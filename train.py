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
import torch
import torch.nn as nn
import torch.nn.functional as F
from random import randint
import sys
from tqdm import tqdm
from argparse import ArgumentParser
import numpy as np
import yaml
import matplotlib.pyplot as plt
sys.path.append("./")
from r2_gaussian.arguments import ModelParams, OptimizationParams, PipelineParams
from r2_gaussian.gaussian import GaussianModel, render, query, initialize_gaussian
from r2_gaussian.utils.general_utils import safe_state
from r2_gaussian.utils.cfg_utils import load_config
from r2_gaussian.utils.log_utils import prepare_output_and_logger
from r2_gaussian.dataset import Scene
from r2_gaussian.utils.loss_utils import l1_loss, ssim, tv_3d_loss
from r2_gaussian.utils.image_utils import metric_vol, metric_proj
from r2_gaussian.utils.plot_utils import show_two_slice
import torchvision.utils as vutils

from r2_gaussian.SAM.get_feature import SAM2FeatureExtractor




def get_xray_rank_loss_stable(gaussians, lambda_iso=0.1):
    scales = gaussians.get_scaling
    scales_sq = torch.square(scales)
    
    # 1. 安全计算 q
    S = torch.sum(scales_sq, dim=-1, keepdim=True)
    q = scales_sq / (S + 1e-8)
    
    # 2. 安全计算熵
    entropy = -torch.sum(q * torch.log(q + 1e-8), dim=-1)
    erank = torch.exp(entropy)
    
    # ---------------------------------------------------------
    # 修正逻辑：
    # 我们希望 erank 远离 1.0 (针)。
    # 只要它远离了 1.0，向 2.0 和 3.0 靠拢的过程应该是平滑的。
    # ---------------------------------------------------------
    eps = 1e-6
    # 模仿论文：在 1.0 处设墙。
    # 这样内部永远是 (erank - 1.0)，最小也是 0 + eps，绝不会出现 NaN。
    log_penalty = -torch.log((erank - 1.0) / 2.0 + eps) # 归一化到 0-1 空间更稳定
    
    # 如果你特别希望它超过 2.0，可以使用 relu 限制
    # 但建议直接使用 log_penalty，因为它会持续产生向 3.0 推进的力
    penalty = torch.relu(log_penalty)

    # 改进 2：强制最小厚度 (非常重要，防止高斯球变薄片)
    # 建议给 min_thickness 一个目标值，比如占平均长度的 1/3
    min_thickness = torch.min(scales, dim=-1)[0]
    avg_thickness = torch.mean(scales, dim=-1)
    thickness_loss = torch.relu(avg_thickness * 0.33 - min_thickness)
    
    return (torch.mean(penalty) + torch.mean(thickness_loss)) * lambda_iso

def build_rotation(r):
    norm = torch.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device='cuda')

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R

def build_scaling_rotation(s, r):
    L = torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")
    R = build_rotation(r)

    L[:,0,0] = s[:,0]
    L[:,1,1] = s[:,1]
    L[:,2,2] = s[:,2]

    L = R @ L
    return L


def training(
    dataset: ModelParams,
    opt: OptimizationParams,
    pipe: PipelineParams,
    tb_writer,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
):
    first_iter = 0

    # Set up dataset
    scene = Scene(dataset, shuffle=False)

    # Set up some parameters
    scanner_cfg = scene.scanner_cfg
    bbox = scene.bbox
    volume_to_world = max(scanner_cfg["sVoxel"])
    max_scale = opt.max_scale * volume_to_world if opt.max_scale else None
    densify_scale_threshold = (
        opt.densify_scale_threshold * volume_to_world
        if opt.densify_scale_threshold
        else None
    )
    scale_bound = None
    if dataset.scale_min > 0 and dataset.scale_max > 0:
        scale_bound = np.array([dataset.scale_min, dataset.scale_max]) * volume_to_world
    queryfunc = lambda x: query(
        x,
        scanner_cfg["offOrigin"],
        scanner_cfg["nVoxel"],
        scanner_cfg["sVoxel"],
        pipe,
    )

    # Set up Gaussians
    gaussians = GaussianModel(scale_bound)
    initialize_gaussian(gaussians, dataset, None)
    scene.gaussians = gaussians
    gaussians.training_setup(opt)
    if checkpoint is not None:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        print(f"Load checkpoint {osp.basename(checkpoint)}.")

    # Set up loss
    use_tv = opt.lambda_tv > 0
    if use_tv:
        print("Use total variation loss")
        tv_vol_size = opt.tv_vol_size
        tv_vol_nVoxel = torch.tensor([tv_vol_size, tv_vol_size, tv_vol_size])
        tv_vol_sVoxel = torch.tensor(scanner_cfg["dVoxel"]) * tv_vol_nVoxel

    # Train
    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)
    ckpt_save_path = osp.join(scene.model_path, "ckpt")
    os.makedirs(ckpt_save_path, exist_ok=True)
    viewpoint_stack = None
    progress_bar = tqdm(range(0, opt.iterations), desc="Train", leave=False)
    progress_bar.update(first_iter)
    first_iter += 1

    # =========================================================
    # [核心新增] 定义DINO模块
    # =========================================================

    # 1. 初始化 SAM2 提取器
    model = SAM2FeatureExtractor() # 确保你使用了之前写的 SAM2 提取器
    model.eval()
    for param in model.parameters():
        param.requires_grad = False




    # =========================================================
    # [核心修改] 预存储所有训练视角的 SAM2 特征
    # =========================================================
    print("Pre-calculating SAM2 features for all GT images...")
    gt_sam_features_cache = {} # 临时存储高维特征
    train_cameras = scene.getTrainCameras()
    
    with torch.no_grad():
        for cam in tqdm(train_cameras, desc="SAM2 Pre-calc"):
            gt_image = cam.original_image.cuda()
            # SAM2 返回 [1, 352, 256, 256]
            feat = model.get_features(gt_image)
            # 必须存入 CPU，因为 SAM2 特征比 DINO 大得多 (约 90MB/张)
            gt_sam_features_cache[cam.uid] = feat.cpu() 

        # 计算每张图的特征 variance
        var_map = feat.var(dim=1)  # [1, H, W]
        plt.imsave("feature_variance.png", var_map[0].cpu().numpy(), cmap="hot")
            
    # # =========================================================
    # # [改进版] 场景自适应 PCA 降维 (针对 SAM2 高分辨率优化)
    # =========================================================
    print("Computing Global PCA for SAM2 features...")
    latent_dim = 16
    all_feat_list = []
    
    # 为了拟合 PCA，我们从每张图中随机抽取点，而不是全部压入内存
    # 因为 SAM2 每张图有 256x256=65536 个点，全量拟合会导致内存崩溃
    for uid in gt_sam_features_cache:
        feat = gt_sam_features_cache[uid] # [1, 352, 256, 256]
        feat_flat = feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1])
        
        # 随机采样：每张图只取 10000 个点用于拟合 PCA
        num_sample = min(feat_flat.shape[0], 10000)
        perm = torch.randperm(feat_flat.shape[0])[:num_sample]
        all_feat_list.append(feat_flat[perm])
    
    # 汇总采样点
    all_feat_tensor = torch.cat(all_feat_list, dim=0).cuda().float()
    
    # 3. 计算均值并中心化 (保持你加入的标准差归一化)
    feat_mean = all_feat_tensor.mean(dim=0)
    feat_std = all_feat_tensor.std(dim=0) + 1e-8
    all_feat_centered = (all_feat_tensor - feat_mean) / feat_std
    
    # 4. 使用 torch.pca_lowrank
    _, _, V = torch.pca_lowrank(all_feat_centered, q=latent_dim)

    # 5. 定义针对 SAM2 的投影函数
    class SAM2PCAProjector(torch.nn.Module):
        def __init__(self, V, mean, std):
            super().__init__()
            self.register_buffer('V', V)      # [352, 64]
            self.register_buffer('mean', mean) # [352]
            self.register_buffer('std', std)   # [352]
        
        def forward(self, x):
            # x shape: [B, 352, H, W]
            B, C, H, W = x.shape
            x = x.permute(0, 2, 3, 1).reshape(-1, C)
            # 标准化并投影
            x = (x - self.mean) / self.std
            x = x @ self.V
            return x.reshape(B, H, W, -1).permute(0, 3, 1, 2)

    pca_projector = SAM2PCAProjector(V, feat_mean, feat_std).cuda()
    print(f"PCA calculation finished for SAM2. Latent dim: {latent_dim}")

    # 6. 压缩所有 GT 特征到 Latent 空间 (256x256x64)
    print("Compressing SAM2 features to latent space...")
    gt_latent_cache = {}
    with torch.no_grad():
        for uid, feat in gt_sam_features_cache.items():
            latent = pca_projector(feat.cuda())
            # L2 归一化是计算相似度的核心
            latent = torch.nn.functional.normalize(latent, p=2, dim=1)
            gt_latent_cache[uid] = latent.cpu() # 压缩后大小减小约 6 倍
    
    # 彻底清理不再需要的高维原始特征
    del gt_sam_features_cache
    torch.cuda.empty_cache()
    # =========================================================


    # [更新版] SAM2 特征相关性验证 (可视化结果将非常清晰)
    # =========================================================
    from sklearn.decomposition import PCA
    import torchvision

    print("Verifying SAM2 feature correlation with PCA visualization...")
    verify_path = osp.join(scene.model_path, "sam2_verification")
    os.makedirs(verify_path, exist_ok=True)

    sample_uids = list(gt_latent_cache.keys())
    step = len(sample_uids) // 4
    test_uids = [sample_uids[0], sample_uids[step], sample_uids[2*step], sample_uids[3*step]]
    
    all_latents_for_viz = []
    for uid in test_uids:
        # latent 为 [1, 64, 256, 256]
        feat = gt_latent_cache[uid].permute(0, 2, 3, 1).reshape(-1, latent_dim)
        all_latents_for_viz.append(feat)
    
    # 1. 全局拟合 PCA (已完成)
    pca_input = torch.cat(all_latents_for_viz, dim=0).numpy()
    pca_3 = PCA(n_components=3)
    pca_features_all = pca_3.fit_transform(pca_input) # 直接获取变换后的所有点

    # 2. 【核心修复】计算全局的统计量，用于统一颜色空间
    # 使用百分位数防止异常值毁掉对比度
    vmin = np.percentile(pca_features_all, 2, axis=0)
    vmax = np.percentile(pca_features_all, 98, axis=0)

    pca_images = []
    rgb_images = [] # 新增：保存原图对比
    target_size = (512, 512)

    cursor = 0
    for uid in test_uids:
        H_feat, W_feat = 128, 128 # 假设你的特征是 256x256
        num_pixels = H_feat * W_feat
        
        # 获取该图片的 PCA 结果
        feat_pca = pca_features_all[cursor : cursor + num_pixels]
        cursor += num_pixels
        
        # 使用全局 vmin/vmax 进行归一化
        feat_pca = (feat_pca - vmin) / (vmax - vmin + 1e-8)
        feat_pca = np.clip(feat_pca, 0, 1) # 截断到 [0, 1] 范围
        
        # 转换为图像格式
        pca_img_low = torch.from_numpy(feat_pca).reshape(H_feat, W_feat, 3).permute(2, 0, 1)
        
        # 插值到高分辨率
        # pca_img_high = torch.nn.functional.interpolate(
        #     pca_img_low.unsqueeze(0),
        #     size=target_size,
        #     mode='bilinear',
        #     align_corners=False
        # ).squeeze(0)
        
        pca_images.append(pca_img_low)
        
        # 顺便获取原图用于对比 (假设你能通过 uid 获取原图)
        # gt_img = get_rgb_by_uid(uid) 
        # rgb_images.append(gt_img)

    # 保存结果
    # 建议将 PCA 图和 RGB 图分两行显示，对比非常直观
    torchvision.utils.save_image(
        pca_images, # 如果有 rgb_images，可以用 pca_images + rgb_images
        osp.join(verify_path, "sam2_cross_view_consistency.png"),
        nrow=4,
        padding=4
    )



    for iteration in range(first_iter, opt.iterations + 1):
        iter_start.record()

        # Update learning rate
        xyz_lr=gaussians.update_learning_rate(iteration)

        # Get one camera for training
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        # Render X-ray projection
        render_pkg = render(viewpoint_cam, gaussians, pipe)
        image, viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["render"],
            render_pkg["viewspace_points"],
            render_pkg["visibility_filter"],
            render_pkg["radii"],
        )

        # Compute loss
        gt_image = viewpoint_cam.original_image.cuda()
        loss = {"total": 0.0}
        render_loss = l1_loss(image, gt_image)
        loss["render"] = render_loss
        loss["total"] += loss["render"]
        if opt.lambda_dssim > 0:
            loss_dssim = 1.0 - ssim(image, gt_image)
            loss["dssim"] = loss_dssim
            loss["total"] = loss["total"] + opt.lambda_dssim * loss_dssim
        # 3D TV loss
        if use_tv:
            # Randomly get the tiny volume center
            tv_vol_center = (bbox[0] + tv_vol_sVoxel / 2) + (
                bbox[1] - tv_vol_sVoxel - bbox[0]
            ) * torch.rand(3)
            vol_pred = query(
                gaussians,
                tv_vol_center,
                tv_vol_nVoxel,
                tv_vol_sVoxel,
                pipe,
            )["vol"]
            loss_tv = tv_3d_loss(vol_pred, reduction="mean")
            loss["tv"] = loss_tv
            loss["total"] = loss["total"] + opt.lambda_tv * loss_tv


        # =========================================================
        # [核心新增] 各向同性 (Rank 3) 正则化
        # =========================================================
        # 建议开启步数：通常在第一次 densification 之后开启 (如 1000步或3000步)
        # 这样可以先让高斯球移动到正确的位置，再约束形状
        if iteration > 3000 and iteration< 20000: 
            iso_reg_weight = 0.01

            loss_iso = get_xray_rank_loss_stable(gaussians, lambda_iso=iso_reg_weight)

            loss["loss_iso"] = loss_iso
            loss["total"] += loss_iso
        # =========================================================

        # # sam_interval = 5
        if iteration > 20000: 
            # 1. 提取渲染图特征
            feat_render = model.get_features(image)
            
            # 2. 降维 (确保你的 pca_projector 输入维度已匹配上面的 160)
            latent_render = pca_projector(feat_render)
            latent_render = torch.nn.functional.normalize(latent_render, p=2, dim=1)
            
            # 3. 获取对应的 GT Latent
            latent_gt = gt_latent_cache[viewpoint_cam.uid].to(latent_render.device)

            # ---------------------------------------------------------
            # [强化 A] 结构相似度损失 (SSIM for Latents)
            # 几何特征非常适合用 SSIM，因为它关注局部结构而不是像素值
            # ---------------------------------------------------------
            # 如果你有 SSIM 函数可以直接用，没有的话可以用 SmoothL1 保持稳定
            cos_sim = torch.nn.functional.cosine_similarity(latent_render, latent_gt, dim=1)
            
            loss_pixel = 1.0 - cos_sim.mean()  # 越小越好，范围 [0, 2]

            error_map = 1.0 - cos_sim
            error_vis = error_map[0].detach().cpu().numpy()
            plt.imsave("debug_cos_error.png", error_vis, cmap="hot")  # 误差大 → 亮色

            
            # ---------------------------------------------------------
            # [强化 C] 动态权重：偏向几何
            # ---------------------------------------------------------
            # 提高 lambda 权重，因为几何特征对高斯球的精细化（Pruning/Splitting）影响更大

            # 这里给 loss_grad 极高的权重 (例如 2.0)，强制 3D 高斯对齐边缘
            total_sam_loss = loss_pixel
            
            loss["loss_sam"] = total_sam_loss
            loss["total"] += 0.01 * total_sam_loss


        # if iteration > 15000:  # 稠密化通常在 ~15k 结束
        #     # 1. 提取渲染图特征
        #     feat_render = model.get_features(image)
            
        #     # 2. 降维 + L2 归一化（保持不变，非常重要）
        #     latent_render = pca_projector(feat_render)
        #     latent_render = torch.nn.functional.normalize(latent_render, p=2, dim=1)  # [B, C, H, W]
            
        #     # 3. 获取对应的 GT Latent（已归一化）
        #     latent_gt = gt_latent_cache[viewpoint_cam.uid].to(latent_render.device)

        #     # ---------------------------------------------------------
        #     # 使用 L2 损失（推荐用于几何对齐）
        #     # ---------------------------------------------------------
        #     l2_error = torch.norm(latent_render - latent_gt, p=2, dim=1)  # [B, H, W]
        #     loss_pixel = l2_error.mean()  # scalar

        #     # 可视化误差图（可选：仅偶尔保存避免 IO 开销）
        #     if iteration % 100 == 0:  # 每 100 轮保存一次 debug 图
        #         error_vis = l2_error[0].detach().cpu().numpy()
        #         plt.imsave("debug_l2_error.png", error_vis, cmap="hot")

        #     # ---------------------------------------------------------
        #     # 加入总损失（权重 0.1 可根据效果调整）
        #     # ---------------------------------------------------------
        #     total_sam_loss = loss_pixel
        #     loss["loss_sam"] = total_sam_loss
        #     loss["total"] += 0.1 * total_sam_loss
        # # =========================================================
        # # [SAM2 版] 语义与几何监督 (每 5 轮执行一次)
        # # =========================================================
        # sam_interval = 5
        # if iteration > 7000 and iteration % sam_interval == 0: 
        #     # 1. 提取渲染图特征
        #     feat_render = model.get_features(image)
            
        #     # 2. 降维
        #     latent_render = pca_projector(feat_render)
            
        #     # 3. L2 归一化（单位超球面）
        #     latent_render = F.normalize(latent_render, p=2, dim=1)
        #     latent_gt = gt_latent_cache[viewpoint_cam.uid].to(latent_render.device)
        #     latent_gt = F.normalize(latent_gt, p=2, dim=1)  # 确保 GT 也归一化！

        #     # ---------------------------------------------------------
        #     # [优化 A] 像素级对齐：余弦损失（✅ 匹配归一化特征）
        #     # ---------------------------------------------------------
        #     cos_sim = F.cosine_similarity(latent_render, latent_gt, dim=1)
        #     loss_pixel = 1.0 - cos_sim.mean()

        #     # ---------------------------------------------------------
        #     # [优化 B] 高频梯度对齐：Sobel 梯度 + L1 loss
        #     # ---------------------------------------------------------
        #     def sobel_gradient(feat):
        #         """计算 Sobel 梯度幅值，保持尺寸不变"""
        #         B, C, H, W = feat.shape
        #         device = feat.device
        #         dtype = feat.dtype
                
        #         # Sobel kernels
        #         sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=dtype, device=device).view(1,1,3,3)
        #         sy = torch.tensor([[-1,-2,-1], [ 0, 0, 0], [ 1, 2, 1]], dtype=dtype, device=device).view(1,1,3,3)
                
        #         feat_flat = feat.view(B*C, 1, H, W)
        #         gx = F.conv2d(feat_flat, sx, padding=1)
        #         gy = F.conv2d(feat_flat, sy, padding=1)
        #         grad_mag = torch.sqrt(gx**2 + gy**2 + 1e-8)
        #         return grad_mag.view(B, C, H, W)

        #     grad_render = sobel_gradient(latent_render)
        #     grad_gt = sobel_gradient(latent_gt)
        #     loss_grad = F.l1_loss(grad_render, grad_gt)

        #     # ---------------------------------------------------------
        #     # [优化 C] 动态权重 & 组合
        #     # ---------------------------------------------------------
        #     max_sam_weight = 0.15
        #     warmup_steps = 8000
        #     current_lambda = min(max_sam_weight, max_sam_weight * (iteration - 7000) / warmup_steps)
            
        #     # 推荐：梯度 loss 权重 0.3 ~ 0.5（不要超过 0.5）
        #     loss_sam2 = loss_pixel + 0.4 * loss_grad
            
        #     loss["loss_sam"] = loss_sam2
        #     loss["total"] += current_lambda * loss_sam2




        loss["total"].backward()
        iter_end.record()
        torch.cuda.synchronize()

        with torch.no_grad():
            # Adaptive control
            # gaussians.max_radii2D[visibility_filter] = torch.max(
            #     gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
            # )
            gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
            # if iteration < opt.densify_until_iter:
            #     if (
            #         iteration > opt.densify_from_iter
            #         and iteration % opt.densification_interval == 0
            #     ):
            #         gaussians.densify_and_prune(
            #             opt.densify_grad_threshold,
            #             opt.density_min_threshold,
            #             opt.max_screen_size,
            #             max_scale,
            #             opt.max_num_gaussians,
            #             densify_scale_threshold,
            #             bbox,
            #         )
            # if gaussians.get_density.shape[0] == 0:
            #     raise ValueError(
            #         "No Gaussian left. Change adaptive control hyperparameters!"
            #     )

            # if iteration % 500 == 0:
            #     # gaussians 是你的 GaussianModel 实例
            #     gaussians.visualize_sampling_logic(iteration,save_path=os.path.join(args.model_path, "sampling_vis"))
                             


            gaussians.perform_mcmc_evolution(
                    iteration=iteration,
                    densify_from_iter=args.densify_from_iter, # 比如 500
                    densify_until_iter=args.densify_until_iter, # 比如 20000
                    densification_interval=args.densification_interval, # 比如 100
                    cap_max=args.cap_max
                )
                

            # Optimization
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)


                L = build_scaling_rotation(gaussians.get_scaling, gaussians.get_rotation)
                actual_covariance = L @ L.transpose(1, 2)

                # 密度版本的噪声注入
                density_values = gaussians.get_density.squeeze(-1)
                
                # 将密度映射到等效不透明度范围
                density_to_opacity_scale = 2.0  # 可调节参数：控制密度到不透明度的映射强度
                effective_opacity = 1.0 - torch.exp(-density_values * density_to_opacity_scale)
                
                # 使用原始的不透明度噪声公式
                def op_sigmoid(x, k=100, x0=0.995):
                    return 1 / (1 + torch.exp(-k * (x - x0)))
                
                noise_weight = op_sigmoid(1 - effective_opacity).unsqueeze(-1)
                noise = torch.randn_like(gaussians._xyz) * noise_weight * args.noise_lr * xyz_lr
                noise = torch.bmm(actual_covariance, noise.unsqueeze(-1)).squeeze(-1)
                gaussians._xyz.add_(noise)


            # Save gaussians
            if iteration in saving_iterations or iteration == opt.iterations:
                tqdm.write(f"[ITER {iteration}] Saving Gaussians")
                scene.save(iteration, queryfunc)

            # Save checkpoints
            if iteration in checkpoint_iterations:
                tqdm.write(f"[ITER {iteration}] Saving Checkpoint")
                torch.save(
                    (gaussians.capture(), iteration),
                    ckpt_save_path + "/chkpnt" + str(iteration) + ".pth",
                )

            # Progress bar
            if iteration % 10 == 0:
                progress_bar.set_postfix(
                    {
                        "loss": f"{loss['total'].item():.1e}",
                        "pts": f"{gaussians.get_density.shape[0]:2.1e}",
                    }
                )
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Logging
            metrics = {}
            for l in loss:
                metrics["loss_" + l] = loss[l].item()
            for param_group in gaussians.optimizer.param_groups:
                metrics[f"lr_{param_group['name']}"] = param_group["lr"]
            training_report(
                tb_writer,
                iteration,
                metrics,
                iter_start.elapsed_time(iter_end),
                testing_iterations,
                scene,
                lambda x, y: render(x, y, pipe),
                queryfunc,
            )


def training_report(
    tb_writer,
    iteration,
    metrics_train,
    elapsed,
    testing_iterations,
    scene: Scene,
    renderFunc,
    queryFunc,
):
    # Add training statistics
    if tb_writer:
        for key in list(metrics_train.keys()):
            tb_writer.add_scalar(f"train/{key}", metrics_train[key], iteration)
        tb_writer.add_scalar("train/iter_time", elapsed, iteration)
        tb_writer.add_scalar(
            "train/total_points", scene.gaussians.get_xyz.shape[0], iteration
        )

    if iteration in testing_iterations:
        # Evaluate 2D rendering performance
        eval_save_path = osp.join(scene.model_path, "eval", f"iter_{iteration:06d}")
        os.makedirs(eval_save_path, exist_ok=True)
        torch.cuda.empty_cache()

        validation_configs = [
            {"name": "render_train", "cameras": scene.getTrainCameras()},
            {"name": "render_test", "cameras": scene.getTestCameras()},
        ]
        psnr_2d, ssim_2d = None, None
        for config in validation_configs:
            if config["cameras"] and len(config["cameras"]) > 0:
                images = []
                gt_images = []
                image_show_2d = []
                # Render projections
                show_idx = np.linspace(0, len(config["cameras"]), 7).astype(int)[1:-1]
                for idx, viewpoint in enumerate(config["cameras"]):
                    image = renderFunc(
                        viewpoint,
                        scene.gaussians,
                    )["render"]
                    gt_image = viewpoint.original_image.to("cuda")
                    images.append(image)
                    gt_images.append(gt_image)
                    if tb_writer and idx in show_idx:
                        image_show_2d.append(
                            torch.from_numpy(
                                show_two_slice(
                                    gt_image[0],
                                    image[0],
                                    f"{viewpoint.image_name} gt",
                                    f"{viewpoint.image_name} render",
                                    vmin=gt_image[0].min() if iteration != 1 else None,
                                    vmax=gt_image[0].max() if iteration != 1 else None,
                                    save=True,
                                )
                            )
                        )
                images = torch.concat(images, 0).permute(1, 2, 0)
                gt_images = torch.concat(gt_images, 0).permute(1, 2, 0)
                psnr_2d, psnr_2d_projs = metric_proj(gt_images, images, "psnr")
                ssim_2d, ssim_2d_projs = metric_proj(gt_images, images, "ssim")
                eval_dict_2d = {
                    "psnr_2d": psnr_2d,
                    "ssim_2d": ssim_2d,
                    "psnr_2d_projs": psnr_2d_projs,
                    "ssim_2d_projs": ssim_2d_projs,
                }
                with open(
                    osp.join(eval_save_path, f"eval2d_{config['name']}.yml"),
                    "w",
                ) as f:
                    yaml.dump(
                        eval_dict_2d, f, default_flow_style=False, sort_keys=False
                    )

                if tb_writer:
                    image_show_2d = torch.from_numpy(
                        np.concatenate(image_show_2d, axis=0)
                    )[None].permute([0, 3, 1, 2])
                    tb_writer.add_images(
                        config["name"] + f"/{viewpoint.image_name}",
                        image_show_2d,
                        global_step=iteration,
                    )
                    tb_writer.add_scalar(
                        config["name"] + "/psnr_2d", psnr_2d, iteration
                    )
                    tb_writer.add_scalar(
                        config["name"] + "/ssim_2d", ssim_2d, iteration
                    )

        # Evaluate 3D reconstruction performance
        vol_pred = queryFunc(scene.gaussians)["vol"]
        vol_gt = scene.vol_gt
        psnr_3d, _ = metric_vol(vol_gt, vol_pred, "psnr")
        ssim_3d, ssim_3d_axis = metric_vol(vol_gt, vol_pred, "ssim")
        eval_dict = {
            "psnr_3d": psnr_3d,
            "ssim_3d": ssim_3d,
            "ssim_3d_x": ssim_3d_axis[0],
            "ssim_3d_y": ssim_3d_axis[1],
            "ssim_3d_z": ssim_3d_axis[2],
        }
        with open(osp.join(eval_save_path, "eval3d.yml"), "w") as f:
            yaml.dump(eval_dict, f, default_flow_style=False, sort_keys=False)
        if tb_writer:
            image_show_3d = np.concatenate(
                [
                    show_two_slice(
                        vol_gt[..., i],
                        vol_pred[..., i],
                        f"slice {i} gt",
                        f"slice {i} pred",
                        vmin=vol_gt[..., i].min(),
                        vmax=vol_gt[..., i].max(),
                        save=True,
                    )
                    for i in np.linspace(0, vol_gt.shape[2], 7).astype(int)[1:-1]
                ],
                axis=0,
            )
            image_show_3d = torch.from_numpy(image_show_3d)[None].permute([0, 3, 1, 2])
            tb_writer.add_images(
                "reconstruction/slice-gt_pred_diff",
                image_show_3d,
                global_step=iteration,
            )
            tb_writer.add_scalar("reconstruction/psnr_3d", psnr_3d, iteration)
            tb_writer.add_scalar("reconstruction/ssim_3d", ssim_3d, iteration)
        tqdm.write(
            f"[ITER {iteration}] Evaluating: psnr3d {psnr_3d:.3f}, ssim3d {ssim_3d:.3f}, psnr2d {psnr_2d:.3f}, ssim2d {ssim_2d:.3f}"
        )

        # Record other metrics
        if tb_writer:
            tb_writer.add_histogram(
                "scene/density_histogram", scene.gaussians.get_density, iteration
            )

    torch.cuda.empty_cache()


if __name__ == "__main__":
    # fmt: off
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[5_000, 10_000, 15_000,18_000,19_000,20_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    args.test_iterations.append(args.iterations)
    args.test_iterations.append(1)
    # fmt: on

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Load configuration files
    args_dict = vars(args)
    if args.config is not None:
        print(f"Loading configuration file from {args.config}")
        cfg = load_config(args.config)
        for key in list(cfg.keys()):
            args_dict[key] = cfg[key]

    # Set up logging writer
    tb_writer = prepare_output_and_logger(args)

    print("Optimizing " + args.model_path)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        tb_writer,
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
    )

    # All done
    print("Training complete.")
