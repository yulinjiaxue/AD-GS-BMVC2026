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
import matplotlib.pyplot as plt
import sys
import torch
from torch import nn
import numpy as np
import pickle
import torch.nn.functional as F
from plyfile import PlyData, PlyElement
import pyvista as pv
import nibabel as nib

sys.path.append("./")
from r2_gaussian.utils.reloc_utils import compute_relocation_cuda
from simple_knn._C import distCUDA2
from r2_gaussian.utils.general_utils import t2a
from r2_gaussian.utils.system_utils import mkdir_p
from r2_gaussian.utils.gaussian_utils import (
    inverse_sigmoid,
    get_expon_lr_func,
    build_rotation,
    inverse_softplus,
    strip_symmetric,
    build_scaling_rotation,
)

EPS = 1e-5


class GaussianModel:
    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        if self.scale_bound is not None:
            scale_min_bound, scale_max_bound = self.scale_bound
            assert (
                scale_min_bound < scale_max_bound
            ), "scale_min must be smaller than scale_max."
            self.scaling_activation = (
                lambda x: torch.sigmoid(x) * (scale_max_bound - scale_min_bound)
                + scale_min_bound
            )
            self.scaling_inverse_activation = lambda x: inverse_sigmoid(
                torch.relu((x - scale_min_bound) / (scale_max_bound - scale_min_bound))
            )
        else:
            # self.scaling_activation = torch.exp
            self.scaling_activation = lambda x: torch.exp(torch.clamp(x, min=-10, max=10))
            self.scaling_inverse_activation = torch.log
        self.covariance_activation = build_covariance_from_scaling_rotation

        # self.density_activation = torch.nn.Softplus()  # use softplus for [0, +inf]

        self.density_activation = lambda x: torch.clamp(torch.nn.functional.softplus(x), max=25.0)

        self.density_inverse_activation = inverse_softplus

        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, scale_bound=None):
        self._xyz = torch.empty(0)  # world coordinate
        self._scaling = torch.empty(0)  # 3d scale
        self._rotation = torch.empty(0)  # rotation expressed in quaternions
        self._density = torch.empty(0)  # density
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.importance_accum = torch.empty(0)
        self.importance_denom = torch.empty(0)
        self.optimizer = None
        self.spatial_lr_scale = 0
        self.scale_bound = scale_bound
        self.setup_functions()

    def capture(self):
        return (
            self._xyz,
            self._scaling,
            self._rotation,
            self._density,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self.scale_bound,
        )

    def restore(self, model_args, training_args):
        (
            self._xyz,
            self._scaling,
            self._rotation,
            self._density,
            self.max_radii2D,
            xyz_gradient_accum,
            denom,
            opt_dict,
            self.spatial_lr_scale,
            self.scale_bound,
        ) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)
        self.setup_functions()  # Reset activation functions

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_density(self):
        return self.density_activation(self._density)
    
    def parameters(self):
        """返回所有受优化器管理的可学习参数列表"""
        return [
            self._xyz,
            self._density,
            self._scaling,
            self._rotation
        ]

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(
            self.get_scaling, scaling_modifier, self._rotation
        )

    def create_from_pcd(self, xyz, density, spatial_lr_scale: float):
        self.spatial_lr_scale = spatial_lr_scale

        fused_point_cloud = torch.tensor(xyz).float().cuda()
        print(
            "Initialize gaussians from {} estimated points".format(
                fused_point_cloud.shape[0]
            )
        )
        fused_density = (
            self.density_inverse_activation(torch.tensor(density)).float().cuda()
        )
        dist = torch.sqrt(
            torch.clamp_min(
                distCUDA2(fused_point_cloud),
                0.001**2,
            )
        )
        if self.scale_bound is not None:
            dist = torch.clamp(
                dist, self.scale_bound[0] + EPS, self.scale_bound[1] - EPS
            )  # Avoid overflow

        scales = self.scaling_inverse_activation(dist)[..., None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._density = nn.Parameter(fused_density.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

        #! Generate one gaussian for debugging purpose
        if False:
            print("Initialize one gaussian")
            fused_xyz = (
                torch.tensor([[0.0, 0.0, 0.0]]).float().cuda()
            )  # position: [0,0,0]
            fused_density = self.density_inverse_activation(
                torch.tensor([[0.8]]).float().cuda()
            )  # density: 0.8
            scales = self.scaling_inverse_activation(
                torch.tensor([[0.5, 0.5, 0.5]]).float().cuda()
            )  # scale: 0.5
            rots = (
                torch.tensor([[1.0, 0.0, 0.0, 0.0]]).float().cuda()
            )  # quaternion: [1, 0, 0, 0]
            # rots = torch.tensor([[0.966, -0.259, 0, 0]]).float().cuda()
            self._xyz = nn.Parameter(fused_xyz.requires_grad_(True))
            self._scaling = nn.Parameter(scales.requires_grad_(True))
            self._rotation = nn.Parameter(rots.requires_grad_(True))
            self._density = nn.Parameter(fused_density.requires_grad_(True))
            self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def training_setup(self, training_args):
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.importance_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.importance_denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {
                "params": [self._xyz],
                "lr": training_args.position_lr_init * self.spatial_lr_scale,
                "name": "xyz",
            },
            {
                "params": [self._density],
                "lr": training_args.density_lr_init * self.spatial_lr_scale,
                "name": "density",
            },
            {
                "params": [self._scaling],
                "lr": training_args.scaling_lr_init * self.spatial_lr_scale,
                "name": "scaling",
            },
            {
                "params": [self._rotation],
                "lr": training_args.rotation_lr_init * self.spatial_lr_scale,
                "name": "rotation",
            },
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final * self.spatial_lr_scale,
            max_steps=training_args.position_lr_max_steps,
        )
        self.density_scheduler_args = get_expon_lr_func(
            lr_init=training_args.density_lr_init * self.spatial_lr_scale,
            lr_final=training_args.density_lr_final * self.spatial_lr_scale,
            max_steps=training_args.density_lr_max_steps,
        )
        self.scaling_scheduler_args = get_expon_lr_func(
            lr_init=training_args.scaling_lr_init * self.spatial_lr_scale,
            lr_final=training_args.scaling_lr_final * self.spatial_lr_scale,
            max_steps=training_args.scaling_lr_max_steps,
        )
        self.rotation_scheduler_args = get_expon_lr_func(
            lr_init=training_args.rotation_lr_init * self.spatial_lr_scale,
            lr_final=training_args.rotation_lr_final * self.spatial_lr_scale,
            max_steps=training_args.rotation_lr_max_steps,
        )

    def update_learning_rate(self, iteration):
        """Learning rate scheduling per step"""
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group["lr"] = lr
                return lr
            if param_group["name"] == "density":
                lr = self.density_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "scaling":
                lr = self.scaling_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "rotation":
                lr = self.rotation_scheduler_args(iteration)
                param_group["lr"] = lr

    def construct_list_of_attributes(self):
        l = ["x", "y", "z", "nx", "ny", "nz"]
        # All channels except the 3 DC
        l.append("density")
        for i in range(self._scaling.shape[1]):
            l.append("scale_{}".format(i))
        for i in range(self._rotation.shape[1]):
            l.append("rot_{}".format(i))
        return l

    def save_ply(self, path):
        # We save pickle files to store more information

        mkdir_p(os.path.dirname(path))

        xyz = t2a(self._xyz)
        densities = t2a(self._density)
        scale = t2a(self._scaling)
        rotation = t2a(self._rotation)

        out = {
            "xyz": xyz,
            "density": densities,
            "scale": scale,
            "rotation": rotation,
            "scale_bound": self.scale_bound,
        }
        with open(path, "wb") as f:
            pickle.dump(out, f, pickle.HIGHEST_PROTOCOL)

    def reset_density(self, reset_density=1.0):
        densities_new = self.density_inverse_activation(
            torch.min(
                self.get_density, torch.ones_like(self.get_density) * reset_density
            )
        )
        optimizable_tensors = self.replace_tensor_to_optimizer(densities_new, "density")
        self._density = optimizable_tensors["density"]

    def load_ply(self, path):
        # We load pickle file.
        with open(path, "rb") as f:
            data = pickle.load(f)

        self._xyz = nn.Parameter(
            torch.tensor(data["xyz"], dtype=torch.float, device="cuda").requires_grad_(
                True
            )
        )
        self._density = nn.Parameter(
            torch.tensor(
                data["density"], dtype=torch.float, device="cuda"
            ).requires_grad_(True)
        )
        self._scaling = nn.Parameter(
            torch.tensor(
                data["scale"], dtype=torch.float, device="cuda"
            ).requires_grad_(True)
        )
        self._rotation = nn.Parameter(
            torch.tensor(
                data["rotation"], dtype=torch.float, device="cuda"
            ).requires_grad_(True)
        )
        self.scale_bound = data["scale_bound"]
        self.setup_functions()  # Reset activation functions

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group["params"][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group["params"][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    (group["params"][0][mask].requires_grad_(True))
                )
                self.optimizer.state[group["params"][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    group["params"][0][mask].requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._density = optimizable_tensors["density"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat(
                    (stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0
                )
                stored_state["exp_avg_sq"] = torch.cat(
                    (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)),
                    dim=0,
                )

                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    torch.cat(
                        (group["params"][0], extension_tensor), dim=0
                    ).requires_grad_(True)
                )
                self.optimizer.state[group["params"][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    torch.cat(
                        (group["params"][0], extension_tensor), dim=0
                    ).requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(
        self,
        new_xyz,
        new_densities,
        new_scaling,
        new_rotation,
        new_max_radii2D,
    ):
        d = {
            "xyz": new_xyz,
            "density": new_densities,
            "scaling": new_scaling,
            "rotation": new_rotation,
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._density = optimizable_tensors["density"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.cat([self.max_radii2D, new_max_radii2D], dim=-1)

    def replace_tensors_to_optimizer(self, inds=None):
        """
        将模型参数替换到优化器中，用于更新优化器管理的张量
        
        参数:
            inds: 可选，索引列表，指定需要重置动量状态的参数位置
                如果提供，只重置指定位置的动量状态；否则重置全部参数
        
        返回:
            optimizable_tensors: 包含所有可优化张量的字典
        """
        
        # 创建模型参数字典，将参数名称映射到对应的张量
        tensors_dict = {
            "xyz": self._xyz,                    # 3D高斯点的位置坐标
            "density": self._density,            # 密度参数
            "scaling": self._scaling,            # 缩放参数
            "rotation": self._rotation           # 旋转参数
        }

        # 初始化可优化张量字典
        optimizable_tensors = {}
        
        # 遍历优化器中的所有参数组
        for group in self.optimizer.param_groups:
            # 确保每个参数组只有一个参数
            assert len(group["params"]) == 1
            
            # 获取当前参数组对应的张量
            tensor = tensors_dict[group["name"]]
            
            # 获取优化器中该参数的当前状态（包括动量等）
            stored_state = self.optimizer.state.get(group['params'][0], None)
            
            # 处理动量状态
            if stored_state is not None:
                if inds is not None:
                    # 如果指定了索引，只重置指定位置的动量状态
                    stored_state["exp_avg"][inds] = 0        # 重置一阶动量（均值）
                    stored_state["exp_avg_sq"][inds] = 0     # 重置二阶动量（平方均值）
                else:
                    # 如果没有指定索引，重置整个张量的动量状态
                    stored_state["exp_avg"] = torch.zeros_like(tensor)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                # 从优化器状态中删除旧的参数
                del self.optimizer.state[group['params'][0]]
                
                # 创建新的参数，设置为需要梯度计算
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                
                # 将保存的状态重新关联到新的参数
                self.optimizer.state[group['params'][0]] = stored_state
            else:
                # 如果没有存储状态，直接创建新参数
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
            
            # 将新参数添加到可优化张量字典中
            optimizable_tensors[group["name"]] = group["params"][0]

        # 更新模型实例的参数引用，指向优化器管理的新参数
        self._xyz = optimizable_tensors["xyz"]
        self._density = optimizable_tensors["density"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        # 清空GPU缓存，释放内存
        torch.cuda.empty_cache()
        
        # 返回包含所有可优化张量的字典
        return optimizable_tensors

    

    def _update_params(self, idxs, ratio):
        new_density, new_scaling = compute_relocation_cuda(
            opacity_old=self.get_density[idxs, 0],
            scale_old=self.get_scaling[idxs],
            N=ratio[idxs, 0] + 1
        )
        
        new_density = self.density_inverse_activation(new_density)
        new_scaling = self.scaling_inverse_activation(new_scaling.reshape(-1, 3))

        return self._xyz[idxs], new_density, new_scaling, self._rotation[idxs]
    

    def _sample_alives(self, probs, num, alive_indices=None):
            # 检查概率值是否有效
        if torch.isnan(probs).any() or torch.isinf(probs).any():
            print("Warning: probs contains NaN or Inf values")
            probs = torch.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
        probs = probs / (probs.sum() + torch.finfo(torch.float32).eps)
        sampled_idxs = torch.multinomial(probs, num, replacement=True)
        if alive_indices is not None:
            sampled_idxs = alive_indices[sampled_idxs]
        ratio = torch.bincount(sampled_idxs).unsqueeze(-1)
        return sampled_idxs, ratio

    def _sample_alives(self, probs, num, alive_indices=None):
        # 概率有效性检查
        if torch.isnan(probs).any() or torch.isinf(probs).any():
            print("Warning: probs contains NaN or Inf values")
            print("sample_nei")
            probs = torch.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
        
        probs_sum = probs.sum()
        if probs_sum <= 0:
            probs = torch.ones_like(probs) / len(probs)
        else:
            probs = probs / probs_sum
        
        sampled_idxs = torch.multinomial(probs, num, replacement=True)
        
        original_sampled_idxs = sampled_idxs.clone()
        
        if alive_indices is not None:
            sampled_idxs = alive_indices[sampled_idxs]
        
        # 重新映射到连续范围用于 bincount
        if alive_indices is not None:
            unique_indices, inverse_indices = torch.unique(sampled_idxs, return_inverse=True)
            bincount_result = torch.bincount(inverse_indices, minlength=len(unique_indices))
            
            # 创建完整大小的 ratio 张量
            ratio = torch.zeros(torch.max(sampled_idxs).item() + 1 if len(sampled_idxs) > 0 else 1, 
                            device=sampled_idxs.device)
            ratio[unique_indices] = bincount_result.float()
            ratio = ratio.unsqueeze(-1)
        else:
            ratio = torch.bincount(sampled_idxs).unsqueeze(-1)
        
        return sampled_idxs, ratio



    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True
        )
        self.denom[update_filter] += 1



    # def _compute_density_grad_probs(self, iteration, indices=None):
    #     """
    #     计算采样概率：
    #     - 前期（<1000）：仅由密度驱动
    #     - 中期（1000~3000）：密度 + 梯度，alpha 线性增长
    #     - 后期（>=3000）：固定混合比例
    #     """
    #     densities = self.get_density.squeeze(-1)
    #     if indices is not None:
    #         densities = densities[indices]

    #     # 基础密度分数（始终使用 log1p）
    #     density_factor = torch.log1p(densities)

    #     if iteration < 3000:
    #         scores = density_factor
    #     else:
    #         # 提取平均梯度
    #         avg_grads = self.xyz_gradient_accum / (self.denom + 1e-8)
    #         if indices is not None:
    #             avg_grads = avg_grads[indices]
    #         avg_grads = avg_grads.squeeze(-1)
    #         grad_factor = torch.log1p(avg_grads)

    #         print("density_factor",density_factor.min(),density_factor.max())
    #         print("grad_factor",grad_factor.min(),grad_factor.max())

    #         # === 动态 alpha 预热 ===
    #         warmup_start = 3000
    #         warmup_end = 10000
    #         target_alpha = 1

    #         if iteration >= warmup_end:
    #             alpha = target_alpha
    #         else:
    #             t = (iteration - warmup_start) / (warmup_end - warmup_start)
    #             alpha = t * target_alpha  # 线性增长

    #         # 混合得分：保留密度主导性，梯度作为加成
    #         scores = density_factor + (1.0 + alpha * grad_factor)

    #     # 转为概率
    #     probs = F.softmax(scores, dim=0)
    #     if torch.isnan(probs).any():
    #         probs = torch.nan_to_num(probs, nan=1.0 / len(probs))
    #     return probs

    # def _compute_density_grad_probs(self, iteration, indices=None):
    #     # 1. 提取基础特征
    #     densities = self.get_density.squeeze(-1)
    #     # 计算平均梯度
    #     avg_grads = self.xyz_gradient_accum / (self.denom + 1e-8)
    #     avg_grads = avg_grads.squeeze(-1)

    #     if indices is not None:
    #         densities = densities[indices]
    #         avg_grads = avg_grads[indices]

    #     # 2. 变换到 Log 空间
    #     d_feat = torch.log1p(densities)
    #     g_feat = torch.log1p(avg_grads)

    #     # 3. === 核心改进：标准化 (Standardization) ===
    #     # 将 D 和 G 都拉到 均值0, 标准差1 的分布
    #     # 这样无论 D 比 G 大多少倍，它们对概率的影响力现在是 1:1 的
    #     d_norm = (d_feat - d_feat.mean()) / (d_feat.std() + 1e-8)
    #     g_norm = (g_feat - g_feat.mean()) / (g_feat.std() + 1e-8)

    #     # # 4. 动态权重 (Warmup)
    #     # warmup_start, warmup_end = 3000, 10000
    #     # if iteration < warmup_start:
    #     #     scores = d_norm
    #     # else:
    #     #     # 计算 alpha (0 -> 1)
    #     #     alpha = min(1.0, (iteration - warmup_start) / (warmup_end - warmup_start))
            
    #     #     # 混合得分：这里可以调整混合比例
    #     #     # 例如：(1-w)*Density + w*Gradient
    #     #     # 建议给梯度稍微多一点点权重，比如最终 0.4:0.6
    #     #     w = 0.6 * alpha 
    #     #     scores = (1 - w) * d_norm + w * g_norm
    #     scores=d_norm

    #     # 5. Softmax 转概率 (建议加入温度系数 T)
    #     # T > 1 会让分布更平滑，T < 1 让分布更集中
    #     # 鉴于你的 scores 现在是标准化过的，范围通常在 -3 ~ 3 之间，T=1 是合适的
    #     probs = F.softmax(scores, dim=0)
        
    #     # 兜底处理
    #     if torch.isnan(probs).any():
    #         probs = torch.nan_to_num(probs, nan=1.0 / len(probs))
            
    #     return probs

    
    def _compute_density_grad_probs(self, iteration,indices =None):
        if indices is not None:
            densities=self.get_density[indices, 0].squeeze(-1)
        else:
            densities=self.get_density.squeeze(-1)
        scores = torch.log1p(densities)
        avg_grads = self.xyz_gradient_accum / (self.denom + 1e-8)
        avg_grads = avg_grads.squeeze(-1)
        if indices is not None:
            avg_grads = avg_grads[indices]
        g_feat = torch.log1p(avg_grads)
        probs_grad = F.softmax(g_feat, dim=0)
        probs_density = F.softmax(scores, dim=0)

        warmup_start, warmup_end = 3000, 10000

        alpha = min(1.0, (iteration - warmup_start) / (warmup_end - warmup_start))
        
        # 混合得分：这里可以调整混合比例
        # 例如：(1-w)*Density + w*Gradient
        # 建议给梯度稍微多一点点权重，比如最终 0.4:0.6
        w = 0.6 * alpha 

        # probs=(1-w)*probs_density+w*probs_grad

        probs=probs_grad
        
        return probs
    # def _compute_density_grad_probs(self, iteration,indices =None):
    #     if indices is not None:
    #         densities=self.get_density[indices, 0].squeeze(-1)
    #     else:
    #         densities=self.get_density.squeeze(-1)
    #     scores = torch.log1p(densities)
    #     probs = F.softmax(scores, dim=0)
        
    #     return probs


    # def _compute_density_grad_probs(self, iteration, indices=None):
    #     if indices is not None:
    #         densities = self.get_density[indices, 0].squeeze(-1)
    #     else:
    #         densities = self.get_density.squeeze(-1)

    #     # --- 第一步：统计诊断 (无梯度计算) ---
    #     with torch.no_grad():
    #         # 1. 计算中位数 (对极值免疫)
    #         med = torch.median(densities)
            
    #         # 2. 计算 MAD (Median Absolute Deviation)
    #         # 它反映了正常点波动的“基本单位”
    #         abs_dev = torch.abs(densities - med)
    #         mad = torch.median(abs_dev) + 1e-6 # 防止除以0
            
    #         # 3. 计算每个点的“离谱程度” (Modified Z-score)
    #         # 正常点的 scores 绝大部分在 0-5 之间
    #         # 金属点的 scores 往往能到 100-1000
    #         outlier_scores = abs_dev / mad

    #     # --- 第二步：差异化处理 ---
    #     # 我们定义一个“禁飞区”阈值，比如 K=20
    #     # 这个阈值非常稳健，因为正常组织再密，也很难超过中位数的 20 倍 MAD
    #     is_outlier = outlier_scores > 50.0 
        
    #     # 打印一下，看看抓住了多少个“内鬼”，方便你调试
    #     if iteration % 100 == 0:
    #         print(f"Detected {is_outlier.sum().item()} metal-like outliers.")

    #     # 计算基础分数
    #     scores = torch.log1p(densities)

    #     # --- 第三步：概率置零 (硬剔除) ---
    #     # 直接把那些“离谱”的点的 score 降到极低，让 Softmax 彻底忽略它们
    #     scores = torch.where(is_outlier, 
    #                         torch.full_like(scores, -1e9), 
    #                         scores)

    #     # --- 第四步：计算最终概率 ---
    #     probs = F.softmax(scores, dim=0)
        
    #     return probs

        
    def relocate_gs(self, iteration,dead_mask=None):
            if dead_mask.sum() == 0:
                return
    
            alive_mask = ~dead_mask 
            dead_indices = dead_mask.nonzero(as_tuple=True)[0]
            alive_indices = alive_mask.nonzero(as_tuple=True)[0]

            if alive_indices.shape[0] <= 0:
                return


            probs = self._compute_density_grad_probs(iteration,indices=alive_indices)
            if torch.isnan(probs).any() or torch.isinf(probs).any():
                print(f"Warning: probs contains NaN or Inf values")
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.99, neginf=0.0)
            
            reinit_idx, ratio = self._sample_alives(alive_indices=alive_indices, probs=probs, num=dead_indices.shape[0])

                    
            (
                # self._xyz[dead_indices], 
                new_xyz,
                # self._density[dead_indices],
                # self._scaling[dead_indices],

                new_density,  # 这里应该是新变量，不是直接赋值给 self._density
                new_scaling,
                self._rotation[dead_indices] 
            ) = self._update_params(reinit_idx, ratio=ratio)
    

            # 在赋值前添加形状检查
            if new_density.dim() == 1:
                new_density = new_density.unsqueeze(-1)  # 从 [2500] 转换为 [2500, 1]

            new_density = torch.nan_to_num(new_density, nan=0.0, posinf=1.0, neginf=0.0)
            
            new_scaling = torch.nan_to_num(new_scaling, nan=0.001, posinf=1.0, neginf=0.001)

            # --- 核心改进 A: 空间扰动 (Jitter) ---
            # 防止多个高斯点重合在同一个坐标导致渲染梯度爆炸
            # 扰动范围设为该点缩放大小的 10%
            jitter = torch.randn_like(new_xyz) * (torch.exp(new_scaling) * 0.1)
            new_xyz = new_xyz + jitter


            # 赋值操作
            # 7. 统一清理无效数值 (NaN/Inf)
            new_xyz = torch.nan_to_num(new_xyz, nan=0.0)
            new_density = torch.nan_to_num(new_density, nan=0.0)
            new_scaling = torch.nan_to_num(new_scaling, nan=-10.0) # 缩放 nan 则设为极小值

            # 8. 最终赋值给模型参数
            self._xyz[dead_indices] = new_xyz
            self._density[dead_indices] = new_density
            self._scaling[dead_indices] = new_scaling
            self._density[reinit_idx] = self._density[dead_indices]
            self._scaling[reinit_idx] = self._scaling[dead_indices]

            self.replace_tensors_to_optimizer(inds=reinit_idx) 

    def add_new_gs(self, iteration,cap_max):
            current_num_points = self._density.shape[0]
            target_num = min(cap_max, int(1.05 * current_num_points))
            num_new = max(0, target_num - current_num_points)

            if num_new <= 0:
                return 0

            # --- 基于 MCMC 梯度的采样概率 ---
            probs = self._compute_density_grad_probs(iteration)

            if torch.isnan(probs).any() or torch.isinf(probs).any():
                print(self.get_density.min(),self.get_density.max(),self.get_density.mean())
                print("Warning: probs contains NaN or Inf values")
                print("add_nei")
                probs = torch.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)

            # 采样需要克隆的索引
            add_idx, ratio = self._sample_alives(probs=probs, num=num_new)

            # 生成新参数
            (
                new_xyz, 
                new_density,
                new_scaling,
                new_rotation 
            ) = self._update_params(add_idx, ratio=ratio)

            # 在赋值前添加形状检查
            if new_density.dim() == 1:
                new_density = new_density.unsqueeze(-1)  # 从 [2500] 转换为 [2500, 1]

            self._density[add_idx] = new_density
            self._scaling[add_idx] = new_scaling

            new_max_radii2D = self.max_radii2D[add_idx]
        
            self.densification_postfix(new_xyz, new_density, new_scaling, new_rotation, new_max_radii2D)

            # self.densification_postfix(new_xyz,new_density, new_scaling, new_rotation, reset_params=False)
            self.replace_tensors_to_optimizer(inds=add_idx)

            return num_new



    def perform_mcmc_evolution(
        self, 
        iteration, 
        densify_from_iter, 
        densify_until_iter, 
        densification_interval, 
        cap_max
    ):
        """
        统合 MCMC 演化函数：包含无效点清理、重定位和新点增长。
        """
        # 1. 检查是否在执行区间内
        if not (densify_from_iter <= iteration <= densify_until_iter and iteration % densification_interval == 0):
            return

        # 2. 动态调整剪枝分位数 (根据训练进度)
        progress = iteration / densify_until_iter
        if progress < 0.3:
            quantile = 0.02
        elif progress < 0.6:
            quantile = 0.015
        else:
            quantile = 0.01

        # 3. 清理无效点 (NaN/Inf)
        density_values = self.get_density.squeeze(-1)
        invalid_mask = torch.isnan(density_values) | torch.isinf(density_values)
        if invalid_mask.sum() > 0:
            print(f"[MCMC] Pruning {invalid_mask.sum().item()} invalid (NaN/Inf) points.")
            self.prune_points(invalid_mask)
            # 更新清理后的数据
            density_values = self.get_density.squeeze(-1)

        # 4. 确定死点掩码 (基于低密度分位数)
        if quantile > 0 and torch.isfinite(density_values).sum() > 0:
            quantile_value = torch.quantile(density_values[torch.isfinite(density_values)], quantile)
            dead_mask = density_values <= quantile_value
        else:
            dead_mask = torch.zeros_like(density_values, dtype=torch.bool)
        
        if dead_mask.sum() > 0:
            self.relocate_gs(iteration,dead_mask=dead_mask)
        self.add_new_gs(iteration,cap_max=cap_max)



    # def visualize_sampling_logic(self, iteration, save_path="./vis_probs"):

    #     os.makedirs(save_path, exist_ok=True)
        
    #     with torch.no_grad():
    #         # 1. 计算原始分值 (在 Softmax 之前看分值，对比度更高)
    #         avg_grads = self.xyz_gradient_accum / (self.denom + 1e-8)
    #         avg_grads = avg_grads.squeeze(-1)
    #         score_grad = F.softmax(torch.log1p(avg_grads.squeeze(-1)), dim=0) # 梯度分值
            
    #         densities = self.get_density.squeeze(-1)
    #         score_dens = F.softmax(torch.log1p(self.get_density.squeeze(-1)),dim=0) # 密度分值
            
    #         xyz = self.get_xyz.cpu().numpy()
            
    #         # 2. 选取 Top 10% 的高概率点，这最能代表“采样趋势”
    #         num_top = int(len(xyz) * 0.1)
    #         _, top_idx_grad = torch.topk(score_grad, num_top)
    #         _, top_idx_dens = torch.topk(score_dens, num_top)

    #     fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
    #     # 设置显示范围，聚焦在中心区域
    #     crop_range = [-1.8, 1.8] 

    #     # --- 左图：梯度引导下，点会加在哪里？ ---
    #     # 灰色的背景点（所有点）
    #     axes[0].scatter(xyz[::5, 0], xyz[::5, 1], c='lightgrey', s=1, alpha=0.1) 
    #     # 红色的 Top 点（采样目标）
    #     sc1 = axes[0].scatter(xyz[top_idx_grad.cpu(), 0], xyz[top_idx_grad.cpu(), 1], 
    #                         c=score_grad[top_idx_grad].cpu(), s=2, cmap='autumn', alpha=0.6)
    #     axes[0].set_title(f"Where will points be added?\n(Gradient-based Top 10%)", fontsize=14)
    #     axes[0].set_xlim(crop_range); axes[0].set_ylim(crop_range)
        
    #     # --- 右图：密度引导下，点会加在哪里？ ---
    #     # 灰色的背景点
    #     axes[1].scatter(xyz[::5, 0], xyz[::5, 1], c='lightgrey', s=1, alpha=0.1)
    #     # 绿/蓝色的 Top 点
    #     sc2 = axes[1].scatter(xyz[top_idx_dens.cpu(), 0], xyz[top_idx_dens.cpu(), 1], 
    #                         c=score_dens[top_idx_dens].cpu(), s=2, cmap='winter', alpha=0.6)
    #     axes[1].set_title(f"Where will points be added?\n(Density-based Top 10%)", fontsize=14)
    #     axes[1].set_xlim(crop_range); axes[1].set_ylim(crop_range)

    #     # 标注：梯度法产生的“射线条纹”和密度的“解剖对齐”
    #     axes[0].annotate('Unreliable/Noisy\nRay-like artifacts', xy=(-1, 1), xytext=(-1.5, 1.5),
    #                     arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))
    #     axes[1].annotate('Structurally Aligned\nwith Anatomy', xy=(0.5, 0.5), xytext=(1.0, 1.2),
    #                     arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))

    #     plt.tight_layout()
    #     plt.savefig(os.path.join(save_path, f"comparison_v2_{iteration}.png"), dpi=300)
    #     plt.close()


    def visualize_sampling_logic(self, iteration, save_path="./vis_probs", num_samples=10000):
        os.makedirs(save_path, exist_ok=True)
        
        with torch.no_grad():
            # 1. 计算原始分值
            # 梯度分值
            avg_grads = self.xyz_gradient_accum / (self.denom + 1e-8)
            avg_grads = avg_grads.squeeze(-1)
            # 使用 log1p 缩小动态范围，然后 Softmax
            score_grad = F.softmax(torch.log1p(avg_grads), dim=0) 
            
            # 密度分值
            densities = self.get_density.squeeze(-1)
            score_dens = F.softmax(torch.log1p(densities), dim=0)
            
            xyz = self.get_xyz.cpu().numpy()
            
            # 2. 选取固定数量的 Top 点
            num_top = min(num_samples, len(xyz))
            val_grad, top_idx_grad = torch.topk(score_grad, num_top)
            val_dens, top_idx_dens = torch.topk(score_dens, num_top)

            # 转换为 CPU 用于绘图
            top_idx_grad = top_idx_grad.cpu().numpy()
            top_idx_dens = top_idx_dens.cpu().numpy()
            
            # 为了让颜色更鲜艳，进行简单的线性归一化到 [0, 1] 用于颜色映射
            def normalize_for_plot(val):
                return (val - val.min()) / (val.max() - val.min() + 1e-8)

            colors_grad = normalize_for_plot(val_grad).cpu().numpy()
            colors_dens = normalize_for_plot(val_dens).cpu().numpy()

        # 3. 创建 3x2 的画布 (行: 3个平面; 列: 梯度 vs 密度)
        fig, axes = plt.subplots(3, 2, figsize=(16, 22))
        crop_range = [-1.8, 1.8]
        planes = [
            (0, 1, "X", "Y"), # XY平面
            (1, 2, "Y", "Z"), # YZ平面
            (0, 2, "X", "Z")  # XZ平面
        ]

        for i, (idx1, idx2, label1, label2) in enumerate(planes):
            # --- 左列：梯度引导 (Gradient-based) ---
            ax_g = axes[i, 0]
            # 背景点
            ax_g.scatter(xyz[::10, idx1], xyz[::10, idx2], c='lightgrey', s=0.5, alpha=0.05)
            # 高概率点 (使用 magma 色带，非常鲜艳)
            sc1 = ax_g.scatter(xyz[top_idx_grad, idx1], xyz[top_idx_grad, idx2], 
                            c=colors_grad, s=3, cmap='magma', alpha=0.8)
            ax_g.set_title(f"Gradient-based Selection ({label1}-{label2})\nTop {num_top} points", fontsize=12)
            ax_g.set_xlim(crop_range); ax_g.set_ylim(crop_range)
            ax_g.set_xlabel(f"{label1} axis"); ax_g.set_ylabel(f"{label2} axis")
            plt.colorbar(sc1, ax=ax_g, shrink=0.6, label="Relative Probability")

            # --- 右列：密度引导 (Density-based) ---
            ax_d = axes[i, 1]
            # 背景点
            ax_d.scatter(xyz[::10, idx1], xyz[::10, idx2], c='lightgrey', s=0.5, alpha=0.05)
            # 高概率点 (使用 viridis 或 jet 色带)
            sc2 = ax_d.scatter(xyz[top_idx_dens, idx1], xyz[top_idx_dens, idx2], 
                            c=colors_dens, s=3, cmap='viridis', alpha=0.8)
            ax_d.set_title(f"Density-based Selection ({label1}-{label2})\nTop {num_top} points", fontsize=12)
            ax_d.set_xlim(crop_range); ax_d.set_ylim(crop_range)
            ax_d.set_xlabel(f"{label1} axis"); ax_d.set_ylabel(f"{label2} axis")
            plt.colorbar(sc2, ax=ax_d, shrink=0.6, label="Relative Probability")

        # 在第一行添加注释（可选）
        axes[0, 0].annotate('High Gradient Regions', xy=(0, 0), xytext=(-1.5, 1.5),
                            arrowprops=dict(facecolor='white', edgecolor='red', shrink=0.05))
        axes[0, 1].annotate('High Density Core', xy=(0, 0), xytext=(1.0, 1.5),
                            arrowprops=dict(facecolor='white', edgecolor='green', shrink=0.05))

        plt.tight_layout()
        save_name = os.path.join(save_path, f"multi_view_sampling_{iteration}.png")
        plt.savefig(save_name, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Visualization saved to {save_name}")


        
    # def visualize_gs_aligned_to_nifti(self, iteration, save_path="./vis_aligned",nifti_path="/openbayes/input/input0/exp/first_exp/test_output/r2-random/sys_ToothFairy3F_021_0000_20/test/iter_30000/vol_gt_hu.nii.gz"):
    #     """
    #     nifti_path: 传入第一段代码用的那个 .nii.gz 文件，用来获取参考坐标系
    #     """
    #     os.makedirs(save_path, exist_ok=True)

    #     # 1. 加载参考 NIfTI 的空间信息
    #     img = nib.load(nifti_path)
    #     data_shape = img.shape
    #     affine = img.affine
    #     # 计算物理间距 (Spacing)
    #     spacing = np.sqrt(np.sum(affine[:3, :3]**2, axis=0))
    #     # 计算体素中心物理坐标（用于对齐）
    #     vol_center_phys = (np.array(data_shape) * spacing) / 2.0

    #     with torch.no_grad():
    #         avg_grads = self.xyz_gradient_accum / (self.denom + 1e-8)
    #         score_grad = F.softmax(torch.log1p(avg_grads.squeeze(-1)), dim=0)
    #         score_dens = F.softmax(torch.log1p(self.get_density.squeeze(-1)),dim=0)
    #         xyz = self.get_xyz.detach().cpu().numpy() # GS 的原始坐标 (通常在 -1 到 1 附近)

    #         # --- 核心映射逻辑 ---
    #         # 假设 GS 训练时是将物体中心放在 (0,0,0)，我们需要把它平移到 NIfTI 网格的中心
    #         # 并且根据 NIfTI 的尺度进行缩放（这里假设 GS 的 1.0 对应 NIfTI 的某个尺度，通常需要微调）
    #         # 如果你的 GS 是基于原图训练的，通常只需要平移
    #         xyz_mapped = xyz.copy()
            
    #         # 这里的 100 是一个估计的 Scale，如果 GS 是缩放过的，需要乘回来
    #         # 如果 GS 坐标已经和原图物理坐标对应，则不需要乘这个 scale
    #         scale_factor = 100.0 
    #         xyz_mapped = xyz_mapped * scale_factor + vol_center_phys

    #     # 2. 创建 Plotter，完全复刻第一段代码的设置
    #     plotter = pv.Plotter(shape=(1, 2), window_size=[1500, 1200], off_screen=True)
    #     plotter.set_background("white")

    #     configs = [
    #         {"vals": score_grad.cpu().numpy(), "title": "GS Gradient (Noise)", "cmap": "magma"},
    #         {"vals": score_dens.cpu().numpy(), "title": "GS Density (Structure)", "cmap": "magma"}
    #     ]

    #     for i, conf in enumerate(configs):
    #         plotter.subplot(0, i)
            
    #         # 筛选 Top 点（防止乱糟糟一片）
    #         num_top = int(len(xyz_mapped) * 0.1)
    #         top_idx = np.argsort(conf["vals"])[-num_top:]
            
    #         pts = xyz_mapped[top_idx]
    #         vals = conf["vals"][top_idx]

    #         cloud = pv.PolyData(pts)
    #         cloud["score"] = vals

    #         # 这里的颜色映射模仿第一段代码的 clim
    #         plotter.add_mesh(cloud, 
    #                         scalars="score",
    #                         cmap=conf["cmap"],
    #                         point_size=5,
    #                         render_points_as_spheres=True,
    #                         opacity=0.8, # 模仿体绘制的透明感
    #                         show_scalar_bar=False)

    #         # --- 3. 视角完全对齐 (完全复制第一段代码) ---
    #         plotter.view_isometric()
    #         plotter.camera.azimuth += 0
    #         plotter.camera.elevation += 0
    #         plotter.camera.zoom(1.6)
            
    #         # 开启边缘增强（第一段代码里的关键步）
    #         plotter.enable_eye_dome_lighting() 
    #         plotter.add_text(conf["title"], font_size=12, color='black')

    #     # 4. 保存
    #     save_file = os.path.join(save_path, f"gs_to_vol_aligned_{iteration}.png")
    #     plotter.screenshot(save_file)
    #     plotter.close()
    #     print(f"对齐图像已保存至: {save_file}")