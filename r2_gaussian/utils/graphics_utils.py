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

import torch
import math
import numpy as np
from typing import NamedTuple
from plyfile import PlyData, PlyElement


class BasicPointCloud(NamedTuple):
    points: np.array
    colors: np.array
    normals: np.array


def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata["vertex"]
    positions = np.vstack([vertices["x"], vertices["y"], vertices["z"]]).T
    colors = np.vstack([vertices["red"], vertices["green"], vertices["blue"]]).T / 255.0
    try:
        normals = np.vstack([vertices["nx"], vertices["ny"], vertices["nz"]]).T
    except:
        normals = np.zeros_like(positions)
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]

    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, "vertex")
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def geom_transform_points(points, transf_matrix):
    P, _ = points.shape
    ones = torch.ones(P, 1, dtype=points.dtype, device=points.device)
    points_hom = torch.cat([points, ones], dim=1)
    points_out = torch.matmul(points_hom, transf_matrix.unsqueeze(0))

    denom = points_out[..., 3:] + 0.0000001
    return (points_out[..., :3] / denom).squeeze(dim=0)


def getWorld2View(R, t):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    return np.float32(Rt)


# def getWorld2View2(R, t, translate=np.array([0.0, 0.0, 0.0]), scale=1.0,quat=torch.tensor(torch.zeros(size=(4), dtype=torch.float32)),T=torch.zeros(size=(3), dtype=torch.float32)):
#     Rt = np.zeros((4, 4))
#     Rt[:3, :3] = R.transpose()
#     Rt[:3, 3] = t
#     Rt[3, 3] = 1.0

#     C2W = np.linalg.inv(Rt)
#     cam_center = C2W[:3, 3]
#     cam_center = (cam_center + translate) * scale
#     C2W[:3, 3] = cam_center
#     Rt = np.linalg.inv(C2W)  # w2c
#     return np.float32(Rt)

# def getWorld2View2(R, t, translate=np.array([0.0, 0.0, 0.0]), scale=1.0):
#     Rt = np.zeros((4, 4))
#     Rt[:3, :3] = R.transpose()
#     Rt[:3, 3] = t
#     Rt[3, 3] = 1.0


#     C2W = np.linalg.inv(Rt)
#     cam_center = C2W[:3, 3]
#     cam_center = (cam_center + translate) * scale
#     C2W[:3, 3] = cam_center
#     Rt = np.linalg.inv(C2W)  # w2c
#     return np.float32(Rt)

# def getWorld2View2(R, t, translate=torch.tensor([0.0, 0.0, 0.0],device="cuda"), scale=1.0):
#     """
#     Args:
#         R: 旋转矩阵 (3,3) torch.Tensor
#         t: 平移向量 (3,) torch.Tensor
#         translate: 额外平移 (3,) torch.Tensor
#         scale: 缩放系数 float
#     Returns:
#         w2c矩阵 (4,4) torch.Tensor
#     """
#     # 确保所有输入都是torch.Tensor
#     if not isinstance(R, torch.Tensor):
#         R = torch.from_numpy(R).float()
#     if not isinstance(t, torch.Tensor):
#         t = torch.from_numpy(t).float()
#     if not isinstance(translate, torch.Tensor):
#         translate = torch.from_numpy(translate).float()
#     translate=translate.to("cuda")
#     # 构建Rt矩阵 (w2c)
#     Rt = torch.zeros((4, 4), dtype=torch.float32, device=R.device)
#     Rt[:3, :3] = R.T  # 使用.T属性转置
#     Rt[:3, 3] = t 
#     Rt[3, 3] = 1.0

#     # # 计算c2w并调整中心点
#     # C2W = torch.linalg.inv(Rt)
#     # cam_center = C2W[:3, 3]
#     # cam_center = (cam_center + translate) * scale
#     # C2W[:3, 3] = cam_center

#     # # 重新计算w2c
#     # Rt = torch.linalg.inv(C2W)
#     return Rt


def getWorld2View2(R, t, translate=torch.tensor([0.0, 0.0, 0.0],device="cuda"), scale=1.0):
    """
    Args:
        R: 旋转矩阵 (3,3) torch.Tensor
        t: 平移向量 (3,) torch.Tensor
        translate: 额外平移 (3,) torch.Tensor
        scale: 缩放系数 float
    Returns:
        w2c矩阵 (4,4) torch.Tensor
    """
    # 确保所有输入都是torch.Tensor
    if not isinstance(R, torch.Tensor):
        R = torch.from_numpy(R).float()
    if not isinstance(t, torch.Tensor):
        t = torch.from_numpy(t).float()
    if not isinstance(translate, torch.Tensor):
        translate = torch.from_numpy(translate).float()
    translate=translate.to("cuda")


    C2W = torch.zeros((4, 4), dtype=torch.float32, device=R.device)
    C2W[:3, :3] = R # 使用.T属性转置
    C2W[:3, 3] = t 
    C2W[3, 3] = 1.0

    # # 计算c2w并调整中心点
    # C2W = torch.linalg.inv(Rt)
    cam_center = C2W[:3, 3]
    cam_center = (cam_center + translate) * scale
    C2W[:3, 3] = cam_center

    # 重新计算w2c
    Rt = torch.linalg.inv(C2W)

    return Rt


def vec2skew(v):
    """
    :param v:  (3, ) torch tensor
    :return:   (3, 3)
    """
    zero = torch.zeros(1, dtype=torch.float32, device=v.device)
    skew_v0 = torch.cat([ zero,    -v[2:3],   v[1:2]])  # (3, 1)
    skew_v1 = torch.cat([ v[2:3],   zero,    -v[0:1]])
    skew_v2 = torch.cat([-v[1:2],   v[0:1],   zero])
    skew_v = torch.stack([skew_v0, skew_v1, skew_v2], dim=0)  # (3, 3)
    return skew_v  # (3, 3)
def Exp(r):
    """so(3) vector to SO(3) matrix
    :param r: (3, ) axis-angle, torch tensor
    :return:  (3, 3)
    """
    #r_lie=pp.so3(r)
    #R_2 = r_lie.matrix()
    skew_r = vec2skew(r)  # (3, 3)
    norm_r = r.norm() + 1e-15
    eye = torch.eye(3, dtype=torch.float32, device=r.device)
    R = eye + (torch.sin(norm_r) / norm_r) * skew_r + ((1 - torch.cos(norm_r)) / norm_r**2) * (skew_r @ skew_r)
    return R
def make_c2w(r, t):
    """
    :param r:  (3, ) axis-angle             torch tensor
    :param t:  (3, ) translation vector     torch tensor
    :return:   (4, 4)
    """
    R = Exp(r)  # (3, 3)
    c2w = torch.cat([R, t.unsqueeze(1)], dim=1)  # (3, 4)
    c2w = convert3x4_4x4(c2w)  # (4, 4)
    return c2w
def convert3x4_4x4(input):
    """
    :param input:  (N, 3, 4) or (3, 4) torch or np
    :return:       (N, 4, 4) or (4, 4) torch or np
    """
    if torch.is_tensor(input):
        if len(input.shape) == 3:
            output = torch.cat([input, torch.zeros_like(input[:, 0:1])], dim=1)  # (N, 4, 4)
            output[:, 3, 3] = 1.0
        else:
            output = torch.cat([input, torch.tensor([[0,0,0,1]], dtype=input.dtype, device=input.device)], dim=0)  # (4, 4)
    else:
        if len(input.shape) == 3:
            output = np.concatenate([input, np.zeros_like(input[:, 0:1])], axis=1)  # (N, 4, 4)
            output[:, 3, 3] = 1.0
        else:
            output = np.concatenate([input, np.array([[0,0,0,1]], dtype=input.dtype)], axis=0)  # (4, 4)
            output[3, 3] = 1.0
    return output




def getProjectionMatrix(fovX, fovY, mode, scanner_cfg,u=torch.tensor(0.),v=torch.tensor(0.)):
    if mode == 0:  # Parallel beam
        P = torch.eye(4)
    elif mode == 1:
        znear = 0.1
        zfar = 100

        znear = torch.tensor(0.1, device="cuda")  # 转为可微张量
        zfar = torch.tensor(100, device="cuda")  # 转为可微张量
        DSD = torch.tensor(scanner_cfg["DSD"], device="cuda")
        fovY=torch.tensor(fovY, device="cuda")
        fovX=torch.tensor(fovX, device="cuda")

        tanHalfFovY = torch.tan((fovY / 2))
        tanHalfFovX = torch.tan((fovX / 2))

        # DSD= scanner_cfg["DSD"]
        offDetector = torch.tensor(scanner_cfg["offDetector"], device="cuda")

        offset_x=-(offDetector[0]+u)*(znear/DSD)
        offset_y=-(offDetector[1]+v)*(znear/DSD)

        top = tanHalfFovY * (znear)
        bottom = -top
        right = tanHalfFovX * (znear)
        left = -right

        top = top + offset_y
        left = left + offset_x
        right = right + offset_x
        bottom = bottom + offset_y

        P = torch.zeros(4, 4)

        z_sign = 1.0

        P[0, 0] = 2.0 * znear / (right - left)
        P[1, 1] = 2.0 * znear / (top - bottom)
        P[0, 2] = (right + left) / (right - left)
        P[1, 2] = (top + bottom) / (top - bottom)
        P[3, 2] = z_sign
        P[2, 2] = z_sign * zfar / (zfar - znear)
        P[2, 3] = -(zfar * znear) / (zfar - znear)
    else:
        raise ValueError("Unsupported mode!")

    return P

# def getProjectionMatrix(fovX, fovY, mode, scanner_cfg):
#     if mode == 0:  # Parallel beam
#         P = torch.eye(4, device="cuda")
#         P = nn.Parameter(P, requires_grad=True)  # 使整个P矩阵可学习
#     elif mode == 1:
#         sVoxel = scanner_cfg["sVoxel"]
#         DSO = scanner_cfg["DSO"]

#         # 将常量转为可微张量
#         znear = torch.tensor(0.1, device="cuda", requires_grad=False)
#         zfar = torch.tensor(100, device="cuda", requires_grad=False)
#         DSD = torch.tensor(scanner_cfg["DSD"], device="cuda", requires_grad=False)
#         fovY = torch.tensor(fovY, device="cuda", requires_grad=False)
#         fovX = torch.tensor(fovX, device="cuda", requires_grad=False)

#         tanHalfFovY = torch.tan((fovY / 2))
#         tanHalfFovX = torch.tan((fovX / 2))

#         offDetector = torch.tensor(scanner_cfg["offDetector"], device="cuda", requires_grad=False)

#         offset_x = -(offDetector[0]) * (znear / DSD)
#         offset_y = -(offDetector[1]) * (znear / DSD)

#         top = tanHalfFovY * znear
#         bottom = -top
#         right = tanHalfFovX * znear
#         left = -right

#         top = top + offset_y
#         left = left + offset_x
#         right = right + offset_x
#         bottom = bottom + offset_y

#         # 创建可学习的P矩阵
#         P = torch.zeros(4, 4, device="cuda")
        
#         # 将关键元素设置为可学习参数
#         P[0, 0] = nn.Parameter(2.0 * znear / (right - left), requires_grad=True)
#         P[1, 1] = nn.Parameter(2.0 * znear / (top - bottom), requires_grad=True)
#         P[0, 2] = nn.Parameter((right + left) / (right - left), requires_grad=True)
#         P[1, 2] = nn.Parameter((top + bottom) / (top - bottom), requires_grad=True)
#         P[3, 2] = 1.0  # 固定值
#         P[2, 2] = nn.Parameter(zfar / (zfar - znear), requires_grad=True)
#         P[2, 3] = nn.Parameter(-(zfar * znear) / (zfar - znear), requires_grad=True)
#     else:
#         raise ValueError("Unsupported mode!")

#     return P

    # elif mode == 1:
    #     DSD=scanner_cfg["DSD"]
    #     DSO=scanner_cfg["DSO"]

    #     f = DSD/(DSD-DSO)
    #     # Nu=scanner_cfg["nDetector"][1]
    #     # Nv=scanner_cfg["nDetector"][0]
    #     # u0 = Nu / 2.0
    #     # v0 = Nv / 2.0
    #     dv,du=scanner_cfg["dDetector"]
        
    #     # a = -f / du
    #     # c = -f / dv
    #     # b = u0
    #     # d = v0
    #     # e = f / DSD-DSO
    #     # f_param = -(DSD-DSO) * f / DSO  # 避免命名冲突
        

    #     P = torch.zeros(4, 4)

    #     # P = np.array([
    #     #     [a, 0, b, 0],
    #     #     [0, c, d, 0],
    #     #     [0, 0, e, f_param],
    #     #     [0, 0, -1, 0]
    #     # ])

    #     P[0, 0] = -DSD/du
    #     P[1, 1] = -DSD/dv
    #     P[0, 2] = b
    #     P[1, 2] = d
    #     P[3, 2] = 1 
    #     P[2, 2] = e
    #     P[2, 3] = f_param
    # else:
    #     raise ValueError("Unsupported mode!")
    # return P


def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))


def focal2fov(focal, pixels):
    return 2 * math.atan(pixels / (2 * focal))
