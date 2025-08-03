# common/camera.py
import numpy as np


def world_to_camera(P, R, t):
    """
    将世界坐标系下的点转换为相机坐标系。
    P: (..., 3) 世界坐标系下的点
    R: (3, 3) 相机旋转矩阵
    t: (3, 1) or (3,) 相机平移向量
    返回: (..., 3) 相机坐标系下的点
    """
    # 确保 t 是 (1, 3) 以便广播
    t = np.reshape(t, (1, 3))
    P_cam = np.dot(P - t, R)
    return P_cam


def project_to_2d(P, K):
    """
    将3D点投影到2D图像平面。
    P: (..., 3) 3D点
    K: (3, 3) 相机内参矩阵
    返回: (..., 2) 2D坐标
    """
    # 投影到齐次坐标
    P_proj = np.dot(P, K.T)

    # --- 核心修正之处 ---
    # 执行透视除法。使用 P_proj[..., 2:3] 来保持维度以便广播
    # 这可以正确处理 (N, 3) 和 (N, J, 3) 两种形状的输入
    P_2d = P_proj[..., :2] / P_proj[..., 2:3]

    return P_2d


def image_coordinates(P, w, h):
    """
    将归一化的2D坐标转换为图像像素坐标。
    P: (..., 2) 归一化的2D坐标
    w: 图像宽度
    h: 图像高度
    返回: (..., 2) 像素坐标
    """
    return P * np.array([w, h]) / 2 + np.array([w, h]) / 2
