# common/utils.py
import numpy as np
import torch
from common.h36m_skeleton import H36M_SKELETON_PARENTS


def get_adj_matrix():
    """
    根据骨骼的父子关系构建邻接矩阵。
    """
    num_joints = len(H36M_SKELETON_PARENTS)
    adj = np.zeros((num_joints, num_joints))

    for i, parent in enumerate(H36M_SKELETON_PARENTS):
        if parent != -1:
            adj[i, parent] = 1
            adj[parent, i] = 1

    return torch.from_numpy(adj).float()


def mpjpe(predicted, target):
    """
    计算平均每关节位置误差 (Mean Per Joint Position Error)。
    """
    assert predicted.shape == target.shape
    return torch.mean(torch.norm(predicted - target, dim=len(target.shape) - 1))


def wrap(func, flag, *args, **kwargs):
    """
    一个简单的包装函数。如果 flag 为 True，则执行 func；否则不执行。
    这在数据处理管道中用于条件性地应用某个函数。
    """
    if flag:
        return func(*args, **kwargs)
    else:
        # 如果 flag 为 False，直接返回第一个位置参数（通常是数据本身）
        return args[0]
