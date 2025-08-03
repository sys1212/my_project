import torch
from torch import nn


def loss_3d(pred, gt):
    return nn.MSELoss()(pred, gt)


def loss_error(error_pred, pred, gt):
    # true_error = torch.abs(pred - gt)
    #使用 pred.detach() 来计算真实误差。
    # 这会创建一个新的张量，它拥有与pred相同的值，但不包含梯度信息。
    # 这可以防止误差损失的梯度错误地流回并干扰主预测分支，从而打破梯度爆炸的恶性循环。
    true_error = torch.abs(pred.detach() - gt)
    return nn.MSELoss()(error_pred, true_error)


def compute_normal(p1, p2, p3):
    # p1, p2, p3: [B, 3]
    v1 = p2 - p1
    v2 = p3 - p1
    normal = torch.cross(v1, v2, dim=-1)
    return nn.functional.normalize(normal, dim=-1, eps=1e-6)


def loss_normal(pred, gt, triangle_indices):
    """
    triangle_indices: list of 3-tuples (i1, i2, i3) for arms/legs
    pred, gt: [B, J, 3]
    """
    loss = 0.0
    for (i1, i2, i3) in triangle_indices:
        n_gt = compute_normal(gt[:, i1], gt[:, i2], gt[:, i3])
        n_pred = compute_normal(pred[:, i1], pred[:, i2], pred[:, i3])
        loss += torch.mean(torch.norm(n_gt - n_pred, p=1, dim=-1))
    return loss / len(triangle_indices)


def loss_bone(pred, gt, parents):
    """
    pred, gt: [B, J, 3]
    parents: list of parent indices, length J
    """
    loss = 0.0
    for i, p in enumerate(parents):
        # if i == p:
        if p == -1:
            continue  # skip root
        bone_gt = gt[:, i] - gt[:, p]
        bone_pred = pred[:, i] - pred[:, p]
        loss += torch.mean(torch.norm(bone_gt - bone_pred, p=1, dim=-1))
    return loss / (len(parents) - 1)


def total_loss(pred, gt, error_pred, parents, triangle_indices,
               alpha=5e-1, beta=2.5e-1, gamma=2.5e-4, delta=5e-4):
    l3d = loss_3d(pred, gt)
    lerror = loss_error(error_pred, pred, gt)
    lnormal = loss_normal(pred, gt, triangle_indices)
    lbone = loss_bone(pred, gt, parents)

    return alpha * l3d + beta * lerror + gamma * lnormal + delta * lbone
