# train.py
import os
import time
import argparse
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.nn.utils import clip_grad_norm_
#导入tqdm库用于显示进度条 ---
from tqdm import tqdm

from model import PoseEstimationModel
from common.load_data import get_data_loader
from common.utils import get_adj_matrix, mpjpe
from tools.loss import total_loss
from common.h36m_skeleton import H36M_SKELETON_PARENTS


def train_epoch(model, data_loader, optimizer, scheduler, adj, device, triangle_indices, epoch):
    model.train()
    total_loss_train = 0

    # 使用tqdm包装数据加载器以显示进度条 ---
    # desc参数设置了进度条的描述文字
    loop = tqdm(data_loader, desc=f"Epoch {epoch} Training", leave=False)

    for poses_2d, poses_3d in loop:
        poses_2d, poses_3d = poses_2d.to(device), poses_3d.to(device)

        optimizer.zero_grad()

        pred_3d, pred_error = model(poses_2d)

        loss = total_loss(pred_3d, poses_3d, pred_error,
                          parents=H36M_SKELETON_PARENTS,
                          triangle_indices=triangle_indices)

        loss.backward()
        clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss_train += loss.item() * poses_2d.size(0)

        # 在进度条上动态更新损失和学习率
        loop.set_postfix(loss=loss.item(), lr=optimizer.param_groups[0]['lr'])

    scheduler.step()
    return total_loss_train / len(data_loader.dataset)


def evaluate_epoch(model, data_loader, adj, device, epoch):
    model.eval()
    total_mpjpe = 0

    with torch.no_grad():
        # 评估过程也使用tqdm
        loop = tqdm(data_loader, desc=f"Epoch {epoch} Evaluating", leave=False)
        for poses_2d, poses_3d in loop:
            poses_2d, poses_3d = poses_2d.to(device), poses_3d.to(device)

            pred_3d, _ = model(poses_2d)

            total_mpjpe += mpjpe(pred_3d, poses_3d).item() * poses_2d.size(0)

    return total_mpjpe / len(data_loader.dataset)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    adj = get_adj_matrix().to(device)

    triangle_indices = [
        (13, 14, 15), (10, 11, 12), (1, 2, 3), (4, 5, 6),
    ]

    model = PoseEstimationModel(
        adj=adj,
        hid_dim=args.hid_dim,
        num_layers=args.num_layers,
        p_dropout=args.dropout,
        num_joints=16
    ).to(device)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M")

    print("正在加载训练数据...")
    train_loader = get_data_loader(args.data_path, actions='all', batch_size=args.batch_size, is_train=True)
    print("正在加载验证数据...")
    val_loader = get_data_loader(args.data_path, actions='all', batch_size=args.batch_size, is_train=False)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, scheduler, adj, device, triangle_indices, epoch)

        val_mpjpe = evaluate_epoch(model, val_loader, adj, device, epoch)

        epoch_time = time.time() - start_time

        print(
            f"Epoch {epoch}/{args.epochs} | Time: {epoch_time:.2f}s | Train Loss: {train_loss:.4f} | Val MPJPE: {val_mpjpe * 1000:.2f} mm")

        if (epoch) % args.save_interval == 0:
            checkpoint_path = os.path.join(args.checkpoint_dir, f'epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': train_loss,
            }, checkpoint_path)
            print(f"模型已保存至 {checkpoint_path}")

    print("\n训练完成!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='模型训练脚本')
    parser.add_argument('--data_path', type=str, default='./data/', help='数据文件所在目录')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints/', help='保存模型的目录')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=200, help='批处理大小')  #与论文保持一致
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')        #与论文保持一致
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='权重衰减')
    parser.add_argument('--hid_dim', type=int, default=128, help='隐藏层维度')    # # 将隐藏层维度的默认值从 256 修改为 128，与论文保持一致
    parser.add_argument('--num_layers', type=int, default=4, help='模型层数')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout概率')
    parser.add_argument('--save_interval', type=int, default=10, help='模型保存间隔')

    args = parser.parse_args()

    # 创建保存模型的目录
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    main(args)
