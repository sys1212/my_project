import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
from glob import glob


class H36M_Dataset(Dataset):
    def __init__(self, data_path, actions, is_train=True):
        self.data_path = os.path.join(data_path, 'processed')
        self.actions = actions
        self.is_train = is_train

        # 根据 Protocol #1 定义训练和测试主体
        train_subjects = ['S1', 'S5', 'S6', 'S7', 'S8']
        test_subjects = ['S9', 'S11']
        self.subjects_to_load = train_subjects if is_train else test_subjects

        self.data_2d, self.data_3d = self.load_data()

        #、定义相机分辨率用于归一化
        self.res_w = 1000
        self.res_h = 1002

    def load_data(self):
        all_2d_poses = []
        all_3d_poses = []

        for subject in self.subjects_to_load:
            file_path = os.path.join(self.data_path, f'{subject}.npz')
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Data file not found for subject {subject} at {file_path}")

            with np.load(file_path, allow_pickle=True) as data:
                poses_3d_subject = data['positions_3d'].item()
                poses_2d_subject = data['positions_2d'].item()

            for action, poses_3d in poses_3d_subject.items():
                if self.actions != 'all' and action not in self.actions:
                    continue

                poses_2d = poses_2d_subject[action]

                # Human3.6M有4个摄像头视角
                for cam_idx in range(poses_2d.shape[0]):
                    num_frames = min(poses_2d[cam_idx].shape[0], poses_3d.shape[0])
                    all_2d_poses.append(poses_2d[cam_idx][:num_frames])
                    all_3d_poses.append(poses_3d[:num_frames])

        if not all_2d_poses:
            raise ValueError("No data loaded. Check actions and subject lists.")

        return np.concatenate(all_2d_poses, axis=0), np.concatenate(all_3d_poses, axis=0)

    def __len__(self):
        return self.data_2d.shape[0]

    def __getitem__(self, index):
        # pose_2d = torch.from_numpy(self.data_2d[index]).float()
        # pose_3d = torch.from_numpy(self.data_3d[index]).float()
        pose_2d = self.data_2d[index].copy() # 使用 .copy() 以避免修改原始数据
        pose_3d = self.data_3d[index]

        # 对2D姿态进行归一化 ---
        # 将像素坐标从 [0, res] 映射到 [-1, 1]
        pose_2d[:, 0] = pose_2d[:, 0] / self.res_w * 2 - 1
        pose_2d[:, 1] = pose_2d[:, 1] / self.res_h * 2 - 1

        # 我们的模型期望输入是 16 个关节，但数据是 17 个
        # 移除 Neck/Nose 关节 (索引 9)
        kept_joints = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16]
        pose_2d_16j = pose_2d[kept_joints]
        pose_3d_16j = pose_3d[kept_joints]

        # 将3D姿态处理为根关节相对坐标 (根关节是索引0，即Hip)
        pose_3d_16j = pose_3d_16j - pose_3d_16j[0:1]

        return pose_2d_16j, pose_3d_16j


def get_data_loader(data_path, actions='all', batch_size=64, is_train=True):
    dataset = H36M_Dataset(data_path, actions, is_train)

    print(f"加载 {'训练' if is_train else '测试'} 数据集... 样本数量: {len(dataset)}")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True if is_train else False,
        num_workers=8,
        pin_memory=True
    )
