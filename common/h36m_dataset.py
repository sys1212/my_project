# common/h36m_dataset.py
from __future__ import print_function, absolute_import, division

import numpy as np
from common.skeleton import Skeleton

# 定义 Human3.6M 的骨架结构
# 这是标准的17个关节定义
# 关节顺序: 0:Hip, 1:RHip, 2:RKnee, 3:RFoot, 4:LHip, 5:LKnee, 6:LFoot, 7:Spine, 8:Thorax,
#           9:Neck/Nose, 10:Head, 11:LShoulder, 12:LElbow, 13:LWrist, 14:RShoulder, 15:RElbow, 16:RWrist
h36m_skeleton = Skeleton(parents=[-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15],
                         joints_left=[4, 5, 6, 11, 12, 13],
                         joints_right=[1, 2, 3, 14, 15, 16])


class Human36mDataset:
    def __init__(self, path):
        """
        加载并封装 Human3.6M 数据集。
        :param path: 指向预处理后的 .npz 文件的路径。
        """
        try:
            # allow_pickle=True 是为了加载 .item() 保存的字典
            data = np.load(path, allow_pickle=True)
        except FileNotFoundError:
            raise FileNotFoundError('错误: 你需要先运行 data/prepare_data_h36m.py 来预处理 Human3.6M 数据集。')

        # 从 .npz 文件中提取3D位置数据
        # .item() 将 numpy object array 转换回 python 字典
        self._data = data['positions_3d'].item()

        # 加载相机参数 (如果存在)
        self._cameras = data['cameras'].item() if 'cameras' in data else {}
        self._root_path = ''

    def subjects(self):
        """返回数据集中的所有主体名称 (e.g., 'S1', 'S5', ...)"""
        return self._data.keys()

    def __getitem__(self, key):
        """
        通过主体名称获取该主体的数据。
        例如: dataset['S1']
        """
        return self._data[key]

    def skeleton(self):
        """返回 h36m_skeleton 对象"""
        return h36m_skeleton

    def cameras(self):
        """返回所有相机的参数"""
        return self._cameras

