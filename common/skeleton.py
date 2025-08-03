# common/skeleton.py
from __future__ import print_function, absolute_import, division

import numpy as np

class Skeleton:
    def __init__(self, parents, joints_left, joints_right):
        """
        初始化骨架对象。
        :param parents: 一个列表，其中每个索引处的元素是该关节的父关节的索引。
        :param joints_left: 左侧身体的关节索引列表。
        :param joints_right: 右侧身体的关节索引列表。
        """
        assert len(joints_left) == len(joints_right)

        self._parents = np.array(parents)
        self._joints_left = joints_left
        self._joints_right = joints_right
        self._joints = list(range(len(parents)))

    def num_joints(self):
        """返回关节数量"""
        return len(self._parents)

    def parents(self):
        """返回父关节数组"""
        return self._parents

    def joints_left(self):
        """返回左侧关节"""
        return self._joints_left

    def joints_right(self):
        """返回右侧关节"""
        return self._joints_right

    def remove_joints(self, joints_to_remove):
        """
        从骨架中移除指定的关节，并返回一个新的骨架对象。
        这对于适配不同的骨架定义很有用。
        """
        valid_joints = []
        for joint in range(len(self._parents)):
            if joint not in joints_to_remove:
                valid_joints.append(joint)

        new_parents = []
        for joint in valid_joints:
            parent = self._parents[joint]
            while parent in joints_to_remove:
                parent = self._parents[parent]
            new_parents.append(np.searchsorted(valid_joints, parent))

        new_joints_left = [np.searchsorted(valid_joints, j) for j in self._joints_left if j in valid_joints]
        new_joints_right = [np.searchsorted(valid_joints, j) for j in self._joints_right if j in valid_joints]

        return Skeleton(new_parents, new_joints_left, new_joints_right)

    def joints_group(self, group):
        """根据分组返回关节索引"""
        return [self._joints_left, self._joints_right]
