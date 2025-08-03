# model.py
import torch
import torch.nn as nn
from models.sem_gan import SemanticGraphAttentionEncoder
from models.body_part_decoder import BodyDecoder
from common.h36m_skeleton import H36M_SKELETON_GROUPS


class PoseEstimationModel(nn.Module):
    def __init__(self, adj, hid_dim=128, num_heads=8, num_layers=4, p_dropout=0.1, num_joints=16):
        super(PoseEstimationModel, self).__init__()

        self.input_embedding = nn.Linear(2, hid_dim)

        self.encoder = SemanticGraphAttentionEncoder(
            adj=adj,
            dim=hid_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            p_dropout=p_dropout,
            nodes_group=H36M_SKELETON_GROUPS
        )

        # 解码器的任务是将特征映射到特定数量的3D坐标。
        # 'num_joints' 参数在这里被正确地使用。
        self.decoder = BodyDecoder(
            dim=hid_dim,
            num_heads=num_heads,
            adj=adj,
            num_layers=num_layers,
            p_dropout=p_dropout,
            out_joints=num_joints
        )

        self.error_decoder = BodyDecoder(
            dim=hid_dim,
            num_heads=num_heads,
            adj=adj,
            num_layers=1,
            p_dropout=p_dropout,
            out_joints=num_joints
        )

    def forward(self, x):
        if x.dim() == 4:
            B, T, J, _ = x.shape
            x = x.view(B * T, J, 2)
        else:
            B, J, _ = x.shape
            T = 1

        x = self.input_embedding(x)

        x = x.view(B, T, J, -1)

        encoded_features = self.encoder(x)

        last_frame_features = encoded_features[:, -1, :, :]

        pred_3d = self.decoder(last_frame_features)

        pred_error = self.error_decoder(last_frame_features)

        return pred_3d, pred_error
