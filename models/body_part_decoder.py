import torch
import torch.nn as nn

from models.sem_gcn import SemGCN


class SemGADecoderBlock(nn.Module):
    def __init__(self, dim, num_heads):
    # def __init__(self, dim, num_heads, semgcn):
        super(SemGADecoderBlock, self).__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        # x: [B, J, D] where J=23
        residual = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x)
        x = residual + x

        x = self.norm2(x)
        x = self.mlp(x)
        x = residual + x

        return x


class BodyDecoder(nn.Module):
    def __init__(self, dim, num_heads, adj, num_layers, p_dropout, out_joints=23):
        super(BodyDecoder, self).__init__()
        self.semgcn = SemGCN(
            adj=adj,
            hid_dim=dim,
            # in_features=dim,
            coords_dim=(dim, dim), # (input_dimension, output_dimension)
            num_layers=num_layers,
            p_dropout=p_dropout,
            nodes_group=None  # only body joints
        )
        self.block1 = SemGADecoderBlock(dim, num_heads)
        self.block2 = SemGADecoderBlock(dim, num_heads)

        self.output_layer = nn.Linear(dim, 3)  # output 3D coordinate per joint

    def forward(self, x):
        # x: [B, 23, 256]
        x = self.block1(x)  # B x 23 x 256
        x = self.block2(x)  # B x 23 x 256
        x = self.semgcn(x)
        x = self.output_layer(x)  # B x 23 x 3
        return x

