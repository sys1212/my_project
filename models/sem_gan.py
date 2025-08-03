import torch
import torch.nn as nn

from models.sem_gcn import SemGCN


class SemanticGraphAttentionBlock(nn.Module):
    def __init__(self, adj, dim, num_heads, num_layers, p_dropout, nodes_group):
        super(SemanticGraphAttentionBlock, self).__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        # self.semgcn = SemGCN(adj=adj, in_features=dim, num_layers=num_layers, p_dropout=p_dropout, nodes_group=nodes_group)
        self.semgcn = SemGCN(adj=adj, hid_dim=dim, coords_dim=(dim, dim), num_layers=num_layers, p_dropout=p_dropout, nodes_group=nodes_group)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        # x: [B, T, J, F] -> reshape to [B*T, J, F]
        B, T, J, F = x.shape
        # Attention is only applied across Joints (J)
        x = x.view(B * T, J, F)

        # --- Block 1 ---
        residual = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x)  # Self-attention across joints
        x = self.semgcn(x)  # Apply SemGCN per frame
        x = residual + x

        # --- Block 2 ---
        x = self.norm2(x)
        x = self.mlp(x)
        x = residual + x

        # Restore shape
        x = x.view(B, T, J, F)
        return x


class SemanticGraphAttentionEncoder(nn.Module):
    def __init__(self, adj, dim, num_heads, num_layers, p_dropout, nodes_group):
        super(SemanticGraphAttentionEncoder, self).__init__()

        self.layers = nn.ModuleList([
                        SemanticGraphAttentionBlock(adj, dim, num_heads, num_layers, p_dropout, nodes_group)
                        for _ in range(num_layers)
                    ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
