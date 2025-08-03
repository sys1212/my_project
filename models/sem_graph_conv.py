'''

Copyright [2019] [garyzhao]

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

'''

from __future__ import absolute_import, division

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SemGraphConv(nn.Module):
    """
    Semantic graph convolution layer
    """

    def __init__(self, in_features, out_features, adj, bias=True):
        super(SemGraphConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.W = nn.Parameter(torch.zeros(size=(2, in_features, out_features), dtype=torch.float))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)

        self.adj = adj    #self.adj是预定义的人体骨骼邻接矩阵，它作为一个掩码，确保只在相连的关节点之间计算权重
        self.m = (self.adj > 0)
        #self.e是一个可学习的参数向量，其长度等于邻接矩阵中非零元素的数量（即骨骼连接的数量）
        # 使用 torch.count_nonzero 来正确计算边的数量，兼容新版PyTorch
        num_edges = torch.count_nonzero(self.m)
        # self.e = nn.Parameter(torch.zeros(1, len(self.m.nonzero()), dtype=torch.float))
        self.e = nn.Parameter(torch.zeros(1, num_edges, dtype=torch.float))
        nn.init.constant_(self.e.data, 1)


        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float))
            stdv = 1. / math.sqrt(self.W.size(2))
            self.bias.data.uniform_(-stdv, stdv)
        else:
            self.register_parameter('bias', None)

    def forward(self, input):
        h0 = torch.matmul(input, self.W[0])
        h1 = torch.matmul(input, self.W[1])

        adj = -9e15 * torch.ones_like(self.adj).to(input.device)
        adj[self.m] = self.e
        adj = F.softmax(adj, dim=1)

        M = torch.eye(adj.size(0), dtype=torch.float).to(input.device)
        # output = torch.matmul(adj * M, h0) + torch.matmul(adj * (1 - M), h1)
        output = torch.einsum('ij,bjk->bik', adj * M, h0) + \
                 torch.einsum('ij,bjk->bik', adj * (1 - M), h1)


        if self.bias is not None:
            return output + self.bias.view(1, 1, -1)
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'
