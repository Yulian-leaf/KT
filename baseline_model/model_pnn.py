

import torch
import torch.nn as nn


class PNN(nn.Module):
    def __init__(self, embed_dim, hidden_dim, keep_prob):
        super(PNN, self).__init__()
        self.linear1 = nn.Linear(embed_dim * 3 + 3, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, 1)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(p=keep_prob)
        self.embed_dim = embed_dim
        # self.inner_weights = nn.Parameter(torch.randn(3, 768) * 0.01)
        self.p = nn.Embedding(128, embed_dim)
        self.q = nn.Embedding(768, embed_dim)
        self.c = nn.Embedding(768, embed_dim)
        self.apply(self.init_params)
        # self.weights = nn.Parameter(torch.randn(3 * 768))

    def init_params(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(module.weight.data, mean=0, std=0.1)

    def forward(self, inputs):
        num_inputs = len(inputs)
        num_pairs = int(num_inputs * (num_inputs - 1) / 2)
        inputs[0] = torch.mm(inputs[0], self.p.weight)
        inputs[1] = torch.mm(inputs[1], self.q.weight)
        inputs[2] = torch.mm(inputs[2], self.c.weight)
        xw = torch.cat(inputs, 1)  # (bs, ,embed_sim)
        # xw = xw * self.weights
        xw3d = xw.reshape(-1, num_inputs, self.embed_dim)  # (bs, 3, embed_dim)

        row, col = [], []
        for i in range(num_inputs - 1):
            for j in range(i + 1, num_inputs):
                row.append(i)
                col.append(j)

        p = xw3d.permute(1, 0, 2)[row].permute(1, 0, 2)
        # (bs, pair, embed_dim)
        q = xw3d.permute(1, 0, 2)[col].permute(1, 0, 2)  # (bs, pair, embed_dim)
        # weights = self.inner_weights.unsqueeze(0)
        ip = torch.sum(p * q, -1).reshape(-1, num_pairs)
        # import ipdb; ipdb.set_trace()
        l = torch.cat([xw, ip], 1)
        # import ipdb; ipdb.set_trace()
        h = self.act(self.linear1(l))
        h = self.dropout(h)
        p = self.linear2(h)
        return h, p

# class PNN(nn.Module):
#     def __init__(self, embed_dim, hidden_dim, keep_prob):
#         super(PNN, self).__init__()
#         self.linear1 = nn.Linear(embed_dim * 2 + 1, hidden_dim)
#         self.linear2 = nn.Linear(hidden_dim, 3)
#         self.act = nn.ReLU()
#         self.dropout = nn.Dropout(p=keep_prob)
#         self.embed_dim = embed_dim
#
#         self.q = nn.Embedding(128, embed_dim)
#         self.c = nn.Embedding(768, embed_dim)
#         self.apply(self.init_params)
#         # self.weights = nn.Parameter(torch.randn(3 * 768))
#
#     def init_params(self, module):
#         if isinstance(module, nn.Embedding):
#             nn.init.trunc_normal_(module.weight.data, mean=0, std=0.1)
#
#     def forward(self, inputs):
#         num_inputs = len(inputs)
#         num_pairs = int(num_inputs * (num_inputs - 1) / 2)
#         inputs[0] = torch.mm(inputs[0], self.q.weight)
#         inputs[1] = torch.mm(inputs[1], self.c.weight)
#
#         xw = torch.cat(inputs, 1)  # (bs, ,embed_sim)
#         # xw = xw * self.weights
#
#         ip = torch.bmm(inputs[0].unsqueeze(1), inputs[1].unsqueeze(2)).squeeze(-1)
#         # import ipdb; ipdb.set_trace()
#         l = torch.cat([xw, ip], 1)
#         # import ipdb; ipdb.set_trace()
#         h = self.act(self.linear1(l))
#         h = self.dropout(h)
#         p = self.linear2(h)
#         return h, p


# class PNN(nn.Module):
#     def __init__(self, embed_dim, hidden_dim, keep_prob):
#         super(PNN, self).__init__()
#         #self.linear1 = nn.Linear(embed_dim * 2 + 1, hidden_dim)
#         self.linear2 = nn.Linear(1664, 3)
#         self.act = nn.ReLU()
#         self.dropout = nn.Dropout(p=keep_prob)
#         self.embed_dim = embed_dim
# 
#         self.apply(self.init_params)
#         # self.weights = nn.Parameter(torch.randn(3 * 768))
# 
#     def init_params(self, module):
#         if isinstance(module, nn.Embedding):
#             nn.init.trunc_normal_(module.weight.data, mean=0, std=0.1)
# 
#     def forward(self, inputs):
# 
#         xw = torch.cat(inputs, 1)  # (bs, ,embed_sim)
# 
#         p = self.linear2(xw)
#         return xw, p



# class PNN(nn.Module):
#     def __init__(self, embed_dim, hidden_dim, keep_prob):
#         super(PNN, self).__init__()
#         self.linear1 = nn.Linear(768, hidden_dim)
#         self.linear2 = nn.Linear(hidden_dim, 3)
#         self.act = nn.ReLU()
#         self.dropout = nn.Dropout(p=keep_prob)
#         self.embed_dim = embed_dim
# 
#     def forward(self, inputs):
# 
#         # import ipdb; ipdb.set_trace()
#         h = self.act(self.linear1(inputs))
#         h = self.dropout(h)
#         p = self.linear2(h)
#         return h, p

class PRE_PNN(nn.Module):
    def __init__(self, embed_dim):
        super(PRE_PNN, self).__init__()
        self.linear1 = torch.load("/data/zeng03/chf/OKT-main/checkpoints/20240330_230346_0.100/PNN").linear1
        # self.linear2 = nn.Linear(hidden_dim, 1)
        self.linear3 = torch.load("/data/zeng03/chf/OKT-main/checkpoints/20240330_230346_0.100/PNN").linear3
        self.act = nn.ReLU()
        # self.dropout = nn.Dropout(p=keep_prob)
        self.embed_dim = embed_dim
        # self.inner_weights = nn.Parameter(torch.randn(3, 768) * 0.01)
        self.weight1 = torch.load("/data/zeng03/chf/OKT-main/checkpoints/20240330_230346_0.100/PNN").weight1
        self.weight2 = torch.load("/data/zeng03/chf/OKT-main/checkpoints/20240330_230346_0.100/PNN").weight2
        self.weight3 = torch.load("/data/zeng03/chf/OKT-main/checkpoints/20240330_230346_0.100/PNN").weight3
        self.apply(self.init_params)
        # self.weights = nn.Parameter(torch.randn(3 * 768))

    def init_params(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(module.weight.data, mean=0, std=0.1)

    def forward(self, inputs):
        num_inputs = len(inputs)
        num_pairs = int(num_inputs * (num_inputs - 1) / 2)
        inputs[0] = self.linear3(inputs[0])
        inputs[0] = inputs[0] * self.weight1.weight
        inputs[1] = inputs[1] * self.weight2.weight
        inputs[2] = inputs[2] * self.weight3.weight
        xw = torch.cat(inputs, 1)  # (bs, ,embed_sim)
        # xw = xw * self.weights
        xw3d = xw.reshape(-1, num_inputs, self.embed_dim)  # (bs, 3, embed_dim)

        row, col = [], []
        for i in range(num_inputs - 1):
            for j in range(i + 1, num_inputs):
                row.append(i)
                col.append(j)

        p = xw3d.permute(1, 0, 2)[row].permute(1, 0, 2)
        # (bs, pair, embed_dim)
        q = xw3d.permute(1, 0, 2)[col].permute(1, 0, 2)  # (bs, pair, embed_dim)
        # weights = self.inner_weights.unsqueeze(0)
        ip = torch.sum(p * q, -1)
        # import ipdb; ipdb.set_trace()
        l = torch.cat([xw, ip], 1)
        # import ipdb; ipdb.set_trace()
        h = self.act(self.linear1(l))
        # h = self.dropout(h)
        # p = self.linear2(h)
        return h

# class PRE_PNN(nn.Module):
#     def __init__(self, embed_dim, hidden_dim, keep_prob):
#         super(PRE_PNN, self).__init__()
#         self.linear1 = torch.load("/data/zeng03/chf/OKT-main/checkpoints/20240330_212646/linear1")
#         self.act = nn.ReLU()
#         #self.dropout = nn.Dropout(p=keep_prob)
#         self.embed_dim = embed_dim
#
#     def forward(self, inputs):
#
#         xw = torch.cat(inputs, 1)  # (bs, ,embed_sim)
#
#         # import ipdb; ipdb.set_trace()
#         h = self.act(self.linear1(xw))
#         #h = self.dropout(h)
#         return h