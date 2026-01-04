import torch
import torch.nn as nn
# class PNN(nn.Module):
#     def __init__(self, embed_dim, hidden_dim, keep_prob):
#         super(PNN, self).__init__()
#         self.linear1 = nn.Linear(128+768+768 + 3, hidden_dim)
#         self.linear2 = nn.Linear(hidden_dim, 1)####改类别数
#         self.act = nn.ReLU()
#         # self.soft=nn.Softmax()
#         self.dropout = nn.Dropout(p=keep_prob)
#         self.embed_dim = embed_dim
#         # self.inner_weights = nn.Parameter(torch.randn(3, 768) * 0.01)
#         self.p = nn.Embedding(128, embed_dim)
#         self.q = nn.Embedding(768, embed_dim)
#         self.c = nn.Embedding(768, embed_dim)
#         self.apply(self.init_params)
#         # self.weights = nn.Parameter(torch.randn(3 * 768))
#     def init_params(self, module):
#         if isinstance(module, nn.Embedding):
#             nn.init.trunc_normal_(module.weight.data, mean=0, std=0.1)

#     def forward(self, inputs):
#         num_inputs = len(inputs)
#         num_pairs = int(num_inputs * (num_inputs - 1) / 2)
#         xw1 = torch.cat(inputs, 1)
#         inputs[0] = torch.mm(inputs[0], self.p.weight)#16 768
#         inputs[1] = torch.mm(inputs[1], self.q.weight)
#         inputs[2] = torch.mm(inputs[2], self.c.weight)
#         xw = torch.cat(inputs, 1)  # (bs, ,embed_sim)
#         # xw = xw * self.weights
#         xw3d = xw.reshape(-1, num_inputs, self.embed_dim)  # (bs, 3, embed_dim)

#         row, col = [], []
#         for i in range(num_inputs - 1):
#             for j in range(i + 1, num_inputs):
#                 row.append(i)
#                 col.append(j)

#         p = xw3d.permute(1, 0, 2)[row].permute(1, 0, 2) #16 3 768
#         # (bs, pair, embed_dim)
#         q = xw3d.permute(1, 0, 2)[col].permute(1, 0, 2)  # (bs, pair, embed_dim)
#         # weights = self.inner_weights.unsqueeze(0)
#         ip = torch.sum(p * q, -1).reshape(-1, num_pairs)#16 3
#         # import ipdb; ipdb.set_trace()
#         l = torch.cat([xw1, ip], 1)
#         # import ipdb; ipdb.set_trace()
#         h = self.act(self.linear1(l))
#         h = self.dropout(h)
#         p=self.linear2(h)
#         # p = self.dropout(p)
#         # p = self.soft(p)
#         return h, p
class PNN(nn.Module):
    def __init__(self, embed_dim, hidden_dim, keep_prob):
        super(PNN, self).__init__()
        self.linear1 = nn.Linear(embed_dim * 3 + 3, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, 1)####改类别数
        self.act = nn.ReLU()
        # self.soft=nn.Softmax()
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
        inputs[0] = torch.mm(inputs[0], self.p.weight)#16 768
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

        p = xw3d.permute(1, 0, 2)[row].permute(1, 0, 2) #16 3 768
        # (bs, pair, embed_dim)
        q = xw3d.permute(1, 0, 2)[col].permute(1, 0, 2)  # (bs, pair, embed_dim)
        # weights = self.inner_weights.unsqueeze(0)
        ip = torch.sum(p * q, -1).reshape(-1, num_pairs)#16 3
        # import ipdb; ipdb.set_trace()
        l = torch.cat([xw, ip], 1)
        # import ipdb; ipdb.set_trace()
        h = self.act(self.linear1(l))
        h = self.dropout(h)
        p=self.linear2(h)
        # p = self.dropout(p)
        # p = self.soft(p)
        return h, p