# -*- coding: utf-8 -*- #
# ------------------------------------------------------------------
# Author:           chf, yx
# Description:      use dkt model to train on chf dataset (config includes ten fold, first submission)
#                  
# ------------------------------------------------------------------
import argparse
from datetime import datetime
import os
import time
from munch import Munch
import numpy as np
import pandas as pd
import torch
import pickle
from model_pnn import PNN
import json
#================================
from utils import aggregate_metrics, set_random_seed
import torch.nn as nn

configs = None
MAX_CODE_LEN = 100

# node_count, path_count = np.load(
#         'train_students_array.npy', allow_pickle=True)
data = np.load('train_students_array.npy', allow_pickle=True)

# 计算节点数量
unique_nodes = set(data)  # 找到所有唯一的节点
node_count = len(unique_nodes)

# 计算路径数量
# 假设路径由标识符的前缀（例如 '8db66f2fc805310b86589bd1aeaa2cd7'）组成，且路径对由标识符后缀（'1' 和 '2'）区分
path_count = len(set([x.split('_')[0] for x in data]))  # 计算路径数量

print(f"Node Count: {node_count}")
print(f"Path Count: {path_count}")

#  data/all_path/np_counts.npy
class c2vRNNModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim, node_count, path_count):
        super(c2vRNNModel, self).__init__()

        self.embed_nodes = nn.Embedding(node_count+2, 100) # adding unk and end
        self.embed_paths = nn.Embedding(path_count+2, 100) # adding unk and end
        self.embed_dropout = nn.Dropout(0.2)
        self.path_transformation_layer = nn.Linear(input_dim+300,input_dim+300)
        self.attention_layer = nn.Linear(input_dim+300,1)
#         self.feature_layer = nn.Linear(300,10)
        self.prediction_layer = nn.Linear(input_dim+300,1)
        self.attention_softmax = nn.Softmax(dim=1)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim
        self.output_dim = output_dim
        self.rnn = nn.LSTM(self.input_dim + 669, hidden_dim, layer_dim, batch_first=True)

        self.fc = nn.Linear(self.hidden_dim, self.output_dim)
        self.dropout = nn.Dropout(p=0.1)
        self.sig = nn.Sigmoid()
    
    def forward(self, x, evaluating=False):
        # 如果输入是 4 维（多了一维），先 squeeze
        if x.dim() == 4 and x.shape[-1] == 1:
            x = x.squeeze(-1)  # 从 [B, L, 769, 1] → [B, L, 769]

        # x: [batch_size, seq_len, input_dim + code_vector_dim]
        # self.input_dim = 100, 所以前100是 question+answer 编码
        rnn_first_part = x[:, :, :self.input_dim]           # shape: [B, L, 100]
        code_vector_part = x[:, :, self.input_dim:]         # shape: [B, L, 669]

        # 拼接两部分作为 RNN 输入
        rnn_input = torch.cat((rnn_first_part, code_vector_part), dim=2)  # [B, L, 100+669=769]

        # RNN
        out, _ = self.rnn(rnn_input)  # [B, L, hidden_dim]

        # 预测
        res = self.sig(self.fc(out))  # [B, L, output_dim]（通常是 questions 数）

        return res



def code_dkt_step(batch, model, hidden_dim,
                  optimizers, loss_fn, config, train=True,
                  init='rand', use_scheduler=True, schedulers=None, configs=None):

    # 解包 batch
    input_tensor, p_target, mask, labels = batch  # input_tensor shape: [B, L, 769]

    # 准备模型输入（去掉最后一时刻）
    batch_new = input_tensor[:, :-1, :].clone().detach().cuda()  # [B, L-1, 769]

    # 准备标签（对齐模型输出）
    # labels: [B, L] → 去掉第一个，只保留和输出对齐的 [B, L-1]
    # 扩展为 [B, L-1, 50] 以匹配 output_dim=questions=50
    label_slice = labels[:, 1:].unsqueeze(-1).repeat(1, 1, config.questions).cuda()

    if train:
        model.train()
        optimizers.zero_grad()
        pred = model(batch_new)
    else:
        model.eval()
        with torch.no_grad():
            pred = model(batch_new)

    # 计算损失
    loss = loss_fn(pred, label_slice)
    prediction = torch.sigmoid(pred)
    ground_truth = label_slice

    # 评估指标
    predictions = (prediction > 0.5).float()
    acc = predictions.detach().cpu() == ground_truth.detach().cpu()

    log = {
        'loss': loss.mean().item(),
        'pred': predictions.detach().cpu(),
        'acc': acc,
        'auc': {'logits': prediction.detach().cpu(), 'scores': ground_truth.detach().cpu()},
        'rmse': {'logits': prediction.detach().cpu(), 'scores': ground_truth.detach().cpu()},
        'mae': {'logits': prediction.detach().cpu(), 'scores': ground_truth.detach().cpu()},
    }

    if train:
        loss.mean().backward()
        optimizers.step()
        return log, model
    else:
        return log






class CollateForDKT(object):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.seqlen = 200

    def __call__(self, batch):
        with open("/data/YX/chf_2/OKT-main/ten_fold_on_clf_dataset/data/pro_id_dict.pickle", 'rb') as file:
            loaded_dict = pickle.load(file)
        q = [b['ProblemID_seq'] for b in batch]#[['P5019', 'P5019', 'P5019', 'P4057', 'P4057', 'P2822', 'P2660', 'P2660', 'P2660', 'P2660', 'P2651', 'P2651', 'P2651', 'P2638', 'P2638', 'P2638', 'P1835', 'P1835', 'P1835', ...], ['P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P2404', 'P2404', 'P2392', 'P2392', 'P2392', 'P2392', 'P2036', 'P2036', 'P1803', 'P1803', 'P1803', 'P1803', 'P1803'], ['P3383', 'P3383', 'P3383', 'P3383', 'P3383', 'P1469', 'P1469', 'P1143', 'P1100', 'P1100', 'P1100', 'P1100', 'P1094', 'P1094'], ['P5723', 'P5723', 'P5723', 'P5723', 'P1914', 'P1914', 'P1914', 'P1914', 'P1914', 'P1601', 'P1307', 'P1307', 'P1307', 'P1303', 'P1303', 'P1303', 'P1303', 'P1303', 'P1303', ...], ['P5015', 'P2550', 'P1765', 'P1563', 'P1427', 'P1116', 'P1094', 'P1094', 'P1094', 'P1094', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', ...], ['P5461', 'P5461', 'P5461', 'P5461', 'P5461', 'P5461', 'P5015', 'P5015', 'P5015', 'P3370', 'P3370', 'P2141', 'P1980', 'P1918', 'P1918', 'P1918', 'P1918', 'P1918', 'P1918', ...], ['P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1554', 'P1554', ...], ['P1873', 'P1873', 'P1873', 'P1873', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', ...], ['P5723', 'P2669', 'P2550', 'P2141', 'P2141', 'P2141', 'P1980', 'P1980', 'P1980', 'P1720', 'P1217', 'P1217', 'P1217', 'P1217', 'P1217', 'P1217', 'P1009'], ['P4057', 'P4057', 'P4057', 'P2926', 'P2926', 'P2926', 'P2926', 'P2926', 'P2926', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', ...], ['P5723', 'P5461', 'P5019', 'P5015', 'P5015', 'P4995', 'P4995', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', ...], ['P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P2678', 'P2678'], ['P5143', 'P2676', 'P2437', 'P2437', 'P2437', 'P2437', 'P2415', 'P2415', 'P1765', 'P1720', 'P1591', 'P1554', 'P1498', 'P1304', 'P1303', 'P1303', 'P1116', 'P1116', 'P1116', ...], ['P5143', 'P5143', 'P4995', 'P4995', 'P4995', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P2676', 'P2676', 'P1208', 'P1116', 'P1116', 'P1116', ...], ['P5143', 'P5143', 'P5143', 'P5143', 'P3817', 'P3817', 'P3817', 'P2437', 'P1164', 'P1164', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', ...], ['P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2036', 'P2036', 'P2036', 'P1706', 'P1157', 'P1157', 'P1157', 'P1088', 'P1088', 'P1088', 'P1088', 'P1088', ...], ['P2241', 'P2241', 'P2240', 'P2089', 'P2089', 'P1803', 'P1803', 'P1803', 'P1781', 'P1781', 'P1706', 'P1223', 'P1217', 'P1157', 'P1157', 'P1157', 'P1157', 'P1157', 'P1152', ...], ['P2676', 'P2676', 'P2676', 'P2676', 'P1996', 'P1157', 'P1157', 'P1157', 'P1157', 'P1059', 'P1035', 'P1035', 'P1035', 'P1035', 'P1035', 'P1012', 'P1002', 'P1002'], ['P2615', 'P1601', 'P1601', 'P1601', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1223', 'P1094', ...], ['P1914', 'P1914', 'P1914', 'P1914', 'P1803', 'P1803', 'P1803', 'P1765', 'P1591', 'P1554', 'P1303', 'P1090'], ['P2676', 'P2676', 'P2676', 'P2676', 'P1914', 'P1914', 'P1914', 'P1765', 'P1307', 'P1152', 'P1152', 'P1152'], ['P2404', 'P2404', 'P2404', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2036', 'P2036', 'P1219', 'P1135', 'P1135', ...], ['P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P1765', 'P1601'], ['P2669', 'P2669', 'P2669', 'P2669', 'P1618', 'P1618', 'P1554', 'P1554', 'P1554', 'P1554', 'P1116'], ['P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2036', 'P2036', 'P2036', 'P1135', 'P1135', 'P1135', 'P1135', 'P1135', 'P1135', 'P1135'], ['P2670', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P1980', ...], ['P5143', 'P5019', 'P5019', 'P5019', 'P5019', 'P5019', 'P5019', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4447', 'P4447', 'P4447', ...], ['P1980', 'P1980', 'P1980', 'P1914', 'P1914', 'P1914', 'P1914', 'P1601', 'P1125', 'P1125', 'P1125', 'P1009', 'P1009', 'P1009'], ['P3392', 'P3392', 'P3392', 'P3392', 'P3392', 'P2440', 'P2437', 'P2249', 'P2249', 'P2249', 'P2249', 'P2241', 'P2241', 'P2241', 'P2241', 'P2089', 'P1706', 'P1706', 'P1706', ...], ['P5723', 'P5723', 'P2669', 'P2550', 'P2550', 'P2141', 'P2141', 'P1980', 'P1980', 'P1980', 'P1720', 'P1720', 'P1720', 'P1554', 'P1554', 'P1427', 'P1427', 'P1307', 'P1217', ...], ['P5461', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2241', 'P2241', 'P2141', 'P2141', 'P2141', 'P2141', 'P2141', ...], ['P3383', 'P3383', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', ...]]
        q_sequence = [Q[:-1] for Q in q]
        q_sequence = [[loaded_dict[i] for i in Q] for Q in q_sequence]#[[74, 74, 74, 12, 12, 154, 15, 15, 15, 15, 14, 14, 14, 157, 157, 157, 8, 8, 8, ...], [71, 71, 71, 71, 71, 98, 98, 65, 65, 65, 65, 93, 93, 69, 69, 69, 69], [7, 7, 7, 7, 7, 150, 150, 149, 151, 151, 151, 151, 76], [48, 48, 48, 48, 58, 58, 58, 58, 58, 133, 49, 49, 49, 134, 134, 134, 134, 134, 134, ...], [61, 54, 63, 132, 52, 29, 76, 76, 76, 76, 70, 70, 70, 70, 70, 70, 70, 70, 70, ...], [140, 140, 140, 140, 140, 140, 61, 61, 61, 32, 32, 57, 30, 36, 36, 36, 36, 36, 36, ...], [20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 56, 56, ...], [81, 81, 81, 81, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, ...], [48, 47, 54, 57, 57, 57, 30, 30, 30, 50, 24, 24, 24, 24, 24, 24], [12, 12, 12, 6, 6, 6, 6, 6, 6, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, ...], [48, 140, 74, 61, 61, 77, 77, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, ...], [42, 42, 42, 42, 42, 42, 42, 42, 42, 85], [127, 28, 109, 109, 109, 109, 141, 141, 63, 50, 137, 56, 116, 142, 134, 134, 29, 29, 29, ...], [127, 127, 77, 77, 77, 71, 71, 71, 71, 71, 71, 71, 71, 28, 28, 75, 29, 29, 29, ...], [127, 127, 127, 127, 71, 71, 71, 109, 110, 110, 72, 72, 72, 72, 72, 72, 72, 72, 72, ...], [17, 17, 17, 17, 17, 17, 17, 93, 93, 93, 20, 19, 19, 19, 21, 21, 21, 21, 21], [16, 16, 67, 17, 17, 69, 69, 69, 27, 27, 20, 68, 24, 19, 19, 19, 19, 19, 125, ...], [28, 28, 28, 28, 118, 19, 19, 19, 19, 25, 31, 31, 31, 31, 31, 129, 104], [55, 133, 133, 133, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 68, 76, ...], [58, 58, 58, 58, 69, 69, 69, 63, 137, 56, 134], [28, 28, 28, 28, 58, 58, 58, 63, 49, 125, 125], [98, 98, 98, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 93, 93, 90, 92, 92, ...], [47, 47, 47, 47, 47, 47, 47, 47, 47, 63], [47, 47, 47, 47, 18, 18, 56, 56, 56, 56], [17, 17, 17, 17, 17, 17, 17, 17, 93, 93, 93, 92, 92, 92, 92, 92, 92], [131, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 17, 17, 17, 17, 17, 17, 17, 30, ...], [127, 74, 74, 74, 74, 74, 74, 77, 77, 77, 77, 77, 77, 77, 77, 77, 78, 78, 78, ...], [30, 30, 30, 58, 58, 58, 58, 133, 59, 59, 59, 46, 46], [22, 22, 22, 22, 22, 84, 109, 80, 80, 80, 80, 16, 16, 16, 16, 17, 20, 20, 20, ...], [48, 48, 47, 54, 54, 57, 57, 30, 30, 30, 50, 50, 50, 56, 56, 52, 52, 49, 24, ...], [140, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 16, 16, 57, 57, 57, 57, 57, ...], [7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, ...]]

        q_target_sequence = [Q[1:] for Q in q]#[['P5019', 'P5019', 'P4057', 'P4057', 'P2822', 'P2660', 'P2660', 'P2660', 'P2660', 'P2651', 'P2651', 'P2651', 'P2638', 'P2638', 'P2638', 'P1835', 'P1835', 'P1835', 'P1414', ...], ['P3817', 'P3817', 'P3817', 'P3817', 'P2404', 'P2404', 'P2392', 'P2392', 'P2392', 'P2392', 'P2036', 'P2036', 'P1803', 'P1803', 'P1803', 'P1803', 'P1803'], ['P3383', 'P3383', 'P3383', 'P3383', 'P1469', 'P1469', 'P1143', 'P1100', 'P1100', 'P1100', 'P1100', 'P1094', 'P1094'], ['P5723', 'P5723', 'P5723', 'P1914', 'P1914', 'P1914', 'P1914', 'P1914', 'P1601', 'P1307', 'P1307', 'P1307', 'P1303', 'P1303', 'P1303', 'P1303', 'P1303', 'P1303', 'P1303', ...], ['P2550', 'P1765', 'P1563', 'P1427', 'P1116', 'P1094', 'P1094', 'P1094', 'P1094', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1059', ...], ['P5461', 'P5461', 'P5461', 'P5461', 'P5461', 'P5015', 'P5015', 'P5015', 'P3370', 'P3370', 'P2141', 'P1980', 'P1918', 'P1918', 'P1918', 'P1918', 'P1918', 'P1918', 'P1428', ...], ['P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1554', 'P1554', 'P1554', ...], ['P1873', 'P1873', 'P1873', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', ...], ['P2669', 'P2550', 'P2141', 'P2141', 'P2141', 'P1980', 'P1980', 'P1980', 'P1720', 'P1217', 'P1217', 'P1217', 'P1217', 'P1217', 'P1217', 'P1009'], ['P4057', 'P4057', 'P2926', 'P2926', 'P2926', 'P2926', 'P2926', 'P2926', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', ...], ['P5461', 'P5019', 'P5015', 'P5015', 'P4995', 'P4995', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P3817', ...], ['P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P2678', 'P2678'], ['P2676', 'P2437', 'P2437', 'P2437', 'P2437', 'P2415', 'P2415', 'P1765', 'P1720', 'P1591', 'P1554', 'P1498', 'P1304', 'P1303', 'P1303', 'P1116', 'P1116', 'P1116', 'P1044', ...], ['P5143', 'P4995', 'P4995', 'P4995', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P2676', 'P2676', 'P1208', 'P1116', 'P1116', 'P1116', 'P1104', ...], ['P5143', 'P5143', 'P5143', 'P3817', 'P3817', 'P3817', 'P2437', 'P1164', 'P1164', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', ...], ['P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2036', 'P2036', 'P2036', 'P1706', 'P1157', 'P1157', 'P1157', 'P1088', 'P1088', 'P1088', 'P1088', 'P1088', 'P1088'], ['P2241', 'P2240', 'P2089', 'P2089', 'P1803', 'P1803', 'P1803', 'P1781', 'P1781', 'P1706', 'P1223', 'P1217', 'P1157', 'P1157', 'P1157', 'P1157', 'P1157', 'P1152', 'P1152', ...], ['P2676', 'P2676', 'P2676', 'P1996', 'P1157', 'P1157', 'P1157', 'P1157', 'P1059', 'P1035', 'P1035', 'P1035', 'P1035', 'P1035', 'P1012', 'P1002', 'P1002'], ['P1601', 'P1601', 'P1601', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1223', 'P1094', 'P1090', ...], ['P1914', 'P1914', 'P1914', 'P1803', 'P1803', 'P1803', 'P1765', 'P1591', 'P1554', 'P1303', 'P1090'], ['P2676', 'P2676', 'P2676', 'P1914', 'P1914', 'P1914', 'P1765', 'P1307', 'P1152', 'P1152', 'P1152'], ['P2404', 'P2404', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2036', 'P2036', 'P1219', 'P1135', 'P1135', 'P1135', ...], ['P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P1765', 'P1601'], ['P2669', 'P2669', 'P2669', 'P1618', 'P1618', 'P1554', 'P1554', 'P1554', 'P1554', 'P1116'], ['P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2036', 'P2036', 'P2036', 'P1135', 'P1135', 'P1135', 'P1135', 'P1135', 'P1135', 'P1135'], ['P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P1980', 'P1980', ...], ['P5019', 'P5019', 'P5019', 'P5019', 'P5019', 'P5019', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4447', 'P4447', 'P4447', 'P4447', ...], ['P1980', 'P1980', 'P1914', 'P1914', 'P1914', 'P1914', 'P1601', 'P1125', 'P1125', 'P1125', 'P1009', 'P1009', 'P1009'], ['P3392', 'P3392', 'P3392', 'P3392', 'P2440', 'P2437', 'P2249', 'P2249', 'P2249', 'P2249', 'P2241', 'P2241', 'P2241', 'P2241', 'P2089', 'P1706', 'P1706', 'P1706', 'P1157', ...], ['P5723', 'P2669', 'P2550', 'P2550', 'P2141', 'P2141', 'P1980', 'P1980', 'P1980', 'P1720', 'P1720', 'P1720', 'P1554', 'P1554', 'P1427', 'P1427', 'P1307', 'P1217', 'P1217', ...], ['P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2241', 'P2241', 'P2141', 'P2141', 'P2141', 'P2141', 'P2141', 'P2141', ...], ['P3383', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', ...]]
        mask = [Q[1:] for Q in q]
        q_target_sequence = [[loaded_dict[i] for i in Q] for Q in q_target_sequence]#[[74, 74, 12, 12, 154, 15, 15, 15, 15, 14, 14, 14, 157, 157, 157, 8, 8, 8, 13, ...], [71, 71, 71, 71, 98, 98, 65, 65, 65, 65, 93, 93, 69, 69, 69, 69, 69], [7, 7, 7, 7, 150, 150, 149, 151, 151, 151, 151, 76, 76], [48, 48, 48, 58, 58, 58, 58, 58, 133, 49, 49, 49, 134, 134, 134, 134, 134, 134, 134, ...], [54, 63, 132, 52, 29, 76, 76, 76, 76, 70, 70, 70, 70, 70, 70, 70, 70, 70, 25, ...], [140, 140, 140, 140, 140, 61, 61, 61, 32, 32, 57, 30, 36, 36, 36, 36, 36, 36, 51, ...], [20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 56, 56, 56, ...], [81, 81, 81, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, ...], [47, 54, 57, 57, 57, 30, 30, 30, 50, 24, 24, 24, 24, 24, 24, 46], [12, 12, 6, 6, 6, 6, 6, 6, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, ...], [140, 74, 61, 61, 77, 77, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 71, ...], [42, 42, 42, 42, 42, 42, 42, 42, 85, 85], [28, 109, 109, 109, 109, 141, 141, 63, 50, 137, 56, 116, 142, 134, 134, 29, 29, 29, 105, ...], [127, 77, 77, 77, 71, 71, 71, 71, 71, 71, 71, 71, 28, 28, 75, 29, 29, 29, 128, ...], [127, 127, 127, 71, 71, 71, 109, 110, 110, 72, 72, 72, 72, 72, 72, 72, 72, 72, 72, ...], [17, 17, 17, 17, 17, 17, 93, 93, 93, 20, 19, 19, 19, 21, 21, 21, 21, 21, 21], [16, 67, 17, 17, 69, 69, 69, 27, 27, 20, 68, 24, 19, 19, 19, 19, 19, 125, 125, ...], [28, 28, 28, 118, 19, 19, 19, 19, 25, 31, 31, 31, 31, 31, 129, 104, 104], [133, 133, 133, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 68, 76, 70, ...], [58, 58, 58, 69, 69, 69, 63, 137, 56, 134, 70], [28, 28, 28, 58, 58, 58, 63, 49, 125, 125, 125], [98, 98, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 93, 93, 90, 92, 92, 92, ...], [47, 47, 47, 47, 47, 47, 47, 47, 63, 133], [47, 47, 47, 18, 18, 56, 56, 56, 56, 29], [17, 17, 17, 17, 17, 17, 17, 93, 93, 93, 92, 92, 92, 92, 92, 92, 92], [54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 17, 17, 17, 17, 17, 17, 17, 30, 30, ...], [74, 74, 74, 74, 74, 74, 77, 77, 77, 77, 77, 77, 77, 77, 77, 78, 78, 78, 78, ...], [30, 30, 58, 58, 58, 58, 133, 59, 59, 59, 46, 46, 46], [22, 22, 22, 22, 84, 109, 80, 80, 80, 80, 16, 16, 16, 16, 17, 20, 20, 20, 19, ...], [48, 47, 54, 54, 57, 57, 30, 30, 30, 50, 50, 50, 56, 56, 52, 52, 49, 24, 24, ...], [54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 16, 16, 57, 57, 57, 57, 57, 57, ...], [7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, ...]]
        mask = [[loaded_dict[i] for i in Q] for Q in  mask]
        scores = [b['Score'] for b in batch]#[[0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, ...], [0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1], [1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, ...], [0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, ...], [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, ...], [1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...], [0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1], [0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, ...], [0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, ...], [0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...]]
        result_data = [r[1:] for r in scores]#[[1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, ...], [1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...], [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...], [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, ...], [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 1, 1], [1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, ...], [0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, ...], [0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...], [0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1], [1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, ...], [0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1], [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 1, 0, 0, 0, 1, 1, 1], [0, 0, 1, 0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, ...], [0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, ...], [0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...]]
        x_result_data = [r[:-1] for r in scores]#[[0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, ...], [0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 1], [1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, ...], [0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, ...], [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...], [0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0], [0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 1, 0, 0, 0, 1, 1], [0, 0, 0, 1, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, ...], [0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, ...], [0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...]]
        p_id_dataArray = np.zeros((len(q_sequence), self.seqlen))#32 99
        for i in range(len(q_sequence)):
            dat = q_sequence[i]
            p_id_dataArray[i, :len(dat)] = dat
        p_t_dataArray = np.zeros((len(q_target_sequence), self.seqlen))
        for i in range(len(q_target_sequence)):
            dat = q_target_sequence[i]
            p_t_dataArray[i, :len(dat)] = dat
        mask_dataArray = np.zeros((len(mask), self.seqlen))
        for i in range(len(mask)):
            dat = mask[i]
            mask_dataArray[i, :len(dat)] = dat
        # x_result_dataArray = np.zeros((len(x_result_data), self.seqlen, 2))
        # for i in range(len(x_result_data)):
        #     for j in range(len(x_result_data[i])):
        #         x_result_dataArray[i, j, x_result_data[i][j]] = 1
        x_result_dataArray = np.zeros((len(x_result_data), self.seqlen))
        for i in range(len(x_result_data)):
            dat = x_result_data[i]
            x_result_dataArray[i, :len(dat)] = dat
        result_dataArray = np.zeros((len(result_data), self.seqlen))
        for i in range(len(result_data)):
            dat = result_data[i]
            result_dataArray[i, :len(dat)] = dat
        
        padded_qa = p_id_dataArray + x_result_dataArray * 57
        code=[b['code_emb'] for b in batch]
        
        
        # code_emb 是一个 list，里面是每个样本的 code 表达 (seq_len_i, MAX_CODE_LEN, 3)
        # 我们将它 padding 成统一形状 (batch_size, seqlen, MAX_CODE_LEN, 3)
        code_emb = [b['code_emb'] for b in batch]  # 每个是 (seq_len, MAX_CODE_LEN, 3)

        # code_emb 是 (batch_size, seq_len, embedding_dim)
        batch_size = len(code_emb)
        seq_len = self.seqlen
        embed_dim = len(code_emb[0][0])  # 768

        # 初始化张量
        code_padded = np.zeros((batch_size, seq_len, embed_dim), dtype=np.float32)

        for i, code_seq in enumerate(code_emb):
            for j in range(min(seq_len, len(code_seq))):
                code_padded[i, j] = code_seq[j]  # shape 应该是 (768,)

        # 转成 tensor
        code_emb_tensor = torch.tensor(code_padded, dtype=torch.float32)  # (batch, seq_len, 768)

        # 拼接 QA（(batch, seq_len, 1)） + code_emb（(batch, seq_len, 768）） → 模型输入
        padded_qa_tensor = torch.tensor(padded_qa, dtype=torch.float32).unsqueeze(-1)
        input_tensor = torch.cat([padded_qa_tensor, code_emb_tensor], dim=-1)  # (batch, seq_len, 1 + 768)


        return input_tensor, torch.tensor(p_t_dataArray), torch.tensor(mask_dataArray), torch.tensor(result_dataArray)




def main():
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    set_random_seed(configs.seed)
    process_result_path=configs.process_result_path
    suffix = ''
    if configs.first_ast_convertible:
        print("using first answer...")
        suffix = '_usefirst'
    theme = f"code_dkt{suffix}_fold{configs.fold_id}" 
    if configs.save_model:
        save_dir = os.path.join(configs.model_save_dir, theme)
        os.makedirs(save_dir,exist_ok=True)
    fold_id = configs.fold_id

    print(f"fold_id = {fold_id} saving in {save_dir}")
    
    with open(os.path.join(process_result_path,f'train_lstm_dataset_fold0{fold_id}{suffix}.pkl'), 'rb') as f:
        train_lstm_dataset = pickle.load(f)
    with open(os.path.join(process_result_path,f'valid_lstm_dataset_fold0{fold_id}{suffix}.pkl'), 'rb') as f:
        valid_lstm_dataset = pickle.load(f)
    with open(os.path.join(process_result_path,f'test_lstm_dataset_fold0{fold_id}{suffix}.pkl'), 'rb') as f:
        test_lstm_dataset = pickle.load(f)

    collate_fn = CollateForDKT(None)
    train_loader = torch.utils.data.DataLoader(
            train_lstm_dataset, collate_fn=collate_fn, shuffle=True, batch_size=configs.batch_size)    
    valid_loader = torch.utils.data.DataLoader(
            valid_lstm_dataset, collate_fn=collate_fn, shuffle=False, batch_size=configs.batch_size)    

    # 创建模型
    model = c2vRNNModel(
        input_dim=100,         # 原始 input（如 padded_qa）
        hidden_dim=configs.hidden,
        layer_dim=configs.layers,
        output_dim=configs.questions,
        node_count=node_count,
        path_count=path_count
    )


    model.cuda()
    model_name = type(model).__name__

    optimizer3 = torch.optim.Adam(model.parameters(), lr=1e-3)
   
    if configs.label_type == 'binary':
        # 估计正负样本比例，比如正样本大约是 10%，则 pos_weight = 9.0
        pos_weight = torch.tensor([9.0]).cuda()
        loss_fn = torch.nn.BCEWithLogitsLoss(reduction='none', pos_weight=pos_weight)

        
    best_valid_metrics =  {'loss': float('inf'), 'rmse': float('inf'), 'mae': float('inf'), 'acc': float('-inf'), 'auc': float('-inf')}
    best_test_metrics =  {'loss': float('inf'), 'rmse': float('inf'), 'mae': float('inf'), 'acc': float('-inf'), 'auc': float('-inf')}

    train_metrics_list = []
    valid_metrics_list = []
    
    for ep in range(configs.epochs):
        print(f'epoch: {ep} ')
        train_logs, valid_logs = [], []

        for idx, batch in enumerate(train_loader):
            train_log, model = code_dkt_step(batch, model,
                                                    configs.lstm_hid_dim, 
                                                    optimizer3, loss_fn, configs, train=True,
                                                    init=configs.lstm_init,
                                                    use_scheduler=configs.use_scheduler, 
                                                    schedulers=None)
            train_logs.append(train_log)

        for idx, batch in enumerate(valid_loader):
            valid_log = code_dkt_step(batch, model,
                                        configs.lstm_hid_dim, 
                                        None, loss_fn, configs, train=False, 
                                        init=configs.lstm_init, 
                                        use_scheduler=None, schedulers=None)
            valid_logs.append(valid_log)
      

        train_logs=aggregate_metrics(train_logs)
        valid_logs=aggregate_metrics(valid_logs)
        train_metrics_list.append(train_logs)
        valid_metrics_list.append(valid_logs)
        print('train: ', train_logs)
        print('valid: ', valid_logs)

        for key in valid_logs:
            if key == 'loss':
                if float(valid_logs[key])<best_valid_metrics[key]:
                    best_valid_metrics[key] = float(valid_logs[key])
                    if configs.save_model:
                        torch.save(model, os.path.join(save_dir, f'{model_name}'))
            else:
                if key != 'pred':
                    if key == 'rmse':
                        if float(valid_logs[key]) < best_valid_metrics[key]:
                            best_valid_metrics[key] = float(valid_logs[key])
                    elif key == 'mae':
                        if float(valid_logs[key]) < best_valid_metrics[key]:
                            best_valid_metrics[key] = float(valid_logs[key])
                    else:
                        if float(valid_logs[key])>best_valid_metrics[key]:
                            best_valid_metrics[key] = float(valid_logs[key])

    train_df = pd.DataFrame(train_metrics_list)
    valid_df = pd.DataFrame(valid_metrics_list)
    
    train_df.to_csv(os.path.join(save_dir ,  'train_metrics.csv'), index=False)
    valid_df.to_csv(os.path.join(save_dir ,  'valid_metrics.csv'), index=False)

    configs.batch_size = 32
    test_loader = torch.utils.data.DataLoader(
            test_lstm_dataset, collate_fn=collate_fn, shuffle=False, batch_size=configs.batch_size)    
    test_logs = []
    # testing
    print('testing ...')
    for idx, batch in enumerate(test_loader):
        test_log = code_dkt_step(batch, model,
                                configs.lstm_hid_dim,
                                None, loss_fn, configs, train=False,
                                init=configs.lstm_init,
                                use_scheduler=None, schedulers=None)
        test_logs.append(test_log)
    test_logs = aggregate_metrics(test_logs)

    print('test : ', test_logs)
    save_test_logs(test_logs,os.path.join(save_dir, f"test_logs_{test_logs['auc']:.5f}.json"))
   
def save_test_logs(test_logs,filename):
    converted_logs = {
        k: float(v) if isinstance(v, np.floating) else v
        for k, v in test_logs.items()
    }
    with open(filename, 'w') as f:
        json.dump(converted_logs, f, indent=4)



if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    # exp_opts
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--exp_name", type=str, default='student_model')
    parser.add_argument("--save_model", type=bool, default=True)
    parser.add_argument("--testing", type=bool, default=False)
    parser.add_argument("--model_save_dir", type=str, default="checkpoints")
    parser.add_argument("--fold_id", type=int, default=0)

    # data_opts
    parser.add_argument("--data_path", type=str, default="/data/zeng03/chf/OKT-main/data")
    parser.add_argument("--data_for", type=str, default="lstm")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--use_kc", type=bool, default=False)
    parser.add_argument("--max_len", type=int, default=200)
    parser.add_argument("--label_type", type=str, default='binary')
    parser.add_argument("--first_ast_convertible", type=bool, default=True)

    # model_opts
    parser.add_argument("--lstm_inp_dim", type=int, default=968)
    parser.add_argument("--lstm_hid_dim", type=int, default=768)
    parser.add_argument("--pre_trained_lstm_path", type=str, default=None)
    parser.add_argument("--use_classifier", type=bool, default=True)
    parser.add_argument("--lstm_train", type=bool, default=True)
    parser.add_argument("--classifier_hid_dim", type=int, default=50)
    parser.add_argument("--lstm_init", type=str, default='rand')

    # train_opts
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lstm_lr", type=float, default=0.0001)
    parser.add_argument("--cls_lr", type=float, default=0.0001)
    parser.add_argument("--use_scheduler", type=bool, default=True)
    parser.add_argument("--use_scheduler_lstm", type=bool, default=True)
    parser.add_argument("--use_scheduler_classifier", type=bool, default=True)
    parser.add_argument("--scheduler_lstm_factor", type=float, default=0.5)
    parser.add_argument("--scheduler_classifier_factor", type=float, default=0.5)
    parser.add_argument("--n_workers", type=int, default=0)
    parser.add_argument("--questions", type=int, default=50)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=1)
   
    parser.add_argument("--process_result_path",type=str,default="/data/YX/ten_fold/ten_fold_on_clf_dataset/data_process_result")

    args = parser.parse_args()

    mydict = vars(args)
    
    configs = Munch(mydict)
    main()



