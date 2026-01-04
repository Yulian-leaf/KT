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
import json
#================================
from utils import aggregate_metrics, set_random_seed
import torch.nn as nn
configs = None
# 问题-概念的二部图 pebg处理之后的问题信息的向量 
# e = np.load("/data/zeng03/chf/OKT-main/data/embedding_300.npz")
# emb = e.f.pro_final_repre
# pnn = torch.load("/data/zeng03/chf/OKT-main/checkpoints/20240416_121555_finetune_0.392/pnn").eval()

def dkt_step(batch, model, hidden_dim,
                    optimizers, loss_fn, train=True,
                    init='rand', use_scheduler=True, schedulers=None, configs=None):

    if train:
        model.train()
        optimizers.zero_grad()
    else:
        model.eval()

    # q_a_dataArray, q_target_dataArray, answer_dataArray = batch[0], batch[1], batch[2]
    #
    # target = (answer_dataArray - 1) / 236
    # target = np.floor(target)
    # input_q_target = torch.tensor(q_target_dataArray).long().cuda()
    # input_x = torch.tensor(q_a_dataArray).long().cuda()
    # target = torch.tensor(target).float().cuda()
    #
    # target_to_1d = torch.chunk(target, len(q_target_dataArray), 0)
    # target_1d = torch.cat([target_to_1d[i] for i in range(len(q_target_dataArray))], 1)
    # target_1d = target_1d.permute(1, 0)
    # input_q_target_to_1d = torch.chunk(input_q_target, len(q_target_dataArray), 0)
    # input_q_target_1d = torch.cat([input_q_target_to_1d[i] for i in range(len(q_target_dataArray))], 1)
    # input_q_target_1d = input_q_target_1d.permute(1, 0)

    pa_id, p_t, mask, result= batch[0], batch[1], batch[2], batch[3]

    input_pa_id = torch.tensor(pa_id).long().cuda()
    input_result = torch.tensor(result).float().cuda().view(-1, 1)

    input_p_t = torch.tensor(p_t).long().cuda().view(-1, 1)
    input_mask = torch.tensor(mask).long().cuda().view(-1, 1)



    if train:
        filtered_logit, filtered_target = model(input_pa_id, input_p_t, input_result, input_mask)
    else:
        with torch.no_grad():
            filtered_logit, filtered_target = model(input_pa_id, input_p_t, input_result, input_mask)

    loss = loss_fn(filtered_logit, filtered_target.float()).sum()
    if train:
        (loss / len(pa_id)).backward()
        # loss.backward()
        optimizers.step()

    predictions = (torch.sigmoid(filtered_logit) > 0.5) * 1.#torch.Size([5381])
    # predictions = (filtered_logit > 0.5) * 1.
    acc = predictions.detach().cpu() == filtered_target.detach().cpu()
    log = {'loss': loss.item() / len(filtered_target),
           'pred': predictions.detach().cpu(), 'acc': acc,
           'auc': {'logits': filtered_logit.detach().cpu(), 'scores': filtered_target.detach().cpu()},
           'rmse': {'logits': torch.sigmoid(filtered_logit).detach().cpu(), 'scores': filtered_target.detach().cpu()},
           'mae': {'logits': torch.sigmoid(filtered_logit).detach().cpu(), 'scores': filtered_target.detach().cpu()}}

    if train:
        return log, model
    else:
        return log

class MODEL_DKT(nn.Module):

    def __init__(self, n_question, x_embed_dim, hidden_dim, hidden_layers, dropout_rate=0.6, gpu=0):
        super(MODEL_DKT, self).__init__()
        self.n_question = n_question
        self.x_embed_dim = x_embed_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate
        self.gpu = gpu
        self.hidden_layers = hidden_layers

        self.x_embed = nn.Embedding(2 * self.n_question-1, self.x_embed_dim, padding_idx=0)

        self.rnn = nn.LSTM(input_size=self.x_embed_dim, hidden_size=self.hidden_dim,
                           num_layers=hidden_layers, batch_first=True)

        self.predict_linear = nn.Linear(self.hidden_dim, self.n_question, bias=True)
        self.dropout = nn.Dropout(dropout_rate)

    def init_params(self):
        nn.init.kaiming_normal_(self.predict_linear.weight)
        nn.init.constant_(self.predict_linear.bias, 0)

    def init_embeddings(self):
        nn.init.kaiming_normal_(self.x_embed.weight)

    def forward(self, x_data, q_t_data, target, mask):
        # Target size [B*L,1]
        # q_t size [B*L,1]

        batch_size = x_data.shape[0]
        seqlen = x_data.shape[1]

        init_h = torch.randn(self.hidden_layers, batch_size, self.hidden_dim).cuda()
        init_c = torch.randn(self.hidden_layers, batch_size, self.hidden_dim).cuda()
        
        ## (q,a) embedding
        x_embed_data = self.x_embed(x_data)#32 100 100
        
        # c = torch.tensor(c,dtype=torch.float32) 
        # # 将张量 c 移动到 GPU 设备 cuda:0
        # c = c.to(device=torch.device('cuda', index=0))

        # # print(type(x_embed_data), x_embed_data.shape)
        # # print(type(c), c.shape)
        # x = torch.cat([x_embed_data, c], dim=-1)#32 100 100+768
        
        ## lstm process
        lstm_out, final_status = self.rnn(x_embed_data, (init_h, init_c))
        # print("lstm_out=", lstm_out)
        ## lstm out size [B,L,E]
        ## Target size [B,L]
        ## prediction size [B*L,Q]
        lstm_out = lstm_out.contiguous()#torch.Size([32,100, 32])
        prediction = self.predict_linear(self.dropout(lstm_out.view(batch_size * seqlen, -1)))#torch.Size([3200, 158])

        ## predict_slice[i] size [1*Q]
        prediction_slice = torch.chunk(prediction, batch_size * seqlen, 0)#3200  158

        # prediction_1d size [B*L,1]
        mask = mask.gt(0)

        prediction_1d = torch.cat([prediction_slice[i][:, q_t_data[i]] for i in range(batch_size * seqlen)], 0)

        target_1d = target # [batch_size * seq_len, 1]

        filtered_pred = torch.masked_select(prediction_1d, mask).squeeze(-1)#1108
        # filtered_pred = torch.sigmoid(filtered_pred)
        filtered_target = torch.masked_select(target_1d, mask).squeeze(-1)#1108
        # filtered_pred = torch.sigmoid(filtered_pred)

        # loss = torch.nn.functional.binary_cross_entropy_with_logits(filtered_pred, filtered_target)

        return filtered_pred, filtered_target

def dkt():
    """
    MODEL_DKT(
  (x_embed): Embedding(315, 100, padding_idx=0)
  (rnn): LSTM(100, 32, num_layers=2, batch_first=True)
  (predict_linear): Linear(in_features=32, out_features=158, bias=True)
  (dropout): Dropout(p=0.6, inplace=False)
)
    """
    # Model = get_class('DKT')
    model = MODEL_DKT(n_question=58,
                  hidden_dim=32,
                  x_embed_dim=116,
                  hidden_layers=2,
                  dropout_rate=0.6)
    return model

class CollateForDKT(object):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.seqlen = 200

    def __call__(self, batch):
        #加载问题映射字典
        with open("/data/YX/chf_2/OKT-main/ten_fold_on_clf_dataset/data/pro_id_dict.pickle", 'rb') as file:
            loaded_dict = pickle.load(file)
        #提取数据
        q = [b['ProblemID_seq'] for b in batch]#[['P5019', 'P5019', 'P5019', 'P4057', 'P4057', 'P2822', 'P2660', 'P2660', 'P2660', 'P2660', 'P2651', 'P2651', 'P2651', 'P2638', 'P2638', 'P2638', 'P1835', 'P1835', 'P1835', ...], ['P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P2404', 'P2404', 'P2392', 'P2392', 'P2392', 'P2392', 'P2036', 'P2036', 'P1803', 'P1803', 'P1803', 'P1803', 'P1803'], ['P3383', 'P3383', 'P3383', 'P3383', 'P3383', 'P1469', 'P1469', 'P1143', 'P1100', 'P1100', 'P1100', 'P1100', 'P1094', 'P1094'], ['P5723', 'P5723', 'P5723', 'P5723', 'P1914', 'P1914', 'P1914', 'P1914', 'P1914', 'P1601', 'P1307', 'P1307', 'P1307', 'P1303', 'P1303', 'P1303', 'P1303', 'P1303', 'P1303', ...], ['P5015', 'P2550', 'P1765', 'P1563', 'P1427', 'P1116', 'P1094', 'P1094', 'P1094', 'P1094', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', ...], ['P5461', 'P5461', 'P5461', 'P5461', 'P5461', 'P5461', 'P5015', 'P5015', 'P5015', 'P3370', 'P3370', 'P2141', 'P1980', 'P1918', 'P1918', 'P1918', 'P1918', 'P1918', 'P1918', ...], ['P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1554', 'P1554', ...], ['P1873', 'P1873', 'P1873', 'P1873', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', ...], ['P5723', 'P2669', 'P2550', 'P2141', 'P2141', 'P2141', 'P1980', 'P1980', 'P1980', 'P1720', 'P1217', 'P1217', 'P1217', 'P1217', 'P1217', 'P1217', 'P1009'], ['P4057', 'P4057', 'P4057', 'P2926', 'P2926', 'P2926', 'P2926', 'P2926', 'P2926', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', ...], ['P5723', 'P5461', 'P5019', 'P5015', 'P5015', 'P4995', 'P4995', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', ...], ['P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P2678', 'P2678'], ['P5143', 'P2676', 'P2437', 'P2437', 'P2437', 'P2437', 'P2415', 'P2415', 'P1765', 'P1720', 'P1591', 'P1554', 'P1498', 'P1304', 'P1303', 'P1303', 'P1116', 'P1116', 'P1116', ...], ['P5143', 'P5143', 'P4995', 'P4995', 'P4995', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P2676', 'P2676', 'P1208', 'P1116', 'P1116', 'P1116', ...], ['P5143', 'P5143', 'P5143', 'P5143', 'P3817', 'P3817', 'P3817', 'P2437', 'P1164', 'P1164', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', ...], ['P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2036', 'P2036', 'P2036', 'P1706', 'P1157', 'P1157', 'P1157', 'P1088', 'P1088', 'P1088', 'P1088', 'P1088', ...], ['P2241', 'P2241', 'P2240', 'P2089', 'P2089', 'P1803', 'P1803', 'P1803', 'P1781', 'P1781', 'P1706', 'P1223', 'P1217', 'P1157', 'P1157', 'P1157', 'P1157', 'P1157', 'P1152', ...], ['P2676', 'P2676', 'P2676', 'P2676', 'P1996', 'P1157', 'P1157', 'P1157', 'P1157', 'P1059', 'P1035', 'P1035', 'P1035', 'P1035', 'P1035', 'P1012', 'P1002', 'P1002'], ['P2615', 'P1601', 'P1601', 'P1601', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1223', 'P1094', ...], ['P1914', 'P1914', 'P1914', 'P1914', 'P1803', 'P1803', 'P1803', 'P1765', 'P1591', 'P1554', 'P1303', 'P1090'], ['P2676', 'P2676', 'P2676', 'P2676', 'P1914', 'P1914', 'P1914', 'P1765', 'P1307', 'P1152', 'P1152', 'P1152'], ['P2404', 'P2404', 'P2404', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2036', 'P2036', 'P1219', 'P1135', 'P1135', ...], ['P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P1765', 'P1601'], ['P2669', 'P2669', 'P2669', 'P2669', 'P1618', 'P1618', 'P1554', 'P1554', 'P1554', 'P1554', 'P1116'], ['P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2036', 'P2036', 'P2036', 'P1135', 'P1135', 'P1135', 'P1135', 'P1135', 'P1135', 'P1135'], ['P2670', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P1980', ...], ['P5143', 'P5019', 'P5019', 'P5019', 'P5019', 'P5019', 'P5019', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4447', 'P4447', 'P4447', ...], ['P1980', 'P1980', 'P1980', 'P1914', 'P1914', 'P1914', 'P1914', 'P1601', 'P1125', 'P1125', 'P1125', 'P1009', 'P1009', 'P1009'], ['P3392', 'P3392', 'P3392', 'P3392', 'P3392', 'P2440', 'P2437', 'P2249', 'P2249', 'P2249', 'P2249', 'P2241', 'P2241', 'P2241', 'P2241', 'P2089', 'P1706', 'P1706', 'P1706', ...], ['P5723', 'P5723', 'P2669', 'P2550', 'P2550', 'P2141', 'P2141', 'P1980', 'P1980', 'P1980', 'P1720', 'P1720', 'P1720', 'P1554', 'P1554', 'P1427', 'P1427', 'P1307', 'P1217', ...], ['P5461', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2241', 'P2241', 'P2141', 'P2141', 'P2141', 'P2141', 'P2141', ...], ['P3383', 'P3383', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', ...]]
        scores = [b['Score'] for b in batch]#[[0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, ...], [0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1], [1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, ...], [0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, ...], [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, ...], [1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...], [0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1], [0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, ...], [0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, ...], [0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...]]
      
        #构建输入
        #去掉最后一个 --> 通过前n-1个问题预测第n个问题
        q_sequence = [Q[:-1] for Q in q]
        #将问题ID转为数字ID e.g. P5019 --> 74
        q_sequence = [[loaded_dict[i] for i in Q] for Q in q_sequence]#[[74, 74, 74, 12, 12, 154, 15, 15, 15, 15, 14, 14, 14, 157, 157, 157, 8, 8, 8, ...], [71, 71, 71, 71, 71, 98, 98, 65, 65, 65, 65, 93, 93, 69, 69, 69, 69], [7, 7, 7, 7, 7, 150, 150, 149, 151, 151, 151, 151, 76], [48, 48, 48, 48, 58, 58, 58, 58, 58, 133, 49, 49, 49, 134, 134, 134, 134, 134, 134, ...], [61, 54, 63, 132, 52, 29, 76, 76, 76, 76, 70, 70, 70, 70, 70, 70, 70, 70, 70, ...], [140, 140, 140, 140, 140, 140, 61, 61, 61, 32, 32, 57, 30, 36, 36, 36, 36, 36, 36, ...], [20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 56, 56, ...], [81, 81, 81, 81, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, ...], [48, 47, 54, 57, 57, 57, 30, 30, 30, 50, 24, 24, 24, 24, 24, 24], [12, 12, 12, 6, 6, 6, 6, 6, 6, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, ...], [48, 140, 74, 61, 61, 77, 77, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, ...], [42, 42, 42, 42, 42, 42, 42, 42, 42, 85], [127, 28, 109, 109, 109, 109, 141, 141, 63, 50, 137, 56, 116, 142, 134, 134, 29, 29, 29, ...], [127, 127, 77, 77, 77, 71, 71, 71, 71, 71, 71, 71, 71, 28, 28, 75, 29, 29, 29, ...], [127, 127, 127, 127, 71, 71, 71, 109, 110, 110, 72, 72, 72, 72, 72, 72, 72, 72, 72, ...], [17, 17, 17, 17, 17, 17, 17, 93, 93, 93, 20, 19, 19, 19, 21, 21, 21, 21, 21], [16, 16, 67, 17, 17, 69, 69, 69, 27, 27, 20, 68, 24, 19, 19, 19, 19, 19, 125, ...], [28, 28, 28, 28, 118, 19, 19, 19, 19, 25, 31, 31, 31, 31, 31, 129, 104], [55, 133, 133, 133, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 68, 76, ...], [58, 58, 58, 58, 69, 69, 69, 63, 137, 56, 134], [28, 28, 28, 28, 58, 58, 58, 63, 49, 125, 125], [98, 98, 98, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 93, 93, 90, 92, 92, ...], [47, 47, 47, 47, 47, 47, 47, 47, 47, 63], [47, 47, 47, 47, 18, 18, 56, 56, 56, 56], [17, 17, 17, 17, 17, 17, 17, 17, 93, 93, 93, 92, 92, 92, 92, 92, 92], [131, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 17, 17, 17, 17, 17, 17, 17, 30, ...], [127, 74, 74, 74, 74, 74, 74, 77, 77, 77, 77, 77, 77, 77, 77, 77, 78, 78, 78, ...], [30, 30, 30, 58, 58, 58, 58, 133, 59, 59, 59, 46, 46], [22, 22, 22, 22, 22, 84, 109, 80, 80, 80, 80, 16, 16, 16, 16, 17, 20, 20, 20, ...], [48, 48, 47, 54, 54, 57, 57, 30, 30, 30, 50, 50, 50, 56, 56, 52, 52, 49, 24, ...], [140, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 16, 16, 57, 57, 57, 57, 57, ...], [7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, ...]]   
        
        #目标问题同样操作, 删除第一个问题
        q_target_sequence = [Q[1:] for Q in q]#[['P5019', 'P5019', 'P4057', 'P4057', 'P2822', 'P2660', 'P2660', 'P2660', 'P2660', 'P2651', 'P2651', 'P2651', 'P2638', 'P2638', 'P2638', 'P1835', 'P1835', 'P1835', 'P1414', ...], ['P3817', 'P3817', 'P3817', 'P3817', 'P2404', 'P2404', 'P2392', 'P2392', 'P2392', 'P2392', 'P2036', 'P2036', 'P1803', 'P1803', 'P1803', 'P1803', 'P1803'], ['P3383', 'P3383', 'P3383', 'P3383', 'P1469', 'P1469', 'P1143', 'P1100', 'P1100', 'P1100', 'P1100', 'P1094', 'P1094'], ['P5723', 'P5723', 'P5723', 'P1914', 'P1914', 'P1914', 'P1914', 'P1914', 'P1601', 'P1307', 'P1307', 'P1307', 'P1303', 'P1303', 'P1303', 'P1303', 'P1303', 'P1303', 'P1303', ...], ['P2550', 'P1765', 'P1563', 'P1427', 'P1116', 'P1094', 'P1094', 'P1094', 'P1094', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1090', 'P1059', ...], ['P5461', 'P5461', 'P5461', 'P5461', 'P5461', 'P5015', 'P5015', 'P5015', 'P3370', 'P3370', 'P2141', 'P1980', 'P1918', 'P1918', 'P1918', 'P1918', 'P1918', 'P1918', 'P1428', ...], ['P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1706', 'P1554', 'P1554', 'P1554', ...], ['P1873', 'P1873', 'P1873', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', 'P1102', ...], ['P2669', 'P2550', 'P2141', 'P2141', 'P2141', 'P1980', 'P1980', 'P1980', 'P1720', 'P1217', 'P1217', 'P1217', 'P1217', 'P1217', 'P1217', 'P1009'], ['P4057', 'P4057', 'P2926', 'P2926', 'P2926', 'P2926', 'P2926', 'P2926', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', 'P2822', ...], ['P5461', 'P5019', 'P5015', 'P5015', 'P4995', 'P4995', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P4447', 'P3817', ...], ['P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P3879', 'P2678', 'P2678'], ['P2676', 'P2437', 'P2437', 'P2437', 'P2437', 'P2415', 'P2415', 'P1765', 'P1720', 'P1591', 'P1554', 'P1498', 'P1304', 'P1303', 'P1303', 'P1116', 'P1116', 'P1116', 'P1044', ...], ['P5143', 'P4995', 'P4995', 'P4995', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P3817', 'P2676', 'P2676', 'P1208', 'P1116', 'P1116', 'P1116', 'P1104', ...], ['P5143', 'P5143', 'P5143', 'P3817', 'P3817', 'P3817', 'P2437', 'P1164', 'P1164', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', 'P1106', ...], ['P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2036', 'P2036', 'P2036', 'P1706', 'P1157', 'P1157', 'P1157', 'P1088', 'P1088', 'P1088', 'P1088', 'P1088', 'P1088'], ['P2241', 'P2240', 'P2089', 'P2089', 'P1803', 'P1803', 'P1803', 'P1781', 'P1781', 'P1706', 'P1223', 'P1217', 'P1157', 'P1157', 'P1157', 'P1157', 'P1157', 'P1152', 'P1152', ...], ['P2676', 'P2676', 'P2676', 'P1996', 'P1157', 'P1157', 'P1157', 'P1157', 'P1059', 'P1035', 'P1035', 'P1035', 'P1035', 'P1035', 'P1012', 'P1002', 'P1002'], ['P1601', 'P1601', 'P1601', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1563', 'P1223', 'P1094', 'P1090', ...], ['P1914', 'P1914', 'P1914', 'P1803', 'P1803', 'P1803', 'P1765', 'P1591', 'P1554', 'P1303', 'P1090'], ['P2676', 'P2676', 'P2676', 'P1914', 'P1914', 'P1914', 'P1765', 'P1307', 'P1152', 'P1152', 'P1152'], ['P2404', 'P2404', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2392', 'P2036', 'P2036', 'P1219', 'P1135', 'P1135', 'P1135', ...], ['P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P2669', 'P1765', 'P1601'], ['P2669', 'P2669', 'P2669', 'P1618', 'P1618', 'P1554', 'P1554', 'P1554', 'P1554', 'P1116'], ['P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2036', 'P2036', 'P2036', 'P1135', 'P1135', 'P1135', 'P1135', 'P1135', 'P1135', 'P1135'], ['P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P2089', 'P1980', 'P1980', ...], ['P5019', 'P5019', 'P5019', 'P5019', 'P5019', 'P5019', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4995', 'P4447', 'P4447', 'P4447', 'P4447', ...], ['P1980', 'P1980', 'P1914', 'P1914', 'P1914', 'P1914', 'P1601', 'P1125', 'P1125', 'P1125', 'P1009', 'P1009', 'P1009'], ['P3392', 'P3392', 'P3392', 'P3392', 'P2440', 'P2437', 'P2249', 'P2249', 'P2249', 'P2249', 'P2241', 'P2241', 'P2241', 'P2241', 'P2089', 'P1706', 'P1706', 'P1706', 'P1157', ...], ['P5723', 'P2669', 'P2550', 'P2550', 'P2141', 'P2141', 'P1980', 'P1980', 'P1980', 'P1720', 'P1720', 'P1720', 'P1554', 'P1554', 'P1427', 'P1427', 'P1307', 'P1217', 'P1217', ...], ['P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2550', 'P2241', 'P2241', 'P2141', 'P2141', 'P2141', 'P2141', 'P2141', 'P2141', ...], ['P3383', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', 'P1835', ...]]
        q_target_sequence = [[loaded_dict[i] for i in Q] for Q in q_target_sequence]#[[74, 74, 12, 12, 154, 15, 15, 15, 15, 14, 14, 14, 157, 157, 157, 8, 8, 8, 13, ...], [71, 71, 71, 71, 98, 98, 65, 65, 65, 65, 93, 93, 69, 69, 69, 69, 69], [7, 7, 7, 7, 150, 150, 149, 151, 151, 151, 151, 76, 76], [48, 48, 48, 58, 58, 58, 58, 58, 133, 49, 49, 49, 134, 134, 134, 134, 134, 134, 134, ...], [54, 63, 132, 52, 29, 76, 76, 76, 76, 70, 70, 70, 70, 70, 70, 70, 70, 70, 25, ...], [140, 140, 140, 140, 140, 61, 61, 61, 32, 32, 57, 30, 36, 36, 36, 36, 36, 36, 51, ...], [20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 56, 56, 56, ...], [81, 81, 81, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, ...], [47, 54, 57, 57, 57, 30, 30, 30, 50, 24, 24, 24, 24, 24, 24, 46], [12, 12, 6, 6, 6, 6, 6, 6, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, ...], [140, 74, 61, 61, 77, 77, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 71, ...], [42, 42, 42, 42, 42, 42, 42, 42, 85, 85], [28, 109, 109, 109, 109, 141, 141, 63, 50, 137, 56, 116, 142, 134, 134, 29, 29, 29, 105, ...], [127, 77, 77, 77, 71, 71, 71, 71, 71, 71, 71, 71, 28, 28, 75, 29, 29, 29, 128, ...], [127, 127, 127, 71, 71, 71, 109, 110, 110, 72, 72, 72, 72, 72, 72, 72, 72, 72, 72, ...], [17, 17, 17, 17, 17, 17, 93, 93, 93, 20, 19, 19, 19, 21, 21, 21, 21, 21, 21], [16, 67, 17, 17, 69, 69, 69, 27, 27, 20, 68, 24, 19, 19, 19, 19, 19, 125, 125, ...], [28, 28, 28, 118, 19, 19, 19, 19, 25, 31, 31, 31, 31, 31, 129, 104, 104], [133, 133, 133, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 68, 76, 70, ...], [58, 58, 58, 69, 69, 69, 63, 137, 56, 134, 70], [28, 28, 28, 58, 58, 58, 63, 49, 125, 125, 125], [98, 98, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 93, 93, 90, 92, 92, 92, ...], [47, 47, 47, 47, 47, 47, 47, 47, 63, 133], [47, 47, 47, 18, 18, 56, 56, 56, 56, 29], [17, 17, 17, 17, 17, 17, 17, 93, 93, 93, 92, 92, 92, 92, 92, 92, 92], [54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 17, 17, 17, 17, 17, 17, 17, 30, 30, ...], [74, 74, 74, 74, 74, 74, 77, 77, 77, 77, 77, 77, 77, 77, 77, 78, 78, 78, 78, ...], [30, 30, 58, 58, 58, 58, 133, 59, 59, 59, 46, 46, 46], [22, 22, 22, 22, 84, 109, 80, 80, 80, 80, 16, 16, 16, 16, 17, 20, 20, 20, 19, ...], [48, 47, 54, 54, 57, 57, 30, 30, 30, 50, 50, 50, 56, 56, 52, 52, 49, 24, 24, ...], [54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 16, 16, 57, 57, 57, 57, 57, 57, ...], [7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, ...]]
        
        #标记真实值位置
        mask = [Q[1:] for Q in q]
        mask = [[loaded_dict[i] for i in Q] for Q in  mask]
        
        #构建答题结果
        result_data = [r[1:] for r in scores]#[[1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, ...], [1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...], [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...], [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, ...], [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 1, 1], [1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, ...], [0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, ...], [0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...], [0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1], [1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, ...], [0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1], [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 1, 0, 0, 0, 1, 1, 1], [0, 0, 1, 0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, ...], [0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, ...], [0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...]]
        x_result_data = [r[:-1] for r in scores]#[[0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, ...], [0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 1], [1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, ...], [0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, ...], [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, ...], [0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0], [0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 1, 0, 0, 0, 1, 1], [0, 0, 0, 1, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, ...], [0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, ...], [0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...]]
        
        p_id_dataArray = np.zeros((len(q_sequence), self.seqlen))#32 99, 问题长度 and 嵌入维度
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

        #前57为错误，后57为正确
        padded_qa = p_id_dataArray + x_result_dataArray * 57

        # code=[b['code_emb'] for b in batch]
        # padded_code = [i + [np.zeros(i[0].shape[0])] * (self.seqlen - len(i)) for i in code]
        # padded_code=code_new(padded_code)
        
        # concept = [b['concept'] for b in batch]
        # padded_concept = [i + [np.zeros(i[0].shape[0])] * (max_len - len(i)) for i in concept]

        return padded_qa, p_t_dataArray, mask_dataArray, result_dataArray# 32 99 原始，目标问题，掩码问题id，目标问题id


def main():
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    set_random_seed(configs.seed)
    process_result_path=configs.process_result_path
    suffix = ''

    if configs.first_ast_convertible:
        print("using first answer...")
        suffix = '_usefirst'
    print(configs.first_ast_convertible)
    theme = f"dkt{suffix}_fold{configs.fold_id}" 
    if configs.save_model:
        save_dir = os.path.join(configs.model_save_dir, theme)
        os.makedirs(save_dir)
    fold_id = configs.fold_id

    print(f"fold_id = {fold_id} saving in {save_dir}")
    
    with open(os.path.join(process_result_path,f'train_lstm_dataset_fold0{fold_id}{suffix}.pkl'), 'rb') as f:
        train_lstm_dataset = pickle.load(f)
    with open(os.path.join(process_result_path,f'valid_lstm_dataset_fold0{fold_id}{suffix}.pkl'), 'rb') as f:
        valid_lstm_dataset = pickle.load(f)
    with open(os.path.join(process_result_path,f'test_lstm_dataset_fold0{fold_id}{suffix}.pkl'), 'rb') as f:
        test_lstm_dataset = pickle.load(f)
    # print("test_lstm_dataset:",test_lstm_dataset)

    collate_fn = CollateForDKT(None)
    train_loader = torch.utils.data.DataLoader(
            train_lstm_dataset, collate_fn=collate_fn, shuffle=True, batch_size=configs.batch_size)    
    valid_loader = torch.utils.data.DataLoader(
            valid_lstm_dataset, collate_fn=collate_fn, shuffle=False, batch_size=configs.batch_size)    

    model = dkt()

    model.cuda()
    model_name = type(model).__name__

    optimizer3 = torch.optim.Adam(model.parameters(), lr=1e-3)
   
    if configs.label_type == 'binary':
        loss_fn = torch.nn.BCEWithLogitsLoss(reduction='none')
        
    best_valid_metrics =  {'loss': float('inf'), 'rmse': float('inf'), 'mae': float('inf'), 'acc': float('-inf'), 'auc': float('-inf')}
    best_test_metrics =  {'loss': float('inf'), 'rmse': float('inf'), 'mae': float('inf'), 'acc': float('-inf'), 'auc': float('-inf')}

    train_metrics_list = []
    valid_metrics_list = []
    
    for ep in range(configs.epochs):
        print(f'epoch: {ep} ')
        train_logs, valid_logs = [], []

        for idx, batch in enumerate(train_loader):
            train_log, model = dkt_step(batch, model,
                                                    configs.lstm_hid_dim, 
                                                    optimizer3, loss_fn, train=True,
                                                    init=configs.lstm_init,
                                                    use_scheduler=configs.use_scheduler, 
                                                    schedulers=None)
            train_logs.append(train_log)

        for idx, batch in enumerate(valid_loader):
            valid_log = dkt_step(batch, model,
                                        configs.lstm_hid_dim, 
                                        None, loss_fn, train=False, 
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
        test_log = dkt_step(batch, model,
                                configs.lstm_hid_dim,
                                None, loss_fn, train=False,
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
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lstm_lr", type=float, default=0.0001)
    parser.add_argument("--cls_lr", type=float, default=0.0001)
    parser.add_argument("--use_scheduler", type=bool, default=True)
    parser.add_argument("--use_scheduler_lstm", type=bool, default=True)
    parser.add_argument("--use_scheduler_classifier", type=bool, default=True)
    parser.add_argument("--scheduler_lstm_factor", type=float, default=0.5)
    parser.add_argument("--scheduler_classifier_factor", type=float, default=0.5)
    parser.add_argument("--n_workers", type=int, default=0)
    parser.add_argument("--process_result_path",type=str,default="./ten_fold/ten_fold_on_clf_dataset/data_process_result")

    args = parser.parse_args()
    
    mydict = vars(args)
    
    configs = Munch(mydict)
    main()


