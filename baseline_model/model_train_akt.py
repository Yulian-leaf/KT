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
from torch.nn.init import xavier_uniform_
from torch.nn.init import constant_

import torch.nn.functional as F
import math
configs = None


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def akt_step(batch, model, hidden_dim,
                    optimizers, loss_fn, train=True,
                    init='rand', use_scheduler=True, schedulers=None, configs=None):

    if train:
        model.train()
        optimizers.zero_grad()
    else:
        model.eval()

    scores, q_data, concept, mask = batch[0], batch[1], batch[2], batch[3]

    qa_data = np.array(q_data) + np.array(scores) * 49
    q_data = np.array(q_data)
    pid_data = np.array(concept)
    
    q_data = q_data.T
    qa_data = qa_data.T
    pid_data = pid_data.T

    input_q = np.transpose(q_data[:, :])
    input_qa = np.transpose(qa_data[:, :])
    target = np.transpose(qa_data[:, :])
    input_pid = np.transpose(pid_data[:, :])
    # print("input_pid.shape=",input_pid.shape)
    # print("input_pid[0].shape=",input_pid[0].shape)
    # print("input_pid[1].shape=",input_pid[1].shape)
    # print("input_pid=",input_pid)
    # print("input_pid[0]=",input_pid[0])
    # print("input_pid[1]=",input_pid[1])
    
    target = (target - 1) / 49
    target_1 = np.floor(target)

    input_q = torch.from_numpy(input_q).long().cuda()
    input_qa = torch.from_numpy(input_qa).long().cuda()
    target = torch.from_numpy(target_1).float().cuda()

    # # 处理 input_pid
    # new_input_pid = []
    # max_length = 0

    # # 展开元素并找出最长行的长度
    # for row in input_pid:
    #     new_row = []
    #     for item in row:
    #         if isinstance(item, np.ndarray):
    #             new_row.extend(item)
    #         else:
    #             new_row.append(item)
    #     new_input_pid.append(new_row)
    #     if len(new_row) > max_length:
    #         max_length = len(new_row)

    # # 填充每一行到最长长度
    # padded_input_pid = []
    # for row in new_input_pid:
    #     padded_row = row + [0] * (max_length - len(row))
    #     padded_input_pid.append(padded_row)

    # input_pid = np.array(padded_input_pid, dtype=np.float32)
    
    input_pid = torch.from_numpy(input_pid).float().cuda()
    input_mask = torch.tensor(mask).long().cuda()
    result = torch.tensor(scores).float().cuda()


    if train:
        c_reg_loss, filtered_logit, filtered_target = model(input_q, input_qa, result, input_mask, input_pid)
    else:
        with torch.no_grad():
            c_reg_loss, filtered_logit, filtered_target = model(input_q, input_qa, result, input_mask, input_pid)

    out = loss_fn(filtered_logit, filtered_target.float()).sum()
    loss = out + c_reg_loss

    if train:
        (loss / len(scores)).backward()
        # loss.backward()
        optimizers.step()

    predictions = (torch.sigmoid(filtered_logit) > 0.5) * 1.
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

class CollateForAKT(object):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        with open("/data/YX/chf_2/OKT-main/ten_fold_on_clf_dataset/data/pro_id_dict.pickle", 'rb') as file:
            loaded_dict = pickle.load(file)

        ## input padding for scores
        scores = [b['Score'] for b in batch]
        max_len = max(len(i) for i in scores)
        padded_scores = [i + [0]*(max_len-len(i)) for i in scores]

        problem_id = [b['ProblemID_seq'] for b in batch]
        maskid = [Q for Q in problem_id]
        mask = [[loaded_dict[i]+1 for i in Q] for Q in maskid]
        q_sequence = [[loaded_dict[i] for i in Q] for Q in problem_id]
        max_len = max(len(i) for i in q_sequence)
        padded_problem_id = [i + [0] * (max_len - len(i)) for i in q_sequence]
        padded_mask = [i + [0] * (max_len - len(i)) for i in mask]

        concept = [b['concept'] for b in batch]
        concept_embed_dim = 18
        padded_concept = [i + [np.zeros(concept_embed_dim)] * (max_len - len(i)) for i in concept]
        # padded_concept = [  list(map(list, i)) + [ [0]*29 ] * (max_len - len(i)) for i in concept]

        # print("len(padded_concept):",len(padded_concept))
        # for id,i in enumerate(padded_concept):
        #     print(f"len({id}):{len(i)}")
        # # print("padded_concept=",padded_concept)
        # print("len(padded_concept[0]):",len(padded_concept[0]))
        # print("padded_concept[0]:", padded_concept[0])
        # print("padded_concept[0][0]:", padded_concept[0][0])
        # exit(0)
        # print("padded_concept[0]:", padded_concept[0])
        
        return padded_scores, padded_problem_id, padded_concept, padded_mask

def attention(q, k, v, d_k, mask, dropout, zero_pad, gamma=None):
    """
    This is called by Multi-head atention object to find the values.
    """
    scores = torch.matmul(q, k.transpose(-2, -1)) / \
        math.sqrt(d_k)  # BS, 8, seqlen, seqlen
    bs, head, seqlen = scores.size(0), scores.size(1), scores.size(2)

    x1 = torch.arange(seqlen).expand(seqlen, -1).to(device)
    x2 = x1.transpose(0, 1).contiguous()

    with torch.no_grad():
        scores_ = scores.masked_fill(mask == 0, -1e32)
        scores_ = F.softmax(scores, dim=-1)  # BS,8,seqlen,seqlen
        scores_ = scores_ * mask.float().to(device)
        distcum_scores = torch.cumsum(scores_, dim=-1)  # bs, 8, sl, sl
        disttotal_scores = torch.sum(
            scores_, dim=-1, keepdim=True)  # bs, 8, sl, 1
        position_effect = torch.abs(
            x1-x2)[None, None, :, :].type(torch.FloatTensor).to(device)  # 1, 1, seqlen, seqlen
        # bs, 8, sl, sl positive distance
        dist_scores = torch.clamp(
            (disttotal_scores-distcum_scores)*position_effect, min=0.)
        dist_scores = dist_scores.sqrt().detach()
    m = nn.Softplus()
    gamma = -1. * m(gamma).unsqueeze(0)  # 1,8,1,1
    # Now after do exp(gamma*distance) and then clamp to 1e-5 to 1e5
    total_effect = torch.clamp(torch.clamp(
        (dist_scores*gamma).exp(), min=1e-5), max=1e5)
    scores = scores * total_effect

    scores.masked_fill_(mask == 0, -1e32)
    scores = F.softmax(scores, dim=-1)  # BS,8,seqlen,seqlen
    if zero_pad:
        pad_zero = torch.zeros(bs, head, 1, seqlen).to(device)
        scores = torch.cat([pad_zero, scores[:, :, 1:, :]], dim=2)
    scores = dropout(scores)
    output = torch.matmul(scores, v)
    return output



class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, d_feature, n_heads, dropout, kq_same, bias=True):
        super().__init__()
        """
        It has projection layer for getting keys, queries and values. Followed by attention and a connected layer.
        """
        self.d_model = d_model
        self.d_k = d_feature
        self.h = n_heads
        self.kq_same = kq_same

        self.v_linear = nn.Linear(d_model, d_model, bias=bias)
        self.k_linear = nn.Linear(d_model, d_model, bias=bias)
        if kq_same is False:
            self.q_linear = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.proj_bias = bias
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.gammas = nn.Parameter(torch.zeros(n_heads, 1, 1))
        torch.nn.init.xavier_uniform_(self.gammas)

        self._reset_parameters()

    def _reset_parameters(self):
        xavier_uniform_(self.k_linear.weight)
        xavier_uniform_(self.v_linear.weight)
        if self.kq_same is False:
            xavier_uniform_(self.q_linear.weight)

        if self.proj_bias:
            constant_(self.k_linear.bias, 0.)
            constant_(self.v_linear.bias, 0.)
            if self.kq_same is False:
                constant_(self.q_linear.bias, 0.)
            constant_(self.out_proj.bias, 0.)

    def forward(self, q, k, v, mask, zero_pad):

        bs = q.size(0)

        # perform linear operation and split into h heads

        k = self.k_linear(k).view(bs, -1, self.h, self.d_k)
        if self.kq_same is False:
            q = self.q_linear(q).view(bs, -1, self.h, self.d_k)
        else:
            q = self.k_linear(q).view(bs, -1, self.h, self.d_k)
        v = self.v_linear(v).view(bs, -1, self.h, self.d_k)

        # transpose to get dimensions bs * h * sl * d_model

        k = k.transpose(1, 2)
        q = q.transpose(1, 2)
        v = v.transpose(1, 2)
        # calculate attention using function we will define next
        gammas = self.gammas
        scores = attention(q, k, v, self.d_k,
                           mask, self.dropout, zero_pad, gammas)

        # concatenate heads and put through final linear layer
        concat = scores.transpose(1, 2).contiguous()\
            .view(bs, -1, self.d_model)

        output = self.out_proj(concat)

        return output



class TransformerLayer(nn.Module):
    def __init__(self, d_model, d_feature,
                 d_ff, n_heads, dropout,  kq_same):
        super().__init__()
        """
            This is a Basic Block of Transformer paper. It containts one Multi-head attention object. Followed by layer norm and postion wise feedforward net and dropout layer.
        """
        kq_same = kq_same == 1
        # Multi-Head Attention Block
        self.masked_attn_head = MultiHeadAttention(
            d_model, d_feature, n_heads, dropout, kq_same=kq_same)

        # Two layer norm layer and two droput layer
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, mask, query, key, values, apply_pos=True):
        """
        Input:
            block : object of type BasicBlock(nn.Module). It contains masked_attn_head objects which is of type MultiHeadAttention(nn.Module).
            mask : 0 means, it can peek only past values. 1 means, block can peek only current and pas values
            query : Query. In transformer paper it is the input for both encoder and decoder
            key : Keys. In transformer paper it is the input for both encoder and decoder
            Values. In transformer paper it is the input for encoder and  encoded output for decoder (in masked attention part)

        Output:
            query: Input gets changed over the layer and returned.

        """

        seqlen, batch_size = query.size(1), query.size(0)
        nopeek_mask = np.triu(
            np.ones((1, 1, seqlen, seqlen)), k=mask).astype('uint8')
        src_mask = (torch.from_numpy(nopeek_mask) == 0).to(device)
        if mask == 0:  # If 0, zero-padding is needed.
            # Calls block.masked_attn_head.forward() method
            query2 = self.masked_attn_head(
                query, key, values, mask=src_mask, zero_pad=True)
        else:
            # Calls block.masked_attn_head.forward() method
            query2 = self.masked_attn_head(
                query, key, values, mask=src_mask, zero_pad=False)

        query = query + self.dropout1((query2))
        query = self.layer_norm1(query)
        if apply_pos:
            query2 = self.linear2(self.dropout(
                self.activation(self.linear1(query))))
            query = query + self.dropout2((query2))
            query = self.layer_norm2(query)
        return query


class Architecture(nn.Module):
    def __init__(self, n_question,  n_blocks, d_model, d_feature,
                 d_ff, n_heads, dropout, kq_same, model_type):
        super().__init__()
        """
            n_block : number of stacked blocks in the attention
            d_model : dimension of attention input/output
            d_feature : dimension of input in each of the multi-head attention part.
            n_head : number of heads. n_heads*d_feature = d_model
        """
        self.d_model = d_model
        self.model_type = model_type

        if model_type in {'akt'}:
            self.blocks_1 = nn.ModuleList([
                TransformerLayer(d_model=d_model, d_feature=d_model // n_heads,
                                 d_ff=d_ff, dropout=dropout, n_heads=n_heads, kq_same=kq_same)
                for _ in range(n_blocks)
            ])
            self.blocks_2 = nn.ModuleList([
                TransformerLayer(d_model=d_model, d_feature=d_model // n_heads,
                                 d_ff=d_ff, dropout=dropout, n_heads=n_heads, kq_same=kq_same)
                for _ in range(n_blocks*2)
            ])

    def forward(self, q_embed_data, qa_embed_data):
        # target shape  bs, seqlen
        seqlen, batch_size = q_embed_data.size(1), q_embed_data.size(0)

        qa_pos_embed = qa_embed_data
        q_pos_embed = q_embed_data

        y = qa_pos_embed
        seqlen, batch_size = y.size(1), y.size(0)
        x = q_pos_embed

        # encoder
        for block in self.blocks_1:  # encode qas
            y = block(mask=1, query=y, key=y, values=y)
        flag_first = True
        for block in self.blocks_2:
            if flag_first:  # peek current question
                x = block(mask=1, query=x, key=x,
                          values=x, apply_pos=False)
                flag_first = False
            else:  # dont peek current response
                x = block(mask=0, query=x, key=x, values=y, apply_pos=True)
                flag_first = True
        return x



class AKT(nn.Module):
    def __init__(self, n_question, n_pid, d_model, n_blocks,
                 kq_same, dropout, model_type, final_fc_dim=512, n_heads=8, d_ff=2048,  l2=1e-5, separate_qa=False):
        super().__init__()
        """
        Input:
            d_model: dimension of attention block
            final_fc_dim: dimension of final fully connected net before prediction
            n_heads: number of heads in multi-headed attention
            d_ff : dimension for fully conntected net inside the basic block
        """
        self.n_question = n_question
        self.dropout = dropout
        self.kq_same = kq_same
        self.n_pid = n_pid
        self.l2 = l2
        self.model_type = model_type
        self.separate_qa = separate_qa
        embed_l = d_model
        if self.n_pid > 0:
            concept_embed_dim = 18
            self.difficult_param = nn.Linear(18, 1)
            # self.difficult_param = nn.Embedding(self.n_pid+1, 1)
            self.q_embed_diff = nn.Embedding(self.n_question, embed_l)
            self.qa_embed_diff = nn.Embedding(2 * self.n_question - 1, embed_l)
        # n_question+1 ,d_model
        self.q_embed = nn.Embedding(self.n_question, embed_l)
        if self.separate_qa:
            self.qa_embed = nn.Embedding(2*self.n_question-1, embed_l)
        else:
            self.qa_embed = nn.Embedding(2, embed_l)
        # Architecture Object. It contains stack of attention block
        self.model = Architecture(n_question=n_question, n_blocks=n_blocks, n_heads=n_heads, dropout=dropout,
                                    d_model=d_model, d_feature=d_model / n_heads, d_ff=d_ff,  kq_same=self.kq_same, model_type=self.model_type)

        self.out = nn.Sequential(
            nn.Linear(d_model + embed_l,
                      final_fc_dim), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(final_fc_dim, 256), nn.ReLU(
            ), nn.Dropout(self.dropout),
            nn.Linear(256, 1)
        )
        self.reset()

    def reset(self):
        for p in self.parameters():
            if p.size(0) == self.n_pid+1 and self.n_pid > 0:
                torch.nn.init.constant_(p, 0.)

    def forward(self, q_data, qa_data, target, mask, pid_data=None):
        # Batch First
        q_embed_data = self.q_embed(q_data)  # BS, seqlen,  d_model# c_ct
        if self.separate_qa:
            # BS, seqlen, d_model #f_(ct,rt)
            qa_embed_data = self.qa_embed(qa_data)
        else:
            qa_data = (qa_data-q_data)//49  # rt
            # BS, seqlen, d_model # c_ct+ g_rt =e_(ct,rt)
            qa_embed_data = self.qa_embed(qa_data)+q_embed_data

        if self.n_pid > 0:
            q_embed_diff_data = self.q_embed_diff(q_data)  # d_ct
            pid_embed_data = self.difficult_param(pid_data)  # uq
            q_embed_data = q_embed_data + pid_embed_data * \
                q_embed_diff_data  # uq *d_ct + c_ct 32 100 256
            qa_embed_diff_data = self.qa_embed_diff(
                qa_data)  # f_(ct,rt) or #h_rt
            if self.separate_qa:
                qa_embed_data = qa_embed_data + pid_embed_data * \
                    qa_embed_diff_data  # uq* f_(ct,rt) + e_(ct,rt)
            else:
                qa_embed_data = qa_embed_data + pid_embed_data * \
                    (qa_embed_diff_data+q_embed_diff_data)  # + uq *(h_rt+d_ct) 32 100 256
            c_reg_loss = (pid_embed_data ** 2.).sum() * self.l2
        else:
            c_reg_loss = 0.

        # BS.seqlen,d_model
        # Pass to the decoder
        # output shape BS,seqlen,d_model or d_model//2
        d_output = self.model(q_embed_data, qa_embed_data)  # 211x512  #隐藏状态

        concat_q = torch.cat([d_output, q_embed_data], dim=-1) #将隐藏状态和当前t时刻的xt拼接
        output = self.out(concat_q)
        labels = target.reshape(-1)
        m = nn.Sigmoid()
        preds = (output.reshape(-1))  # logit
        mask = mask.reshape(-1)
        mask = mask > 0
        masked_labels = labels[mask].float()
        masked_preds = preds[mask]
        # loss = nn.BCEWithLogitsLoss(reduction='none')
        # output = loss(masked_preds, masked_labels)
        return c_reg_loss, masked_preds, masked_labels


def akt():
    model = AKT(n_question=50,
                n_pid=50,
                n_blocks=1,
                d_model=256,
                dropout=0.05,
                kq_same=1,
                model_type='akt',
                l2=1e-5)
    return model

def main():
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    set_random_seed(configs.seed)
    process_result_path=configs.process_result_path
    suffix = '_use_concept'
    if configs.first_ast_convertible:
        print("using first answer...")
        suffix = '_usefirst'
    theme = f"akt{suffix}_fold{configs.fold_id}" 
    if configs.save_model:
        save_dir = os.path.join(configs.model_save_dir, theme)
        os.makedirs(save_dir, exist_ok=configs.fugai)
    fold_id = configs.fold_id

    print(f"fold_id = {fold_id} saving in {save_dir}")
    
    with open(os.path.join(process_result_path,f'train_lstm_dataset_fold0{fold_id}{suffix}.pkl'), 'rb') as f:
        train_lstm_dataset = pickle.load(f)
    with open(os.path.join(process_result_path,f'valid_lstm_dataset_fold0{fold_id}{suffix}.pkl'), 'rb') as f:
        valid_lstm_dataset = pickle.load(f)
    with open(os.path.join(process_result_path,f'test_lstm_dataset_fold0{fold_id}{suffix}.pkl'), 'rb') as f:
        test_lstm_dataset = pickle.load(f)

    collate_fn = CollateForAKT(None)
    train_loader = torch.utils.data.DataLoader(
            train_lstm_dataset, collate_fn=collate_fn, shuffle=True, batch_size=configs.batch_size)    
    valid_loader = torch.utils.data.DataLoader(
            valid_lstm_dataset, collate_fn=collate_fn, shuffle=False, batch_size=configs.batch_size)    

    model = akt()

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
            train_log, model = akt_step(batch, model,
                                                    configs.lstm_hid_dim, 
                                                    optimizer3, loss_fn, train=True,
                                                    init=configs.lstm_init,
                                                    use_scheduler=configs.use_scheduler, 
                                                    schedulers=None)
            train_logs.append(train_log)

        for idx, batch in enumerate(valid_loader):
            valid_log = akt_step(batch, model,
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
        test_log = akt_step(batch, model,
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
    for i in range(10):
        parser = argparse.ArgumentParser()
        # exp_opts
        parser.add_argument("--seed", type=int, default=1)
        parser.add_argument("--exp_name", type=str, default='student_model')
        parser.add_argument("--save_model", type=bool, default=True)
        parser.add_argument("--testing", type=bool, default=False)
        parser.add_argument("--fugai", type=bool, default=True)
        parser.add_argument("--model_save_dir", type=str, default="checkpoints")
        parser.add_argument("--fold_id", type=int, default=i)

        # data_opts
        parser.add_argument("--data_path", type=str, default="/data/zeng03/chf/OKT-main/data")
        parser.add_argument("--data_for", type=str, default="lstm")
        parser.add_argument("--test_size", type=float, default=0.2)
        parser.add_argument("--use_kc", type=bool, default=False)
        parser.add_argument("--max_len", type=int, default=200)
        parser.add_argument("--label_type", type=str, default='binary')
        parser.add_argument("--first_ast_convertible", type=bool, default=False)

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
        parser.add_argument("--process_result_path",type=str,default="/data/YX/ten_fold/ten_fold_on_clf_dataset/data_process_result")

        args = parser.parse_args()

        mydict = vars(args)
        
        configs = Munch(mydict)
        main()


