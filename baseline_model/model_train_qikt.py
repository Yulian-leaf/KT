# -*- coding: utf-8 -*- #
# ------------------------------------------------------------------
# Author:           chf, yx
# Description:      use dkt model to train on chf dataset (config includes ten fold, first submission)
#                   changed：MODELQIT AttentionMoudule qikt——step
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
import torch.nn.functional as F
#================================
from utils import aggregate_metrics, set_random_seed
import torch.nn as nn
configs = None
# 问题-概念的二部图 pebg处理之后的问题信息的向量 

NUM_KNOWLEDGE_POINTS= 18

class EmbeddingProcessor(nn.Module):
    def __init__(self, num_knowledge_points=18, embedding_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(num_knowledge_points + 1, embedding_dim, padding_idx=0).cuda()

    def process_batch(self, batch_data):
        indices = batch_data.nonzero(as_tuple=True)
        embeddings = self.embedding(indices[2])

        batch_output = torch.zeros(
            batch_data.size(0), batch_data.size(1), embeddings.size(-1), device=embeddings.device
        ).view(-1, embeddings.size(-1))

        linear_indices = indices[0] * batch_data.size(1) + indices[1]
        batch_output.index_add_(0, linear_indices, embeddings)

        count = batch_data.sum(-1, keepdim=True).clamp(min=1).float()
        batch_output = batch_output.view(batch_data.size(0), batch_data.size(1), -1) / count

        return batch_output

class AttentionModule(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, hidden_dim)
        self.context_vector = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, lstm_output):
        energy = torch.tanh(self.attn(lstm_output))
        attention = F.softmax(self.context_vector(energy), dim=1)
        weighted_output = (lstm_output * attention).sum(dim=1)
        return weighted_output, attention

#增加了Attention模块 Gate门控机制 线性映射层统一维度 维度修正
class MODEL_QIKT(nn.Module):

    def __init__(self, n_question, x_embed_dim, hidden_dim, hidden_layers, dropout_rate=0.1, gpu=0):
        super(MODEL_QIKT, self).__init__()
        self.n_question = n_question
        self.x_embed_dim = x_embed_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate
        self.gpu = gpu
        self.hidden_layers = hidden_layers

        self.q_embed = nn.Embedding(self.n_question, self.x_embed_dim, padding_idx=0)
        self.c_embed = EmbeddingProcessor()

        self.que_lstm_layer = nn.LSTM(self.x_embed_dim * 4, self.hidden_dim, batch_first=True)
        self.concept_lstm_layer = nn.LSTM(self.x_embed_dim * 2, self.hidden_dim, batch_first=True)

        # Attention modules
        self.question_attention = AttentionModule(self.hidden_dim)
        self.concept_attention = AttentionModule(self.hidden_dim)

        # Gates
        self.out_question = MLP(2, self.hidden_dim, 1, 0.1)
        self.out_concept = MLP(2, self.hidden_dim, 1, 0.1)
        self.out_next = MLP(2, self.hidden_dim + self.x_embed_dim * 2, 1, 0.1)

        self.qc_t_linear = nn.Linear(self.x_embed_dim * 2, self.hidden_dim)

        self.predict_linear = nn.Linear(self.hidden_dim, 1, bias=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_uniform_(self.q_embed.weight)
        nn.init.xavier_uniform_(self.predict_linear.weight)
        nn.init.zeros_(self.predict_linear.bias)

    def forward(self, p, p_t, mask, s, s_t, concept, concept_t):
        batch_size, seqlen = p.shape[0], p.shape[1]
        init_h = torch.zeros(self.hidden_layers, batch_size, self.hidden_dim).cuda()
        init_c = torch.zeros(self.hidden_layers, batch_size, self.hidden_dim).cuda()

        q_data = self.q_embed(p)
        q_t_data = self.q_embed(p_t)
        concept_data = self.c_embed.process_batch(concept)
        concept_t_data = self.c_embed.process_batch(concept_t)

        que_con = torch.cat([q_data, concept_data], dim=-1)
        s = s.unsqueeze(-1)
        que_x = torch.cat([que_con * (s >= 0.5).float(), que_con * (s < 0.5).float()], dim=-1)
        con_x = torch.cat([concept_data * (s >= 0.5).float(), concept_data * (s < 0.5).float()], dim=-1)
        qc_t = torch.cat([q_t_data, concept_t_data], dim=-1)

        que_h, _ = self.que_lstm_layer(que_x, (init_h, init_c))
        concept_h, _ = self.concept_lstm_layer(con_x, (init_h, init_c))

        aerfa = torch.sigmoid(self.out_question(que_h))
        beita = torch.sigmoid(self.out_concept(concept_h))
        next_input = torch.cat([concept_h, qc_t], dim=-1)
        gama = torch.sigmoid(self.out_next(next_input))

        qc_t_mapped = self.qc_t_linear(qc_t)

        r = aerfa * que_h + beita * concept_h + gama * qc_t_mapped
        final_logits = self.predict_linear(r).squeeze(-1)

        mask = mask.gt(0)
        target = s_t.float()

        filtered_logits = final_logits[mask]
        filtered_target = target[mask]

        return filtered_logits, filtered_target




class MLP(nn.Module):

    def __init__(self, n_layer, hidden_dim, output_dim, dpo):
        super().__init__()

        self.lins = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim)
            for _ in range(n_layer)
        ])
        self.dropout = nn.Dropout(p = dpo)
        self.out = nn.Linear(hidden_dim, output_dim)
        self.act = torch.nn.Sigmoid()

    def forward(self, x):
        for lin in self.lins:
            x = F.relu(lin(x))
        return self.out(self.dropout(x))


# 改进了loss
def qikt_step(batch, model, hidden_dim,
              optimizer, loss_fn, train=True,
              init='rand', use_scheduler=True, scheduler=None):

    p, p_t, mask, s, s_t, concept, concept_t = [torch.tensor(x).cuda() for x in batch]

    if train:
        model.train()
        optimizer.zero_grad()
        logits, target = model(p.long(), p_t.long(), mask.long(), s.long(), s_t.float(), concept.long(), concept_t.long())
        #loss改为取mean的形式
        loss = loss_fn(logits, target.float()).mean()
        loss.backward()
        optimizer.step()
        if use_scheduler and scheduler:
            scheduler.step()
    else:
        model.eval()
        with torch.no_grad():
            logits, target = model(p.long(), p_t.long(), mask.long(), s.long(), s_t.float(), concept.long(), concept_t.long())
            loss = loss_fn(logits, target.float()).mean()

    predictions = (torch.sigmoid(logits) > 0.5).float()
    accuracy = (predictions == target).float().mean().item()

    log = {
        'loss': loss.item(),
        'acc': accuracy,
        'pred': predictions.detach().cpu(),
        'logits': logits.detach().cpu(),
        'target': target.detach().cpu()
    }

    if train:
        return log, model
    else:
        return log




class CollateForQIKT(object):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.seqlen = 199

    def __call__(self, batch):

        with open("/data/zeng03/chf/OKT-main/data/pro_id_dict.pickle", 'rb') as file:
            loaded_dict = pickle.load(file)
        q = [b['ProblemID_seq'] for b in batch]
        q_sequence = [Q[:-1] for Q in q]
        q_sequence = [[loaded_dict[i] for i in Q] for Q in q_sequence]

        q_target_sequence = [Q[1:] for Q in q]
        mask = [Q[1:] for Q in q]
        q_target_sequence = [[loaded_dict[i] for i in Q] for Q in q_target_sequence]
        scores = [b['Score'] for b in batch]
        result_data = [r[1:] for r in scores]
        x_result_data = [r[:-1] for r in scores]
        p_id_dataArray = np.zeros((len(q_sequence), self.seqlen))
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

        # padded_qa = p_id_dataArray + x_result_dataArray * 49

        concept = [b['concept'] for b in batch]
        concept_data = [r[1:] for r in concept]
        x_concept_data = [r[:-1] for r in concept]
        x_concept_dataArray = np.ones((len(x_concept_data), self.seqlen, 18))
        for i in range(len(x_concept_data)):
            for j in range(len(x_concept_data[i])):
                x_concept_dataArray[i, j] = x_concept_data[i][j]

        concept_dataArray = np.ones((len(concept_data), self.seqlen, 18))
        for i in range(len(concept_data)):
            for j in range(len(concept_data[i])):
                concept_dataArray[i, j] = concept_data[i][j]

        return p_id_dataArray, p_t_dataArray, mask_dataArray, x_result_dataArray, result_dataArray, x_concept_dataArray, concept_dataArray

def main():
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    set_random_seed(configs.seed)
    process_result_path=configs.process_result_path
    suffix = '_use_concept'
    if configs.first_ast_convertible:
        print("using first answer...")
        suffix = '_usefirst'
    theme = f"qikt{suffix}_fold{configs.fold_id}" 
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

    collate_fn = CollateForQIKT(None)
    train_loader = torch.utils.data.DataLoader(
            train_lstm_dataset, collate_fn=collate_fn, shuffle=True, batch_size=configs.batch_size)    
    valid_loader = torch.utils.data.DataLoader(
            valid_lstm_dataset, collate_fn=collate_fn, shuffle=False, batch_size=configs.batch_size)    

    model = MODEL_QIKT(n_question=50,
                  hidden_dim=50,
                  x_embed_dim=128,
                  hidden_layers=1,
                  dropout_rate=0.1)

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
            train_log, model = qikt_step(batch, model,
                                                    configs.lstm_hid_dim, 
                                                    optimizer3, loss_fn, train=True,
                                                    init=configs.lstm_init,
                                                    use_scheduler=configs.use_scheduler, 
                                                    scheduler=None)
            train_logs.append(train_log)

        for idx, batch in enumerate(valid_loader):
            valid_log = qikt_step(batch, model,
                                        configs.lstm_hid_dim, 
                                        None, loss_fn, train=False, 
                                        init=configs.lstm_init, 
                                        use_scheduler=None, scheduler=None)
            valid_logs.append(valid_log)
      

        train_logs=aggregate_metrics(train_logs)
        valid_logs=aggregate_metrics(valid_logs)
        train_metrics_list.append(train_logs)
        valid_metrics_list.append(valid_logs)
        print('train: ', train_logs)
        print('valid: ', valid_logs)

       # 只对loss和acc进行比较和保存模型
        for key in ['loss', 'acc']:
            if key == 'loss':
                if valid_logs[key] < best_valid_metrics[key]:
                    best_valid_metrics[key] = valid_logs[key]
                    if configs.save_model:
                        torch.save(model, os.path.join(save_dir, f'{model_name}'))
            else:  # acc
                if valid_logs[key] > best_valid_metrics[key]:
                    best_valid_metrics[key] = valid_logs[key]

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
        test_log = qikt_step(batch, model,
                                configs.lstm_hid_dim,
                                None, loss_fn, train=False,
                                init=configs.lstm_init,
                                use_scheduler=None, scheduler=None)
        test_logs.append(test_log)
    test_logs = aggregate_metrics(test_logs)

    print('test : ', test_logs)
    save_test_logs(test_logs,os.path.join(save_dir, f"test_logs_{test_logs['auc']:.5f}.json"))
   
def save_test_logs(test_logs, filename):
    converted_logs = {
        k: v.tolist() if isinstance(v, np.ndarray) else float(v) if isinstance(v, (np.floating, np.float32, np.float64)) else v
        for k, v in test_logs.items()
    }
    with open(filename, 'w') as f:
        json.dump(converted_logs, f, indent=4)




if __name__ == "__main__":
    for i in range(50):
        parser = argparse.ArgumentParser()
        # exp_opts
        parser.add_argument("--seed", type=int, default=1)
        parser.add_argument("--exp_name", type=str, default='student_model')
        parser.add_argument("--save_model", type=bool, default=True)
        parser.add_argument("--testing", type=bool, default=False)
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


