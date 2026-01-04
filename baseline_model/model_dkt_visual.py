# -*- coding: utf-8 -*- #
# ------------------------------------------------------------------
# Author:           chf, yx
# Description:      use dkt model to train on chf dataset (config includes ten fold, first submission)
# changed: 1.重复操作的汇总一下 2.mask操作显示的明显一点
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
from utils import aggregate_metrics, set_random_seed
import torch.nn as nn

configs = None

class CollateForDKT(object):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.seqlen = 200

    def __call__(self, batch):
        with open("/data/YX/chf_2/OKT-main/ten_fold_on_clf_dataset/data/pro_id_dict.pickle", 'rb') as file:
            loaded_dict = pickle.load(file)
        
        q = [b['ProblemID_seq'] for b in batch]
        scores = [b['Score'] for b in batch]

        # 输入序列（去掉最后一个问题）
        q_sequence = [Q[:-1] for Q in q]
        q_sequence = [[loaded_dict[i] for i in Q] for Q in q_sequence]

        # 目标问题序列（去掉第一个问题）
        q_target_sequence = [Q[1:] for Q in q]
        q_target_sequence = [[loaded_dict[i] for i in Q] for Q in q_target_sequence]

        # 答题结果（与目标问题对齐）
        result_data = [r[1:] for r in scores]
        x_result_data = [r[:-1] for r in scores]  # 输入序列的答题结果

        # 初始化填充矩阵
        p_id_dataArray = np.zeros((len(q_sequence), self.seqlen))
        p_t_dataArray = np.zeros((len(q_target_sequence), self.seqlen))
        x_result_dataArray = np.zeros((len(x_result_data), self.seqlen))
        result_dataArray = np.zeros((len(result_data), self.seqlen))
        
        # 直接生成布尔型掩码
        mask_dataArray = np.zeros((len(q_sequence), self.seqlen), dtype=bool)  # 初始化为False

        for i, (q_seq, t_seq, x_res, res) in enumerate(zip(q_sequence, q_target_sequence, x_result_data, result_data)):
            p_id_dataArray[i, :len(q_seq)] = q_seq
            p_t_dataArray[i, :len(t_seq)] = t_seq
            x_result_dataArray[i, :len(x_res)] = x_res
            result_dataArray[i, :len(res)] = res
            mask_dataArray[i, :len(q_seq)] = True  # 真实数据位置设为True

        # 组合问题和答题结果
        padded_qa = p_id_dataArray + x_result_dataArray * 57

        return padded_qa, p_t_dataArray, mask_dataArray, result_dataArray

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

    def forward(self, x_data, q_t_data, target, mask):
        batch_size = x_data.shape[0]
        seqlen = x_data.shape[1]

        init_h = torch.randn(self.hidden_layers, batch_size, self.hidden_dim).cuda()
        init_c = torch.randn(self.hidden_layers, batch_size, self.hidden_dim).cuda()
        
        x_embed_data = self.x_embed(x_data)
        lstm_out, _ = self.rnn(x_embed_data, (init_h, init_c))
        
        lstm_out = lstm_out.contiguous()
        prediction = self.predict_linear(self.dropout(lstm_out.view(batch_size * seqlen, -1)))
        
        prediction_slice = torch.chunk(prediction, batch_size * seqlen, 0)
        mask = mask.gt(0)  # 确保掩码是布尔型
        
        prediction_1d = torch.cat([prediction_slice[i][:, q_t_data[i]] for i in range(batch_size * seqlen)], 0)
        filtered_pred = torch.masked_select(prediction_1d, mask).squeeze(-1)
        filtered_target = torch.masked_select(target, mask).squeeze(-1)
        
        return filtered_pred, filtered_target

def dkt():
    model = MODEL_DKT(n_question=58,
                    hidden_dim=32,
                    x_embed_dim=116,
                    hidden_layers=2,
                    dropout_rate=0.6)
    return model

def dkt_step(batch, model, hidden_dim, optimizers, loss_fn, train=True, init='rand', use_scheduler=True, schedulers=None, configs=None):
    if train:
        model.train()
        optimizers.zero_grad()
    else:
        model.eval()

    pa_id, p_t, mask, result = batch[0], batch[1], batch[2], batch[3]

    input_pa_id = torch.tensor(pa_id).long().cuda()
    input_result = torch.tensor(result).float().cuda().view(-1, 1)
    input_p_t = torch.tensor(p_t).long().cuda().view(-1, 1)
    input_mask = torch.tensor(mask).bool().cuda().view(-1, 1)  # 明确转换为布尔型
    
    #前向传播
    if train:
        filtered_logit, filtered_target = model(input_pa_id, input_p_t, input_result, input_mask)
    else:
        with torch.no_grad():
            filtered_logit, filtered_target = model(input_pa_id, input_p_t, input_result, input_mask)

    #方向传播
    loss = loss_fn(filtered_logit, filtered_target.float()).sum()
    if train:
        (loss / len(pa_id)).backward()
        optimizers.step()

    predictions = (torch.sigmoid(filtered_logit) > 0.5) * 1.
    acc = predictions.detach().cpu() == filtered_target.detach().cpu()
    log = {
        'loss': loss.item() / len(filtered_target),
        'pred': predictions.detach().cpu(), 
        'acc': acc,
        'auc': {
            'logits': filtered_logit.detach().cpu(),
            'scores': filtered_target.detach().cpu()
        },
        'rmse': {
            'logits': torch.sigmoid(filtered_logit).detach().cpu(),
            'scores': filtered_target.detach().cpu()
        },
        'mae': {
            'logits': torch.sigmoid(filtered_logit).detach().cpu(),
            'scores': filtered_target.detach().cpu()
        }
    }

    return (log, model) if train else log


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
        os.makedirs(save_dir, exist_ok=configs.fugai)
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


