# -*- coding: utf-8 -*- #
# ------------------------------------------------------------------
# Author:           chf, yx
# Description:      use dkvmn model to train on chf dataset (config includes ten fold, first submission)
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
from tqdm import tqdm
#================================
from utils import aggregate_metrics, set_random_seed
import torch.nn as nn
from memory import DKVMN
configs = None
# 问题-概念的二部图 pebg处理之后的问题信息的向量 
e = np.load("/data/zeng03/chf/OKT-main/data/embedding_300.npz")
emb = e.f.pro_final_repre
pnn = torch.load("/data/zeng03/chf/OKT-main/checkpoints/20240416_121555_finetune_0.392/pnn").eval()
def make_pytorch_dataset(dataset_full, students):
    '''
    convert the pandas dataframe into dataset format that pytorch dataloader takes
    the resulting format is a list of dictionaries
    '''
    lstm_dataset = []
    for student in students:
        dataset2 = pd.read_pickle(f'/data/YX/chf_2/OKT-main/ten_fold_on_clf_dataset/data/use_codebert_pnn_removeproduct/{student}.pkl')
        # dataset2 = pd.read_pickle(f'/data/zeng03/chf/OKT-main/self_test/split_for_all/{student}.pkl')
        p_text = pd.read_pickle(f"/data/YX/chf_2/OKT-main/ten_fold_on_clf_dataset/data/use_gpt2/{student}.pkl")
        #p_text = pd.read_pickle(f"/data/zeng03/chf/OKT-main/self_test/split_for_all/use_codebert_text/{student}.pkl")
        subset = dataset_full[dataset_full.SubjectID==student]
        asts = subset['code-embedding'].tolist()
        # astt = [len(a) for a in asts]
        astss = [a[:min(len(a), 30)] for a in asts]
        lstm_dataset.append({
            'SubjectID': student,
            'ProblemID_seq': subset.ProblemID.tolist(),
            'prompt': subset.prompt.tolist(),
            'Score': subset.Score.tolist(),
            'Score_y': subset.Score_y.tolist(),
            'prompt-embedding': subset['prompt-embedding'].tolist(),
            'input': subset.Score.tolist(),
            #'topic_emb': dataset1.embedding.tolist(),
            # 'concept': subset.kc_vec.tolist(),
            'code_emb': dataset2.embedding.tolist(),
            'topic_emb': p_text.embedding.tolist(),
            'ast': astss
        })
    return lstm_dataset

def dkvmn_step(batch, model, hidden_dim,
                    optimizers, loss_fn, train=True,
                    init='rand', use_scheduler=True, schedulers=None, configs=None):

    if train:
        model.train()
        optimizers.zero_grad()
    else:
        model.eval()

    scores, q_data, mask = batch[0], batch[1], batch[2]#32 200
    qa_data = q_data + scores * 49#用来根据评分或权重调整数据值。q_data = torch.tensor([1, 2, 3, 4])  # 问题索引 -->qa_data = torch.tensor([50, 2, 52, 4])
    target_to_1d = torch.chunk(scores, len(scores), 0)
    target_1d = torch.cat([target_to_1d[i] for i in range(len(scores))], 1)# 1 6400
    target_1d = target_1d.permute(1, 0)# 6400 1
    if train:
        filtered_logit, filtered_target = model(q_data.cuda(), qa_data.cuda(), target_1d.cuda(), mask.cuda())
    else:
        with torch.no_grad():
            filtered_logit, filtered_target = model(q_data.cuda(), qa_data.cuda(), target_1d.cuda(), mask.cuda())

    loss = loss_fn(filtered_logit, filtered_target.float()).sum()
    if train:
        (loss / len(scores)).backward()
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
    
class MODEL_DKVMN(nn.Module):

    def __init__(self, n_question, batch_size, q_embed_dim, qa_embed_dim,
                 memory_size, memory_key_state_dim, memory_value_state_dim, final_fc_dim, student_num=None):
        super(MODEL_DKVMN, self).__init__()
        self.n_question = n_question
        self.batch_size = batch_size
        self.q_embed_dim = q_embed_dim
        self.qa_embed_dim = qa_embed_dim
        self.memory_size = memory_size
        self.memory_key_state_dim = memory_key_state_dim
        self.memory_value_state_dim = memory_value_state_dim
        self.final_fc_dim = final_fc_dim
        self.student_num = student_num

        self.input_embed_linear = nn.Linear(self.q_embed_dim, self.q_embed_dim, bias=True)
        self.read_embed_linear = nn.Linear(self.memory_value_state_dim + self.q_embed_dim, self.final_fc_dim, bias=True)
        self.predict_linear = nn.Linear(self.final_fc_dim, 1, bias=True)

        self.init_memory_key = nn.Parameter(torch.randn(self.memory_size, self.memory_key_state_dim))
        nn.init.kaiming_normal_(self.init_memory_key)
        self.init_memory_value = nn.Parameter(torch.randn(self.memory_size, self.memory_value_state_dim))
        nn.init.kaiming_normal_(self.init_memory_value)
        
        self.mem = DKVMN(memory_size=self.memory_size,
                   memory_key_state_dim=self.memory_key_state_dim,
                   memory_value_state_dim=self.memory_value_state_dim, init_memory_key=self.init_memory_key)

        memory_value = nn.Parameter(torch.cat([self.init_memory_value.unsqueeze(0) for _ in range(batch_size)], 0).data)
        self.mem.init_value_memory(memory_value)

        # 题目序号从1开始
        # nn.embedding输入是一个下标的列标，输出是对应的嵌入
        self.q_embed = nn.Embedding(self.n_question, self.q_embed_dim, padding_idx=0)
        self.qa_embed = nn.Embedding(2 * self.n_question - 1, self.qa_embed_dim, padding_idx=0)

    def init_params(self):
        nn.init.kaiming_normal_(self.predict_linear.weight)
        nn.init.kaiming_normal_(self.read_embed_linear.weight)
        nn.init.constant_(self.read_embed_linear.bias, 0)
        nn.init.constant_(self.predict_linear.bias, 0)
        # nn.init.constant(self.input_embed_linear.bias, 0)
        # nn.init.normal(self.input_embed_linear.weight, std=0.02)

    def init_embeddings(self):
        nn.init.kaiming_normal_(self.q_embed.weight)
        nn.init.kaiming_normal_(self.qa_embed.weight)

    def forward(self, q_data, qa_data, target, mask, student_id=None):

        batch_size = q_data.shape[0]   #32
        seqlen = q_data.shape[1]   #200

        ## qt && (q,a) embedding
        q_embed_data = self.q_embed(q_data)# 32 200 50    32 53 158
        qa_embed_data = self.qa_embed(qa_data)#32 200 100    32 53 316

        ## copy mk batch times for dkvmn
        memory_value = nn.Parameter(torch.cat([self.init_memory_value.unsqueeze(0) for _ in range(batch_size)], 0).data) #32 18 100 32 50 316
        self.mem.init_value_memory(memory_value)

        ## slice data for seqlen times by axis 1
        # torch.chunk(tensor, chunk_num, dim)
        slice_q_data = torch.chunk(q_data, seqlen, 1)#200 32 1
        slice_q_embed_data = torch.chunk(q_embed_data, seqlen, 1)#200 32 1 50     53 32 1 158
        slice_qa_embed_data = torch.chunk(qa_embed_data, seqlen, 1)#200 32 1 100   53 32 1 316
        #分割序列长度-->便于计算QKV

        value_read_content_l = []
        input_embed_l = []  

        for i in range(seqlen):
            ## Attention
            q = slice_q_embed_data[i].squeeze(1)# 32 50
            correlation_weight = self.mem.attention(q)# 32 18

            ## Read Process
            read_content = self.mem.read(correlation_weight)#32 100 32 316

            ## save intermedium data
            value_read_content_l.append(read_content)# 200 32 100
            input_embed_l.append(q)# 200 32 50

            ## Write Process
            qa = slice_qa_embed_data[i].squeeze(1)#32 100
            new_memory_value = self.mem.write(correlation_weight, qa)
            #没赋值：原地更新机制

        # Projection
        all_read_value_content = torch.cat([value_read_content_l[i].unsqueeze(1) for i in range(seqlen)], 1)# 32 100 200 32 53 316
        input_embed_content = torch.cat([input_embed_l[i].unsqueeze(1) for i in range(seqlen)], 1)# 32 200 50  32 53 158

        ## Project rt
        input_embed_content = input_embed_content.view(batch_size * seqlen, -1)
        input_embed_content = torch.tanh(self.input_embed_linear(input_embed_content))
        input_embed_content = input_embed_content.view(batch_size, seqlen, -1)

        ## Concat Read_Content and input_embedding_value
        predict_input = torch.cat([all_read_value_content, input_embed_content], 2)# 32 200 150   32 53 474
        read_content_embed = torch.tanh(self.read_embed_linear(predict_input.view(batch_size*seqlen, -1)))#6400 50 1696 158

        pred = self.predict_linear(read_content_embed)#6400 1  1696 1
        # predicts = torch.cat([predict_logs[i] for i in range(seqlen)], 1)
        target_1d = target                   # [batch_size * seq_len, 1]
        # mask = target_1d.ge(0)               # [batch_size * seq_len, 1]
        mask = mask.gt(0).view(-1, 1)
        # pred_1d = predicts.view(-1, 1)           # [batch_size * seq_len, 1]
        pred_1d = pred.view(-1, 1)           # [batch_size * seq_len, 1]

        filtered_pred = torch.masked_select(pred_1d, mask).squeeze(-1)
        filtered_target = torch.masked_select(target_1d, mask).squeeze(-1)

        # loss = torch.nn.functional.binary_cross_entropy_with_logits(filtered_pred, filtered_target)

        return filtered_pred, filtered_target#3866

def dkvmn(configs):
    model = MODEL_DKVMN(n_question=50,
                  batch_size=configs.batch_size,
                  q_embed_dim=50,
                  qa_embed_dim=100,
                  memory_size=18,
                  memory_key_state_dim=50,
                  memory_value_state_dim=100,
                  final_fc_dim=50)
    return model

class CollateForDKVMN(object):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        with open("/data/YX/chf_2/OKT-main/ten_fold_on_clf_dataset/data/pro_id_dict.pickle", 'rb') as f:
            self.pro_id_dict = pickle.load(f) 
    def __call__(self, batch):
        ## input padding for scores
        scores = [b['Score'] for b in batch]
        max_len = max(len(s) for s in scores)
        padded_scores = torch.tensor([s + [0]*(max_len-len(s)) for s in scores]).long()

        # 处理题目ID和掩码
        problem_ids = [b['ProblemID_seq'] for b in batch]
        q_sequences = [[self.pro_id_dict[p] for p in pid] for pid in problem_ids]
        padded_problem_id = torch.tensor([q + [0]*(max_len-len(q)) for q in q_sequences]).long()
        
        padded_mask = torch.tensor([[1]*len(q) + [0]*(max_len-len(q)) for q in q_sequences]).long()

        return padded_scores, padded_problem_id, padded_mask
 
def main():
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    set_random_seed(configs.seed)
    process_result_path=configs.process_result_path
    suffix = ''
    if configs.first_ast_convertible:
        print("using first answer...")
        suffix = '_usefirst'
    theme = f"dkvmn{suffix}_fold{configs.fold_id}" 

    if configs.save_model:
        save_dir = os.path.join(configs.model_save_dir, theme)
        os.makedirs(save_dir, exist_ok=configs.fugai)
    fold_id = configs.fold_id

    print(f"fold_id = {fold_id} saving in {save_dir}")
    #加载数据集
    dataset = pd.read_pickle('./dataset/csedm/csedm_dataset.pkl')
    ## if only testing, subsample part of dataset
    if configs.testing:
        dataset = dataset.sample(n=500)
    
    # choose label format
    if configs.label_type == 'binary':
        scores_y = []
        for item in dataset['Score_y']:
            if item >= 2:
                scores_y.append(1)
            else:
                scores_y.append(0)
        dataset['Score'] = scores_y
    elif configs.label_type == 'ternary':
        dataset['Score'] = dataset['Score_y']
    elif configs.label_type == 'raw':
        dataset['Score'] = dataset['Score_x']
    #socre-x - acc
    #socre-y - 0/1/2 0:acc=0,1:acc=0~1,2:acc=1
    
    
    # convert prompt embedding to tensor
    if configs.data_for == 'lstm':
        dataset['prompt-embedding'] = dataset['prompt-embedding'].apply(lambda x: torch.tensor(x))
    
    ## optionally keep only the first answer by the student
    if configs.first_ast_convertible:
        print('only using first ast-convertible code')
        dataset = dataset.drop_duplicates(
                        subset = ['SubjectID', 'ProblemID'],
                        keep = 'first').reset_index(drop = True)
    
    ## split a student's record into multiples 
    ## if it exceeds configs.max_len, change the subject ID to next one
    # 试试重叠分割
    prev_subject_id = 0
    subjectid_appedix = []
    timesteps = []
    window_size = configs.max_len
    step_size = int(window_size * 0.50)  # 75% overlap

    for i in tqdm(range(len(dataset)), desc="splitting students' records with overlapping windows..."):
        if prev_subject_id != dataset.iloc[i].SubjectID:
            prev_subject_id = dataset.iloc[i].SubjectID
            accumulated = 0
            id_appendix = 1
            window_start = 0
        else:
            accumulated += 1
        if accumulated >= window_start + window_size:
            window_start += step_size
            id_appendix += 1
        
        timesteps.append(accumulated - window_start)
        subjectid_appedix.append(id_appendix)

    dataset['timestep'] = timesteps
    dataset['SubjectID_appendix'] = subjectid_appedix
    dataset['SubjectID'] = [dataset.iloc[i].SubjectID + \
                '_{}'.format(dataset.iloc[i].SubjectID_appendix) for i in range(len(dataset))]

    student_ids = dataset['SubjectID'].unique() 
    total_size = len(student_ids)
    with open("./student_max200sequence_5groups.txt", "r") as f:
        lines = f.readlines()
        groups = [line.strip().split(",") for line in lines]
    #  进行十(5)折交叉验证
    
    for fold_idx, test_student_ids in enumerate(groups):
        if fold_idx != configs.fold_id:
            continue
        test_indices = [i for i in test_student_ids]
        valid_indices =[i for i in groups[(fold_idx + 1)%10-1] ]
        train_indices = [i for i in student_ids if i not in test_indices and i not in valid_indices]
        train_lstm_dataset = make_pytorch_dataset(dataset,train_indices)
        valid_lstm_dataset = make_pytorch_dataset(dataset,valid_indices)
        test_lstm_dataset = make_pytorch_dataset(dataset,test_indices)
        break

    collate_fn = CollateForDKVMN(None)
    train_loader = torch.utils.data.DataLoader(
            train_lstm_dataset, collate_fn=collate_fn, shuffle=True, batch_size=configs.batch_size)    
    valid_loader = torch.utils.data.DataLoader(
            valid_lstm_dataset, collate_fn=collate_fn, shuffle=False, batch_size=configs.batch_size)    

    model = dkvmn(configs)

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
            train_log, model = dkvmn_step(batch, model,
                                                    configs.lstm_hid_dim, 
                                                    optimizer3, loss_fn, train=True,
                                                    init=configs.lstm_init,
                                                    use_scheduler=configs.use_scheduler, 
                                                    schedulers=None)
            train_logs.append(train_log)

        for idx, batch in enumerate(valid_loader):
            valid_log = dkvmn_step(batch, model,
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
        test_log = dkvmn_step(batch, model,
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
    for i in range(3,10):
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
        parser.add_argument("--process_result_path",type=str,default="/data/YX/ten_fold/ten_fold_on_clf_dataset/data_process_result")

        args = parser.parse_args()

        mydict = vars(args)
        
        configs = Munch(mydict)
        main()
