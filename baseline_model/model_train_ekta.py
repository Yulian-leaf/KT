# -*- coding: utf-8 -*- #
 
# ------------------------------------------------------------------
# File Name:        model_train_ekta.py
# Author:           chf, yx
# Version:          ver0_1
# Created:          2025/5/7
# Description:      use model ekta to train on chf dataset 
#                   
# Function List:    exit() -- exit the interpreter by   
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
import tqdm
from model_pnn import PNN
import json
from nltk.tokenize import word_tokenize
#================================
from utils import aggregate_metrics, set_random_seed
import torch.nn as nn
import string
import gensim

configs = None
# 问题-概念的二部图 pebg处理之后的问题信息的向量 
# e = np.load("/data/zeng03/chf/OKT-main/data/embedding_300.npz")
# emb = e.f.pro_final_repre
# pnn = torch.load("/data/zeng03/chf/OKT-main/checkpoints/20240416_121555_finetune_0.392/pnn").eval()


def ekt_step(batch, model, hidden_dim,
                    optimizers, loss_fn, train=True,
                    init='rand', use_scheduler=True, schedulers=None, configs=None):

    if train:
        model.train()
        optimizers.zero_grad()
    else:
        model.eval()
    
    #q = np.load("/data/zeng03/chf/OKT-main/embedding_1000.npz")
    #q_emb = q.f.pro_repre
    #pnn = PRE_PNN(768)
    # Problem_id, Code_emb, Score, topic_emb, cls = batch[3], batch[1], batch[4], batch[0], batch[-2]
    # Problem_id, Code_emb, Score, topic_emb, cls, prompt, concept = batch[3], batch[1], batch[4], batch[0], batch[-2], batch[2], batch[7]
    Score, prompt, concept = batch[4], batch[2], batch[7]
    total_loss = 0
    total_seq_cnt = 0
    logits = []

#   枚举学生
    for i in range(len(Score)):
        total_seq_cnt += 1
        length = len(Score[i])
        h = None

        score = Score[i]
        
        # 文本
        texts = prompt[i]
        # 知识概念
        knows = concept[i]
        
#       枚举每个学生的作答序列 长度
        for j in range(length):
            s = score[j]
            s = torch.tensor(s).float().cuda()
            text = texts[j]
            k = knows[j]
            k = torch.tensor(k, requires_grad=False).float().cuda()
            t = torch.tensor(j).unsqueeze(0).cuda()
            if train:
                s_, h = model(text, k, s, t, h)
            else:
                with torch.no_grad():
                    s_, h = model(text, k, s, t, h)

            logits.append(s_)

    logits = torch.stack(logits).view(-1)
    Score = [item for sublist in Score for item in sublist]
    Score = torch.tensor(Score).float().cuda()
    total_loss = loss_fn(logits, Score).sum()
    if train:
        total_loss.backward()
        optimizers.step()



    predictions = (torch.sigmoid(logits) > 0.5) * 1.

    acc = predictions.detach().cpu() == Score.detach().cpu()
    log = {'loss': total_loss.item() / len(Score),
           'pred': predictions.detach().cpu(), 'acc': acc,
           'auc': {'logits': logits.detach().cpu(), 'scores': Score.detach().cpu()},
           'rmse': {'logits': torch.sigmoid(logits).detach().cpu(), 'scores': Score.detach().cpu()},
           'mae': {'logits': torch.sigmoid(logits).detach().cpu(), 'scores': Score.detach().cpu()}}

    if train:
        return log, model
    else:
        return log


class KnowledgeModel(nn.Module):
    """
    Transform Knowledge index to knowledge embedding
    """

    def __init__(self, know_len, know_emb_size):
        '''
        Parameters:
        know_len (int): Dimensionality of the input knowledge representation (typically the number of unique knowledge items).
        know_emb_size (int): Dimensionality of the output embedding vectors.
        '''
        super(KnowledgeModel, self).__init__()
        self.knowledge_embedding = nn.Linear(know_len, know_emb_size)

    def forward(self, knowledge):
        '''
        参数:
        knowledge (torch.Tensor): 输入的知识表示，通常是一个张量。
        返回:
        torch.Tensor: 经过线性变换后的知识嵌入向量。
        '''
        # 将输入的知识张量转换为浮点类型，并调整形状为 (1, -1)
        # 即保证输入为二维张量，第一维大小为 1，第二维自动计算
        return self.knowledge_embedding(knowledge.float().view(1, -1))


def tokenize_sentence(sentence):
    """
    Tokenizes an input sentence by removing punctuation and splitting it into individual words.

    Args:
        sentence (str): The input sentence to be tokenized.

    Returns:
        list: A list of tokens (words) obtained from the input sentence after removing punctuation.
    """
    # Remove all punctuation from the input sentence.
    # str.maketrans("", "", string.punctuation) creates a translation table
    # that maps all punctuation characters to None.
    # The translate() method then applies this table to the sentence
    sentence_no_punct = sentence.translate(str.maketrans("", "", string.punctuation))
    # Tokenize the sentence without punctuation into individual words.
    # word_tokenize is a function from the nltk.tokenize module
    # that splits the sentence into a list of tokens (words).
    tokens = word_tokenize(sentence_no_punct)
    return tokens



class TopicRNNModel(nn.Module):
    """
    A Recurrent Neural Network (RNN) model using Gated Recurrent Unit (GRU) layers to process topic-related text data.
    This model converts text input into a fixed-size topic representation.
    """
    def __init__(self, emb_size, topic_size, num_layers=1):
        super(TopicRNNModel, self).__init__()
        self.num_layers = num_layers
        # self.embedding = nn.Embedding(wcnt, emb_size, padding_idx=0)
        if num_layers > 1:
            # If multiple layers are used, set the embedding size to the topic size
            self.emb_size = topic_size
            # First GRU layer with bidirectional processing and dropout
            self.rnn = nn.GRU(emb_size, topic_size, 1,
                              bidirectional=True,
                              dropout=0.1)
            self.output = nn.GRU(topic_size * 2,
                                 topic_size, num_layers - 1,
                                 dropout=0.1)
        else:
            self.emb_size = topic_size // 2
            self.rnn = nn.GRU(emb_size, topic_size // 2, 1,
                              bidirectional=True)

    def forward(self, input, hidden):
        # Tokenize the input sentence and remove punctuation
        tok = tokenize_sentence(input) # tok: list of str, length depends on input sentence
        # Load the pre-trained Word2Vec model

        # 词向量查找
        model_word2vec = gensim.models.Word2Vec.load('/data/zeng03/chf/OKT-main/test.model')  # word_vectors: numpy.ndarray, shape (len(tok), embedding_dim)
        # Get word vectors for the tokenized words
        word_vectors = model_word2vec.wv[tok]
        # Convert word vectors to a PyTorch tensor and move it to GPU
        x = torch.tensor(word_vectors, requires_grad=True).float().cuda() # x: torch.Tensor, shape (len(tok), embedding_dim)
        
        # Pass the input through the first GRU layer
        y, h1 = self.rnn(x.unsqueeze(1), hidden[0])
        # x.unsqueeze(1): torch.Tensor, shape (len(tok), 1, embedding_dim)
        # hidden[0]: torch.Tensor, shape (2, 1, self.emb_size) (2 for bidirectional)
        # y: torch.Tensor, shape (len(tok), 1, topic_size * 2 if num_layers > 1 else topic_size // 2 * 2)
        # h1: torch.Tensor, shape (2, 1, self.emb_size)
        if self.num_layers > 1:
            # If multiple layers are used, pass the output through the subsequent GRU layers
            y, h2 = self.output(y, hidden[1])
            return y[-1], (h1, h2)
        else:
            # If only one layer is used, take the maximum value along the sequence dimension
            # y: torch.Tensor, shape (1, topic_size // 2 * 2)
            y, _ = torch.max(y, 0)
            return y, (h1, None)



    def default_hidden(self, batch_size):
        """
        Generate the default initial hidden state for the GRU layers in the model.

        This method creates a tensor filled with zeros as the initial hidden state.
        For a bidirectional GRU, it generates an initial state for both directions.
        If the model has multiple GRU layers, it also generates initial states for the subsequent layers.

        Args:
            batch_size (int): The number of samples in a batch.

        Returns:
            tuple: A tuple containing the initial hidden states for the GRU layers.
                   The first element is the initial state for the first GRU layer (bidirectional).
                   The second element is the initial state for the subsequent GRU layers if num_layers > 1,
                   otherwise, it is None.
        """
        return torch.zeros(2, batch_size, self.emb_size).cuda(), \
            torch.zeros(self.num_layers - 1,
                                 batch_size, self.emb_size).cuda() \
            if self.num_layers > 1 else None

    def load_emb(self, emb):
        self.embedding.weight.data.copy_(torch.from_numpy(emb))



class EKTA(nn.Module):
    """
    Knowledge Tracing Model with Attention mechnaism combined with exercise texts and knowledge concepts
    """
    @staticmethod
    def add_arguments(parser):
        parser.add_argument('-k', type=int, default=10, help='use top k similar topics to predict')
        parser.add_argument('-kc', '--kcnt', type=int, default=0, help='numbers of knowledge concepts')
        parser.add_argument('-ks', '--knowledge_hidden_size', type=int, default=25, help='knowledge emb size')
        parser.add_argument('-l', '--num_layers', type=int, default=1, help='#topic rnn layers')

    def __init__(self):
        super(EKTA, self).__init__()
        self.knowledge_model = KnowledgeModel(know_len=18, know_emb_size=10)

        # exercise embedding module
        self.topic_model = TopicRNNModel(emb_size=50, topic_size=100)

        # student seq module
        self.seq_model = EKTAttnSeqModel(topic_size=100, know_emb_size=10, know_length=18,
                                         seq_hidden_size=100, k=10, score_mode='double')

    def forward(self, topic, knowledge, score, time, hidden=None, alpha=False):
        # 定义前向传播方法，接收主题信息、知识信息、得分、时间、隐藏状态（默认为None）和一个布尔标志alpha（默认为False）作为参数
        """
        Args:
            topic (Any): Input topic information, typically text data related to the topic.
            knowledge (torch.Tensor): Input knowledge representation, a tensor containing knowledge information.
            score (torch.Tensor): Input score data, a tensor representing the scores.
            time (Any): Input time information, currently unused in this method.
            hidden (tuple, optional): Hidden state of the model, a tuple containing previous states. Defaults to None.
            alpha (bool, optional): A boolean flag indicating whether to return the alpha weights. Defaults to False.
        Returns:
            tuple: If alpha is True, returns (s, hidden, a), where s is the predicted score, 
                   hidden is the updated hidden state, and a is the alpha weights.
                   If alpha is False, returns (s, hidden).
        """

        k = self.knowledge_model(knowledge)
        # 调用self.knowledge_model对输入的知识信息进行处理，将处理后的结果存储在变量k中

        h = self.topic_model.default_hidden(1)
        # 调用self.topic_model的default_hidden方法，生成批次大小为1的默认隐藏状态，存储在变量h中

        topic_v, _ = self.topic_model(topic, h)
        # 调用self.topic_model对输入的主题信息和默认隐藏状态进行处理，得到主题向量topic_v，忽略第二个返回值

        s, h, a = self.seq_model(topic_v[0], k, knowledge, score, hidden)
        
        if hidden is None:
            # 如果没有初始隐藏状态，就直接用当前计算得到的状态
            hidden = h, topic_v, h
        else:
            # 否则，将新的主题向量和隐藏状态追加到之前的状态中
            _, vs, hs = hidden
            vs = torch.cat([vs, topic_v])
            hs = torch.cat([hs, h])
            hidden = h, vs, hs

        if alpha:
            return s, hidden, a
        else:
            return s, hidden

class EKTAttnSeqModel(nn.Module):
    """
    Student seq modeling combined with exercise texts and knowledge point
    """

    def __init__(self, topic_size, know_emb_size, know_length, seq_hidden_size, k, score_mode, num_layers=1):
        super(EKTAttnSeqModel, self).__init__()
        self.topic_size = topic_size
        self.know_emb_size = know_emb_size
        self.seq_hidden_size = seq_hidden_size
        self.know_length = know_length
        self.score_mode = score_mode
        self.num_layers = num_layers
        self.k = k
        # self.with_last = with_last

        # Knowledge memory matrix
        self.knowledge_memory = nn.Parameter(torch.zeros(self.know_length, self.know_emb_size))
        self.knowledge_memory.data.uniform_(-1, 1)

        # Student seq rnn
        if self.score_mode == 'concat':
            self.rnn = nn.GRU(self.topic_size + 1, seq_hidden_size, num_layers)
        else:
            self.rnn = nn.GRU(self.topic_size * 2 + 1, seq_hidden_size, num_layers)

        # the first student state
        self.h_initial = nn.Parameter(torch.zeros(know_length, seq_hidden_size))
        self.h_initial.data.uniform_(-1, 1)

        # prediction layer
        self.score_layer = nn.Linear(topic_size + seq_hidden_size, 1)
        self.k = k

    def forward(self, v, kn, ko, s, hidden):
        if hidden is None:
            h = self.h_initial.view(self.num_layers, self.know_length, self.seq_hidden_size)
            attn_h = self.h_initial
            # length = Variable(torch.FloatTensor([0.]))
            beta = None

        else:

            h, vs, hs = hidden

            # calculate beta weights of seqs using dot product
            beta = torch.mm(vs, v.view(-1, 1)).view(-1)
            beta, idx = beta.topk(min(len(beta), self.k), sorted=False)
            beta = nn.functional.softmax(beta.view(1, -1), dim=-1)
            # length = Variable(torch.FloatTensor([beta.size()[1]]))

            hs = hs.view(-1, self.know_length * self.seq_hidden_size)
            attn_h = torch.mm(beta, torch.index_select(hs, 0, idx)).view(-1)

        # calculate alpha weights of knowledges using dot product
        alpha = torch.mm(self.knowledge_memory, kn.view(-1, 1)).view(-1)
        alpha = nn.functional.softmax(alpha.view(1, -1), dim=-1)

        hkp = torch.mm(alpha, attn_h.view(self.know_length, self.seq_hidden_size)).view(-1)
        pred_v = torch.cat([v, hkp]).view(1, -1)
        predict_score = self.score_layer(pred_v)

        # seq states update
        if self.score_mode == 'concat':
            x = v
        else:
            x = torch.cat([v * (s >= 0.5).type_as(v).expand_as(v), v * (s < 0.5).type_as(v).expand_as(v)])
        s = s.unsqueeze(dim=0)
        x = torch.cat([x, s])
        xk = x.view(1, -1).expand(self.know_length, -1)
        xk = alpha.view(-1, 1) * xk
        _, h = self.rnn(xk.unsqueeze(0), h)
        return predict_score.view(1), h, beta

def ekta():
    model = EKTA()
    return model


class CollateForEKT(object):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        with open("/data/YX/chf_2/OKT-main/ten_fold_on_clf_dataset/data/pro_id_dict.pickle", 'rb') as file:
            loaded_dict = pickle.load(file)
        problem_emb = [b['prompt-embedding'] for b in batch]
        # topic_emb = [b['topic_emb'] for b in batch]
        prompt = [b['prompt'] for b in batch]
        problem_id = [b['ProblemID_seq'] for b in batch]
        p_sequence = [[loaded_dict[i] for i in Q] for Q in problem_id]
        #problem_id = torch.tensor(problem_id).long()
        score = [b['Score'] for b in batch]
        cls = [b['Score_y'] for b in batch]

        #score = torch.tensor(score).float()
        inputs = [b['input'] for b in batch]
        #inputs = torch.tensor(inputs).float()

        students = [b['SubjectID'] for b in batch]
        concept = [b['concept'] for b in batch]
        code_emb = [b['code_emb'] for b in batch]
        topic_emb = [b['topic_emb'] for b in batch]



        return problem_emb, code_emb, prompt, p_sequence, score, students, inputs, concept, cls, topic_emb



def main():
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    set_random_seed(configs.seed)
    process_result_path=configs.process_result_path
    suffix = '_use_concept'
    if configs.first_ast_convertible:
        print("using first answer...")
        suffix = '_usefirst'
    theme = f"ekta{suffix}_fold{configs.fold_id}" 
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

    collate_fn = CollateForEKT(None)
    train_loader = torch.utils.data.DataLoader(
            train_lstm_dataset, collate_fn=collate_fn, shuffle=True, batch_size=configs.batch_size)    
    valid_loader = torch.utils.data.DataLoader(
            valid_lstm_dataset, collate_fn=collate_fn, shuffle=False, batch_size=configs.batch_size)    

    model = ekta()

    model.cuda()
    model_name = type(model).__name__

    optimizer3 = torch.optim.Adam(model.parameters(), lr=1e-3)
   
    if configs.label_type == 'binary':
        loss_fn = torch.nn.BCEWithLogitsLoss(reduction='none')
        
    best_valid_metrics =  {'loss': float('inf'), 'rmse': float('inf'), 'mae': float('inf'), 'acc': float('-inf'), 'auc': float('-inf')}
    best_test_metrics =  {'loss': float('inf'), 'rmse': float('inf'), 'mae': float('inf'), 'acc': float('-inf'), 'auc': float('-inf')}

    train_metrics_list = []
    valid_metrics_list = []
    
    for ep in tqdm.tqdm(range(configs.epochs)):
        print(f'epoch: {ep} ')
        train_logs, valid_logs = [], []

        for idx, batch in enumerate(train_loader):
            train_log, model = ekt_step(batch, model,
                                                    configs.lstm_hid_dim, 
                                                    optimizer3, loss_fn, train=True,
                                                    init=configs.lstm_init,
                                                    use_scheduler=configs.use_scheduler, 
                                                    schedulers=None)
            train_logs.append(train_log)

        for idx, batch in enumerate(valid_loader):
            valid_log = ekt_step(batch, model,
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
        test_log = ekt_step(batch, model,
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


