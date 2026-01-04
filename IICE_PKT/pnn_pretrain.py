import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelWithLMHead, AutoModel
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import numpy as np
import os
import random
import logging

def create_logger(logger_file_name):
    """
    :param logger_file_name:
    :return:
    """
    logger = logging.getLogger('CustomLogger')         # 设定日志对象
    logger.setLevel(logging.INFO)        # 设定日志等级

    file_handler = logging.FileHandler(logger_file_name)   # 文件输出
    console_handler = logging.StreamHandler()              # 控制台输出

    # 输出格式
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s: %(message)s "
    )

    file_handler.setFormatter(formatter)       # 设置文件输出格式
    console_handler.setFormatter(formatter)    # 设施控制台输出格式
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.info("Codebert and Pnn Pretrain Begin...")
    return logger

logger = create_logger('./checkpoints/pnn_pretrain_lr1e-5_1e-4.txt')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"using device {device}")
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ':4096:8'

class PnnPretrainDataset(Dataset):
    def __init__(self, df):
        self.problem_ids = df['problemId']
        self.Code_token = df['Code_token']
        self.attention_mask = df['attention_mask']
        self.prompt_emb = df['prompt_emb']
        self.pebg_emb = df['pebg_emb']
        self.Score_x = df['Score_x']
    def __len__(self):
        return len(self.problem_ids)
    def __getitem__(self, idx):
        return self.problem_ids[idx], self.Code_token[idx], self.attention_mask[idx], self.prompt_emb[idx], self.pebg_emb[idx], self.Score_x[idx]
    
class PNN(nn.Module):
    def __init__(self, embed_dim, hidden_dim, keep_prob):
        super(PNN, self).__init__()
        self.linear1 = nn.Linear(embed_dim * 3 + 3, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, 3)####改类别数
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
    
class EarlyStopping:
    """如果验证损失在给定的耐心周期内没有改善，则提前停止训练。"""
    def __init__(self, save_path, patience=10, verbose=False, delta=0):
        """
        参数:
        save_path : 模型保存路径
        patience (int): 在验证损失改善之前等待的周期数。默认值: 50
        verbose (bool): 如果为True，则每次验证损失改善时打印消息。默认值: False
        delta (float): 监控数量的最小变化，以此作为改进的标准。默认值: 0
        """
        self.save_path = save_path
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    def __call__(self, val_loss, epoch, model1, model2):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, epoch, model1, model2)
        elif score < self.best_score + self.delta:
            self.counter += 1
            logger.info(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, epoch, model1, model2)
            self.counter = 0

    def save_checkpoint(self, val_loss, epoch, model1, model2):
        """当验证损失减少时保存模型。"""
        if self.verbose:
            logger.info(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model ...')
        path = os.path.join(self.save_path,"model")
        state = {
            'val_loss': val_loss,
            'best_epoch': epoch,
            'state1': model1.state_dict(),
            'state2': model2.state_dict(),
        }
        torch.save(state, path)
        self.val_loss_min = val_loss

def set_random_seed(seed):
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

def evaluate(dataloader, model, codebert, loss_fn, optimizer):
    model.eval()
    codebert.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for problem_ids, Code_token, attention_mask, prompt_emb, pebg_emb, Score_x in dataloader:
            Code_token = Code_token.to(device)
            attention_mask = attention_mask.to(device)
            pebg_emb = pebg_emb.to(device)
            prompt_emb = prompt_emb.to(device)
            Score_x = torch.where(
                    Score_x == 0.0, Score_x,               # 如果是 0.0，保持不变
                    torch.where(
                        Score_x == 1.0, 2.0,         # 如果是 1.0，设置为 2.0
                        torch.tensor(1.0)      # 否则设为 1.0
                    )
                ).to(device)
            out = codebert(input_ids=Code_token, attention_mask=attention_mask)[1]
            # print(type(out))
            # print(out.shape)
            h, s = model([pebg_emb, out ,prompt_emb])
            loss = loss_fn(s , Score_x.long())

            total_loss += loss.item()
            preds = torch.argmax(s, dim=1)
            correct += (preds == Score_x).sum().item()
            total += Score_x.size(0)

            # 收集 logits 和 labels
            all_logits.append(s.detach().cpu().numpy())
            all_labels.append(Score_x.cpu().numpy())
            # break
            

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total

    # 转换为 numpy
    all_logits = np.concatenate(all_logits)
    all_labels = np.concatenate(all_labels)

    try:
        
        all_probs_np = torch.softmax(torch.tensor(all_logits), dim=1).numpy()
        auc = roc_auc_score(all_labels, all_probs_np, multi_class='ovr', average='macro')
    except ValueError as e:
        logger.warning(f"AUC 计算失败: {e}")
        auc = float('nan')

    logger.info(f"Test Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}, AUC: {auc:.4f}")
    return avg_loss, accuracy, auc

def train_one_epoch(dataloader, model, codebert, loss_fn, optimizer):
    model.train()
    codebert.train()
    total_loss = 0
    correct = 0
    total = 0
    all_logits = []
    all_labels = []

    for problem_ids, Code_token, attention_mask, prompt_emb, pebg_emb, Score_x in dataloader:
        Code_token = Code_token.to(device)
        attention_mask = attention_mask.to(device)
        pebg_emb = pebg_emb.to(device)
        prompt_emb = prompt_emb.to(device)
        Score_x = torch.where(
                Score_x == 0.0, Score_x,               # 如果是 0.0，保持不变
                torch.where(
                    Score_x == 1.0, 2.0,         # 如果是 1.0，设置为 2.0
                    torch.tensor(1.0)      # 否则设为 1.0
                )
            ).to(device)
        out = codebert(input_ids=Code_token, attention_mask=attention_mask)[1]
        # print(type(out))
        # print(out.shape)
        h, s = model([pebg_emb, out ,prompt_emb])
        loss = loss_fn(s , Score_x.long())
        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪（可选）
        # torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # torch.nn.utils.clip_grad_norm_(codebert.parameters(), 1.0)
        # 参数更新
        optimizer.step()
        total_loss += loss.item()
        preds = torch.argmax(s, dim=1)
        correct += (preds == Score_x).sum().item()
        total += Score_x.size(0)
        # 收集 logits 和 labels
        all_logits.append(s.detach().cpu().numpy())
        all_labels.append(Score_x.cpu().numpy())
        # break

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total

    # 转换为 numpy
    all_logits = np.concatenate(all_logits)
    all_labels = np.concatenate(all_labels)

    try:
        # 使用 one-vs-rest 计算 AUC
        all_probs_np = torch.softmax(torch.tensor(all_logits), dim=1).numpy()
        auc = roc_auc_score(all_labels, all_probs_np, multi_class='ovr', average='macro')
    except ValueError as e:
        logger.warning(f"AUC 计算失败: {e}")
        auc = float('nan')

    logger.info(f"Train Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}, AUC: {auc:.4f}")
    return avg_loss, accuracy, auc
    

set_random_seed(0)

train_data = pd.read_pickle("../2025062002_pnn_pretrain_dataprocess/checkpoints/pnn_pretrain_data.pkl")

dataset = PnnPretrainDataset(train_data)

# 总样本数
total_size = len(dataset)
train_size = int(0.8 * total_size)
val_size = int(0.1 * total_size)
test_size = total_size - train_size - val_size
# 划分
train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

pnn = PNN(embed_dim=768, hidden_dim=768, keep_prob=0.5).to(device)
codebert = AutoModel.from_pretrained("../data/codebert/").to(device)

loss_fn = torch.nn.CrossEntropyLoss()

optimizer = torch.optim.Adam([
    {'params': codebert.parameters(), 'lr': 1e-5},
    {'params': pnn.parameters(), 'lr': 1e-4}
])
model_path = "./checkpoints"

early_stopping = EarlyStopping(save_path=model_path, patience=10, verbose=True)


train_logs = []
valid_logs = []

for epoch in tqdm(range(100),desc="Training ..."):
    logger.info(f"Epoch {epoch}/100")
    avg_loss, avg_acc, avg_auc = train_one_epoch(train_loader, pnn, codebert, loss_fn, optimizer)
    val_loss, val_acc, val_auc = evaluate(val_loader, pnn, codebert, loss_fn, optimizer)
    early_stopping(-val_auc, epoch, pnn, codebert)
    if early_stopping.early_stop:
        logger.info("Early stopping")
        break
    
state_dict = torch.load(os.path.join(model_path,"model"))

logger.info(f'best_epoch: {state_dict["best_epoch"]}')
logger.info(f'val_loss: {state_dict["val_loss"]}' )

# 加载状态字典到模型中
pnn.load_state_dict(state_dict['state1'])
codebert.load_state_dict(state_dict['state2'])

logger.info("testing ....")
test_loss, test_acc, test_auc = evaluate(test_loader, pnn, codebert, loss_fn, optimizer)



        
    