import os
import random
import csv
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

# ========= 路径与配置 =========
DATA_PATH     = "/data/YCH/related_data/pnn_pretrain_data.pkl"
CODEBERT_CKPT = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
MODEL_ROOT    = "/data/YCH/process_3to_finetuninged_model/three2one_seq_2stage_alltrain_cn_with_both"

os.makedirs(MODEL_ROOT, exist_ok=True)

SEED        = 0
BATCH_SIZE  = 32          # 两阶段统一 batch size
DROPOUT     = 0.1

# 两阶段训练轮数与学习率（无衰减）
EPOCHS_STAGE1   = 20
LR_HEAD_STAGE1  = 5e-4    # 冻结阶段只训头

EPOCHS_STAGE2   = 10
LR_CBERT_STAGE2 = 5e-5    # 解冻后的 CodeBERT lr
LR_HEAD_STAGE2  = 5e-5    # 解冻后的头 lr

NUM_WORKERS = 4

# ========= 实用函数 =========
def set_random_seed(seed=0):
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def append_metrics_csv(csv_path, row_dict, header):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if not file_exists:
            w.writeheader()
        w.writerow({k: row_dict.get(k) for k in header})

# ========= 数据集 =========
class PnnPretrainDataset(Dataset):
    def __init__(self, df):
        self.problem_ids    = df['problemId'].tolist()
        self.Code_token     = df['Code_token'].tolist()
        self.attention_mask = df['attention_mask'].tolist()
        self.prompt_emb     = df['prompt_emb'].tolist()   # [*,768]
        self.pebg_emb       = df['pebg_emb'].tolist()     # [*,128]
        self.Score_x        = df['Score_x'].tolist()

    def __len__(self): return len(self.problem_ids)

    def __getitem__(self, idx):
        code_ids = torch.as_tensor(self.Code_token[idx], dtype=torch.long)
        attn     = torch.as_tensor(self.attention_mask[idx], dtype=torch.long)
        prompt   = torch.as_tensor(self.prompt_emb[idx], dtype=torch.float32)
        pebg     = torch.as_tensor(self.pebg_emb[idx], dtype=torch.float32)
        label    = 1 if float(self.Score_x[idx]) == 1.0 else 0
        return self.problem_ids[idx], code_ids, attn, prompt, pebg, label

# ========= 表征（CLS 池化）=========
def codebert_repr(model, input_ids, attention_mask):
    out = model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
    return out.last_hidden_state[:, 0, :]  # [B, 768]，CLS 向量

# ========= 分类头 =========
class SimpleClassifier(nn.Module):
    def __init__(self, in_dim, hidden, num_classes=2, drop=DROPOUT):
        super().__init__()
        self.input_drop = nn.Dropout(drop)   # 输入级 dropout（对拼接后特征）
        self.fc1        = nn.Linear(in_dim, hidden)
        self.act        = nn.Tanh()
        self.post_drop  = nn.Dropout(drop)   # 激活后 dropout
        self.fc2        = nn.Linear(hidden, num_classes)

    def forward(self, code_emb, side_emb):
        x = torch.cat([code_emb, side_emb], dim=1)
        x = self.input_drop(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.post_drop(x)
        return self.fc2(x)

# ========= 训练一个 epoch =========
loss_fn = torch.nn.CrossEntropyLoss()

def train_one_epoch(dataloader, head, codebert, optimizer, side="prompt"):
    head.train(); codebert.train()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_labels = [], []

    for _, Code_token, attention_mask, prompt_emb, pebg_emb, label in dataloader:
        Code_token     = Code_token.to(device)
        attention_mask = attention_mask.to(device)
        labels         = label.to(device)

        if side == "prompt":
            side_emb = prompt_emb.to(device).float()
        elif side == "pebg":
            side_emb = pebg_emb.to(device).float()
        elif side == "both":
            side_emb = torch.cat([prompt_emb.to(device).float(),
                                  pebg_emb.to(device).float()], dim=1)
        else:
            raise ValueError(f"Unknown side: {side}")

        code_emb = codebert_repr(codebert, Code_token, attention_mask)
        logits   = head(code_emb, side_emb)

        loss = loss_fn(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds  = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

        probs1 = torch.softmax(logits, dim=1)[:,1].detach().cpu().numpy()
        all_probs.append(probs1)
        all_labels.append(labels.detach().cpu().numpy())

    avg_loss = total_loss / max(1, len(dataloader))
    acc      = correct / max(1, total)
    try:
        probs = np.concatenate(all_probs).ravel()
        labs  = np.concatenate(all_labels).ravel()
        auc   = roc_auc_score(labs, probs)
    except ValueError:
        auc = float('nan')

    return avg_loss, acc, auc

# ========= 两阶段训练 =========
def run_single_2stage(side, hidden, train_loader, seed=0):
    """
    side: 'prompt' | 'pebg' | 'both'
    hidden: 128 | 768
    """
    tag = f"{side}_h{hidden}"
    save_dir = os.path.join(MODEL_ROOT, tag)
    os.makedirs(save_dir, exist_ok=True)

    set_random_seed(seed)
    codebert = AutoModel.from_pretrained(CODEBERT_CKPT).to(device)

    side_dim = 768 if side == "prompt" else (128 if side == "pebg" else (768 + 128))
    in_dim   = 768 + side_dim

    head     = SimpleClassifier(in_dim=in_dim, hidden=hidden, num_classes=2, drop=DROPOUT).to(device)

    header = ["stage", "epoch", "loss", "acc", "auc"]

    # 阶段1：冻结编码器
    stage1_dir = os.path.join(save_dir, "stage1")
    os.makedirs(stage1_dir, exist_ok=True)
    metrics_csv1 = os.path.join(stage1_dir, "metrics.csv")

    for p in codebert.parameters():
        p.requires_grad = False

    optimizer1 = torch.optim.AdamW(head.parameters(), lr=LR_HEAD_STAGE1, weight_decay=0.0)

    for epoch in tqdm(range(EPOCHS_STAGE1), desc=f"Stage1 {tag}"):
        tr_loss, tr_acc, tr_auc = train_one_epoch(train_loader, head, codebert, optimizer1, side=side)
        append_metrics_csv(metrics_csv1,
                           {"stage": "stage1", "epoch": epoch, "loss": tr_loss, "acc": tr_acc, "auc": tr_auc},
                           header)

    torch.save({"stage": "stage1",
                "last_epoch": EPOCHS_STAGE1-1,
                "state_head": head.state_dict(),
                "state_codebert": codebert.state_dict()},
               os.path.join(stage1_dir, "model.pt"))

    # 阶段2：解冻编码器
    stage2_dir = os.path.join(save_dir, "stage2")
    os.makedirs(stage2_dir, exist_ok=True)
    metrics_csv2 = os.path.join(stage2_dir, "metrics.csv")

    for p in codebert.parameters():
        p.requires_grad = True

    optimizer2 = torch.optim.AdamW([
        {"params": codebert.parameters(), "lr": LR_CBERT_STAGE2},
        {"params": head.parameters(),     "lr": LR_HEAD_STAGE2},
    ], weight_decay=0.0)

    for epoch in tqdm(range(EPOCHS_STAGE2), desc=f"Stage2 {tag}"):
        tr_loss, tr_acc, tr_auc = train_one_epoch(train_loader, head, codebert, optimizer2, side=side)
        append_metrics_csv(metrics_csv2,
                           {"stage": "stage2", "epoch": epoch, "loss": tr_loss, "acc": tr_acc, "auc": tr_auc},
                           header)

    torch.save({"stage": "stage2",
                "last_epoch": EPOCHS_STAGE2-1,
                "state_head": head.state_dict(),
                "state_codebert": codebert.state_dict()},
               os.path.join(stage2_dir, "model.pt"))

# ========= 主程序 =========
if __name__ == "__main__":
    set_random_seed(SEED)
    df = pd.read_pickle(DATA_PATH)
    dataset = PnnPretrainDataset(df)

    pin = (device.type == "cuda")
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=pin)

    # 之前两类 + 新增的“both”两档 hidden
    runs = [
        
        ("both",   128),   # 新增
        ("both",   768),   # 新增
    ]
    for side, hidden in runs:
        run_single_2stage(side, hidden, train_loader, seed=SEED)
