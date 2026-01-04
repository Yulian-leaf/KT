import argparse
from datetime import datetime
import json
import os
import time
from munch import Munch
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from torch.optim import lr_scheduler
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch
import pickle
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error, mean_absolute_error
from tqdm import tqdm
from torch.utils.data import random_split
import random
from torch.utils.tensorboard import SummaryWriter
from IICE_PKT_dataset import IICE_PKT_Dataset
from IICE_PKT_model import IICE

class EarlyStopping:
    """如果验证损失在给定的耐心周期内没有改善，则提前停止训练。"""
    def __init__(self, save_path, patience=50, verbose=False, delta=0):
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

    def __call__(self, val_loss, epoch, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, epoch, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, epoch, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, epoch, model):
        """当验证损失减少时保存模型。"""
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model ...')
        path = os.path.join(self.save_path, type(model).__name__)
        state = {
            'val_loss': val_loss,
            'best_epoch': epoch,
            'state': model.state_dict(),
        }
        torch.save(state, path)
        self.val_loss_min = val_loss


def aggregate_metrics(log):
    results = {}
    for k in log[0].keys():
        if k == 'auc':
            logits = np.concatenate([x[k]['logits'].numpy().reshape(-1) for x in log])
            scores = np.concatenate([x[k]['scores'].numpy().reshape(-1) for x in log])
            try:
                auc = roc_auc_score(scores, logits)
            except ValueError:
                auc = float('nan')  # 如果只有一个类别，跳过 AUC
            results[k] = auc
        elif k == 'rmse':
            logits = np.concatenate([x[k]['logits'].numpy().reshape(-1) for x in log])
            scores = np.concatenate([x[k]['scores'].numpy().reshape(-1) for x in log])
            mse = mean_squared_error(scores, logits)
            results[k] = np.sqrt(mse)
        elif k == 'mae':
            logits = np.concatenate([x[k]['logits'].numpy().reshape(-1) for x in log])
            scores = np.concatenate([x[k]['scores'].numpy().reshape(-1) for x in log])
            mae = mean_absolute_error(scores, logits)
            results[k] = mae
        elif k == 'pred':
            res = np.concatenate([x[k].numpy().reshape(-1) for x in log])
            results[k] = res.sum()
        elif k == 'loss':
            ls = np.array([x[k] for x in log])
            results[k] = np.mean(ls)
        else:
            res = np.concatenate([x[k].numpy().reshape(-1) for x in log])
            results[k] = np.mean(res)
    return results

def evaluate(model, loss_fn, data_loader, device, configs):
    model.eval()
    valid_logs = []
    with torch.no_grad():
        for i, (problem_proj_id, single_problem_pebg_emb, problem_pebg_emb, three2one, mask, score) in enumerate(data_loader):
            B = score.size(0)
            L = score.size(1)
            # 将数据移动到对应设备
            single_problem_pebg_emb= single_problem_pebg_emb.to(device)
            problem_pebg_emb = problem_pebg_emb.to(device)
            three2one = three2one.to(device)
            mask = mask.to(device)

            # mask左移一位
            # mask = torch.roll(mask, shifts=-1, dims=-1)
            # mask = torch.cat([mask[:, 1:], torch.ones(B, 1, dtype=torch.bool, device=mask.device)], dim=-1)            

            score = score.to(device)
            # 左移一位
            # score = torch.roll(score, shifts=-1, dims=-1)

            problem_proj_id = problem_proj_id.to(device)
            # problem_proj_id = torch.roll(problem_proj_id, shifts=-1, dims=-1)

            logits = model(single_problem_pebg_emb, problem_pebg_emb, three2one, B, mask)
            # 展平成二维的 [B*L, H] 和 [B*L]
            logits_flat = logits.view(-1, logits.size(-1))     # [B*L, H]
            targets_flat = score.view(-1)                    # [B*L]
            mask_flat = mask.view(-1)                          # [B*L]
            id_flat = problem_proj_id.view(-1)                  # [B*L]

            # 过滤掉被 mask 掉的位置
            valid_logits=logits_flat[~mask_flat]
            valid_id_flat = id_flat[~mask_flat]

            valid_logits = torch.gather(valid_logits, dim=-1, index=valid_id_flat.unsqueeze(-1)).view(-1)
            valid_scores = targets_flat[~mask_flat]
            
        
            total_loss = loss_fn(valid_logits,valid_scores.float()).sum()
            logits = valid_logits
            Score = valid_scores
            # print("logits",logits)
            # print("Score",Score)
            predictions = (torch.sigmoid(logits) > 0.5) * 1.
            
            acc =( predictions.detach().cpu() == Score.detach().cpu() )
            log = {'loss': total_loss.item() / len(Score),
                'pred': predictions.detach().cpu(), 
                'acc': acc,
                'auc': {'logits': torch.sigmoid(logits).detach().cpu(), 'scores': Score.detach().cpu()},
                'rmse': {'logits': torch.sigmoid(logits).detach().cpu(), 'scores': Score.detach().cpu()},
                'mae': {'logits': torch.sigmoid(logits).detach().cpu(), 'scores': Score.detach().cpu()}}
            valid_logs.append(log)

    return aggregate_metrics(valid_logs)

def train_one_epoch(model, optimizer, loss_fn, train_loader, epoch, device, configs):
    model.train()
    train_logs = []
    for i, (problem_proj_id, single_problem_pebg_emb, problem_pebg_emb, three2one, mask, score) in enumerate(train_loader):
        B = score.size(0)
        L = score.size(1)
        # 将数据移动到对应设备
        single_problem_pebg_emb= single_problem_pebg_emb.to(device)
        problem_pebg_emb = problem_pebg_emb.to(device)
        three2one = three2one.to(device)
        mask = mask.to(device)

        # mask左移一位
        # mask = torch.roll(mask, shifts=-1, dims=-1)
        # mask = torch.cat([mask[:, 1:], torch.ones(B, 1, dtype=torch.bool, device=mask.device)], dim=-1)            

        score = score.to(device)
        # # 左移一位
        # score = torch.roll(score, shifts=-1, dims=-1)

        problem_proj_id = problem_proj_id.to(device)
        # problem_proj_id = torch.roll(problem_proj_id, shifts=-1, dims=-1)

        logits = model(single_problem_pebg_emb, problem_pebg_emb, three2one, B, mask)
        # 展平成二维的 [B*L, H] 和 [B*L]
        logits_flat = logits.view(-1, logits.size(-1))     # [B*L, H]
        
        targets_flat = score.view(-1)                    # [B*L]
        mask_flat = mask.view(-1)                          # [B*L]
        id_flat = problem_proj_id.view(-1)                  # [B*L]

        # print("logits_flat",logits_flat.shape)
        # print("targets_flat",targets_flat.shape)
        # print("mask_flat",mask_flat.shape)
        # print("id_flat",id_flat.shape)
        # 过滤掉被 mask 掉的位置
        valid_logits=logits_flat[~mask_flat]
        valid_id_flat = id_flat[~mask_flat]
        # print("valid_logits",valid_logits.shape)

        valid_logits = torch.gather(valid_logits, dim=-1, index=valid_id_flat.unsqueeze(-1)).view(-1)
        valid_scores = targets_flat[~mask_flat]
        
       
        total_loss = loss_fn(valid_logits,valid_scores.float()).mean()
        logits = valid_logits
        Score = valid_scores
        # 反向传播与优化
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        predictions = (torch.sigmoid(logits) > 0.5) * 1.

        acc = predictions.detach().cpu() == Score.detach().cpu()
        log = {'loss': total_loss.item() / len(Score),
            'pred': predictions.detach().cpu(), 'acc': acc,
            'auc': {'logits': torch.sigmoid(logits).detach().cpu(), 'scores': Score.detach().cpu()},
            'rmse': {'logits': torch.sigmoid(logits).detach().cpu(), 'scores': Score.detach().cpu()},
            'mae': {'logits': torch.sigmoid(logits).detach().cpu(), 'scores': Score.detach().cpu()}}
        train_logs.append(log)
    return aggregate_metrics(train_logs)


def set_random_seed(seed):
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def save_test_logs(test_logs,filename):
    converted_logs = {
        k: float(v) if isinstance(v, np.floating) else v
        for k, v in test_logs.items()
    }
    with open(filename, 'w') as f:
        json.dump(converted_logs, f, indent=4)

def main(configs):
    set_random_seed(0)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device: ", device)
    # new
    theme=f"IICE_PKT_mlm{configs.mlm}_ft{configs.ft}_{configs.modna}_fold{configs.target_fold}"
    
    save_dir = os.path.join(configs.model_save_dir, theme)
    os.makedirs(save_dir,exist_ok=True)
    writer = SummaryWriter(log_dir=save_dir)
    # 加载整个数据集
    dataset = IICE_PKT_Dataset(file_path=configs.data_path)
    
    total_size = len(dataset)
    student_ids = dataset.keys
    
    folds = []
    with open("/data/YCH/related_data/student_max200sequence_5groups.txt", "r") as f:
        lines = f.readlines()
        groups = [line.strip().split(",") for line in lines]
    s = []
    for i in groups:
        for j in i:
            s.append(j)

    
    # 进行十折交叉验证
    for fold_idx, test_student_ids in enumerate(groups):
         # 获取当前折的测试集索引
        test_indices = [i for i,sid in enumerate(student_ids) if sid in test_student_ids]
        # 剩余的索引作为训练+验证集
        valid_indices =[i for i,sid in enumerate(student_ids) if sid in groups[(fold_idx + 1) % 5] ]
        train_indices = [i for i in range(total_size) if i not in test_indices and i not in valid_indices]

        # # 将训练集和验证集按 8:1:1 比例划分
        # valid_size = len(train_valid_indices) // 10  # 验证集占 1/10
        # valid_indices = train_valid_indices[:valid_size]
        # train_indices = train_valid_indices[valid_size:]
        # 构建子集
        train_subset = torch.utils.data.Subset(dataset, train_indices)
        valid_subset = torch.utils.data.Subset(dataset, valid_indices)
        test_subset = torch.utils.data.Subset(dataset, test_indices)
        print("train_indices",train_indices)
        print("valid_indices",valid_indices)
        print("test_indices",test_indices)
        # 创建 DataLoader
        train_loader = torch.utils.data.DataLoader(train_subset, batch_size=configs.batch_size, shuffle=True)
        valid_loader = torch.utils.data.DataLoader(valid_subset, batch_size=configs.batch_size, shuffle=False)
        test_loader = torch.utils.data.DataLoader(test_subset, batch_size=configs.batch_size, shuffle=False)
        print("size of train, valid, test: ",len(train_subset),len(valid_subset),len(test_subset))
        
        # return
        folds.append((train_loader, valid_loader, test_loader))
    # 存储每一折的结果
    
    all_fold_results = []
    evaluate_metrics = ['loss','pred','acc','auc','rmse','mae']
    # 开始十折交叉验证循环
    for fold_idx, (train_loader, valid_loader, test_loader) in enumerate(folds):
        if fold_idx!=configs.target_fold:
            continue
        early_stopping = EarlyStopping(save_dir, patience=100, verbose=True)
        print(f"\n\n=== Fold {fold_idx + 1} ===")

        # 构建模型
        model = IICE(n_question=50,
                     hidden_dim=50,
                     seq_len=200,
                     problem_pebg_emb_dim=128*2,
                     code_embed_dim=768*2,
                     device=device,
                     lamda_val=0.4)
        model.to(device)
        model_name = type(model).__name__
        # 定义优化器和损失函数
        optimizer = torch.optim.Adam(model.parameters(), lr=configs.lr)        
        # scheduler=lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, verbose=True)
        # scheduler = lr_scheduler.StepLR(optimizer=optimizer, step_size=10, gamma=0.7,verbose=True)
        # scheduler = ReduceLROnPlateau(
        #     optimizer,          # 优化器
        #     mode='min',         # 监控验证损失，目标是最小化
        #     factor=0.1,         # 学习率降低因子（new_lr = lr * factor）
        #     patience=50,         # 容忍验证损失不下降的轮次数
        #     verbose=True,       # 打印学习率调整信息
        #     threshold=0.0001,   # 最小变化阈值（损失变化小于此值视为无改善）
        #     cooldown=0,         # 学习率调整后，等待的轮次
        #     min_lr=0,           # 学习率下限
        #     eps=1e-08,           # 学习率最小变化量
        # )
        loss_fn = torch.nn.BCEWithLogitsLoss(reduction='none')

        # 训练多个 epoch
        train_metrics_list = []
        valid_metrics_list = []
        test_metrics_list = []

        for epoch in tqdm(range(configs.epochs), desc=f"Training Fold {fold_idx + 1}"):
            train_logs = train_one_epoch(model, optimizer, loss_fn, train_loader, epoch, device, configs)
            train_metrics_list.append(train_logs)
            print('train: ', train_logs)

            valid_logs = evaluate(model, loss_fn, valid_loader, device, configs)
            valid_metrics_list.append(valid_logs)
            print('valid: ', valid_logs)

            valid_auc = -valid_logs['auc']
            early_stopping(valid_auc, epoch, model)

            test_logs = evaluate(model, loss_fn, test_loader, device, configs)
            test_metrics_list.append(test_logs)
            print('test: ', test_logs)
            
            for metric in evaluate_metrics:
                writer.add_scalar(f'{metric}/train', train_logs[metric], epoch)       # 自定义名称Loss/train,并可视化监控
                writer.add_scalar(f'{metric}/valid', valid_logs[metric], epoch)
                writer.add_scalar(f'{metric}/test',test_logs[metric],epoch)
            # scheduler.step(valid_auc)

            if early_stopping.early_stop:
                print("Early stopping")
                break

        # 加载最佳模型并评估测试集
        model_path = os.path.join(save_dir, f'{model_name}')  # save_path 是保存模型的目录
        state_dict = torch.load(model_path)
        print('best_epoch: ', state_dict['best_epoch'])
        print('val_loss: ', state_dict['val_loss'])

        # 加载状态字典到模型中
        model.load_state_dict(state_dict['state'])
        test_logs = evaluate(model, loss_fn, test_loader, device, configs)
        save_test_logs(test_logs,os.path.join(save_dir, f"test_logs_{test_logs['auc']:.5f}.json"))
   
        print(f'Fold {fold_idx + 1} Test evaluation: ', test_logs)
        pd.DataFrame(train_metrics_list).to_csv(os.path.join(save_dir ,  'train_metrics.csv'), index=False)
        pd.DataFrame(valid_metrics_list).to_csv(os.path.join(save_dir ,  'valid_metrics.csv'), index=False)
        pd.DataFrame(test_metrics_list).to_csv(os.path.join(save_dir ,  'test_metrics.csv'), index=False)
        # 保存该折结果
        all_fold_results.append(test_logs)
    
    # 打印所有折的平均指标
    avg_result = {}
    for key in all_fold_results[0].keys():
        avg_result[key] = np.mean([result[key] for result in all_fold_results])
        print(f"Average {key}: {avg_result[key]:.4f}")


if __name__ == "__main__":
    mlmtrain  = 5
    finetuning = "20-10"
    EMB_SOURCES= ['fc2_act']
    for MMM in ["fc2_act_codecls", "fc2_act_prompt", "fc2_act_pebg"]:
    # for MMM in ["both_postExtra_3fc_dense128","pebg_postExtra_3fc_dense128","prompt_postExtra_3fc_dense128"]: 
    # for MMM in ["pebg_postExtra_2fc_dense128"]:
        for first_stage in [0]:
            for second_stage in [0]:
                for EMB_SOURCE in EMB_SOURCES:
                    HID_DIM=768
                    if MMM in ['fc2_act_pebg']:
                        HID_DIM=128
                    # if EMB_SOURCE in ['fc2_act']:
                        # HID_DIM=128
                    # CES=f"three2one_beforeadd_fc/{MM}"
                    # MODEL_NAME=f"{MM}_three2one_beforeadd_fc_splitdataset"
                    MODEL_NAME=f"{MMM}-{first_stage}-{second_stage}"
                    for i in range(1):
                        parser = argparse.ArgumentParser()
                        parser.add_argument("--mlm", type=int, default=mlmtrain)
                        parser.add_argument("--ft", type=str, default=finetuning)
                        parser.add_argument("--EMB_SOURCE", type=str, default=EMB_SOURCE)
                        parser.add_argument("--modna", type=str, default=MODEL_NAME)
                        
                        parser.add_argument("--data_path", type=str, default=f"/data/YCH/process_4to_endpkl_model(three2one)/3part_simplified/{MODEL_NAME}/mlm{mlmtrain}_{EMB_SOURCE}.pkl")
                        parser.add_argument("--batch_size", type=int, default=32)
                        parser.add_argument("--model_save_dir", type=str, default="/data/YCH/result/three2one-tri-concat_response")
                        parser.add_argument("--lr", type=float, default=1e-3)
                        parser.add_argument("--epochs", type=int, default=200)
                        parser.add_argument("--target_fold", type=int, default=i)
                        args = parser.parse_args()
                        # exit(0)
                        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ':4096:8'
                        main(args)
        # export CUBLAS_WORKSPACE_CONFIG=:4096:8
    # mlmtrain=5
    # finetuning="15-3-1"
    # model_name = "use_end_of_fc"
    # # /data/YCH/process_4to_endpkl_model(codeemb)/binary/mlm5_ft15-3-1_use_end_of_fc.pkl
    # for fold_i in range(5):
    #     parser = argparse.ArgumentParser()
    #     parser.add_argument("--mlm", type=int, default=mlmtrain)
    #     parser.add_argument("--ft", type=str, default=finetuning)
    #     parser.add_argument("--modna", type=str, default=model_name)
    #     parser.add_argument("--data_path", type=str, default=f"/data/YCH/process_4to_endpkl_model(codeemb)/binary/mlm{mlmtrain}_ft{finetuning}_{model_name}.pkl")
    #     parser.add_argument("--batch_size", type=int, default=32)
    #     parser.add_argument("--model_save_dir", type=str, default="/data/YCH/result/codeemb-bin-new")
    #     parser.add_argument("--lr", type=float, default=1e-3)
    #     parser.add_argument("--epochs", type=int, default=300)
    #     parser.add_argument("--target_fold", type=int, default=fold_i)
    #     args = parser.parse_args()
    #     # exit(0)z
    #     os.environ["CUBLAS_WORKSPACE_CONFIG"] = ':4096:8'
    #     main(args)








