# =================================
# three2one（PKL版，自动合成维度，无投影）
# - 仅从一个 PKL 读取：Code_token、attention_mask、prompt_emb、pebg_emb、Score_x
# - 两阶段微调（冻结头 -> 端到端）
# - 合成维度 = 实际拼接维度（或 sum），不做线性投影
# - 仅 second_fc_dim 可配置
# - 批量跑 4 个实验
# =================================

import os
import time
import csv
import json
import logging
from typing import Optional
import unicodedata
from collections import Counter
import hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import load_dataset, concatenate_datasets
from datasets import Dataset, concatenate_datasets
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from safetensors.torch import load_file, save_file
from scipy.special import softmax

from transformers import (
    set_seed,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    RobertaTokenizer,
    RobertaConfig,
    RobertaForSequenceClassification,
    AdamW,
    TrainerCallback,
    DefaultDataCollator,   # 修复：用于 data_collator
)
from transformers.modeling_outputs import SequenceClassifierOutput

# ========= 基础配置（按需改） =========
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
DATA_PKL       = "/data/YCH/related_data/filtered_with_pebg_att.pkl"   # pkl 需含：Code_token、attention_mask、prompt_emb、pebg_emb、Score_x
ALL_PKL = "/data/YCH/related_data/filtered_all_with_pebg_att.pkl"
# pkl 列名
PKL_INPUT_IDS_COL   = "code-token"
PKL_ATTENTION_COL   = "attention_mask"
PKL_PROMPT_COL      = "prompt-embedding"
PKL_PEBG_COL        = "pebg-embedding"
PKL_LABEL_COL       = "Score_x"

# 向量维度（按你数据实际改）
PROMPT_DIM = 768
PEBG_DIM   = 128   # 如果你的 pebg 是 300 维，这里改为 300

# 训练超参（与首版保持一致）
NUM_LABELS        = 3
VAL_WITHIN_TRAIN  = 0.1

EPOCHS_STAGE1     = 20
LR_HEAD_STAGE1    = 1e-3
BATCH_SIZE_STAGE1 = 32
SAVE_STEPS_STAGE1 = 1000
LOGGING_STEPS     = 200
EARLY_STOP_PATIENCE = 3

EPOCHS_STAGE2     = 5
LR_HEAD_STAGE2    = 5e-5
BATCH_SIZE_STAGE2 = 32
SAVE_STEPS_STAGE2 = 1000

SEED     = 42
FP16     = True
BF16     = False
NUM_PROC = 8  # 数据已是 id 序列，无需 tokenize，1 或 8 都可
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
DATA_CSV = "/data/YCH/process_1to_data/code_label_3.csv"
# DATA_CSV = "/data/YCH/process_1to_data/code_label_test_yx.csv"
TEST_CSV = "/data/YCH/process_1to_data/code_test_label_3.csv"  # 已有

MAX_LENGTH = 512

VAL_WITHIN_TRAIN = 0.1

EPOCHS_STAGE1 = 20
LR_HEAD_STAGE1 = 1e-3
BATCH_SIZE_STAGE1 = 32

EPOCHS_STAGE2 = 7
ENCODER_LR_STAGE2 = 5e-5
HEAD_LR_STAGE2 = 5e-5
BATCH_SIZE_STAGE2 = 16 

# 训练日志频率与保存
TRAIN_LOGGING_STEPS = 1000
SAVE_STRATEGY = "epoch"
EARLY_STOP_PATIENCE = 3

# 其他训练细节
SEED = 42
FP16 = True
NUM_PROC = 8
USE_DYNAMIC_PADDING = True
WARMUP_RATIO = 0.06
WEIGHT_DECAY = 0.01
GRAD_ACCUM = 1
DATALOADER_WORKERS = 4
MAX_GRAD_NORM = 1.0
METRIC_FOR_SAVE = "eval_auc_macro"  # 或 "eval_accuracy"
GRADIENT_CHECKPOINTING = False
# OUTPUT_ROOT = f"/data/YCH/process_3to_finetuninged_model/code_emb/3fc_splitdataset_everyepochs-yx_test/"
OUTPUT_ROOT = f"/data/YCH/process_3to_finetuninged_model/three2one/3fc_splitdataset_128_3part/"

# ============== 日志 ==============
def setup_logger(save_dir: str) -> logging.Logger:
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger("train_logger")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))

    fh = logging.FileHandler(os.path.join(save_dir, "train.log"), encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger

def bf16_supported() -> bool:
    """修复：原脚本引用了 bf16_supported()，未定义。"""
    if not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(0)
        return major >= 8  # Ampere+
    except Exception:
        return False


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple): logits = logits[0]
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)

    auc = float("nan")
    try:
        n_classes = logits.shape[1]
        probs = softmax(logits, axis=1)
        uniq = np.unique(labels)
        if n_classes == 2 and len(uniq) == 2:
            auc = roc_auc_score(labels, probs[:, 1])
        elif n_classes > 2:
            if len(uniq) == 2:  # 测试集中只出现两个类 -> 降级为二分类
                idx = list(uniq)
                auc = roc_auc_score((labels == idx[1]).astype(int), probs[:, idx][:, 1])
            elif len(uniq) > 2:
                auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro", labels=np.arange(n_classes))
    except Exception:
        pass

    return {"accuracy": acc, "precision_macro": p, "recall_macro": r, "f1_macro": f1, "auc_macro": auc}


# def compute_metrics(eval_pred):
#     logits, labels = eval_pred
#     if isinstance(logits, tuple): logits = logits[0]
#     preds = np.argmax(logits, axis=-1)
#     acc = accuracy_score(labels, preds)
#     p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
#     try:
#         auc = roc_auc_score(labels, logits[:, 1]) if logits.shape[1] == 2 \
#                 else roc_auc_score(labels, logits, multi_class="ovr", average="macro")
#     except ValueError:
#         auc = float("nan")
#     return {"accuracy": acc, "precision_macro": p, "recall_macro": r, "f1_macro": f1, "auc_macro": auc}

# ====== Side 合成（自动维度）======
class SideFusion(nn.Module):
    """
    mode="concat": 直接拼接（默认）
    mode="sum":    按元素相加（要求维度相等）
    返回张量的最后一维就是“合成后维度”（自动决定）
    修复点：prompt(768) 与 pebg(128) 先映射到统一 128，再 concat/sum
    """
    def __init__(self, mode: str = "concat"):
        super().__init__()
        assert mode in ("concat", "sum")
        self.mode = mode
        self.pebgfc = nn.Linear(128,128)
        self.gptfc = nn.Linear(768,128)

    def forward(self, prompt: Optional[torch.Tensor], pebg: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if prompt is None and pebg is None:
            return None
        if prompt is None: return self.pebgfc(pebg)
        if pebg   is None: return self.gptfc(prompt)
        if self.mode == "concat":
            # 修复：concat 映射后的 128+128=256
            return torch.cat([self.gptfc(prompt), self.pebgfc(pebg)], dim=-1)
        # sum：两路都变成 128 后再相加 => 128
        return self.gptfc(prompt)+ self.pebgfc(pebg)

# ====== 分类头（第二层隐藏维度可配）======
class RobertaConcatClassificationHead(nn.Module):
    """
    Dropout -> (可在 CLS 前拼接) -> extra_fc+tanH -> (可在此拼接) -> dense(second_fc_dim)+tanH -> Dropout -> out
    concat_at: "cls" | "post_extra"
    side_dim:  侧向量维度（自动得出）
    second_fc_dim: 倒数第二层隐藏维度（你唯一需要调的）
    """
    def __init__(self, config, side_dim: int, concat_at: str, second_fc_dim: int):
        super().__init__()
        assert concat_at in ("cls", "post_extra")
        self.concat_at = concat_at
        self.side_dim = side_dim
        self.second_fc_dim = second_fc_dim

        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        in_dim_extra = (config.hidden_size + side_dim) if (side_dim > 0 and concat_at == "cls") else config.hidden_size
        self.extra_fc = nn.Linear(in_dim_extra, 128)

        in_dim_dense = (128 + side_dim) if (side_dim > 0 and concat_at == "post_extra") else 128
        self.dense = nn.Linear(in_dim_dense, second_fc_dim)
        self.out_proj = nn.Linear(second_fc_dim, config.num_labels)

    def forward(self, sequence_output: torch.Tensor, side_fused: Optional[torch.Tensor] = None):
        x = sequence_output[:, 0, :]  # CLS
        x = self.dropout(x)
        if self.side_dim > 0 and self.concat_at == "cls":
            if side_fused is None:
                raise ValueError("concat_at='cls' 需提供 side_fused")
            x = torch.cat([x, side_fused], dim=-1)
        x = torch.tanh(self.extra_fc(x))
        if self.side_dim > 0 and self.concat_at == "post_extra":
            if side_fused is None:
                raise ValueError("concat_at='post_extra' 需提供 side_fused")
            x = torch.cat([x, side_fused], dim=-1)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)

class RobertaForSequenceClassificationThree2One(RobertaForSequenceClassification):
    """
    - codeemb = CLS
    - side_source: "none" | "prompt" | "pebg" | "both"
    - concat_at:   "cls" | "post_extra"
    - fusion:      "concat"（默认）或 "sum"（可选）
    - second_fc_dim: 倒数第二层隐藏维度
    """
    def __init__(self, config):
        super().__init__(config)
        self.concat_at     = getattr(config, "concat_at", "post_extra")
        self.side_source   = getattr(config, "side_source", "none")
        self.side_dim_prompt = getattr(config, "side_dim_prompt", 768)
        self.side_dim_pebg   = getattr(config, "side_dim_pebg", 128)
        self.fusion_mode     = getattr(config, "fusion_mode", "concat")
        self.second_fc_dim   = getattr(config, "second_fc_dim", config.hidden_size)

        self.fusion = SideFusion(mode=self.fusion_mode)

        # 修复：按融合后的实际维度设置 side_dim
        if self.side_source == "none":
            side_dim_effective = 0
        elif self.side_source in ("prompt", "pebg"):
            side_dim_effective = 128
        elif self.side_source == "both":
            side_dim_effective = 256 if self.fusion_mode == "concat" else 128
        else:
            raise ValueError(f"未知 side_source: {self.side_source}")

        self.classifier = RobertaConcatClassificationHead(
            config=config,
            side_dim=side_dim_effective,
            concat_at=self.concat_at,
            second_fc_dim=self.second_fc_dim,
        )
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        side_prompt=None,   # [B, PROMPT_DIM]
        side_pebg=None,     # [B, PEBG_DIM]
        **kwargs
    ):
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            **kwargs
        )
        sequence_output = outputs.last_hidden_state

        fused = None
        if self.side_source != "none":
            p_t  = side_prompt.float() if (side_prompt is not None) else None
            e_t  = side_pebg.float()   if (side_pebg   is not None) else None
            if self.side_source == "prompt":
                fused = self.fusion(p_t, None)
            elif self.side_source == "pebg":
                fused = self.fusion(None, e_t)
            elif self.side_source == "both":
                fused = self.fusion(p_t, e_t)

        logits = self.classifier(sequence_output, side_fused=fused)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))

        return SequenceClassifierOutput(
            loss=loss, logits=logits,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions,
        )

    # 修复：custom_inference 原先错放在分类头里
    @torch.no_grad()
    def custom_inference(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        side_prompt: Optional[torch.Tensor] = None,
        side_pebg: Optional[torch.Tensor] = None,
        **kwargs
    ):
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            **{k: v for k, v in kwargs.items() if k not in ("side_prompt", "side_pebg")}
        )
        seq = outputs.last_hidden_state
        cls = seq[:, 0, :]  # [B, hidden]

        fused = None
        if self.side_source != "none":
            p_t  = side_prompt.float() if (side_prompt is not None) else None
            e_t  = side_pebg.float()   if (side_pebg   is not None) else None
            if self.side_source == "prompt":
                fused = self.fusion(p_t, None)
            elif self.side_source == "pebg":
                fused = self.fusion(None, e_t)
            elif self.side_source == "both":
                fused = self.fusion(p_t, e_t)
        head = self.classifier
        x = cls
        if head.side_dim > 0 and head.concat_at == "cls":
            if fused is None:
                raise ValueError("concat_at='cls' 需提供 side_fused")
            x = torch.cat([x, fused], dim=-1)
        fc1_linear = head.extra_fc(x)
        fc1_act    = torch.tanh(fc1_linear)
        x2 = fc1_act
        if head.side_dim > 0 and head.concat_at == "post_extra":
            if fused is None:
                raise ValueError("concat_at='post_extra' 需提供 side_fused")
            x2 = torch.cat([x2, fused], dim=-1)
        fc2_linear = head.dense(x2)
        fc2_act    = torch.tanh(fc2_linear)
        logits     = head.out_proj(fc2_act)

        out = {
            "cls": cls,
            "fc1_linear": fc1_linear,
            "fc1_act": fc1_act,
            "fc2_linear": fc2_linear,
            "fc2_act": fc2_act,
            "logits": logits
        }
        return out

def save_best_and_epoch(trainer: Trainer, base_dir: str, tokenizer: RobertaTokenizer, epoch_prefix="epoch"):
    best_dir = os.path.join(base_dir, "best_model")
    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir); tokenizer.save_pretrained(best_dir)
    epoch_tag = f"{epoch_prefix}{int(round(trainer.state.epoch))}" if trainer.state.epoch else f"{epoch_prefix}_unknown"
    epoch_dir = os.path.join(base_dir, epoch_tag)
    os.makedirs(epoch_dir, exist_ok=True)
    trainer.save_model(epoch_dir); tokenizer.save_pretrained(epoch_dir)
    return best_dir, epoch_dir

# ====== 读取 PKL 为 HF Dataset ======
def load_hf_dataset_from_pkl(pkl_path: str) -> Dataset:
    df = pd.read_pickle(pkl_path)

    if PKL_LABEL_COL not in df.columns:
        raise ValueError(f"PKL 缺少标签列：{PKL_LABEL_COL}")
    def _to01(x):
        try: v = float(x); return 1 if v == 1.0 or v == 1 else 0
        except Exception: return int(x)
    df["labels"] = df[PKL_LABEL_COL].apply(_to01)

    for col in [PKL_INPUT_IDS_COL, PKL_ATTENTION_COL]:
        if col not in df.columns:
            raise ValueError(f"PKL 缺少列：{col}")
    df["input_ids"] = df[PKL_INPUT_IDS_COL]
    df["attention_mask"] = df[PKL_ATTENTION_COL]

    if PKL_PROMPT_COL in df.columns:
        def _to_prompt(arr):
            if arr is None: return np.zeros((PROMPT_DIM,), dtype=np.float32)
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 0: return np.zeros((PROMPT_DIM,), dtype=np.float32)
            if a.shape[-1] != PROMPT_DIM:
                raise ValueError(f"prompt 维度不匹配：期望 {PROMPT_DIM}，实得 {a.shape[-1]}")
            return a
        df["side_prompt"] = df[PKL_PROMPT_COL].apply(_to_prompt)

    if PKL_PEBG_COL in df.columns:
        def _to_pebg(arr):
            if arr is None: return np.zeros((PEBG_DIM,), dtype=np.float32)
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 0: return np.zeros((PEBG_DIM,), dtype=np.float32)
            if a.shape[-1] != PEBG_DIM:
                raise ValueError(f"pebg 维度不匹配：期望 {PEBG_DIM}，实得 {a.shape[-1]}")
            return a
        df["side_pebg"] = df[PKL_PEBG_COL].apply(_to_pebg)

    return Dataset.from_pandas(df, preserve_index=False)

def export_for_inference(hf_dir: str):
    """
    从 HF save_pretrained 产物读取 {roberta.*, classifier.*}，
    重命名成 {roberta.*, fc1.*, fc2.*, out.*}，写出 fc_model.safetensors
    """
    cand = ["model.safetensors", "pytorch_model.safetensors",
            "pytorch_model.bin", "model.bin"]

    ckpt = None
    for name in cand:
        p = os.path.join(hf_dir, name)
        if os.path.isfile(p):
            ckpt = p
            break
    if ckpt is None:
        raise FileNotFoundError(f"no weights in {hf_dir}; tried {cand}")

    # 2) 读取 state_dict
    if ckpt.endswith(".safetensors"):
        sd = load_file(ckpt)  # 正确读取 safetensors
    else:
        sd = torch.load(ckpt, map_location="cpu")

    # 兼容各种包装
    if isinstance(sd, dict) and "state" in sd and isinstance(sd["state"], dict):
        sd = sd["state"]
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]

    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}

    need = [
        "classifier.extra_fc.weight","classifier.extra_fc.bias",
        "classifier.dense.weight","classifier.dense.bias",
        "classifier.out_proj.weight","classifier.out_proj.bias",
    ]
    miss = [k for k in need if k not in sd]
    if miss:
        raise RuntimeError(f"缺少分类头权重: {miss} in {ckpt}")

    out = {k: v for k, v in sd.items() if k.startswith("roberta.")}
    out["fc1.weight"] = sd["classifier.extra_fc.weight"]
    out["fc1.bias"]   = sd["classifier.extra_fc.bias"]
    out["fc2.weight"] = sd["classifier.dense.weight"]
    out["fc2.bias"]   = sd["classifier.dense.bias"]
    out["out.weight"] = sd["classifier.out_proj.weight"]
    out["out.bias"]   = sd["classifier.out_proj.bias"]

    save_file(out, os.path.join(hf_dir, "fc_model.safetensors"))
    print(f"[export] using {os.path.basename(ckpt)} -> fc_model.safetensors  keys={len(out)}")


# ===== CSV 回调：分开写 train / eval =====
class TrainCSVLogger(TrainerCallback):
    """每 logging_steps 写一行训练日志到 train_logs.csv"""
    def __init__(self, csv_path: str, stage_name: str):
        self.csv_path = csv_path
        self.stage_name = stage_name
        self.header = ["stage", "step", "epoch", "loss", "learning_rate", "timestamp"]
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.header).writeheader()

    def on_log(self, args, state, control, logs=None, **kwargs):
        # 只记录训练步（不含 eval_ 前缀的日志）
        if logs is None or any(k.startswith("eval_") for k in logs.keys()):
            return
        if not ((getattr(args, "local_rank", -1) in (-1, 0)) and getattr(args, "process_index", 0) == 0):
            return
        row = {
            "stage": self.stage_name,
            "step": state.global_step,
            "epoch": logs.get("epoch", state.epoch),
            "loss": logs.get("loss", None),
            "learning_rate": logs.get("learning_rate", None),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }
        with open(self.csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.header).writerow(row)


class EvalCSVLogger(TrainerCallback):
    """每个 epoch 评估一次，写一行到 eval_logs.csv（包含 AUC）。"""
    def __init__(self, csv_path: str, stage_name: str):
        self.csv_path = csv_path
        self.stage_name = stage_name
        self.header = [
            "stage", "epoch", "step",
            "eval_loss", "eval_accuracy", "eval_precision_macro",
            "eval_recall_macro", "eval_f1_macro", "eval_auc_macro",
            "timestamp"
        ]
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.header).writeheader()

    @staticmethod
    def _first(metrics: dict, *candidates):
        for k in candidates:
            if k in metrics:
                return metrics[k]
        return None

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        # 只在主进程记录
        if not ((getattr(args, "local_rank", -1) in (-1, 0)) and getattr(args, "process_index", 0) == 0):
            return
        # 关键过滤：只认 eval_ 前缀。没有 eval_ 指标就直接返回
        if not any(k.startswith("eval_") for k in metrics.keys()):
            return
        row = {
            "stage": self.stage_name,
            "epoch": state.epoch,
            "step": state.global_step,
            "eval_loss": self._first(metrics, "eval_loss", "loss"),
            "eval_accuracy": self._first(metrics, "eval_accuracy", "accuracy", "eval_acc", "acc"),
            "eval_precision_macro": self._first(metrics, "eval_precision_macro", "precision_macro"),
            "eval_recall_macro": self._first(metrics, "eval_recall_macro", "recall_macro"),
            "eval_f1_macro": self._first(metrics, "eval_f1_macro", "f1_macro"),
            "eval_auc_macro": self._first(metrics, "eval_auc_macro", "auc_macro", "eval_auc", "auc"),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }

        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.header)
            writer.writerow(row)


# >>> NEW: 仅“每个 epoch 结束”对 TEST 集评估并写 CSV
class TestCSVLogger(TrainerCallback):
    """每个 epoch 结束，对独立测试集评估一次，写 test_logs.csv。"""
    def __init__(self, csv_path: str, stage_name: str):
        self.csv_path = csv_path
        self.stage_name = stage_name
        self.header = [
            "stage", "epoch", "step",
            "test_loss", "test_accuracy", "test_precision_macro",
            "test_recall_macro", "test_f1_macro", "test_auc_macro",
            "timestamp"
        ]
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.header).writeheader()
        # 外部注入
        self.trainer: Trainer = None
        self.test_dataset = None

    @staticmethod
    def _first(metrics: dict, *candidates):
        for k in candidates:
            if k in metrics:
                return metrics[k]
        return None

    def on_epoch_end(self, args, state, control, **kwargs):
        if not ((getattr(args, "local_rank", -1) in (-1, 0)) and getattr(args, "process_index", 0) == 0):
            return
        if self.trainer is None or self.test_dataset is None:
            return
        metrics = self.trainer.evaluate(
            eval_dataset=self.test_dataset,
            metric_key_prefix="test"   # 关键改动：加 test 前缀
        )

        row = {
            "stage": self.stage_name,
            "epoch": state.epoch,
            "step": state.global_step,
            "test_loss": self._first(metrics, "test_loss", "loss"),
            "test_accuracy": self._first(metrics, "test_accuracy", "accuracy"),
            "test_precision_macro": self._first(metrics, "test_precision_macro", "precision_macro"),
            "test_recall_macro": self._first(metrics, "test_recall_macro", "recall_macro"),
            "test_f1_macro": self._first(metrics, "test_f1_macro", "f1_macro"),
            "test_auc_macro": self._first(metrics, "test_auc_macro", "auc_macro"),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }

        with open(self.csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.header).writerow(row)

class SaveModelAtEpochCallback(TrainerCallback):
    """每个 epoch 结束时保存模型"""
    def __init__(self, tokenizer, base_dir, stage_num, save_epochs=[10, 15], code_txt_lst=None, ):
        self.tokenizer = tokenizer
        self.base_dir = base_dir
        self.save_epochs = save_epochs
        self.code_txt_lst = code_txt_lst
        self.cached_batches = None  # 以 batch 形式缓存 inputs
        self.stage_num = stage_num

    def cache_inputs(self, max_length=512, batch_size=8):
        """预处理并缓存 inputs"""
        if self.code_txt_lst is None:
            raise ValueError("code_txt_lst is None, cannot cache inputs")
        if self.tokenizer is None:
            raise ValueError("tokenizer is None, cannot cache inputs")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # 预处理所有文本
        batched_inputs = []

        # 分批处理文本
        for i in range(0, len(self.code_txt_lst), batch_size):
            batch_texts = self.code_txt_lst[i:i+batch_size]
            
            # 批量 tokenization
            batch_inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
                padding="max_length",
                return_attention_mask=True
            )
            
            # 存储整个 batch
            batch_inputs_device = {
                "input_ids": batch_inputs["input_ids"].to(device),
                "attention_mask": batch_inputs["attention_mask"].to(device)
            }
            batched_inputs.append(batch_inputs_device)
        
        self.cached_batches = batched_inputs
        return batched_inputs

    def on_epoch_end(self, args, state, control, model=None, tokenizer=None, **kwargs):
        epoch = int(state.epoch)
        if epoch in self.save_epochs:
            self.save_code_embeddings(model, epoch)

    def save_code_embeddings(
        self,
        model,
        epoch: int,
        shard_every: int = 1000,                 # 每多少个 batch 存一片
        keep_keys=("cls", "fc1_linear", "fc1_act", "fc2_linear", "fc2_act"),# 只保留这些 key
        use_half: bool = True                   # 半精度存储，显存减半
    ):
        """
        窗口式在 GPU 累积少量 batch 的指定层 embedding，达到 shard_every 就分片落盘并清空，
        最终合并成一个与原来一致的单文件：stage{stage_num}_code_embeddings.pth
        """
        import gc
        model_dir = os.path.join(self.base_dir, f"epoch_{epoch}")
        os.makedirs(model_dir, exist_ok=True)
        shard_dir = os.path.join(model_dir, f"stage{self.stage_num}_emb_shards")
        os.makedirs(shard_dir, exist_ok=True)

        # 确保缓存好的 batch
        if self.cached_batches is None:
            self.cache_inputs()

        device = next(model.parameters()).device
        was_training = model.training
        model.eval()

        use_cuda = torch.cuda.is_available() and (device.type == "cuda")
        amp_dtype = torch.float16 if (use_cuda and use_half) else torch.float32

        all_embeddings = []  # 窗口式缓存，定期清空
        shard_idx = 0

        with torch.inference_mode():
            # 自动混精上下文
            ctx = torch.cuda.amp.autocast(dtype=amp_dtype) if (use_cuda and use_half) else torch.autocast("cpu", enabled=False)
            with ctx:
                for b, batch_inputs in enumerate(self.cached_batches):
                    batch_cuda = {k: v.to(device, non_blocking=True) for k, v in batch_inputs.items()}

                    # 修复：当需要 side 向量时提供 0 占位，避免 concat 分支报错
                    side_kwargs = {}
                    if getattr(model, "side_source", "none") in ("prompt", "both"):
                        side_kwargs["side_prompt"] = torch.zeros(batch_cuda["input_ids"].size(0), PROMPT_DIM, device=device, dtype=torch.float32)
                    if getattr(model, "side_source", "none") in ("pebg", "both"):
                        side_kwargs["side_pebg"] = torch.zeros(batch_cuda["input_ids"].size(0), PEBG_DIM, device=device, dtype=torch.float32)

                    outputs = model.custom_inference(**batch_cuda, **side_kwargs)

                    filtered = {}
                    for k in keep_keys:
                        t = outputs[k].detach()
                        if use_half and t.is_floating_point():
                            t = t.to(torch.float16) if t.dtype != torch.float16 else t
                        filtered[k] = t

                    all_embeddings.append(filtered)

                    del outputs, batch_cuda
                    if use_cuda:
                        torch.cuda.empty_cache()

                    if (b + 1) % shard_every == 0:
                        shard_path = os.path.join(shard_dir, f"shard_{shard_idx:05d}.pt")
                        torch.save(all_embeddings, shard_path)
                        del all_embeddings
                        all_embeddings = []
                        shard_idx += 1
                        if use_cuda:
                            torch.cuda.empty_cache()
                        gc.collect()

                if len(all_embeddings) > 0:
                    shard_path = os.path.join(shard_dir, f"shard_{shard_idx:05d}.pt")
                    torch.save(all_embeddings, shard_path)
                    del all_embeddings
                    if use_cuda:
                        torch.cuda.empty_cache()
                    gc.collect()

        # 合并分片
        final_list = []
        for fname in sorted(os.listdir(shard_dir)):
            if not fname.endswith(".pt"):
                continue
            part = torch.load(os.path.join(shard_dir, fname), map_location="cuda" if use_cuda else "cpu")
            final_list.extend(part)
            del part
            if use_cuda:
                torch.cuda.empty_cache()

        final_path = os.path.join(model_dir, f"code_embeddings.pth")
        torch.save(final_list, final_path)
        del final_list
        if use_cuda:
            torch.cuda.empty_cache()
        gc.collect()

        # 保存模型与导出
        model.save_pretrained(model_dir)
        self.tokenizer.save_pretrained(model_dir)
        export_for_inference(model_dir)

        print(f"Stage {self.stage_num}: Epoch {epoch} model saved at {model_dir}")
        print(f"Embeddings merged to: {final_path}")

def build_training_args(
    out_dir: str,
    epochs: int,
    per_device_bs: int,
    fp16: bool,
    bf16: bool,
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=per_device_bs,
        fp16=fp16,
        bf16=bf16,
        logging_strategy="steps",               # 修复：避免 IntervalStrategy 未导入
        logging_steps=TRAIN_LOGGING_STEPS,      # 每 1000 step 记录一次
        evaluation_strategy="epoch",            # 每个 epoch 评估一次（验证集）
        save_strategy=SAVE_STRATEGY,            # 每个 epoch 保存（与早停配合）
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=METRIC_FOR_SAVE,
        greater_is_better=True,
        report_to="none",
        seed=SEED,
        lr_scheduler_type="linear",
        warmup_ratio=WARMUP_RATIO,
        gradient_accumulation_steps=GRAD_ACCUM,
        dataloader_num_workers=DATALOADER_WORKERS,
        max_grad_norm=MAX_GRAD_NORM,
        dataloader_pin_memory=True,
    )
def preprocess_function_builder(tokenizer, max_len):
    def _fn(examples):
        tokenized = tokenizer(
            examples["code"],
            truncation=True,
            max_length=max_len,
            padding=False,  # 动态 padding 用 DataCollator 控制
        )
        tokenized["labels"] = examples["label"]
        return tokenized
    return _fn
def main():
    # ========= 基础准备 =========
    set_seed(SEED)
    base_out = OUTPUT_ROOT
    os.makedirs(base_out, exist_ok=True)
    logger = setup_logger(base_out)

    # 小工具：token-ids 规范化（按有效长度裁切）、code 规范化与哈希
    def normalize_ids(ids, attn=None, pad_id=None):
        arr = np.asarray(ids, dtype=np.int64)
        if attn is not None:
            alen = int(np.asarray(attn, dtype=np.int64).sum())
            arr = arr[:alen]
        elif pad_id is not None:
            i = len(arr)
            while i > 0 and arr[i - 1] == pad_id:
                i -= 1
            arr = arr[:i]
        return tuple(arr.tolist())

    def normalize_code(text: str) -> str:
        if text is None:
            return ""
        t = text.replace("\r\n", "\n").replace("\r", "\n")
        t = unicodedata.normalize("NFC", t)
        t = "\n".join([ln.rstrip() for ln in t.split("\n")]).strip("\n")
        return t

    def code_hash(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    # ========= 1) 从 PKL 读取 train/val =========
    logger.info(f"从 PKL 加载：{DATA_PKL}")
    if not os.path.isfile(DATA_PKL):
        raise FileNotFoundError(f"找不到 PKL 文件：{DATA_PKL}")
    try:
        df_all_trainval = pd.read_pickle(DATA_PKL)
    except Exception as e:
        raise RuntimeError(f"读取 PKL 失败：{type(e).__name__}: {e}")

    # 列检查
    required_cols = [PKL_INPUT_IDS_COL, PKL_ATTENTION_COL, PKL_PROMPT_COL, PKL_PEBG_COL, PKL_LABEL_COL]
    miss = [c for c in required_cols if c not in df_all_trainval.columns]
    if miss:
        raise ValueError(f"PKL 缺少必要列：{miss}；现有列：{list(df_all_trainval.columns)}")

    # 维度检查（严格一次就够）
    def _check_vec(name, want_dim):
        arr0 = df_all_trainval[name].iloc[0]
        if arr0 is None or np.asarray(arr0).ndim == 0 or np.asarray(arr0).shape[-1] != want_dim:
            raise ValueError(f"{name} 维度不匹配：期望 {want_dim}，首样本 shape={np.asarray(arr0).shape if arr0 is not None else None}")
    _check_vec(PKL_PROMPT_COL, PROMPT_DIM)
    _check_vec(PKL_PEBG_COL, PEBG_DIM)

    # 学生级切分（若无则条目级随机）
    CAND_SUBJ_COLS = ["SubjectID"]
    subj_col = next((c for c in CAND_SUBJ_COLS if c in df_all_trainval.columns), None)
    if subj_col:
        rng = np.random.RandomState(SEED)
        sid_list = df_all_trainval[subj_col].drop_duplicates().tolist()
        rng.shuffle(sid_list)
        n_val = max(1, int(round(len(sid_list) * VAL_WITHIN_TRAIN)))
        val_sid = set(sid_list[:n_val])
        train_sid = set(sid_list[n_val:])
        df_train = df_all_trainval[df_all_trainval[subj_col].isin(train_sid)].copy()
        df_val   = df_all_trainval[df_all_trainval[subj_col].isin(val_sid)].copy()
    else:
        logger.warning("PKL 未找到学生ID列，将使用条目级随机切分验证集（可能轻微泄漏）。")
        m = len(df_all_trainval)
        idx = np.arange(m); rng = np.random.RandomState(SEED); rng.shuffle(idx)
        n_val = max(1, int(round(m * VAL_WITHIN_TRAIN)))
        val_idx = set(idx[:n_val].tolist())
        df_train = df_all_trainval.iloc[[i for i in range(m) if i not in val_idx]].copy()
        df_val   = df_all_trainval.iloc[[i for i in range(m) if i in val_idx   ]].copy()

    if df_train.empty or df_val.empty:
        raise ValueError(f"训练/验证切分为空：train={len(df_train)} val={len(df_val)}")
    logger.info(f"训练/验证样本数：train={len(df_train)}  val={len(df_val)}")

    # 构建 HF Dataset（直接用 PKL 中现成列）
    def _labels_to_int(x):
        v = float(x)
        if v == 0:
            return 0
        elif v == 1:
            return 2
        elif 0 < v < 1:
            return 1
        else:
            raise ValueError(f"Unexpected label value: {x}")

    def to_hfds_from_pkl(df_):
        return Dataset.from_dict({
            "input_ids":      df_[PKL_INPUT_IDS_COL].tolist(),
            "attention_mask": df_[PKL_ATTENTION_COL].tolist(),
            "labels":         df_[PKL_LABEL_COL].map(_labels_to_int).tolist(),
            "side_prompt":    df_[PKL_PROMPT_COL].tolist(),
            "side_pebg":      df_[PKL_PEBG_COL].tolist(),
        })
    train_ds = to_hfds_from_pkl(df_train)
    val_ds   = to_hfds_from_pkl(df_val)

    # ========= 2) 为测试集构建“token 优先 + code 兜底”的查找表（来自 ALL_PKL） =========
    if not os.path.isfile(ALL_PKL):
        raise FileNotFoundError(f"找不到 ALL_PKL 文件：{ALL_PKL}")
    df_all = pd.read_pickle(ALL_PKL)

    tokenizer = RobertaTokenizer.from_pretrained(PRETRAINED_DIR)
    pad_id = tokenizer.pad_token_id

    # 推断 PKL 的有效长度（众数，用于 test 的 max_length）
    eff_lens = []
    for _, r in df_all.iterrows():
        am = r.get(PKL_ATTENTION_COL, None)
        if am is not None:
            eff_lens.append(int(np.asarray(am, dtype=np.int64).sum()))
    PKL_EFF_MAXLEN = Counter(eff_lens).most_common(1)[0][0] if eff_lens else MAX_LENGTH

    # 以“有效序列”为 key 的 token 字典
    side_by_ids = {}
    for _, row in df_all.iterrows():
        key = normalize_ids(row[PKL_INPUT_IDS_COL], row.get(PKL_ATTENTION_COL, None), pad_id)
        if key not in side_by_ids:
            side_by_ids[key] = {
                "prompt": np.asarray(row[PKL_PROMPT_COL], dtype=np.float32).tolist(),
                "pebg":   np.asarray(row[PKL_PEBG_COL],   dtype=np.float32).tolist(),
            }

    # 可选：code 兜底字典（若 ALL_PKL 有 code 列）
    CODE_COL = "code"
    side_by_code, collisions = {}, Counter()
    if CODE_COL in df_all.columns:
        for _, row in df_all.iterrows():
            norm = normalize_code(row[CODE_COL])
            keyc = code_hash(norm)
            if keyc not in side_by_code:
                side_by_code[keyc] = {
                    "prompt": np.asarray(row[PKL_PROMPT_COL], dtype=np.float32).tolist(),
                    "pebg":   np.asarray(row[PKL_PEBG_COL],   dtype=np.float32).tolist(),
                }
            else:
                collisions[keyc] += 1

    logger.info(f"pad_id={pad_id}, PKL_EFF_MAXLEN(inferred)={PKL_EFF_MAXLEN}, test.max_length={PKL_EFF_MAXLEN}")
    logger.info(f"Tokenizer for test: {PRETRAINED_DIR}")

    # ========= 3) 加载测试 CSV → tokenize（与 PKL 有效长度对齐）→ 混合匹配补侧向量 =========
    if not os.path.isfile(TEST_CSV):
        raise FileNotFoundError(f"找不到测试CSV：{TEST_CSV}")
    raw_test = load_dataset("csv", data_files=TEST_CSV, split="train")

    def preprocess_test(examples):
        enc = tokenizer(
            examples["code"],
            truncation=True,
            max_length=int(PKL_EFF_MAXLEN),
            padding=False,
            return_attention_mask=True,
        )
        enc["labels"] = examples["label"]
        return enc
    test_tokenized = raw_test.map(preprocess_test, batched=True, num_proc=NUM_PROC)

    def add_side_or_flag_hybrid(examples):
        inp  = examples.get("input_ids", [])
        ams  = examples.get("attention_mask", [None] * len(inp))
        codes = examples["code"]

        sp_list, se_list, ok = [], [], []
        for ids, am, code in zip(inp, ams, codes):
            matched = False
            # 1) token（去 padding）优先
            key_ids = normalize_ids(ids, am, pad_id)
            side = side_by_ids.get(key_ids)
            if side is not None:
                sp_list.append(side["prompt"]); se_list.append(side["pebg"]); ok.append(True); matched = True
            # 2) 兜底：code 匹配
            if (not matched) and side_by_code:
                keyc = code_hash(normalize_code(code))
                side = side_by_code.get(keyc)
                if side is not None:
                    sp_list.append(side["prompt"]); se_list.append(side["pebg"]); ok.append(True); matched = True
            if not matched:
                sp_list.append(None); se_list.append(None); ok.append(False)
        return {"side_prompt": sp_list, "side_pebg": se_list, "_matched": ok}

    test_with_side = test_tokenized.map(add_side_or_flag_hybrid, batched=True, num_proc=NUM_PROC)

    n_all = len(test_with_side)
    test_matched = test_with_side.filter(lambda m: m is True, input_columns=["_matched"])
    n_matched = len(test_matched)
    n_miss = n_all - n_matched
    if n_miss > 0:
        debug_dir = os.path.join(base_out, "test_miss_debug"); os.makedirs(debug_dir, exist_ok=True)
        miss_rows = test_with_side.filter(lambda m: m is False, input_columns=["_matched"])
        head_n = min(200, len(miss_rows))
        try:
            miss_df = pd.DataFrame({
                "code": miss_rows["code"][:head_n],
                "label": miss_rows["label"][:head_n],
                "input_ids_head10": [row[:10] for row in miss_rows["input_ids"][:head_n]],
                "input_len": [len(row) for row in miss_rows["input_ids"][:head_n]],
            })
            miss_df.to_csv(os.path.join(debug_dir, "unmatched_test_samples_preview.csv"), index=False)
        except Exception:
            pass
        logger.warning(f"[测试集匹配] 总样本={n_all}，匹配到侧向量={n_matched}，未匹配={n_miss}。预览写入 {debug_dir}/unmatched_test_samples_preview.csv")
    if n_matched == 0:
        raise RuntimeError("测试集 0 条样本匹配到侧向量；请检查 tokenizer/截断/code 规范化是否一致。")
    if sum(collisions.values()) > 0:
        logger.warning(f"[code键冲突] 有 {sum(collisions.values())} 次同文多样本；默认取首次出现的侧向量。")

    test_ds = test_matched.remove_columns(["_matched"])

    # ========= 4) DataCollator（动态 padding） =========
    from transformers import DataCollatorWithPadding
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8 if (FP16 and torch.cuda.is_available()) else None
    )
    # 避免强制 type="torch"，让 collator 处理不等长序列
    columns = ["input_ids", "attention_mask", "labels", "side_prompt", "side_pebg"]
    train_ds.set_format(columns=columns)
    val_ds.set_format(columns=columns)
    test_ds.set_format(columns=columns)

    # ========= 5) 实验配置 =========
    EXPERIMENTS = [
        dict(name="prompt_postExtra_2fc_dense128", side_source="prompt", concat_at="post_extra", fusion_mode="concat", second_fc_dim=128),
        dict(name="pebg_postExtra_2fc_dense128",   side_source="pebg",   concat_at="post_extra", fusion_mode="concat", second_fc_dim=128),
        dict(name="both_postExtra_2fc_dense128",   side_source="both",   concat_at="post_extra", fusion_mode="concat", second_fc_dim=128),
    ]

    # 混合精度
    use_bf16 = (not FP16) and bf16_supported()
    use_fp16 = FP16 and not use_bf16
    logger.info(f"混合精度: bf16={use_bf16}, fp16={use_fp16}")

    # （可选）保存中间层 embedding 用原始代码文本（若需要）
    try:
        dataset_for_txt = pd.read_pickle("/data/YCH/related_data/csedm_dataset.pkl")
        code_txt_lst = dataset_for_txt['Code'].tolist()
    except Exception:
        code_txt_lst = None

    # ========= 6) 逐实验训练 & 评测 =========
    for exp in EXPERIMENTS:
        out_dir = os.path.join(base_out, exp["name"]); os.makedirs(out_dir, exist_ok=True)
        logger.info(f"=== 开始实验：{exp['name']} ===")

        # 配置与模型
        config = RobertaConfig.from_pretrained(PRETRAINED_DIR)
        config.num_labels      = NUM_LABELS
        config.concat_at       = exp["concat_at"]
        config.side_source     = exp["side_source"]
        config.side_dim_prompt = PROMPT_DIM
        config.side_dim_pebg   = PEBG_DIM
        config.fusion_mode     = exp["fusion_mode"]
        config.second_fc_dim   = exp["second_fc_dim"]

        model = RobertaForSequenceClassificationThree2One.from_pretrained(PRETRAINED_DIR, config=config)

        # ===== 阶段 1：冻结编码器，仅训分类头 =====
        stage1_dir = os.path.join(OUTPUT_ROOT, exp["name"], "stage1"); os.makedirs(stage1_dir, exist_ok=True)
        for p in model.roberta.parameters():
            p.requires_grad = False
        logger.info("阶段1：已冻结编码器参数，仅训练分类头")

        head_params = list(model.classifier.parameters())
        optimizer_stage1 = AdamW(head_params, lr=LR_HEAD_STAGE1, weight_decay=WEIGHT_DECAY)
        args1 = build_training_args(stage1_dir, EPOCHS_STAGE1, BATCH_SIZE_STAGE1, use_fp16, use_bf16)

        train_csv_logger1 = TrainCSVLogger(csv_path=os.path.join(stage1_dir, "train_logs.csv"), stage_name="stage1")
        eval_csv_logger1  = EvalCSVLogger(csv_path=os.path.join(stage1_dir, "eval_logs.csv"),  stage_name="stage1")
        test_csv_logger1  = TestCSVLogger(csv_path=os.path.join(stage1_dir, "test_logs.csv"),  stage_name="stage1")
        save_model_cb1    = SaveModelAtEpochCallback(tokenizer, stage1_dir, stage_num=1, save_epochs=[5, 10, 20], code_txt_lst=code_txt_lst)
        trainer1 = Trainer(
            model=model,
            args=args1,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
            data_collator=data_collator,
            optimizers=(optimizer_stage1, None),
            callbacks=[train_csv_logger1, eval_csv_logger1, test_csv_logger1, save_model_cb1],
        )
        test_csv_logger1.trainer = trainer1
        test_csv_logger1.test_dataset = test_ds

        logger.info("======== 阶段 1 开始训练 ========")
        trainer1.train()
        best1, epoch1 = save_best_and_epoch(trainer1, stage1_dir, tokenizer)
        logger.info(f"阶段 1 保存完成：best_dir={best1} | epoch_dir={epoch1}")

        # ===== 阶段 2：解冻编码器，端到端微调（从若干 epoch 的 ckpt 继续） =====
        for EPOCH in [5, 10, 20]:
            stage2_dir = os.path.join(OUTPUT_ROOT, exp["name"], f"stage2_epoch{EPOCH}"); os.makedirs(stage2_dir, exist_ok=True)
            best_model = os.path.join(stage1_dir, f"epoch_{EPOCH}")

            model = RobertaForSequenceClassificationThree2One.from_pretrained(best_model, num_labels=NUM_LABELS)
            logger.info("======== 阶段 2：解冻编码器，训练全模型 ========")
            for p in model.roberta.parameters():
                p.requires_grad = True

            encoder_params, head_params = [], []
            for name, p in model.named_parameters():
                (encoder_params if name.startswith("roberta.") else head_params).append(p)

            optimizer_stage2 = AdamW(
                [{"params": encoder_params, "lr": ENCODER_LR_STAGE2, "weight_decay": WEIGHT_DECAY},
                 {"params": head_params,    "lr": HEAD_LR_STAGE2,    "weight_decay": WEIGHT_DECAY}]
            )
            args2 = build_training_args(stage2_dir, EPOCHS_STAGE2, BATCH_SIZE_STAGE2, use_fp16, use_bf16)

            train_csv_logger2 = TrainCSVLogger(csv_path=os.path.join(stage2_dir, "train_logs.csv"), stage_name="stage2")
            eval_csv_logger2  = EvalCSVLogger(csv_path=os.path.join(stage2_dir, "eval_logs.csv"),  stage_name="stage2")
            test_csv_logger2  = TestCSVLogger(csv_path=os.path.join(stage2_dir, "test_logs.csv"),  stage_name="stage2")
            save_model_cb2    = SaveModelAtEpochCallback(tokenizer, stage2_dir, stage_num=2, save_epochs=[3, 5, 7], code_txt_lst=code_txt_lst)

            trainer2 = Trainer(
                model=model,
                args=args2,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                compute_metrics=compute_metrics,
                data_collator=data_collator,
                optimizers=(optimizer_stage2, None),
                callbacks=[train_csv_logger2, eval_csv_logger2, test_csv_logger2, save_model_cb2],
            )
            test_csv_logger2.trainer = trainer2
            test_csv_logger2.test_dataset = test_ds

            trainer2.train()
            best2, epoch2 = save_best_and_epoch(trainer2, stage2_dir, tokenizer)
            logger.info(f"阶段 2 保存完成：best_dir={best2} | epoch_dir={epoch2}")

        logger.info("该实验训练完成！已写入：train_logs.csv / eval_logs.csv / test_logs.csv")

    logger.info("所有实验完成。")


if __name__ == "__main__":
    main()