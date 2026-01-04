import os
import csv
import time
import json
import logging
from typing import Tuple
import torch
import torch.nn as nn
from transformers import RobertaForSequenceClassification


import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    set_seed,
    RobertaForSequenceClassification,
    DataCollatorWithPadding,
)
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_utils import IntervalStrategy
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

# ========= 可配置区域 =========
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
DATA_CSV = "/data/YCH/process_1to_data/code_classify.csv"

NUM_LABELS = 2
MAX_LENGTH = 512

VAL_WITHIN_TRAIN = 0.1

EPOCHS_STAGE1 = 20
LR_HEAD_STAGE1 = 1e-3
BATCH_SIZE_STAGE1 = 32

EPOCHS_STAGE2 = 10
ENCODER_LR_STAGE2 = 5e-5
HEAD_LR_STAGE2 = 5e-5
BATCH_SIZE_STAGE2 = 32

# 训练日志频率与保存
TRAIN_LOGGING_STEPS = 1000  # ← 训练过程每 1000 step 记录一次到 train_logs.csv
SAVE_STRATEGY = "epoch"     # 每个 epoch 保存一次（可改为 "steps"）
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
OUTPUT_ROOT = f"/data/YCH/process_3to_finetuninged_model/code_emb/3fc_allinput/{EPOCHS_STAGE1}-{EPOCHS_STAGE2}/mlm5-2stage"
# =================================

# ---- 自定义分类头 ----

class TokenWiseClassifier(nn.Module):
    """
    对每个 token 做同一个小 MLP，输出 [B, L, C]
    """
    def __init__(self, config):
        super().__init__()
        H = config.hidden_size
        C = config.num_labels
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.fc1 = nn.Linear(H, H)
        self.fc2 = nn.Linear(H, H)
        self.out = nn.Linear(H, C)

    def forward(self, x):  # x: [B, L, H]
        x = self.dropout(x)
        x = torch.tanh(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        return self.out(x)  # [B, L, C]

class RobertaForSCPerToken(RobertaForSequenceClassification):
    """
    不做句向量池化，直接 token-wise 分类 -> 掩码 max 汇聚为句级 logits
    """
    def __init__(self, config):
        super().__init__(config)
        self.token_head = TokenWiseClassifier(config)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.roberta(input_ids, attention_mask=attention_mask, **kwargs)
        hidden = outputs.last_hidden_state                              # [B, L, H]
        token_logits = self.token_head(hidden)                          # [B, L, C]

        # 掩码 max：把 padding 位置的 logits 置为非常小，再在 L 维取最大
        very_neg = torch.finfo(token_logits.dtype).min
        mask = attention_mask.unsqueeze(-1).bool()                      # [B, L, 1]
        masked_logits = token_logits.masked_fill(~mask, very_neg)       # [B, L, C]
        logits = masked_logits.max(dim=1).values                        # [B, C]

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))
        return {"loss": loss, "logits": logits}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    # AUC (macro)：二分类直接用正类概率，多分类用 OVR 宏平均
    try:
        if logits.shape[1] == 2:
            probs = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
            auc = roc_auc_score(labels, probs)
        else:
            probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
            auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    except Exception:
        auc = float("nan")
    return {
        "accuracy": acc,
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        "auc_macro": auc
    }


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


def save_best_and_epoch(trainer: Trainer, base_dir: str, tokenizer, epoch_prefix="epoch") -> Tuple[str, str]:
    best_dir = os.path.join(base_dir, "best_model")
    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)

    epoch_val = trainer.state.epoch
    epoch_tag = f"{epoch_prefix}{int(round(epoch_val))}" if epoch_val is not None else f"{epoch_prefix}_unknown"
    epoch_dir = os.path.join(base_dir, epoch_tag)
    os.makedirs(epoch_dir, exist_ok=True)
    trainer.save_model(epoch_dir)
    tokenizer.save_pretrained(epoch_dir)
    return best_dir, epoch_dir


def setup_logging(log_dir: str, filename: str = "training.log") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("train_logger")
    logger.setLevel(logging.INFO)
    logger.handlers = []  # 防止重复添加

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(os.path.join(log_dir, filename))
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def bf16_supported() -> bool:
    return torch.cuda.is_available() and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()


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
    """每个 epoch 评估一次，写一行到 eval_logs.csv（包含 AUC）。
       兼容指标命名差异：accuracy/acc、auc/auc_macro 等。
    """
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
        """返回 metrics 中第一个存在的 key 的值，否则 None"""
        for k in candidates:
            if k in metrics:
                return metrics[k]
        return None

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        # 只在主进程记录
        if not ((getattr(args, "local_rank", -1) in (-1, 0)) and getattr(args, "process_index", 0) == 0):
            return

        # 统一映射：不论 compute_metrics 返回什么命名，最终都落到 header 里定义的键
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
        logging_strategy=IntervalStrategy.STEPS,  # 按 step 记录训练日志
        logging_steps=TRAIN_LOGGING_STEPS,        # 每 1000 step 记录一次
        evaluation_strategy=IntervalStrategy.EPOCH,  # 每个 epoch 评估一次
        save_strategy=SAVE_STRATEGY,              # 每个 epoch 保存（与早停配合）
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


def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    logger = setup_logging(OUTPUT_ROOT)

    logger.info("========== 启动训练 ==========")
    logger.info(f"预训练模型目录: {PRETRAINED_DIR}")
    logger.info(f"数据CSV: {DATA_CSV}")
    logger.info(f"输出根目录: {OUTPUT_ROOT}")

    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_DIR, use_fast=True)
    model = RobertaForSCPerToken.from_pretrained(
        PRETRAINED_DIR, num_labels=NUM_LABELS
    )

    if GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()
        logger.info("已启用 gradient checkpointing")

    # 数据载入与划分
    raw_all = load_dataset("csv", data_files=DATA_CSV, split="train")
    tv = raw_all.train_test_split(test_size=VAL_WITHIN_TRAIN, seed=SEED)
    train_ds = tv["train"]
    val_ds = tv["test"]

    preprocess_fn = preprocess_function_builder(tokenizer, MAX_LENGTH)
    train_ds = train_ds.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    val_ds = val_ds.map(preprocess_fn, batched=True, num_proc=NUM_PROC)

    columns = ["input_ids", "attention_mask", "labels"]
    train_ds.set_format(type="torch", columns=columns)
    val_ds.set_format(type="torch", columns=columns)

    data_collator = None
    if USE_DYNAMIC_PADDING:
        data_collator = DataCollatorWithPadding(
            tokenizer=tokenizer,
            pad_to_multiple_of=8 if FP16 else None
        )
        logger.info("使用动态 padding (DataCollatorWithPadding)")

    # 混合精度设置
    use_bf16 = (not FP16) and bf16_supported()
    use_fp16 = FP16 and not use_bf16
    logger.info(f"混合精度: bf16={use_bf16}, fp16={use_fp16}")

    # ===== 阶段 1：冻结编码器，只训练分类头 =====
    # ===== 阶段 1：冻结编码器，只训练 token_head（方案B） =====
    stage1_dir = os.path.join(OUTPUT_ROOT, "stage1")
    os.makedirs(stage1_dir, exist_ok=True)

    # 冻结编码器
    for p in model.roberta.parameters():
        p.requires_grad = False
    logger.info("阶段1：已冻结编码器参数，仅训练 token_head（Per-Token 方案）")

    # 【关键】只训练 token_head（而不是 classifier）
    if not hasattr(model, "token_head"):
        raise RuntimeError("当前模型不是方案B（Per-Token），未找到 token_head。")

    # 确保只有 token_head 的参数是可训练的（避免误绑）
    for n, p in model.named_parameters():
        if n.startswith("roberta."):
            continue  # 已冻结
        if n.startswith("token_head."):
            p.requires_grad = True
        else:
            p.requires_grad = False  # 比如 classifier.* 等，全部关掉

    head_params = list(model.token_head.parameters())
    optimizer_stage1 = AdamW(head_params, lr=LR_HEAD_STAGE1, weight_decay=WEIGHT_DECAY)

    # 可选：自检，确保优化器里确实有参数
    num_head = sum(p.numel() for p in head_params if p.requires_grad)
    num_all  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"[stage1] token_head trainable params: {num_head}, total trainable now: {num_all}")

    args1 = build_training_args(stage1_dir, EPOCHS_STAGE1, BATCH_SIZE_STAGE1, use_fp16, use_bf16)

    train_csv_logger1 = TrainCSVLogger(csv_path=os.path.join(stage1_dir, "train_logs.csv"), stage_name="stage1")
    eval_csv_logger1  = EvalCSVLogger(csv_path=os.path.join(stage1_dir, "eval_logs.csv"),  stage_name="stage1")

    trainer1 = Trainer(
        model=model,
        args=args1,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        data_collator=data_collator,
        optimizers=(optimizer_stage1, None),  # scheduler 交给 Trainer
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE),
                  train_csv_logger1, eval_csv_logger1],
    )

    logger.info("======== 阶段 1 开始训练 ========")
    trainer1.train()
    best1, epoch1 = save_best_and_epoch(trainer1, stage1_dir, tokenizer)
    logger.info(f"阶段 1 保存完成：best_dir={best1} | epoch_dir={epoch1}")
    
    # ===== 阶段 2：解冻编码器，训练全模型 =====
    stage2_dir = os.path.join(OUTPUT_ROOT, "stage2")
    os.makedirs(stage2_dir, exist_ok=True)

    logger.info("======== 阶段 2：解冻编码器，训练全模型 ========")
    for p in model.roberta.parameters():
        p.requires_grad = True

    # 分组学习率：encoder vs 其它（包含 token_head）
    encoder_params = []
    head_params_all = []
    for name, p in model.named_parameters():
        if name.startswith("roberta."):
            encoder_params.append(p)
        else:
            # 只加入仍然需要训练的头部参数
            if p.requires_grad or name.startswith("token_head."):
                head_params_all.append(p)

    optimizer_stage2 = AdamW(
        [
            {"params": encoder_params, "lr": ENCODER_LR_STAGE2, "weight_decay": WEIGHT_DECAY},
            {"params": head_params_all, "lr": HEAD_LR_STAGE2,    "weight_decay": WEIGHT_DECAY},
        ]
    )

    args2 = build_training_args(stage2_dir, EPOCHS_STAGE2, BATCH_SIZE_STAGE2, use_fp16, use_bf16)

    train_csv_logger2 = TrainCSVLogger(csv_path=os.path.join(stage2_dir, "train_logs.csv"), stage_name="stage2")
    eval_csv_logger2  = EvalCSVLogger(csv_path=os.path.join(stage2_dir, "eval_logs.csv"),  stage_name="stage2")

    trainer2 = Trainer(
        model=model,
        args=args2,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        data_collator=data_collator,
        optimizers=(optimizer_stage2, None),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE),
                  train_csv_logger2, eval_csv_logger2],
    )


    trainer2.train()
    best2, epoch2 = save_best_and_epoch(trainer2, stage2_dir, tokenizer)
    logger.info(f"阶段 2 保存完成：best_dir={best2} | epoch_dir={epoch2}")

    # ===== 训练+验证合并评估（注意：非独立测试集） =====
    full_train_val_ds = concatenate_datasets([train_ds, val_ds])
    logger.info("使用训练集 + 验证集评估模型（非最终测试指标，仅供参考）")
    eval_res = trainer2.evaluate(full_train_val_ds)
    logger.info("Final Eval on train+val: %s", json.dumps(eval_res, ensure_ascii=False, indent=2))

    logger.info("训练完成！各阶段 CSV 已分别写入 train_logs.csv 与 eval_logs.csv")


if __name__ == "__main__":
    main()
