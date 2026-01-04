import os
import json
import shutil
import logging
import math
import copy
from statistics import mean, pstdev
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from datetime import datetime

from transformers import (
    RobertaTokenizer,
    RobertaModel,
    AutoConfig,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    AdamW,
    set_seed,
    TrainerCallback,
)
from transformers.modeling_outputs import SequenceClassifierOutput

# ========= 可配置区域 =========
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
DATA_CSV = "/data/YCH/process_1to_data/code_classify.csv"

NUM_LABELS = 2
MAX_LENGTH = 512

EPOCHS_STAGE1 = 10
LR_HEAD_STAGE1 = 1e-3
BATCH_SIZE_STAGE1 = 32
SAVE_STEPS_STAGE1 = 1000
EVAL_STEPS_STAGE1 = 1000

EPOCHS_STAGE2 = 3
LR_HEAD_STAGE2 = 5e-5
BATCH_SIZE_STAGE2 = 32
SAVE_STEPS_STAGE2 = 1000
EVAL_STEPS_STAGE2 = 1000

LOGGING_STEPS = 200
EARLY_STOP_PATIENCE = 3

N_SPLITS = 5  # 5 折交叉验证

OUTPUT_ROOT = f"/data/YCH/process_3to_finetuninged_model/cv_{N_SPLITS}fold/{EPOCHS_STAGE1}-{EPOCHS_STAGE2}/mlm5-2stage-cls2fc"
SEED = 42
FP16 = True
NUM_PROC = 8
# =================================

# ====== 日志配置 ======
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
os.makedirs(OUTPUT_ROOT, exist_ok=True)
log_file = os.path.join(OUTPUT_ROOT, f"train_log_{timestamp}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ====== 将 Trainer 的 on_log 输出并入当前 logger（不关闭 tqdm）======
class LogToPythonLogger(TrainerCallback):
    def __init__(self, logger):
        self.logger = logger

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        payload = {"step": state.global_step, "epoch": state.epoch}
        payload.update(logs)
        self.logger.info(f"[trainer_log] {json.dumps(payload, ensure_ascii=False)}")


# ====== 指标计算（含 AUC）======
def _softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )

    auc = float("nan")
    try:
        if logits.ndim == 2 and logits.shape[1] == 2:
            probs = _softmax(logits)[:, 1]
            auc = roc_auc_score(labels, probs)
        elif logits.ndim == 2 and logits.shape[1] > 2:
            probs = _softmax(logits)
            auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    except Exception:
        pass

    return {
        "accuracy": acc,
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        "auc": auc,
    }


def preprocess_function_builder(tokenizer, max_len):
    def _fn(examples):
        tokenized = tokenizer(
            examples["code"],
            truncation=True,
            max_length=max_len,
            padding="max_length",
        )
        tokenized["labels"] = examples["label"]
        return tokenized
    return _fn


# —— 统一保存权重 + tokenizer + config + training_args（并可复制日志）
def save_bundle(
    trainer: Trainer,
    out_dir: str,
    tokenizer: RobertaTokenizer,
    config,
    training_args: TrainingArguments,
    copy_log: bool = True,
    log_file_path: str = None,
):
    os.makedirs(out_dir, exist_ok=True)

    # 1) 权重（按 TrainingArguments.save_safetensors 决定 .safetensors 或 .bin）
    trainer.save_model(out_dir)

    # —— 如需强制额外导出 .bin，可取消注释以下三行 —— #
    # try:
    #     bin_path = os.path.join(out_dir, "pytorch_model.bin")
    #     torch.save({k: v.detach().cpu() for k, v in trainer.model.state_dict().items()}, bin_path)
    # except Exception as e:
    #     logging.warning(f"Failed to also save pytorch_model.bin: {e}")

    # 2) tokenizer
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)

    # 3) config
    if hasattr(config, "save_pretrained"):
        config.save_pretrained(out_dir)
    else:
        try:
            with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
                f.write(config.to_json_string())
        except Exception:
            pass

    # 4) 训练参数
    try:
        with open(os.path.join(out_dir, "training_args.json"), "w", encoding="utf-8") as f:
            f.write(training_args.to_json_string())
    except Exception:
        pass

    # 5) 复制当前日志
    if copy_log and log_file_path and os.path.isfile(log_file_path):
        try:
            shutil.copy2(log_file_path, os.path.join(out_dir, os.path.basename(log_file_path)))
        except Exception:
            pass


def save_best_and_epoch(trainer: Trainer, base_dir: str, tokenizer: RobertaTokenizer, config, args: TrainingArguments, epoch_prefix="epoch"):
    best_dir = os.path.join(base_dir, "best_model")
    save_bundle(trainer, best_dir, tokenizer, config, args, copy_log=True, log_file_path=log_file)

    epoch_tag = f"{epoch_prefix}{int(round(trainer.state.epoch))}" if trainer.state.epoch else f"{epoch_prefix}_unknown"
    epoch_dir = os.path.join(base_dir, epoch_tag)
    save_bundle(trainer, epoch_dir, tokenizer, config, args, copy_log=True, log_file_path=log_file)

    return best_dir, epoch_dir


class RobertaCLS2FC(nn.Module):
    def __init__(self, pretrained_dir: str, num_labels: int):
        super().__init__()
        self.config = AutoConfig.from_pretrained(pretrained_dir)
        self.roberta = RobertaModel.from_pretrained(pretrained_dir, config=self.config)
        hidden = self.config.hidden_size
        self.dropout = nn.Dropout(self.config.hidden_dropout_prob)
        self.fc1 = nn.Linear(hidden, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, num_labels)
        self.num_labels = num_labels
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        cls = outputs.last_hidden_state[:, 0, :]
        x = self.dropout(cls)
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        logits = self.fc2(x)
        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)
        return SequenceClassifierOutput(loss=loss, logits=logits)


# —— 单折训练（两阶段），返回该折验证集指标和最终 trainer —— #
def train_one_fold(train_ds, val_ds, fold_dir, tokenizer):
    # 每折单独设随机种子，保证可复现
    set_seed(SEED)

    model = RobertaCLS2FC(PRETRAINED_DIR, num_labels=NUM_LABELS)

    # ======== 阶段1：冻结编码器 ========
    for p in model.roberta.parameters():
        p.requires_grad = False
    head_params = list(model.fc1.parameters()) + list(model.fc2.parameters())
    optimizer_stage1 = AdamW(head_params, lr=LR_HEAD_STAGE1)

    args1 = TrainingArguments(
        output_dir=os.path.join(fold_dir, "stage1"),
        num_train_epochs=EPOCHS_STAGE1,
        per_device_train_batch_size=BATCH_SIZE_STAGE1,
        fp16=FP16,
        logging_steps=LOGGING_STEPS,
        evaluation_strategy="steps",
        eval_steps=EVAL_STEPS_STAGE1,
        save_steps=SAVE_STEPS_STAGE1,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=SEED,
        # 如想固定学习率：lr_scheduler_type="constant", warmup_steps=0,
    )
    trainer1 = Trainer(
        model=model,
        args=args1,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        optimizers=(optimizer_stage1, None),  # 让 Trainer 默认建线性调度器；若不想变，传自定义 scheduler
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE),
            LogToPythonLogger(logger),
        ],
    )
    logger.info(f"[Fold] 阶段1开始：{args1.output_dir}")
    trainer1.train()
    save_best_and_epoch(trainer1, args1.output_dir, tokenizer, model.config, args1)

    # ======== 阶段2：解冻编码器 ========
    for p in model.roberta.parameters():
        p.requires_grad = True
    optimizer_stage2 = AdamW(model.parameters(), lr=LR_HEAD_STAGE2)

    args2 = TrainingArguments(
        output_dir=os.path.join(fold_dir, "stage2"),
        num_train_epochs=EPOCHS_STAGE2,
        per_device_train_batch_size=BATCH_SIZE_STAGE2,
        fp16=FP16,
        logging_steps=LOGGING_STEPS,
        evaluation_strategy="steps",
        eval_steps=EVAL_STEPS_STAGE2,
        save_steps=SAVE_STEPS_STAGE2,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=SEED,
        # 如想固定学习率：lr_scheduler_type="constant", warmup_steps=0,
    )
    trainer2 = Trainer(
        model=model,
        args=args2,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        optimizers=(optimizer_stage2, None),
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE),
            LogToPythonLogger(logger),
        ],
    )
    logger.info(f"[Fold] 阶段2开始：{args2.output_dir}")
    trainer2.train()
    save_best_and_epoch(trainer2, args2.output_dir, tokenizer, model.config, args2)

    # —— 最终用该折验证集做评估（CV 不做 final fit）——
    eval_res = trainer2.evaluate(val_ds)
    logger.info(f"[Fold] 验证评估: {eval_res}")
    return eval_res, trainer2


def main():
    set_seed(SEED)
    logger.info("==== 开始训练（5 折交叉验证） ====")
    logger.info(f"日志文件保存到: {log_file}")

    tokenizer = RobertaTokenizer.from_pretrained(PRETRAINED_DIR)

    # 1) 读全量数据（未切分）
    raw_all = load_dataset("csv", data_files=DATA_CSV, split="train")

    # 2) 分层 K 折索引
    labels_np = np.array(raw_all["label"])
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # 3) 统一 tokenize（一次即可）
    preprocess_fn = preprocess_function_builder(tokenizer, MAX_LENGTH)
    tokenized_all = raw_all.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    tokenized_all.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # 4) 逐折训练
    fold_metrics = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels_np)), labels_np), start=1):
        fold_dir = os.path.join(OUTPUT_ROOT, f"fold_{fold_idx}")
        os.makedirs(fold_dir, exist_ok=True)

        train_ds = tokenized_all.select(train_idx.tolist())
        val_ds   = tokenized_all.select(val_idx.tolist())

        logger.info(f"====== Fold {fold_idx}/{N_SPLITS} | 训练样本: {len(train_ds)} | 验证样本: {len(val_ds)} ======")
        metrics, _ = train_one_fold(train_ds, val_ds, fold_dir, tokenizer)
        fold_metrics.append(metrics)

    # 5) 汇总 5 折指标
    keys = ["eval_loss", "eval_accuracy", "eval_precision_macro", "eval_recall_macro", "eval_f1_macro", "eval_auc"]
    summary = {}
    for k in keys:
        vals = [float(m.get(k, "nan")) for m in fold_metrics if k in m]
        if len(vals) > 0:
            summary[k + "_mean"] = mean(vals)
            summary[k + "_std"]  = pstdev(vals) if len(vals) > 1 else 0.0

    print("===== 5 折交叉验证汇总 =====")
    print(summary)
    logger.info(f"===== 5 折交叉验证汇总 ===== {summary}")

    # （可选，高风险泄漏：不建议在 CV 过程中做 final fit）
    # 如果你为了部署需要一个“最终模型”，建议在确定超参后，另开脚本用全量数据训练，
    # 指标不要复用这里的折内验证分数，而应使用独立评估或上线 A/B。
    logger.info("==== 训练完成 ====")


if __name__ == "__main__":
    main()
