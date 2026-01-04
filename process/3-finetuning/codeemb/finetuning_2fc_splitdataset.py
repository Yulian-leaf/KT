import os
import logging
import json
import shutil
import csv  # <<< NEW
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset, concatenate_datasets
from typing import Optional

from transformers import (
    RobertaTokenizer,
    RobertaModel,
    AutoConfig,
    AutoConfig,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    AdamW,
    set_seed,
    TrainerCallback,
)
from transformers.modeling_outputs import SequenceClassifierOutput
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score
from datetime import datetime
import time
# ========= 可配置区域 =========
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
DATA_CSV = "/data/YCH/process_1to_data/code_label.csv"
TEST_CSV = "/data/YCH/process_1to_data/code_label_test.csv"
NUM_LABELS = 2
MAX_LENGTH = 512
VAL_WITHIN_TRAIN = 0.1

EPOCHS_STAGE1 = 20
LR_HEAD_STAGE1 = 1e-3
BATCH_SIZE_STAGE1 = 32
SAVE_STEPS_STAGE1 = 1000
EVAL_STEPS_STAGE1 = 1000
LOGGING_STEPS = 200
EARLY_STOP_PATIENCE = 3

EPOCHS_STAGE2 = 10
LR_HEAD_STAGE2 = 5e-5
BATCH_SIZE_STAGE2 = 32
SAVE_STEPS_STAGE2 = 1000
EVAL_STEPS_STAGE2 = 1000

OUTPUT_ROOT = f"/data/YCH/process_3to_finetuninged_model/firstfreeze_secondtot_splitdataset/"

SEED = 42
FP16 = True
NUM_PROC = 8

# >>> NEW: 测试评估频率（按步）。设为 None 则只在每个 epoch 结束评估一次。
TEST_EVAL_EVERY_STEPS = LOGGING_STEPS
# =================================

# ====== 日志配置 ======
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = os.path.join(OUTPUT_ROOT, f"train_log_{timestamp}.log")
os.makedirs(OUTPUT_ROOT, exist_ok=True)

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
        metrics = self.trainer.evaluate(eval_dataset=self.test_dataset)
        row = {
            "stage": self.stage_name,
            "epoch": state.epoch,
            "step": state.global_step,
            "test_loss": self._first(metrics, "eval_loss", "loss"),
            "test_accuracy": self._first(metrics, "eval_accuracy", "accuracy", "eval_acc", "acc"),
            "test_precision_macro": self._first(metrics, "eval_precision_macro", "precision_macro"),
            "test_recall_macro": self._first(metrics, "eval_recall_macro", "recall_macro"),
            "test_f1_macro": self._first(metrics, "eval_f1_macro", "f1_macro"),
            "test_auc_macro": self._first(metrics, "eval_auc_macro", "auc_macro", "eval_auc", "auc"),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }
        with open(self.csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.header).writerow(row)



# ====== AUC 相关 ======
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

# —— 统一保存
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
    trainer.save_model(out_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    if hasattr(config, "save_pretrained"):
        config.save_pretrained(out_dir)
    else:
        try:
            with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
                f.write(config.to_json_string())
        except Exception:
            pass
    try:
        with open(os.path.join(out_dir, "training_args.json"), "w", encoding="utf-8") as f:
            f.write(training_args.to_json_string())
    except Exception:
        pass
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
        self.act = nn.Tanh()
        self.fc2 = nn.Linear(hidden, num_labels)
        self.num_labels = num_labels
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        cls = outputs.last_hidden_state[:, 0, :]
        x = self.dropout(cls)
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.act(x)
        logits = self.dropout(x)
        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)
        return SequenceClassifierOutput(loss=loss, logits=logits)

def main():
    set_seed(SEED)
    logger.info("==== 开始训练 ====")
    logger.info(f"日志文件保存到: {log_file}")

    tokenizer = RobertaTokenizer.from_pretrained(PRETRAINED_DIR)
    model = RobertaCLS2FC(PRETRAINED_DIR, num_labels=NUM_LABELS)

    raw_all = load_dataset("csv", data_files=DATA_CSV, split="train")

    preprocess_fn = preprocess_function_builder(tokenizer, MAX_LENGTH)
    train_ds = raw_all.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # >>> NEW: 载入 TEST 数据集（用于按步/epoch 评估）
    raw_test = load_dataset("csv", data_files=TEST_CSV, split="train")
    test_ds = raw_test.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    test_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # 阶段1（冻结编码器）
    for p in model.roberta.parameters():
        p.requires_grad = False
    head_params = list(model.fc1.parameters()) + list(model.fc2.parameters())
    optimizer_stage1 = AdamW(head_params, lr=LR_HEAD_STAGE1)
    stage1_dir = os.path.join(OUTPUT_ROOT, "stage1")
    args1 = TrainingArguments(
        output_dir=stage1_dir,
        num_train_epochs=EPOCHS_STAGE1,
        per_device_train_batch_size=BATCH_SIZE_STAGE1,
        fp16=FP16,
        logging_steps=LOGGING_STEPS,
        eval_steps=EVAL_STEPS_STAGE1,
        save_steps=SAVE_STEPS_STAGE1,
        save_total_limit=2,
        greater_is_better=False,
        report_to="none",
        seed=SEED,
    )
    train_csv_logger1 = TrainCSVLogger(csv_path=os.path.join(stage1_dir, "train_logs.csv"), stage_name="stage1")
    eval_csv_logger1 = EvalCSVLogger(csv_path=os.path.join(stage1_dir, "eval_logs.csv"), stage_name="stage1")

    # >>> NEW: 测试集记录回调（每个 epoch 一次）
    test_csv_logger1 = TestCSVLogger(csv_path=os.path.join(stage1_dir, "test_logs.csv"), stage_name="stage1")
    trainer1 = Trainer(
        model=model,
        args=args1,
        train_dataset=train_ds,
        compute_metrics=compute_metrics,
        optimizers=(optimizer_stage1, None),
        callbacks=[train_csv_logger1, eval_csv_logger1, test_csv_logger1]
    )

    # >>> NEW: 注入 Trainer 与 test_ds
    test_csv_logger1.trainer = trainer1
    test_csv_logger1.test_dataset = test_ds

    logger.info("======== 阶段 1：冻结编码器 ========")
    trainer1.train()
    best1, epoch1 = save_best_and_epoch(trainer1, stage1_dir, tokenizer, model.config, args1)
    logger.info(f"阶段 1 保存: best={best1}, epoch={epoch1}")

    # 阶段2（解冻编码器）
    for p in model.roberta.parameters():
        p.requires_grad = True
    optimizer_stage2 = AdamW(model.parameters(), lr=LR_HEAD_STAGE2)
    stage2_dir = os.path.join(OUTPUT_ROOT, "stage2")
    args2 = TrainingArguments(
        output_dir=stage2_dir,
        num_train_epochs=EPOCHS_STAGE2,
        per_device_train_batch_size=BATCH_SIZE_STAGE2,
        fp16=FP16,
        logging_steps=LOGGING_STEPS,
        eval_steps=EVAL_STEPS_STAGE2,
        save_steps=SAVE_STEPS_STAGE2,
        save_total_limit=2,
        greater_is_better=False,
        report_to="none",
        seed=SEED,
    )

    train_csv_logger2 = TrainCSVLogger(csv_path=os.path.join(stage2_dir, "train_logs.csv"), stage_name="stage2")
    eval_csv_logger2 = EvalCSVLogger(csv_path=os.path.join(stage2_dir, "eval_logs.csv"), stage_name="stage2")

    # >>> NEW: 测试集记录回调（每个 epoch 一次）
    test_csv_logger2 = TestCSVLogger(csv_path=os.path.join(stage2_dir, "test_logs.csv"), stage_name="stage2")

    trainer2 = Trainer(
        model=model,
        args=args2,
        train_dataset=train_ds,
        compute_metrics=compute_metrics,
        optimizers=(optimizer_stage2, None),
        callbacks=[train_csv_logger2, eval_csv_logger2, test_csv_logger2],  
    )
    # >>> NEW: 注入 Trainer 与 test_ds
    test_csv_logger2.trainer = trainer2
    test_csv_logger2.test_dataset = test_ds

    logger.info("======== 阶段 2：解冻编码器 ========")
    trainer2.train()
    best2, epoch2 = save_best_and_epoch(trainer2, stage2_dir, tokenizer, model.config, args2)
    logger.info(f"阶段 2 保存: best={best2}, epoch={epoch2}")

    logger.info("==== 训练完成 ====")

if __name__ == "__main__":
    main()
