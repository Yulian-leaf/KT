# -*- coding: utf-8 -*-
"""
CodeBERT / RoBERTa 二分类任务的两阶段微调脚本（含按 epoch 命名的保存）

阶段 1：
  - 同时训练编码器（encoder）和分类头（classification head）
  - 编码器用较小学习率，分类头用较大学习率（差分学习率）
  - 使用验证集、指标、早停机制
  - 训练结束后保存两份模型：
      1) best_model/ 早停选出的最佳模型
      2) epoch{N}/   按当前 trainer.state.epoch 命名的目录

阶段 2：
  - 冻结编码器参数，只训练分类头
  - 分类头使用更大的学习率，少量 epoch
  - 训练结束同样保存 best_model/ 与 epoch{N}/
  - 最后在测试集上评估
"""

import os
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    AdamW,   # 也可用 torch.optim.AdamW
    set_seed,
)
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

# ========= 可配置区域 =========
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"            # 预训练模型目录
DATA_CSV = "/data/YCH/process_1to_data/code_classify.csv"                 # 数据文件（包含 code 与 label）
OUTPUT_ROOT = "/data/YCH/process_3to_finetuninged_model/mlm5-2stage"   # 输出根目录

NUM_LABELS = 2
MAX_LENGTH = 512

# 数据集划分比例
TEST_SIZE = 0.1         # 测试集占比
VAL_WITHIN_TRAIN = 0.1  # 验证集占训练集比例

# 阶段 1 超参数（联合训练：编码器 + 头）
EPOCHS_STAGE1 = 10
LR_ENCODER_STAGE1 = 2e-5    # 编码器学习率（小）
LR_HEAD_STAGE1 = 1e-4       # 分类头学习率（大）
BATCH_SIZE_STAGE1 = 32
SAVE_STEPS_STAGE1 = 1000
EVAL_STEPS_STAGE1 = 1000
LOGGING_STEPS = 200
EARLY_STOP_PATIENCE = 3

# 阶段 2 超参数（冻结编码器，只训练头）
EPOCHS_STAGE2 = 3
LR_HEAD_STAGE2 = 5e-4
BATCH_SIZE_STAGE2 = 32
SAVE_STEPS_STAGE2 = 1000
EVAL_STEPS_STAGE2 = 1000

SEED = 42
FP16 = True         # 无合适 GPU 可改为 False
NUM_PROC = 8        # tokenizer 并行进程数，资源紧张可调小
# =================================


def compute_metrics(eval_pred):
    """评价指标：准确率 + 宏平均 P/R/F1"""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    return {
        "accuracy": acc,
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
    }


def preprocess_function_builder(tokenizer, max_len):
    """构造分词预处理函数"""
    def _fn(examples):
        # 如果 label 是字符串，需要在这里先映射到整数
        tokenized = tokenizer(
            examples["code"],
            truncation=True,
            max_length=max_len,
            padding="max_length",
        )
        tokenized["labels"] = examples["label"]
        return tokenized
    return _fn


def save_best_and_epoch(trainer: Trainer, base_dir: str, tokenizer: RobertaTokenizer, epoch_prefix="epoch"):
    """
    同时保存：
      1) best_model/ （当前已加载的最佳权重，因为 load_best_model_at_end=True）
      2) epoch{N}/   （按训练器 state.epoch 命名）
    返回两个路径，便于打印或后续使用。
    """
    # 保存 best_model
    best_dir = os.path.join(base_dir, "best_model")
    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)

    # 保存按 epoch 命名的目录
    # trainer.state.epoch 在训练完通常是最后一个 epoch 的数值（浮点），这里取四舍五入后的整数
    if trainer.state.epoch is None:
        # 理论上不应为 None，如为 None 则兜底
        epoch_tag = f"{epoch_prefix}_unknown"
    else:
        epoch_tag = f"{epoch_prefix}{int(round(trainer.state.epoch))}"

    epoch_dir = os.path.join(base_dir, epoch_tag)
    os.makedirs(epoch_dir, exist_ok=True)
    trainer.save_model(epoch_dir)
    tokenizer.save_pretrained(epoch_dir)

    return best_dir, epoch_dir


def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    # 1) 加载分词器与模型
    tokenizer = RobertaTokenizer.from_pretrained(PRETRAINED_DIR)
    model = RobertaForSequenceClassification.from_pretrained(
        PRETRAINED_DIR, num_labels=NUM_LABELS
    )

    # 2) 加载数据，并划分 train / val / test
    raw_all = load_dataset("csv", data_files=DATA_CSV, split="train")
    splits = raw_all.train_test_split(test_size=TEST_SIZE, seed=SEED)
    train_full = splits["train"]
    test_ds = splits["test"]

    tv = train_full.train_test_split(test_size=VAL_WITHIN_TRAIN, seed=SEED)
    train_ds = tv["train"]
    val_ds = tv["test"]

    # 3) 分词与张量化
    preprocess_fn = preprocess_function_builder(tokenizer, MAX_LENGTH)

    train_ds = train_ds.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    val_ds = val_ds.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    test_ds = test_ds.map(preprocess_fn, batched=True, num_proc=NUM_PROC)

    columns = ["input_ids", "attention_mask", "labels"]
    train_ds.set_format(type="torch", columns=columns)
    val_ds.set_format(type="torch", columns=columns)
    test_ds.set_format(type="torch", columns=columns)

    # 4) 阶段 1：联合训练（编码器小 LR，分类头大 LR）
    stage1_dir = os.path.join(OUTPUT_ROOT, "stage1")
    training_args_stage1 = TrainingArguments(
        output_dir=stage1_dir,
        num_train_epochs=EPOCHS_STAGE1,
        per_device_train_batch_size=BATCH_SIZE_STAGE1,
        fp16=FP16,
        logging_steps=LOGGING_STEPS,
        evaluation_strategy="steps",
        eval_steps=EVAL_STEPS_STAGE1,
        save_steps=SAVE_STEPS_STAGE1,
        save_total_limit=2,                 # 仅保留少量 checkpoint
        load_best_model_at_end=True,        # 训练结束自动加载最佳模型
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=SEED,
        # 如需梯度累积，可加：gradient_accumulation_steps=2,
        # 如需梯度检查点，可加：gradient_checkpointing=True,
    )

    # 差分学习率参数组
    encoder_params = list(model.roberta.parameters())
    head_params = list(model.classifier.parameters())
    optimizer_stage1 = AdamW(
        [
            {"params": encoder_params, "lr": LR_ENCODER_STAGE1},
            {"params": head_params, "lr": LR_HEAD_STAGE1},
        ]
    )
    trainer1 = Trainer(
        model=model,
        args=training_args_stage1,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        optimizers=(optimizer_stage1, None),  # 不使用 lr scheduler 时传 None
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE)],
    )

    print("======== 阶段 1：训练编码器 + 分类头（差分学习率） ========")
    trainer1.train()

    # 阶段 1 保存：best_model 与 epoch{N}
    best1, epoch1 = save_best_and_epoch(trainer1, stage1_dir, tokenizer)
    print(f"阶段 1 模型已保存：\n  best:  {best1}\n  epoch: {epoch1}")

    # 阶段 1 测试集评估
    print("阶段 1 测试集评估：")
    print(trainer1.evaluate(test_ds))

    # 5) 阶段 2：冻结编码器，只训练分类头
    print("======== 阶段 2：冻结编码器，只训练分类头 ========")
    for p in model.roberta.parameters():
        p.requires_grad = False

    # 只收集可训练参数（分类头）
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer_stage2 = AdamW(trainable_params, lr=LR_HEAD_STAGE2)

    stage2_dir = os.path.join(OUTPUT_ROOT, "stage2_headonly")
    training_args_stage2 = TrainingArguments(
        output_dir=stage2_dir,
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
    )

    trainer2 = Trainer(
        model=model,
        args=training_args_stage2,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        optimizers=(optimizer_stage2, None),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE)],
    )

    trainer2.train()

    # 阶段 2 保存：best_model 与 epoch{N}
    best2, epoch2 = save_best_and_epoch(trainer2, stage2_dir, tokenizer)
    print(f"阶段 2 模型已保存：\n  best:  {best2}\n  epoch: {epoch2}")

    # 阶段 2 测试集评估
    print("阶段 2 测试集评估：")
    print(trainer2.evaluate(test_ds))

    print("训练完成！")


if __name__ == "__main__":
    main()
