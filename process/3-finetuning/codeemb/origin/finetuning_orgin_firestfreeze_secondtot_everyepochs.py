import os
import numpy as np
import torch
from datasets import load_dataset
from datasets import concatenate_datasets
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    AdamW,
    set_seed,
)
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

# ========= 可配置区域 =========
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"            # 预训练模型目录
DATA_CSV = "/data/YCH/process_1to_data/code_classify.csv"                         # 数据文件（包含 code 与 label）

NUM_LABELS = 2
MAX_LENGTH = 512

# 数据集划分比例
VAL_WITHIN_TRAIN = 0.1  # 验证集占训练集比例

# 阶段 1 超参数（冻结编码器，训练分类头）
EPOCHS_STAGE1 = 15  # 训练轮数 15
LR_HEAD_STAGE1 = 1e-5       # 分类头学习率（大）
BATCH_SIZE_STAGE1 = 32
SAVE_STEPS_STAGE1 = 1000
EVAL_STEPS_STAGE1 = 1000
LOGGING_STEPS = 200
EARLY_STOP_PATIENCE = 3

# 阶段 2 超参数（解冻编码器，训练全模型）
EPOCHS_STAGE2 = 30  # 训练轮数 30
LR_HEAD_STAGE2 = 5e-5       # 分类头学习率（较小）
BATCH_SIZE_STAGE2 = 32
SAVE_STEPS_STAGE2 = 1000
EVAL_STEPS_STAGE2 = 1000
OUTPUT_ROOT = f"/data/YCH/process_3to_finetuninged_model/orgin_firstfreeze_secondtot/{EPOCHS_STAGE1}-{EPOCHS_STAGE2}/mlm5-2stage"             # 输出根目录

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
    # 确保保存目录存在
    os.makedirs(base_dir, exist_ok=True)

    # 保存 best_model
    best_dir = os.path.join(base_dir, "best_model")
    os.makedirs(best_dir, exist_ok=True)  # 如果目录不存在，自动创建
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)

    # 保存按 epoch 命名的目录
    epoch_tag = f"{epoch_prefix}{int(round(trainer.state.epoch))}" if trainer.state.epoch else f"{epoch_prefix}_unknown"
    epoch_dir = os.path.join(base_dir, epoch_tag)
    os.makedirs(epoch_dir, exist_ok=True)  # 如果目录不存在，自动创建
    trainer.save_model(epoch_dir)
    tokenizer.save_pretrained(epoch_dir)

    return best_dir, epoch_dir

from transformers import TrainerCallback

class SaveModelAtEpochCallback(TrainerCallback):
    """每个 epoch 结束时保存模型"""
    def __init__(self, tokenizer, base_dir, save_epochs=[10, 15]):
        self.tokenizer = tokenizer
        self.base_dir = base_dir
        self.save_epochs = save_epochs

    def on_epoch_end(self, args, state, control, model=None, tokenizer=None, **kwargs):
        epoch = int(state.epoch)
        if epoch in self.save_epochs:
            model_dir = os.path.join(self.base_dir, f"epoch_{epoch}")
            os.makedirs(model_dir, exist_ok=True)  # 如果目录不存在，自动创建
            model.save_pretrained(model_dir)
            self.tokenizer.save_pretrained(model_dir)
            print(f"Epoch {epoch} model saved at {model_dir}")


def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    tokenizer = RobertaTokenizer.from_pretrained(PRETRAINED_DIR)
    model = RobertaForSequenceClassification.from_pretrained(PRETRAINED_DIR, num_labels=NUM_LABELS)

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

    # 第一阶段训练配置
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
        save_total_limit=2,
        load_best_model_at_end=True,  # 训练结束自动加载最佳模型
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=SEED,
    )

    for p in model.roberta.parameters():
        p.requires_grad = False

    head_params = list(model.classifier.parameters())
    optimizer_stage1 = AdamW(head_params, lr=LR_HEAD_STAGE1)

    # 保存第10和第15轮模型
    save_model_callback = SaveModelAtEpochCallback(tokenizer, stage1_dir, save_epochs=[10, 15])

    trainer1 = Trainer(
        model=model,
        args=training_args_stage1,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        optimizers=(optimizer_stage1, None),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE), save_model_callback],
    )

    print("======== 阶段 1：冻结编码器，只训练分类头 ========")
    trainer1.train()

    # 阶段 1 保存：best_model 与 epoch{N}
    best1, epoch1 = save_best_and_epoch(trainer1, stage1_dir, tokenizer)
    print(f"阶段 1 模型已保存：\n  best:  {best1}\n  epoch: {epoch1}")

    # 加载第一阶段第10轮与第15轮模型的最佳模型路径
    best_model_10_epoch = os.path.join(stage1_dir, "epoch_10")
    best_model_15_epoch = os.path.join(stage1_dir, "epoch_15")

    # 第二阶段训练配置
    stage2_dir_10 = os.path.join(OUTPUT_ROOT, "stage2_epoch10")
    stage2_dir_15 = os.path.join(OUTPUT_ROOT, "stage2_epoch15")

    # 加载第一阶段第10轮模型并训练（保存每一轮）
    model_10 = RobertaForSequenceClassification.from_pretrained(best_model_10_epoch, num_labels=NUM_LABELS)
    training_args_stage2_10 = TrainingArguments(
        output_dir=stage2_dir_10,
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

    save_model_callback_10 = SaveModelAtEpochCallback(tokenizer, stage2_dir_10, save_epochs=list(range(1, 31)))

    trainer_10 = Trainer(
        model=model_10,
        args=training_args_stage2_10,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        optimizers=(AdamW(model_10.parameters(), lr=LR_HEAD_STAGE2), None),
        callbacks=[save_model_callback_10],
    )

    print("======== 使用第一阶段第10轮模型进行第二阶段训练 ========")
    trainer_10.train()

    # 加载第一阶段第15轮模型并训练（保存每一轮）
    model_15 = RobertaForSequenceClassification.from_pretrained(best_model_15_epoch, num_labels=NUM_LABELS)
    training_args_stage2_15 = TrainingArguments(
        output_dir=stage2_dir_15,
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

    save_model_callback_15 = SaveModelAtEpochCallback(tokenizer, stage2_dir_15, save_epochs=list(range(1, 31)))

    trainer_15 = Trainer(
        model=model_15,
        args=training_args_stage2_15,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        optimizers=(AdamW(model_15.parameters(), lr=LR_HEAD_STAGE2), None),
        callbacks=[save_model_callback_15],
    )

    print("======== 使用第一阶段第15轮模型进行第二阶段训练 ========")
    trainer_15.train()

    print("训练完成！")

if __name__ == "__main__":
    main()
