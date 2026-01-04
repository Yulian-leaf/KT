import os
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset, concatenate_datasets
from transformers import (
    RobertaTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    AdamW,
    set_seed,
    RobertaForSequenceClassification
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ========= 可配置区域 =========
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
DATA_CSV = "/data/YCH/process_1to_data/code_classify.csv"

NUM_LABELS = 2
MAX_LENGTH = 512

VAL_WITHIN_TRAIN = 0.1

EPOCHS_STAGE1 = 10
LR_HEAD_STAGE1 = 1e-3
BATCH_SIZE_STAGE1 = 32
SAVE_STEPS_STAGE1 = 1000
EVAL_STEPS_STAGE1 = 1000
LOGGING_STEPS = 200
EARLY_STOP_PATIENCE = 3

EPOCHS_STAGE2 = 5
LR_HEAD_STAGE2 = 5e-5
BATCH_SIZE_STAGE2 = 32
SAVE_STEPS_STAGE2 = 1000
EVAL_STEPS_STAGE2 = 1000
OUTPUT_ROOT = f"/data/YCH/process_3to_finetuninged_model/orgin_firstfreeze_secondtot_add768/{EPOCHS_STAGE1}-{EPOCHS_STAGE2}/mlm5-2stage"

SEED = 42
FP16 = True
NUM_PROC = 8
# =================================

# ---- 自定义分类头：新增 768→768 + GELU + LayerNorm ----
class RobertaClassificationHeadWithExtraFC(nn.Module):
    """
    x = CLS
    x = Dropout
    x = ExtraFC(768->768) + GELU + LayerNorm
    x = Dense(768->768) + Tanh
    x = Dropout
    logits = Out(768->num_labels)
    """
    def __init__(self, config):
        super().__init__()
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.extra_fc = nn.Linear(config.hidden_size, config.hidden_size)
        self.extra_act = nn.GELU()
        self.extra_ln  = nn.LayerNorm(config.hidden_size)

        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        # 取 CLS 向量
        x = features[:, 0, :]
        x = self.dropout(x)

        # 新增块：线性 + GELU + LayerNorm
        x = self.extra_fc(x)
        x = self.extra_act(x)
        x = self.extra_ln(x)

        # 原有 dense + tanh
        x = self.dense(x)
        x = torch.tanh(x)

        x = self.dropout(x)
        x = self.out_proj(x)
        return x

# 继承原模型，替换分类头
class RobertaForSequenceClassificationWithExtraFC(RobertaForSequenceClassification):
    def __init__(self, config):
        super().__init__(config)
        self.classifier = RobertaClassificationHeadWithExtraFC(config)
        self.post_init()

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    return {"accuracy": acc, "precision_macro": p, "recall_macro": r, "f1_macro": f1}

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

def save_best_and_epoch(trainer: Trainer, base_dir: str, tokenizer: RobertaTokenizer, epoch_prefix="epoch"):
    best_dir = os.path.join(base_dir, "best_model")
    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)

    epoch_tag = f"{epoch_prefix}{int(round(trainer.state.epoch))}" if trainer.state.epoch else f"{epoch_prefix}_unknown"
    epoch_dir = os.path.join(base_dir, epoch_tag)
    os.makedirs(epoch_dir, exist_ok=True)
    trainer.save_model(epoch_dir)
    tokenizer.save_pretrained(epoch_dir)
    return best_dir, epoch_dir

def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    tokenizer = RobertaTokenizer.from_pretrained(PRETRAINED_DIR)
    model = RobertaForSequenceClassificationWithExtraFC.from_pretrained(
        PRETRAINED_DIR, num_labels=NUM_LABELS
    )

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

    # ===== 阶段 1：冻结编码器，只训练分类头 =====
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
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=SEED,
    )

    for p in model.roberta.parameters():
        p.requires_grad = False

    head_params = list(model.classifier.parameters())
    optimizer_stage1 = AdamW(head_params, lr=LR_HEAD_STAGE1)

    trainer1 = Trainer(
        model=model,
        args=training_args_stage1,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        optimizers=(optimizer_stage1, None),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE)],
    )

    print("======== 阶段 1：冻结编码器，只训练分类头 ========")
    trainer1.train()
    best1, epoch1 = save_best_and_epoch(trainer1, stage1_dir, tokenizer)
    print(f"阶段 1 模型已保存：\n  best:  {best1}\n  epoch: {epoch1}")

    # ===== 阶段 2：解冻编码器，训练全模型 =====
    print("======== 阶段 2：解冻编码器，训练全模型 ========")
    for p in model.roberta.parameters():
        p.requires_grad = True

    optimizer_stage2 = AdamW(model.parameters(), lr=LR_HEAD_STAGE2)

    stage2_dir = os.path.join(OUTPUT_ROOT, "stage2")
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
    best2, epoch2 = save_best_and_epoch(trainer2, stage2_dir, tokenizer)
    print(f"阶段 2 模型已保存：\n  best:  {best2}\n  epoch: {epoch2}")

    full_train_val_ds = concatenate_datasets([train_ds, val_ds])
    print("使用训练集 + 验证集评估模型：")
    print(trainer2.evaluate(full_train_val_ds))

    print("训练完成！")

if __name__ == "__main__":
    main()
