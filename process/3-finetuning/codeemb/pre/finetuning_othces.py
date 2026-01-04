import os 
import numpy as np
import torch
from datasets import load_dataset, concatenate_datasets
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    AdamW,
    set_seed,
)
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

# ========= 可配置区域 =========
# 从阶段1加载的检查点（你给的路径）
STAGE1_CKPT = "/data/YCH/process_3to_finetuninged_model/orgin_firstfreeze_secondtot/15-30/mlm5-2stage/stage1/epoch12"

DATA_CSV = "/data/YCH/process_1to_data/code_classify.csv"
NUM_LABELS = 2
MAX_LENGTH = 512

VAL_WITHIN_TRAIN = 0.1

# 阶段2只跑10轮
EPOCHS_STAGE2 = 10
LR_STAGE2 = 5e-5
BATCH_SIZE_STAGE2 = 32
LOGGING_STEPS = 200
FP16 = True
SEED = 42
NUM_PROC = 8

# 输出根目录（保持你的结构）
OUTPUT_ROOT = "/data/YCH/process_3to_finetuninged_model/orgin_firstfreeze_secondtot/15-30/mlm5-2stage"
# =================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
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

class SaveEveryEpochCallback(TrainerCallback):
    """
    每个 epoch 结束后，把当前模型/分词器保存到 {base_dir}/epoch{N}
    """
    def __init__(self, base_dir: str, tokenizer):
        self.base_dir = base_dir
        self.tokenizer = tokenizer
        self.epoch_idx = 0

    def on_epoch_end(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        self.epoch_idx += 1
        save_dir = os.path.join(self.base_dir, f"epoch{self.epoch_idx}")
        os.makedirs(save_dir, exist_ok=True)
        if model is not None:
            model.save_pretrained(save_dir)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(save_dir)
        print(f"[SaveEveryEpochCallback] 已保存：{save_dir}")

def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    # === 用阶段1的检查点来初始化阶段2 ===
    # 这样可确保权重与词表都与阶段1一致
    tokenizer = RobertaTokenizer.from_pretrained(STAGE1_CKPT)
    model = RobertaForSequenceClassification.from_pretrained(STAGE1_CKPT, num_labels=NUM_LABELS)

    # === 数据 ===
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

    # === 阶段2：解冻并全参优化，跑10轮，按 epoch 保存 ===
    for p in model.roberta.parameters():
        p.requires_grad = True

    optimizer_stage2 = AdamW(model.parameters(), lr=LR_STAGE2)

    stage2_dir = os.path.join(OUTPUT_ROOT, "stage2_12")
    os.makedirs(stage2_dir, exist_ok=True)

    training_args_stage2 = TrainingArguments(
        output_dir=stage2_dir,
        num_train_epochs=EPOCHS_STAGE2,
        per_device_train_batch_size=BATCH_SIZE_STAGE2,
        fp16=FP16,
        logging_steps=LOGGING_STEPS,
        evaluation_strategy="epoch",   # 每个epoch评估一次
        save_strategy="no",            # 关闭HF默认保存，我们用自定义回调按epoch保存
        load_best_model_at_end=False,  # 我们需要保留每一轮，不做best覆盖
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
        callbacks=[SaveEveryEpochCallback(stage2_dir, tokenizer)],  # 每轮保存
    )

    print("======== 阶段 2：从阶段1 epoch12 加载，训练全模型（10轮） ========")
    trainer2.train()

    # 训练结束，最后再评估一下 train+val
    full_train_val_ds = concatenate_datasets([train_ds, val_ds])
    print("使用训练集 + 验证集评估模型：")
    print(trainer2.evaluate(full_train_val_ds))

    print("训练完成！所有轮次已保存在：", stage2_dir)

if __name__ == "__main__":
    main()
