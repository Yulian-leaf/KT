import os
import logging
import json
import shutil
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset, concatenate_datasets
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
    TrainerCallback,   # 新增
)
from transformers.modeling_outputs import SequenceClassifierOutput
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score  # 新增
from datetime import datetime

# ========= 可配置区域 =========
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
DATA_CSV = "/data/YCH/process_1to_data/code_classify.csv"

NUM_LABELS = 2
MAX_LENGTH = 512
VAL_WITHIN_TRAIN = 0.1

EPOCHS_STAGE1 = 10
LR_HEAD_STAGE1 = 1e-4
BATCH_SIZE_STAGE1 = 32
SAVE_STEPS_STAGE1 = 1000
EVAL_STEPS_STAGE1 = 1000
LOGGING_STEPS = 200
EARLY_STOP_PATIENCE = 3

EPOCHS_STAGE2 = 3
LR_HEAD_STAGE2 = 5e-5
BATCH_SIZE_STAGE2 = 32
SAVE_STEPS_STAGE2 = 1000
EVAL_STEPS_STAGE2 = 1000

FINAL_EPOCHS = 1
FINAL_LR = LR_HEAD_STAGE2

OUTPUT_ROOT = f"/data/YCH/process_3to_finetuninged_model/orgin_firstfreeze_secondtot_freezesome_layers/{EPOCHS_STAGE1}-{EPOCHS_STAGE2}-{FINAL_EPOCHS}/mlm5-2stage-cls2fc"

SEED = 42
FP16 = True
NUM_PROC = 8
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
        logging.StreamHandler()  # 同时输出到终端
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

# —— 新增：统一保存权重 + tokenizer + config + training_args（并可复制日志）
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

    # 1) 权重
    trainer.save_model(out_dir)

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
        x = self.dropout(x)
        logits = self.fc2(x)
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
    tv = raw_all.train_test_split(test_size=VAL_WITHIN_TRAIN, seed=SEED)
    train_ds, val_ds = tv["train"], tv["test"]

    preprocess_fn = preprocess_function_builder(tokenizer, MAX_LENGTH)
    train_ds = train_ds.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    val_ds = val_ds.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # 阶段1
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
    trainer1 = Trainer(
        model=model,
        args=args1,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        optimizers=(optimizer_stage1, None),
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE),
            LogToPythonLogger(logger),
        ],
    )
    logger.info("======== 阶段 1：冻结编码器 ========")
    trainer1.train()
    best1, epoch1 = save_best_and_epoch(trainer1, stage1_dir, tokenizer, model.config, args1)
    logger.info(f"阶段 1 保存: best={best1}, epoch={epoch1}")
    # 阶段 2：循环遍历每一个冻结前 N 层的情况
    print("======== 阶段 2：遍历不同冻结前 N 层的情况 ========")

    # 定义解冻层的选择策略
    num_layers = 12  # 假设编码器有12层
    results = {}

    for frozen_layers in [0,11]: 
        print(f"======== 冻结前 {frozen_layers} 层 ========")

        # 逐层冻结前 frozen_layers 层，后面的层解冻
        for name, param in model.roberta.named_parameters():
            if any(f"encoder.layer.{i}" in name for i in range(frozen_layers, num_layers)):
                param.requires_grad = True
            else:
                param.requires_grad = False
        optimizer_stage2 = AdamW(model.parameters(), lr=LR_HEAD_STAGE2)
        stage2_dir = os.path.join(OUTPUT_ROOT, f"stage2_freeze_{frozen_layers}")
        args2 = TrainingArguments(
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

        logger.info("======== 阶段 2：解冻编码器 ========")
        trainer2.train()
        best2, epoch2 = save_best_and_epoch(trainer2, stage2_dir, tokenizer, model.config, args2)
        logger.info(f"阶段 2 保存: best={best2}, epoch={epoch2}")

        # Final fit
        full_ds = concatenate_datasets([train_ds, val_ds]).shuffle(seed=SEED)
        final_dir = os.path.join(OUTPUT_ROOT, f"final_fullfit_freeze_{frozen_layers}")
        args_final = TrainingArguments(
            output_dir=final_dir,
            num_train_epochs=FINAL_EPOCHS,
            per_device_train_batch_size=BATCH_SIZE_STAGE2,
            fp16=FP16,
            logging_steps=LOGGING_STEPS,
            evaluation_strategy="no",
            save_steps=SAVE_STEPS_STAGE2,
            save_total_limit=1,
            report_to="none",
            seed=SEED,
        )
        optimizer_final = AdamW(trainer2.model.parameters(), lr=FINAL_LR)
        trainer_final = Trainer(
            model=trainer2.model,
            args=args_final,
            train_dataset=full_ds,
            optimizers=(optimizer_final, None),
            compute_metrics=compute_metrics,
            callbacks=[LogToPythonLogger(logger)],
        )
        logger.info("======== Final fit：训练集+验证集 ========")
        trainer_final.train()

        # 统一保存（包含 config / tokenizer / training_args / 日志副本）
        save_bundle(trainer_final, final_dir, tokenizer, model.config, args_final, copy_log=True, log_file_path=log_file)

        full_train_val_ds = concatenate_datasets([train_ds, val_ds])
        print("使用训练集 + 验证集评估模型：")
        eval_res = trainer_final.evaluate(full_train_val_ds)
        print(eval_res)
        logger.info("使用训练集 + 验证集评估模型： ")
        logger.info(eval_res)

        logger.info(f"Final fit 模型已保存到: {final_dir}")
        logger.info(f"==== 训练完成 freeze_{frozen_layers} ====")

if __name__ == "__main__":
    main()
