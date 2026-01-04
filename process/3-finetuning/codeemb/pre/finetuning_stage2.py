import os
import logging
import json
import shutil
from datetime import datetime
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset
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
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

# ========= 可配置区域 =========
# 第一阶段「最佳模型」路径（包含 pytorch_model.bin / config.json / tokenizer 等）
STAGE1_MODEL_DIR = (
    "/data/YCH/process_3to_finetuninged_model/stage1_lr_grid/best_auc_model"
)

# 预训练目录（用于初始化 Roberta 与 tokenizer）；通常与第一阶段一致
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
DATA_CSV = "/data/YCH/process_1to_data/code_classify.csv"

NUM_LABELS = 2
MAX_LENGTH = 512
VAL_WITHIN_TRAIN = 0.1

# —— 本脚本的核心要求 ——
EPOCHS_STAGE2 = 15
LR_CANDIDATES = [1e-4, 1e-5, 5e-5]  # 三种学习率
BATCH_SIZE = 32
LOGGING_STEPS = 200
EARLY_STOP_PATIENCE = 3

OUTPUT_ROOT = (
    "/data/YCH/process_3to_finetuninged_model/stage2"
)

SEED = 42
FP16 = True
NUM_PROC = 8
# =================================

# ====== 日志配置 ======
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = os.path.join(OUTPUT_ROOT, f"stage2_grid_log_{timestamp}.log")
os.makedirs(OUTPUT_ROOT, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ====== 将 Trainer 的 on_log 并入 logger（不关闭 tqdm）======
class LogToPythonLogger(TrainerCallback):
    def __init__(self, logger):
        self.logger = logger

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        payload = {"step": state.global_step, "epoch": state.epoch}
        payload.update(logs)
        self.logger.info(f"[trainer_log] {json.dumps(payload, ensure_ascii=False)}")


# ====== 训练过程度量记录（逐 epoch）======
class MetricsRecorder(TrainerCallback):
    """记录每个 epoch 的训练/验证指标，并在训练结束后导出 CSV 和曲线图。"""

    def __init__(self, out_dir: str, run_tag: str):
        self.out_dir = out_dir
        self.run_tag = run_tag
        self.train_epochs = []   # (epoch, loss)
        self.eval_epochs = []    # (epoch, metrics_dict)

    def on_log(self, args, state, control, logs=None, **kwargs):
        # 记录按 epoch 的训练 loss（需要 logging_strategy="epoch"）
        if logs and "loss" in logs and state.epoch is not None:
            self.train_epochs.append((float(state.epoch), float(logs["loss"])))

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        # 记录验证指标
        if metrics is not None and state.epoch is not None:
            md = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
            md["epoch"] = float(state.epoch)
            self.eval_epochs.append((float(state.epoch), md))

    # 训练结束后导出
    def on_train_end(self, args, state, control, **kwargs):
        os.makedirs(self.out_dir, exist_ok=True)
        rows = []
        # 训练集（只有 loss）
        for ep, loss in self.train_epochs:
            rows.append({
                "epoch": ep,
                "split": "train",
                "loss": loss,
                "accuracy": None,
                "precision_macro": None,
                "recall_macro": None,
                "f1_macro": None,
                "auc": None,
            })
        # 验证集
        for ep, md in self.eval_epochs:
            rows.append({
                "epoch": ep,
                "split": "eval",
                "loss": md.get("eval_loss"),
                "accuracy": md.get("eval_accuracy"),
                "precision_macro": md.get("eval_precision_macro"),
                "recall_macro": md.get("eval_recall_macro"),
                "f1_macro": md.get("eval_f1_macro"),
                "auc": md.get("eval_auc"),
            })
        import pandas as _pd
        df = _pd.DataFrame(rows).sort_values(["split", "epoch"]).reset_index(drop=True)
        csv_path = os.path.join(self.out_dir, f"{self.run_tag}_epoch_metrics.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8")

        # 作图：loss（train/eval）
        import matplotlib.pyplot as _plt
        _plt.figure()
        if len(self.train_epochs) > 0:
            xs = [e for e, _ in self.train_epochs]
            ys = [l for _, l in self.train_epochs]
            _plt.plot(xs, ys, marker="o", label="train_loss")
        eval_loss_points = [(e, md.get("eval_loss")) for e, md in self.eval_epochs if md.get("eval_loss") is not None]
        if len(eval_loss_points) > 0:
            xs = [e for e, _ in eval_loss_points]
            ys = [l for _, l in eval_loss_points]
            _plt.plot(xs, ys, marker="o", label="eval_loss")
        _plt.xlabel("epoch"); _plt.ylabel("loss"); _plt.title(f"Loss over epochs ({self.run_tag})"); _plt.legend(); _plt.grid(True)
        _plt.tight_layout()
        loss_png = os.path.join(self.out_dir, f"{self.run_tag}_loss.png")
        _plt.savefig(loss_png, dpi=150)
        _plt.close()

        # 作图：AUC（仅 eval）
        auc_points = [(e, md.get("eval_auc")) for e, md in self.eval_epochs if md.get("eval_auc") is not None]
        if len(auc_points) > 0:
            _plt.figure()
            xs = [e for e, _ in auc_points]
            ys = [a for _, a in auc_points]
            _plt.plot(xs, ys, marker="o", label="eval_auc")
            _plt.xlabel("epoch"); _plt.ylabel("AUC"); _plt.title(f"AUC over epochs ({self.run_tag})"); _plt.legend(); _plt.grid(True)
            _plt.tight_layout()
            auc_png = os.path.join(self.out_dir, f"{self.run_tag}_auc.png")
            _plt.savefig(auc_png, dpi=150)
            _plt.close()


# ====== AUC 相关 ======
def _softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = (preds == labels).mean()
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
        "accuracy": float(acc),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
        "auc": float(auc) if auc == auc else None,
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
    log_file_path: Optional[str] = None,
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


def load_stage1_weights_into(model: nn.Module, stage1_dir: str):
    bin_path = os.path.join(stage1_dir, "pytorch_model.bin")
    safe_path = os.path.join(stage1_dir, "model.safetensors")
    if os.path.isfile(bin_path):
        state = torch.load(bin_path, map_location="cpu")
    elif os.path.isfile(safe_path):
        from safetensors.torch import load_file
        state = load_file(safe_path)
    else:
        raise FileNotFoundError(f"未找到权重: {bin_path} 或 {safe_path}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    logger.info(f"载入第一阶段权重完成，missing={missing}, unexpected={unexpected}")



def make_trainer(model: nn.Module, args: TrainingArguments, train_ds, val_ds, lr: float, recorder: MetricsRecorder):
    for p in model.roberta.parameters():
        p.requires_grad = True  # 第二阶段解冻
    optimizer = AdamW(model.parameters(), lr=lr)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        optimizers=(optimizer, None),
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE),
            LogToPythonLogger(logger),
            recorder,
        ],
    )
    return trainer


def main():
    set_seed(SEED)
    logger.info("==== 第二阶段（从第一阶段权重恢复）====")
    logger.info(f"日志文件: {log_file}")

    # tokenizer & 数据集
    tokenizer = RobertaTokenizer.from_pretrained(PRETRAINED_DIR)
    raw_all = load_dataset("csv", data_files=DATA_CSV, split="train")
    tv = raw_all.train_test_split(test_size=VAL_WITHIN_TRAIN, seed=SEED)
    train_ds, val_ds = tv["train"], tv["test"]

    preprocess_fn = preprocess_function_builder(tokenizer, MAX_LENGTH)
    train_ds = train_ds.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    val_ds = val_ds.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # 用于比较三种学习率的最佳分数
    trial_summaries = []

    for lr in LR_CANDIDATES:
        run_tag = f"lr_{lr:.0e}".replace("-", "m")  # e.g., 5e-05 -> lr_5e-05; 简化为不含减号
        out_dir = os.path.join(OUTPUT_ROOT, run_tag)
        os.makedirs(out_dir, exist_ok=True)

        # 每个学习率都从第一阶段的相同初始点重新加载权重
        model = RobertaCLS2FC(PRETRAINED_DIR, num_labels=NUM_LABELS)
        load_stage1_weights_into(model, STAGE1_MODEL_DIR)

        args = TrainingArguments(
            output_dir=out_dir,
            num_train_epochs=EPOCHS_STAGE2,
            per_device_train_batch_size=BATCH_SIZE,
            fp16=FP16,
            logging_strategy="epoch",
            evaluation_strategy="epoch",
            save_strategy="epoch",
            logging_steps=LOGGING_STEPS,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to="none",
            seed=SEED,
        )

        recorder = MetricsRecorder(out_dir=out_dir, run_tag=run_tag)
        trainer = make_trainer(model, args, train_ds, val_ds, lr, recorder)
        logger.info(f"======== 第二阶段：解冻编码器 | LR={lr} ========")
        trainer.train()

        # 保存本次 run 的 best 模型 + 训练配置
        save_bundle(trainer, out_dir, tokenizer, model.config, args, copy_log=True, log_file_path=log_file)

        # 记录表现（整体评估一次）
        best_metric = getattr(trainer.state, "best_metric", None)
        metrics = trainer.evaluate()
        trial_summaries.append({
            "lr": lr,
            "best_metric(eval_loss)": float(best_metric) if best_metric is not None else None,
            **{k: (float(v) if isinstance(v, (int, float)) else v) for k, v in metrics.items()}
        })
        logger.info(f"LR={lr} 评估指标: {trial_summaries[-1]}")

    # 将对比结果写入 JSON
    cmp_path = os.path.join(OUTPUT_ROOT, "stage2_lr_comparison.json")
    with open(cmp_path, "w", encoding="utf-8") as f:
        json.dump(trial_summaries, f, ensure_ascii=False, indent=2)
    logger.info(f"三种学习率对比已写入: {cmp_path}")

    # ===== 汇总图（多模型）=====
    # 读取各自 CSV 并作汇总曲线（eval_loss / eval_auc 对比）
    combined = []
    for lr in LR_CANDIDATES:
        run_tag = f"lr_{lr:.0e}".replace("-", "m")
        out_dir = os.path.join(OUTPUT_ROOT, run_tag)
        csv_path = os.path.join(out_dir, f"{run_tag}_epoch_metrics.csv")
        if os.path.isfile(csv_path):
            df = pd.read_csv(csv_path)
            df = df[df["split"] == "eval"][["epoch", "loss", "auc"]].copy()
            df["run"] = run_tag
            combined.append(df)
    if len(combined) > 0:
        combo = pd.concat(combined, ignore_index=True)
        # 汇总图：eval_loss
        plt.figure()
        for run_tag, sub in combo.groupby("run"):
            sub = sub.sort_values("epoch")
            plt.plot(sub["epoch"].values, sub["loss"].values, marker="o", label=run_tag)
        plt.xlabel("epoch"); plt.ylabel("eval_loss"); plt.title("Stage2 eval_loss comparison"); plt.legend(); plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_ROOT, "stage2_eval_loss_comparison.png"), dpi=150)
        plt.close()

        # 汇总图：eval_auc
        plt.figure()
        for run_tag, sub in combo.groupby("run"):
            sub = sub.sort_values("epoch")
            if sub["auc"].notna().any():
                plt.plot(sub["epoch"].values, sub["auc"].values, marker="o", label=run_tag)
        plt.xlabel("epoch"); plt.ylabel("eval_auc"); plt.title("Stage2 eval_auc comparison"); plt.legend(); plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_ROOT, "stage2_eval_auc_comparison.png"), dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
