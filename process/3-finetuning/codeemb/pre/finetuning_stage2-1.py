import os
import json
import shutil
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from datasets import load_dataset
from transformers import (
    RobertaTokenizer, RobertaModel, AutoConfig,
    Trainer, TrainingArguments, set_seed, TrainerCallback
)
from transformers.modeling_outputs import SequenceClassifierOutput
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.optim import AdamW  # 建议使用 torch.optim.AdamW

# ========= 路径与可配置区 =========
# 把这里改成【阶段一】的输出根目录（包含 best_auc_summary.csv）
STAGE1_ROOT = "/data/YCH/process_3to_finetuninged_model/stage1_lr_grid/20ep_manual10"

# 阶段二输出根目录（不会改动阶段一任何东西）
STAGE2_OUTPUT_ROOT = os.path.join(STAGE1_ROOT, "stage2_top2x4")

# 数据与模型
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
DATA_CSV = "/data/YCH/process_1to_data/code_classify.csv"

NUM_LABELS = 2
MAX_LENGTH = 512
VAL_WITHIN_TRAIN = 0.1

# 阶段二训练超参
EPOCHS_STAGE2 = 10
BATCH_SIZE_STAGE2 = 32
# 你写的四个学习率（修正了中文逗号）
STAGE2_LR_GRID = [1e-4, 1e-5,5e-5]

FP16 = True
NUM_PROC = 8
SEED = 42
# =================================

# ===== 日志 =====
os.makedirs(STAGE2_OUTPUT_ROOT, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = os.path.join(STAGE2_OUTPUT_ROOT, f"stage2_log_{timestamp}.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(log_file, "w", "utf-8"), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# ===== Metrics / utils =====
def _softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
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
    return {"accuracy": acc, "precision_macro": p, "recall_macro": r, "f1_macro": f1, "auc": auc}

def preprocess_function_builder(tokenizer, max_len):
    def _fn(examples):
        tokenized = tokenizer(
            examples["code"], truncation=True, max_length=max_len, padding="max_length",
        )
        tokenized["labels"] = examples["label"]
        return tokenized
    return _fn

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

class MetricsRecorder(TrainerCallback):
    def __init__(self):
        self.records = []
        self._epoch_to_train_loss = {}
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs and logs.get("epoch") is not None:
            ep = int(round(logs["epoch"]))
            self._epoch_to_train_loss[ep] = float(logs["loss"])
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics: return
        ep = int(round(state.epoch)) if state.epoch is not None else None
        rec = {
            "epoch": ep,
            "train_loss": self._epoch_to_train_loss.get(ep, None),
            "eval_loss": float(metrics.get("eval_loss")) if metrics.get("eval_loss") is not None else None,
            "auc": float(metrics.get("eval_auc")) if metrics.get("eval_auc") is not None else (
                float(metrics.get("auc")) if metrics.get("auc") is not None else None
            ),
            "accuracy": float(metrics.get("eval_accuracy")) if metrics.get("eval_accuracy") is not None else None,
            "f1_macro": float(metrics.get("eval_f1_macro")) if metrics.get("eval_f1_macro") is not None else None,
        }
        self.records.append(rec)

def save_run_artifacts(records, out_dir, lr, extra_meta=None):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(records).sort_values("epoch")
    csv_path = os.path.join(out_dir, "epoch_metrics.csv")
    df.to_csv(csv_path, index=False)

    # 单学习率曲线
    try:
        plt.figure()
        plt.plot(df["epoch"], df["eval_loss"], marker="o")
        plt.xlabel("Epoch"); plt.ylabel("Eval Loss"); plt.title(f"Stage2 LR={lr} Eval Loss")
        plt.grid(True, linestyle="--", alpha=0.4); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "eval_loss_curve.png")); plt.close()
    except Exception as e:
        logger.warning(f"绘制 loss 失败: {e}")

    try:
        if "auc" in df.columns and df["auc"].notna().any():
            plt.figure()
            plt.plot(df["epoch"], df["auc"], marker="o")
            plt.xlabel("Epoch"); plt.ylabel("AUC"); plt.title(f"Stage2 LR={lr} AUC")
            plt.grid(True, linestyle="--", alpha=0.4); plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "auc_curve.png")); plt.close()
    except Exception as e:
        logger.warning(f"绘制 AUC 失败: {e}")

    # 最佳 AUC
    best_auc, best_epoch = None, None
    if "auc" in df.columns and df["auc"].notna().any():
        idx = df["auc"].idxmax()
        if pd.notna(idx):
            best_auc = float(df.loc[idx, "auc"])
            best_epoch = int(df.loc[idx, "epoch"])

    # 保存元信息
    meta = {"stage": "stage2", "lr": lr, "best_auc": best_auc, "best_epoch": best_epoch}
    if extra_meta: meta.update(extra_meta)
    with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return csv_path, best_auc, best_epoch

def plot_aggregate(all_rows, out_root, title_prefix="Stage2"):
    # loss
    plt.figure()
    for row in all_rows:
        df = pd.read_csv(row["csv_path"])
        label = f"baseLR={row['base_lr']}, s2LR={row['lr']}"
        plt.plot(df["epoch"], df["eval_loss"], marker="o", label=label)
    plt.xlabel("Epoch"); plt.ylabel("Eval Loss"); plt.title(f"{title_prefix} Eval Loss (All)")
    plt.legend(fontsize=8); plt.grid(True, linestyle="--", alpha=0.4); plt.tight_layout()
    plt.savefig(os.path.join(out_root, "all_lr_eval_loss.png")); plt.close()

    # AUC
    plt.figure()
    for row in all_rows:
        df = pd.read_csv(row["csv_path"])
        if "auc" in df.columns and df["auc"].notna().any():
            label = f"baseLR={row['base_lr']}, s2LR={row['lr']}"
            plt.plot(df["epoch"], df["auc"], marker="o", label=label)
    plt.xlabel("Epoch"); plt.ylabel("AUC"); plt.title(f"{title_prefix} AUC (All)")
    plt.legend(fontsize=8); plt.grid(True, linestyle="--", alpha=0.4); plt.tight_layout()
    plt.savefig(os.path.join(out_root, "all_lr_auc.png")); plt.close()

def load_stage1_topN(stage1_root, topn=2):
    """从阶段一汇总中取 AUC Top-N（默认 N=2）"""
    summary_csv = os.path.join(stage1_root, "best_auc_summary.csv")
    if not os.path.isfile(summary_csv):
        raise FileNotFoundError(f"未找到阶段一汇总: {summary_csv}")
    df = pd.read_csv(summary_csv)
    df = df.sort_values(["best_auc", "lr"], ascending=[False, True]).head(topn)
    rows = []
    for _, r in df.iterrows():
        base_lr = float(r["lr"])
        exp_dir = str(r["exp_dir"])
        best_model_dir = os.path.join(exp_dir, "best_auc_model")
        if not os.path.isdir(best_model_dir):
            # 兼容：如果阶段一老版本未固化，尝试用 hf 的 best checkpoint
            ckpt = os.path.join(exp_dir, "checkpoint-best")
            if os.path.isdir(ckpt):
                best_model_dir = ckpt
        rows.append({"base_lr": base_lr, "exp_dir": exp_dir, "best_model_dir": best_model_dir})
    return rows

def plot_grouped_curves(all_rows, stage2_root):
    """
    all_rows: [{'base_lr': float, 'lr': float, 'csv_path': str, 'exp_dir': str, ...}, ...]
    为每个 base_lr 画两张图（loss 与 AUC），每张包含该 base_lr 下所有 s2_lr 曲线（这里是 4 条）。
    同时在该 base_lr 的目录下也各保存一份。
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for row in all_rows:
        groups[row["base_lr"]].append(row)

    for base_lr, rows in groups.items():
        rows = sorted(rows, key=lambda r: r["lr"])
        base_dir = os.path.join(stage2_root, f"base_lr_{str(base_lr).replace('.','p')}")
        os.makedirs(base_dir, exist_ok=True)

        # loss 图
        plt.figure()
        for r in rows:
            df = pd.read_csv(r["csv_path"])
            plt.plot(df["epoch"], df["eval_loss"], marker="o", label=f"s2LR={r['lr']}")
        plt.xlabel("Epoch"); plt.ylabel("Eval Loss")
        plt.title(f"Stage2 Eval Loss (baseLR={base_lr})")
        plt.legend(fontsize=8); plt.grid(True, linestyle="--", alpha=0.4); plt.tight_layout()
        path1 = os.path.join(base_dir, "group_eval_loss.png")
        path2 = os.path.join(stage2_root, f"group_eval_loss_baseLR_{str(base_lr).replace('.','p')}.png")
        plt.savefig(path1); plt.savefig(path2); plt.close()

        # AUC 图
        plt.figure()
        for r in rows:
            df = pd.read_csv(r["csv_path"])
            if "auc" in df.columns and df["auc"].notna().any():
                plt.plot(df["epoch"], df["auc"], marker="o", label=f"s2LR={r['lr']}")
        plt.xlabel("Epoch"); plt.ylabel("AUC")
        plt.title(f"Stage2 AUC (baseLR={base_lr})")
        plt.legend(fontsize=8); plt.grid(True, linestyle="--", alpha=0.4); plt.tight_layout()
        path1 = os.path.join(base_dir, "group_auc.png")
        path2 = os.path.join(stage2_root, f"group_auc_baseLR_{str(base_lr).replace('.','p')}.png")
        plt.savefig(path1); plt.savefig(path2); plt.close()

def main():
    set_seed(SEED)
    logger.info("==== 阶段二：Top-2(阶段一) × 4 学习率 开始 ====")
    logger.info(f"阶段一根目录: {STAGE1_ROOT}")
    logger.info(f"阶段二输出目录: {STAGE2_OUTPUT_ROOT}")

    # 数据与 tokenizer
    tokenizer = RobertaTokenizer.from_pretrained(PRETRAINED_DIR)
    raw_all = load_dataset("csv", data_files=DATA_CSV, split="train")
    tv = raw_all.train_test_split(test_size=VAL_WITHIN_TRAIN, seed=SEED)
    train_ds, val_ds = tv["train"], tv["test"]

    preprocess_fn = preprocess_function_builder(tokenizer, MAX_LENGTH)
    train_ds = train_ds.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    val_ds = val_ds.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # 读取阶段一 Top-2
    top1 = load_stage1_topN(STAGE1_ROOT, topn=1)
    logger.info(f"将从阶段一选择 Top-1 学习率共 {len(top1)} 组作为起点")

    all_rows = []

    for item in top1:
        base_lr = item["base_lr"]
        base_dir = os.path.join(STAGE2_OUTPUT_ROOT, f"base_lr_{str(base_lr).replace('.','p')}")
        os.makedirs(base_dir, exist_ok=True)

        # 对应的阶段一最佳权重
        stage1_best_dir = item["best_model_dir"]
        weight_file = os.path.join(stage1_best_dir, "pytorch_model.bin")
        # 兼容 safetensors（如果你在阶段一打开了 save_safetensors=True）
        if not os.path.isfile(weight_file):
            st_file = os.path.join(stage1_best_dir, "model.safetensors")
            if os.path.isfile(st_file):
                weight_file = st_file
        if not os.path.isfile(weight_file):
            raise FileNotFoundError(f"未找到阶段一最佳权重: {stage1_best_dir}")

        logger.info(f"[Base LR={base_lr}] 使用阶段一最佳权重: {stage1_best_dir}")

        # 逐个阶段二学习率跑（共 4 组）
        for lr2 in STAGE2_LR_GRID:
            if lr2 == 1e-4:
                continue
            run_dir = os.path.join(base_dir, f"s2_lr_{str(lr2).replace('.','p')}")
            os.makedirs(run_dir, exist_ok=True)

            # 初始化模型并加载阶段一最佳权重
            model = RobertaCLS2FC(PRETRAINED_DIR, num_labels=NUM_LABELS)
            if weight_file.endswith(".bin"):
                sd = torch.load(weight_file, map_location="cpu")
            else:
                from safetensors.torch import load_file
                sd = load_file(weight_file)
            model.load_state_dict(sd, strict=True)

            # 阶段二：解冻编码器，端到端训练
            for p in model.roberta.parameters():
                p.requires_grad = True

            optimizer = AdamW(model.parameters(), lr=lr2)
            rec = MetricsRecorder()

            args = TrainingArguments(
                output_dir=run_dir,
                num_train_epochs=EPOCHS_STAGE2,
                per_device_train_batch_size=BATCH_SIZE_STAGE2,
                fp16=FP16,

                logging_strategy="epoch",
                evaluation_strategy="epoch",
                save_strategy="epoch",

                save_total_limit=1,
                load_best_model_at_end=True,
                metric_for_best_model="eval_auc",
                greater_is_better=True,

                report_to="none",
                seed=SEED,
            )

            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                compute_metrics=compute_metrics,
                optimizers=(optimizer, None),
                callbacks=[rec],
            )

            trainer.train()

            # 保存每个学习率的 CSV/图
            csv_path, best_auc, best_epoch = save_run_artifacts(
                rec.records, run_dir, lr2,
                extra_meta={
                    "base_lr_from_stage1": base_lr,
                    "stage1_best_dir": stage1_best_dir
                }
            )

            # 固化阶段二最佳模型到 best_auc_model/
            best_model_dir = os.path.join(run_dir, "best_auc_model")
            os.makedirs(best_model_dir, exist_ok=True)
            trainer.save_model(best_model_dir)        # 写出 pytorch_model.bin / model.safetensors
            tokenizer.save_pretrained(best_model_dir)
            # 保存 config 便于后续一致
            try:
                model.config.save_pretrained(best_model_dir)
            except Exception:
                try:
                    with open(os.path.join(best_model_dir, "config.json"), "w", encoding="utf-8") as f:
                        f.write(model.config.to_json_string())
                except Exception:
                    pass

            # 记录行
            all_rows.append({
                "base_lr": base_lr,
                "lr": lr2,
                "best_auc": float(trainer.state.best_metric) if trainer.state.best_metric is not None else best_auc,
                "best_epoch": best_epoch,
                "csv_path": csv_path,
                "exp_dir": run_dir,
            })

    # 总汇总（跨2×4所有实验）
    df_all = pd.DataFrame(all_rows).sort_values(["best_auc", "base_lr", "lr"], ascending=[False, True, True])
    df_all.to_csv(os.path.join(STAGE2_OUTPUT_ROOT, "stage2_best_auc_summary_all.csv"), index=False)

    # 画所有实验的总曲线
    plot_aggregate(all_rows, STAGE2_OUTPUT_ROOT, title_prefix="Stage2")

    # 全局最佳模型复制到根目录
    if len(df_all) > 0 and pd.notna(df_all.iloc[0]["best_auc"]):
        best = df_all.iloc[0]
        src_dir = os.path.join(best["exp_dir"], "best_auc_model")
        dst_dir = os.path.join(STAGE2_OUTPUT_ROOT, "best_overall_auc_model")
        if os.path.isdir(src_dir):
            shutil.rmtree(dst_dir, ignore_errors=True)
            shutil.copytree(src_dir, dst_dir)
            with open(os.path.join(STAGE2_OUTPUT_ROOT, "best_overall_meta.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "base_lr": float(best["base_lr"]),
                    "stage2_lr": float(best["lr"]),
                    "best_auc": float(best["best_auc"]),
                    "best_epoch": int(best["best_epoch"]) if pd.notna(best["best_epoch"]) else None,
                    "model_dir": "best_overall_auc_model",
                }, f, ensure_ascii=False, indent=2)
            logger.info(f"阶段二全局最佳模型已复制到: {dst_dir}")

    # 分组画图：2 组（每组 4 条曲线）
    plot_grouped_curves(all_rows, STAGE2_OUTPUT_ROOT)
    logger.info("已生成阶段二分组曲线（每个 baseLR 的 4 条 s2LR 曲线）")
    logger.info("==== 阶段二完成 ====")

if __name__ == "__main__":
    main()
