# =================================
# three2one（PKL版，自动合成维度，无投影）
# - 仅从一个 PKL 读取：Code_token、attention_mask、prompt_emb、pebg_emb、Score_x
# - 两阶段微调（冻结头 -> 端到端）
# - 合成维度 = 实际拼接维度（或 sum），不做线性投影
# - 仅 second_fc_dim 可配置
# - 批量跑 4 个实验
# =================================

import os
import time
import csv
import json
import logging
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from datasets import Dataset, concatenate_datasets
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from transformers import (
    set_seed,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    RobertaTokenizer,
    RobertaConfig,
    RobertaForSequenceClassification,
    AdamW,
    TrainerCallback,
)
from transformers.modeling_outputs import SequenceClassifierOutput

# ========= 基础配置（按需改） =========
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
DATA_PKL       = "/data/YCH/related_data/filtered_with_pebg_att.pkl"   # pkl 需含：Code_token, attention_mask, prompt_emb, pebg_emb, Score_x

# pkl 列名
PKL_INPUT_IDS_COL   = "code-token"
PKL_ATTENTION_COL   = "attention_mask"
PKL_PROMPT_COL      = "prompt-embedding"
PKL_PEBG_COL        = "pebg-embedding"
PKL_LABEL_COL       = "Score_x"

# 向量维度（按你数据实际改）
PROMPT_DIM = 768
PEBG_DIM   = 128   # 如果你的 pebg 是 300 维，这里改为 300

# 训练超参（与首版保持一致）
NUM_LABELS        = 2
VAL_WITHIN_TRAIN  = 0.1
EPOCHS_STAGE1     = 20
LR_HEAD_STAGE1    = 1e-3
BATCH_SIZE_STAGE1 = 32
SAVE_STEPS_STAGE1 = 1000
LOGGING_STEPS     = 200
EARLY_STOP_PATIENCE = 3

EPOCHS_STAGE2     = 10
LR_HEAD_STAGE2    = 5e-5
BATCH_SIZE_STAGE2 = 32
SAVE_STEPS_STAGE2 = 1000

SEED     = 42
FP16     = True
BF16     = False
NUM_PROC = 8  # 数据已是 id 序列，无需 tokenize，1 或 8 都可

# ============== 日志 ==============
def setup_logger(save_dir: str) -> logging.Logger:
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger("train_logger")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))

    fh = logging.FileHandler(os.path.join(save_dir, "train.log"), encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger

class EpochCSVCallback(TrainerCallback):
    def __init__(self, csv_path: str, stage_tag: str, logger: logging.Logger):
        self.csv_path = csv_path
        self.stage_tag = stage_tag
        self.logger = logger
        self.header = [
            "stage", "epoch", "step",
            "eval_loss", "eval_accuracy", "eval_precision_macro",
            "eval_recall_macro", "eval_f1_macro", "eval_auc_macro",
            "timestamp"
        ]
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.header).writeheader()

    @staticmethod
    def _first(metrics: dict, *candidates):
        for k in candidates:
            if k in metrics: return metrics[k]
        return None

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if not ((getattr(args, "local_rank", -1) in (-1, 0)) and getattr(args, "process_index", 0) == 0):
            return
        row = {
            "stage": self.stage_tag,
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
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.header).writerow(row)
        self.logger.info(
            f"[{self.stage_tag}] epoch={row['epoch']}, loss={row['eval_loss']}, "
            f"acc={row['eval_accuracy']}, f1={row['eval_f1_macro']}, auc={row['eval_auc_macro']}"
        )

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple): logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(labels, logits[:, 1]) if logits.shape[1] == 2 \
              else roc_auc_score(labels, logits, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")
    return {"accuracy": acc, "precision_macro": p, "recall_macro": r, "f1_macro": f1, "auc_macro": auc}

# ====== Side 合成（自动维度）======
class SideFusion(nn.Module):
    """
    mode="concat": 直接拼接（默认）
    mode="sum":    按元素相加（要求维度相等）
    返回张量的最后一维就是“合成后维度”（自动决定）
    """
    def __init__(self, mode: str = "concat"):
        super().__init__()
        assert mode in ("concat", "sum")
        self.mode = mode

    def forward(self, prompt: Optional[torch.Tensor], pebg: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if prompt is None and pebg is None:
            return None
        if prompt is None: return pebg
        if pebg   is None: return prompt
        if self.mode == "concat":
            return torch.cat([prompt, pebg], dim=-1)
        # sum
        if prompt.size(-1) != pebg.size(-1):
            raise ValueError(f"sum 模式要求同维度：prompt={prompt.size(-1)}, pebg={pebg.size(-1)}")
        return prompt + pebg

# ====== 分类头（第二层隐藏维度可配）======
# ====== 分类头（新增：side 向量先过一层 FC 再参与拼接/融合）======
class RobertaConcatClassificationHead(nn.Module):
    """
    新增：
    - side_prompt_fc / side_pebg_fc：在拼接/融合前各自过一层 Linear (+tanh)，输出维度与输入相同（等维“非线性重标定”，不改变维度）
    - 内部完成 side 的融合（concat/sum），再按 concat_at=('cls'|'post_extra') 融到主干
    这样放在 classifier 里，阶段1也会训练到这些参数。
    """
    def __init__(self, config, side_dim_prompt: int, side_dim_pebg: int,
                 side_source: str, fusion_mode: str, concat_at: str, second_fc_dim: int):
        super().__init__()
        assert concat_at in ("cls", "post_extra")
        assert fusion_mode in ("concat", "sum")
        assert side_source in ("none", "prompt", "pebg", "both")

        self.concat_at    = concat_at
        self.side_source  = side_source
        self.fusion_mode  = fusion_mode
        self.side_dim_prompt = side_dim_prompt
        self.side_dim_pebg   = side_dim_pebg
        self.second_fc_dim   = second_fc_dim

        # 侧向量等维预处理 FC（保持“无投影”语义，纯非线性变换；如需改维可把 out_features 改成你想要的）
        if side_source in ("prompt", "both"):
            self.side_prompt_fc = nn.Linear(side_dim_prompt, side_dim_prompt)
        else:
            self.side_prompt_fc = None
        if side_source in ("pebg", "both"):
            self.side_pebg_fc   = nn.Linear(side_dim_pebg, side_dim_pebg)
        else:
            self.side_pebg_fc   = None

        # 计算融合后的有效 side 维度
        if side_source == "none":
            side_dim_effective = 0
        elif side_source == "prompt":
            side_dim_effective = side_dim_prompt
        elif side_source == "pebg":
            side_dim_effective = side_dim_pebg
        else:  # both
            if fusion_mode == "concat":
                side_dim_effective = side_dim_prompt + side_dim_pebg
            else:
                if side_dim_prompt != side_dim_pebg:
                    raise ValueError("sum 模式要求 prompt 与 pebg 维度一致")
                side_dim_effective = side_dim_prompt
        self.side_dim_effective = side_dim_effective

        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        in_dim_extra = (config.hidden_size + side_dim_effective) if (side_dim_effective > 0 and concat_at == "cls") else config.hidden_size
        self.extra_fc = nn.Linear(in_dim_extra, config.hidden_size)

        in_dim_dense = (config.hidden_size + side_dim_effective) if (side_dim_effective > 0 and concat_at == "post_extra") else config.hidden_size
        self.dense = nn.Linear(in_dim_dense, second_fc_dim)

        self.out_proj = nn.Linear(second_fc_dim, config.num_labels)

    def _fuse_side(self, side_prompt: Optional[torch.Tensor], side_pebg: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        # 先分别过等维 FC + tanh
        p = None
        e = None
        if self.side_prompt_fc is not None and side_prompt is not None:
            p = torch.tanh(self.side_prompt_fc(side_prompt.float()))
        if self.side_pebg_fc is not None and side_pebg is not None:
            e = torch.tanh(self.side_pebg_fc(side_pebg.float()))

        # 按 side_source 取用
        if self.side_source == "none":
            return None
        if self.side_source == "prompt":
            return p
        if self.side_source == "pebg":
            return e
        # both
        if p is None and e is None:
            return None
        if self.fusion_mode == "concat":
            p_ = p if p is not None else torch.zeros_like(e)
            e_ = e if e is not None else torch.zeros_like(p)
            return torch.cat([p_, e_], dim=-1)
        # sum
        if p is None or e is None:
            raise ValueError("sum 模式要求 prompt 与 pebg 同时提供")
        if p.size(-1) != e.size(-1):
            raise ValueError("sum 模式要求 prompt 与 pebg 维度一致")
        return p + e

    def forward(self, sequence_output: torch.Tensor,
                side_prompt: Optional[torch.Tensor] = None,
                side_pebg: Optional[torch.Tensor] = None):
        x = sequence_output[:, 0, :]  # CLS
        x = self.dropout(x)

        fused = self._fuse_side(side_prompt, side_pebg)

        if self.side_dim_effective > 0 and self.concat_at == "cls":
            if fused is None:
                raise ValueError("concat_at='cls' 需提供 side 向量")
            x = torch.cat([x, fused], dim=-1)

        x = torch.tanh(self.extra_fc(x))

        if self.side_dim_effective > 0 and self.concat_at == "post_extra":
            if fused is None:
                raise ValueError("concat_at='post_extra' 需提供 side 向量")
            x = torch.cat([x, fused], dim=-1)

        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)


class RobertaForSequenceClassificationThree2One(RobertaForSequenceClassification):
    """
    只改模型：把 side 的等维 FC 预处理和融合都放到 classifier 里，
    其余训练/数据流水线不变。
    """
    def __init__(self, config):
        super().__init__(config)
        self.concat_at       = getattr(config, "concat_at", "post_extra")
        self.side_source     = getattr(config, "side_source", "none")
        self.side_dim_prompt = getattr(config, "side_dim_prompt", 768)
        self.side_dim_pebg   = getattr(config, "side_dim_pebg", 128)
        self.fusion_mode     = getattr(config, "fusion_mode", "concat")
        self.second_fc_dim   = getattr(config, "second_fc_dim", config.hidden_size)

        self.classifier = RobertaConcatClassificationHead(
            config=config,
            side_dim_prompt=self.side_dim_prompt,
            side_dim_pebg=self.side_dim_pebg,
            side_source=self.side_source,
            fusion_mode=self.fusion_mode,
            concat_at=self.concat_at,
            second_fc_dim=self.second_fc_dim,
        )
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        side_prompt=None,   # [B, PROMPT_DIM]
        side_pebg=None,     # [B, PEBG_DIM]
        **kwargs
    ):
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            **kwargs
        )
        sequence_output = outputs.last_hidden_state

        logits = self.classifier(
            sequence_output,
            side_prompt=side_prompt,
            side_pebg=side_pebg
        )

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))

        return SequenceClassifierOutput(
            loss=loss, logits=logits,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions,
        )


def save_best_and_epoch(trainer: Trainer, base_dir: str, tokenizer: RobertaTokenizer, epoch_prefix="epoch"):
    best_dir = os.path.join(base_dir, "best_model")
    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir); tokenizer.save_pretrained(best_dir)
    epoch_tag = f"{epoch_prefix}{int(round(trainer.state.epoch))}" if trainer.state.epoch else f"{epoch_prefix}_unknown"
    epoch_dir = os.path.join(base_dir, epoch_tag)
    os.makedirs(epoch_dir, exist_ok=True)
    trainer.save_model(epoch_dir); tokenizer.save_pretrained(epoch_dir)
    return best_dir, epoch_dir

# ====== 读取 PKL 为 HF Dataset ======
def load_hf_dataset_from_pkl(pkl_path: str) -> Dataset:
    df = pd.read_pickle(pkl_path)

    if PKL_LABEL_COL not in df.columns:
        raise ValueError(f"PKL 缺少标签列：{PKL_LABEL_COL}")
    def _to01(x):
        try: v = float(x); return 1 if v == 1.0 or v == 1 else 0
        except Exception: return int(x)
    df["labels"] = df[PKL_LABEL_COL].apply(_to01)

    for col in [PKL_INPUT_IDS_COL, PKL_ATTENTION_COL]:
        if col not in df.columns:
            raise ValueError(f"PKL 缺少列：{col}")
    df["input_ids"] = df[PKL_INPUT_IDS_COL]
    df["attention_mask"] = df[PKL_ATTENTION_COL]

    if PKL_PROMPT_COL in df.columns:
        def _to_prompt(arr):
            if arr is None: return np.zeros((PROMPT_DIM,), dtype=np.float32)
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 0: return np.zeros((PROMPT_DIM,), dtype=np.float32)
            if a.shape[-1] != PROMPT_DIM:
                raise ValueError(f"prompt 维度不匹配：期望 {PROMPT_DIM}，实得 {a.shape[-1]}")
            return a
        df["side_prompt"] = df[PKL_PROMPT_COL].apply(_to_prompt)

    if PKL_PEBG_COL in df.columns:
        def _to_pebg(arr):
            if arr is None: return np.zeros((PEBG_DIM,), dtype=np.float32)
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 0: return np.zeros((PEBG_DIM,), dtype=np.float32)
            if a.shape[-1] != PEBG_DIM:
                raise ValueError(f"pebg 维度不匹配：期望 {PEBG_DIM}，实得 {a.shape[-1]}")
            return a
        df["side_pebg"] = df[PKL_PEBG_COL].apply(_to_pebg)

    return Dataset.from_pandas(df, preserve_index=False)

# ============== 多实验循环 ==============
def main():
    set_seed(SEED)
    base_out = "/data/YCH/process_3to_finetuninged_model/three2one_beforeadd_fc"
    os.makedirs(base_out, exist_ok=True)
    logger = setup_logger(base_out)

    tokenizer = RobertaTokenizer.from_pretrained(PRETRAINED_DIR)

    logger.info(f"加载 PKL: {DATA_PKL}")
    raw_all = load_hf_dataset_from_pkl(DATA_PKL)
    tv = raw_all.train_test_split(test_size=VAL_WITHIN_TRAIN, seed=SEED)
    base_train_ds, base_val_ds = tv["train"], tv["test"]
    logger.info(f"训练样本数：{len(base_train_ds)}，验证样本数：{len(base_val_ds)}")

    # 4 个实验（合成维度自动决定；仅 second_fc_dim/concat_at/side_source 可配）
    EXPERIMENTS = [
        dict(
            name="prompt_postExtra_2fc_dense768",
            side_source="prompt",
            concat_at="post_extra",
            fusion_mode="concat",
            second_fc_dim=768,
        ),
        # dict(
        #     name="prompt_clsConcat_3fc_dense768",
        #     side_source="prompt",
        #     concat_at="cls",
        #     fusion_mode="concat",
        #     second_fc_dim=768,
        # ),
    ]
    # - side_source: "none" | "prompt" | "pebg" | "both"
    # - concat_at:   "cls" | "post_extra"
    # - fusion:      "concat"（默认）或 "sum"（可选）
    for exp in EXPERIMENTS:
        out_dir = os.path.join(base_out, exp["name"])
        os.makedirs(out_dir, exist_ok=True)
        logger.info(f"=== 开始实验：{exp['name']} ===")

        # 配置（把必要信息写进 config，保存可复现）
        config = RobertaConfig.from_pretrained(PRETRAINED_DIR)
        config.num_labels      = NUM_LABELS
        config.concat_at       = exp["concat_at"]
        config.side_source     = exp["side_source"]
        config.side_dim_prompt = PROMPT_DIM
        config.side_dim_pebg   = PEBG_DIM
        config.fusion_mode     = exp["fusion_mode"]    # "concat" 或 "sum"
        config.second_fc_dim   = exp["second_fc_dim"]

        model = RobertaForSequenceClassificationThree2One.from_pretrained(PRETRAINED_DIR, config=config)

        # 选择张量列
        train_ds = base_train_ds
        val_ds   = base_val_ds
        columns = ["input_ids", "attention_mask", "labels"]
        if exp["side_source"] in ("prompt", "both"): columns.append("side_prompt")
        if exp["side_source"] in ("pebg", "both"):   columns.append("side_pebg")
        train_ds.set_format(type="torch", columns=columns)
        val_ds.set_format(  type="torch", columns=columns)

        # 阶段 1：冻结编码器
        logger.info("[阶段1] 冻结编码器，只训练头")
        stage1_dir = os.path.join(out_dir, "stage1")
        args1 = TrainingArguments(
            output_dir=stage1_dir,
            num_train_epochs=EPOCHS_STAGE1,
            per_device_train_batch_size=BATCH_SIZE_STAGE1,
            fp16=FP16, bf16=BF16,
            logging_steps=LOGGING_STEPS,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            save_steps=SAVE_STEPS_STAGE1,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_auc_macro",
            greater_is_better=True,
            report_to="none",
            seed=SEED,
            dataloader_num_workers=NUM_PROC,
        )
        for p in model.roberta.parameters(): p.requires_grad = False
        optim1 = AdamW(list(model.classifier.parameters()), lr=LR_HEAD_STAGE1)
        cb1 = EpochCSVCallback(os.path.join(stage1_dir, "metrics_by_epoch.csv"), "stage1", logger)

        trainer1 = Trainer(
            model=model,
            args=args1,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
            optimizers=(optim1, None),
            callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE), cb1],
        )
        trainer1.train()
        best1, epoch1 = save_best_and_epoch(trainer1, stage1_dir, tokenizer)
        logger.info(f"[阶段1] 保存 best={best1} | epoch_dir={epoch1}")

        # 阶段 2：端到端
        logger.info("[阶段2] 解冻编码器，端到端训练")
        for p in model.roberta.parameters(): p.requires_grad = True
        stage2_dir = os.path.join(out_dir, "stage2")
        args2 = TrainingArguments(
            output_dir=stage2_dir,
            num_train_epochs=EPOCHS_STAGE2,
            per_device_train_batch_size=BATCH_SIZE_STAGE2,
            fp16=FP16, bf16=BF16,
            logging_steps=LOGGING_STEPS,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            save_steps=SAVE_STEPS_STAGE2,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_auc_macro",
            greater_is_better=True,
            report_to="none",
            seed=SEED,
            dataloader_num_workers=NUM_PROC,
        )
        optim2 = AdamW(model.parameters(), lr=LR_HEAD_STAGE2)
        cb2 = EpochCSVCallback(os.path.join(stage2_dir, "metrics_by_epoch.csv"), "stage2", logger)

        trainer2 = Trainer(
            model=model,
            args=args2,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
            optimizers=(optim2, None),
            callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE), cb2],
        )
        trainer2.train()
        best2, epoch2 = save_best_and_epoch(trainer2, stage2_dir, tokenizer)
        logger.info(f"[阶段2] 保存 best={best2} | epoch_dir={epoch2}")

        # 最终评估（train+val）
        final_metrics = trainer2.evaluate(concatenate_datasets([train_ds, val_ds]))
        pd.DataFrame([final_metrics]).to_csv(os.path.join(out_dir, "final_metrics.csv"), index=False)
        with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(exp, f, ensure_ascii=False, indent=2)
        logger.info(f"=== 实验完成：{exp['name']} | final={final_metrics} ===\n")

if __name__ == "__main__":
    main()
