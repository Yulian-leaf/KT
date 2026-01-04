import os
import csv
import time
import json
import logging
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from typing import List, Union, Optional, Tuple
from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    set_seed,
    RobertaForSequenceClassification,
    DataCollatorWithPadding,
)
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_utils import IntervalStrategy
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from safetensors.torch import load_file, save_file


# ========= 可配置区域 =========
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
DATA_CSV = "/data/YCH/process_1to_data/code_label.csv"
# DATA_CSV = "/data/YCH/process_1to_data/code_label_test_yx.csv"
TEST_CSV = "/data/YCH/process_1to_data/code_label_test.csv"  # 已有
NUM_LABELS = 2
MAX_LENGTH = 512

VAL_WITHIN_TRAIN = 0.1

EPOCHS_STAGE1 = 20
LR_HEAD_STAGE1 = 1e-3
BATCH_SIZE_STAGE1 = 32

EPOCHS_STAGE2 = 10
ENCODER_LR_STAGE2 = 5e-5
HEAD_LR_STAGE2 = 5e-5
BATCH_SIZE_STAGE2 = 16 

# 训练日志频率与保存
TRAIN_LOGGING_STEPS = 1000
SAVE_STRATEGY = "epoch"
EARLY_STOP_PATIENCE = 3

# 其他训练细节
SEED = 42
FP16 = True
NUM_PROC = 8
USE_DYNAMIC_PADDING = True
WARMUP_RATIO = 0.06
WEIGHT_DECAY = 0.01
GRAD_ACCUM = 1
DATALOADER_WORKERS = 4
MAX_GRAD_NORM = 1.0
METRIC_FOR_SAVE = "eval_auc_macro"  # 或 "eval_accuracy"
GRADIENT_CHECKPOINTING = False
MODEL_NAME= "3fc_splitdataset_bottleneck_256"

# OUTPUT_ROOT = f"/data/YCH/process_3to_finetuninged_model/code_emb/3fc_splitdataset_everyepochs-yx_test/"

OUTPUT_ROOT = f"/data/YCH/process_3to_finetuninged_model/code_emb/"+MODEL_NAME+'/'

# =================================

# ---- 自定义分类头 ----
class RobertaClassificationHeadWithExtraFC(nn.Module):
    """
    x = CLS
    x = Dropout
    x = ExtraFC(768->768) + tanh
    x = Dense(768->768) + tanh
    x = Dropout
    logits = Out(768->num_labels)
    """
    def __init__(self, config):
        super().__init__()
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.extra_fc = nn.Linear(config.hidden_size, 256)
        self.dense = nn.Linear(256, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)
    def forward(self, features, **kwargs):
        x = features[:, 0, :]          # 取 CLS 向量
        x = self.dropout(x)
        x = self.extra_fc(x)
        x = torch.tanh(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x

    def custom_inference(self, features, **kwargs):
        cls = features[:, 0, :]          # 取 CLS 向量
        fc1_linear = self.extra_fc(cls)
        fc1_act = torch.tanh(fc1_linear)
        fc2_linear = self.dense(fc1_act)
        fc2_act = torch.tanh(fc2_linear)
        logits = self.out_proj(fc2_act)
        result_dict={
            "cls": cls,
            "fc1_linear": fc1_linear,
            "fc1_act": fc1_act,
            "fc2_linear": fc2_linear,
            "fc2_act": fc2_act,
            "logits": logits
        }
        return result_dict

from transformers.modeling_outputs import SequenceClassifierOutput
# 继承原模型，替换分类头
class RobertaForSequenceClassificationWithExtraFC(RobertaForSequenceClassification):
    def __init__(self, config):
        super().__init__(config)
        self.classifier = RobertaClassificationHeadWithExtraFC(config)
        self.post_init()        
    def custom_inference(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the sequence classification/regression loss. Indices should be in `[0, ...,
            config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square loss), If
            `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        sequence_output = outputs[0]
        return self.classifier.custom_inference(sequence_output)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    # AUC (macro)：二分类直接用正类概率，多分类用 OVR 宏平均
    try:
        if logits.shape[1] == 2:
            probs = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
            auc = roc_auc_score(labels, probs)
        else:
            probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
            auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    except Exception:
        auc = float("nan")
    return {
        "accuracy": acc,
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        "auc_macro": auc
    }


def preprocess_function_builder(tokenizer, max_len):
    def _fn(examples):
        tokenized = tokenizer(
            examples["code"],
            truncation=True,
            max_length=max_len,
            padding=False,  # 动态 padding 用 DataCollator 控制
        )
        tokenized["labels"] = examples["label"]
        return tokenized
    return _fn


from safetensors.torch import load_file, save_file

def export_for_inference(hf_dir: str):
    """
    从 HF save_pretrained 产物读取 {roberta.*, classifier.*}，
    重命名成 {roberta.*, fc1.*, fc2.*, out.*}，写出 fc_model.safetensors
    """
    cand = ["model.safetensors", "pytorch_model.safetensors",
            "pytorch_model.bin", "model.bin"]

    ckpt = None
    for name in cand:
        p = os.path.join(hf_dir, name)
        if os.path.isfile(p):
            ckpt = p
            break
    if ckpt is None:
        raise FileNotFoundError(f"no weights in {hf_dir}; tried {cand}")

    # 2) 读取 state_dict
    if ckpt.endswith(".safetensors"):
        sd = load_file(ckpt)  # 正确读取 safetensors
    else:
        sd = torch.load(ckpt, map_location="cpu")

    # 兼容各种包装
    if isinstance(sd, dict) and "state" in sd and isinstance(sd["state"], dict):
        sd = sd["state"]
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]

    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}

    need = [
        "classifier.extra_fc.weight","classifier.extra_fc.bias",
        "classifier.dense.weight","classifier.dense.bias",
        "classifier.out_proj.weight","classifier.out_proj.bias",
    ]
    miss = [k for k in need if k not in sd]
    if miss:
        raise RuntimeError(f"缺少分类头权重: {miss} in {ckpt}")

    out = {k: v for k, v in sd.items() if k.startswith("roberta.")}
    out["fc1.weight"] = sd["classifier.extra_fc.weight"]
    out["fc1.bias"]   = sd["classifier.extra_fc.bias"]
    out["fc2.weight"] = sd["classifier.dense.weight"]
    out["fc2.bias"]   = sd["classifier.dense.bias"]
    out["out.weight"] = sd["classifier.out_proj.weight"]
    out["out.bias"]   = sd["classifier.out_proj.bias"]

    save_file(out, os.path.join(hf_dir, "fc_model.safetensors"))
    print(f"[export] using {os.path.basename(ckpt)} -> fc_model.safetensors  keys={len(out)}")


def save_best_and_epoch(trainer: Trainer, base_dir: str, tokenizer, epoch_prefix="epoch") -> Tuple[str, str]:
    best_dir = os.path.join(base_dir, "best_model")
    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    # export_for_inference(best_dir)

    epoch_val = trainer.state.epoch
    epoch_tag = f"{epoch_prefix}{int(round(epoch_val))}" if epoch_val is not None else f"{epoch_prefix}_unknown"
    epoch_dir = os.path.join(base_dir, epoch_tag)
    os.makedirs(epoch_dir, exist_ok=True)
    trainer.save_model(epoch_dir)
    tokenizer.save_pretrained(epoch_dir)
    # export_for_inference(epoch_dir)
    return best_dir, epoch_dir


def setup_logging(log_dir: str, filename: str = "training.log") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("train_logger")
    logger.setLevel(logging.INFO)
    logger.handlers = []  # 防止重复添加

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(os.path.join(log_dir, filename))
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def bf16_supported() -> bool:
    return torch.cuda.is_available() and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()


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
        # 关键过滤：只认 eval_ 前缀。没有 eval_ 指标就直接返回
        if not any(k.startswith("eval_") for k in metrics.keys()):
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
        metrics = self.trainer.evaluate(
            eval_dataset=self.test_dataset,
            metric_key_prefix="test"   # 关键改动：加 test 前缀
        )

        row = {
            "stage": self.stage_name,
            "epoch": state.epoch,
            "step": state.global_step,
            "test_loss": self._first(metrics, "test_loss", "loss"),
            "test_accuracy": self._first(metrics, "test_accuracy", "accuracy"),
            "test_precision_macro": self._first(metrics, "test_precision_macro", "precision_macro"),
            "test_recall_macro": self._first(metrics, "test_recall_macro", "recall_macro"),
            "test_f1_macro": self._first(metrics, "test_f1_macro", "f1_macro"),
            "test_auc_macro": self._first(metrics, "test_auc_macro", "auc_macro"),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }

        with open(self.csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.header).writerow(row)

class SaveModelAtEpochCallback(TrainerCallback):
    """每个 epoch 结束时保存模型"""
    def __init__(self, tokenizer, base_dir, stage_num, save_epochs=[10, 15], code_txt_lst=None, ):
        self.tokenizer = tokenizer
        self.base_dir = base_dir
        self.save_epochs = save_epochs
        self.code_txt_lst = code_txt_lst
        self.cached_batches = None  # 以 batch 形式缓存 inputs
        self.stage_num = stage_num

    def cache_inputs(self, max_length=512, batch_size=8):
        """预处理并缓存 inputs"""
        if self.code_txt_lst is None:
            raise ValueError("code_txt_lst is None, cannot cache inputs")
        if self.tokenizer is None:
            raise ValueError("tokenizer is None, cannot cache inputs")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # 预处理所有文本
        batched_inputs = []

        # 分批处理文本
        for i in range(0, len(self.code_txt_lst), batch_size):
            batch_texts = self.code_txt_lst[i:i+batch_size]
            
            # 批量 tokenization
            batch_inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
                padding="max_length",
                return_attention_mask=True
            )
            
            # 存储整个 batch
            batch_inputs_device = {
                "input_ids": batch_inputs["input_ids"].to(device),
                "attention_mask": batch_inputs["attention_mask"].to(device)
            }
            batched_inputs.append(batch_inputs_device)
        
        self.cached_batches = batched_inputs
        return batched_inputs

    # def save_code_embeddings(self, model, epoch):
    #     model_dir = os.path.join(self.base_dir, f"epoch_{epoch}")
    #     os.makedirs(model_dir, exist_ok=True)  # 如果目录不存在，自动创建
    #         # 如果还没有缓存 inputs，则进行缓存
    #     if self.cached_batches is None:
    #         self.cache_inputs()
    #         assert self.cached_batches is not None, "cached_inputs should not be None here"
    #     # 使用缓存的 batch inputs 进行推理
    #     with torch.no_grad():
    #         all_embeddings = []
    #         for batch_inputs in self.cached_batches:
    #             # print("batch_inputs:", batch_inputs['input_ids'].shape)
    #             outputs = model.custom_inference(**batch_inputs)
    #             # 提取 batch 中每个样本的 CLS 向量
    #             # batch_embeddings = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]
    #             all_embeddings.append(outputs)
    #             torch.cuda.empty_cache()
    #         # 合并所有 batch 的 embeddings
    #         # print(all_embeddings[0]['cls'].shape)
    #         # embeddings_tensor = torch.cat(all_embeddings, dim=0)
    #         # torch.save(all_embeddings, "embeddings_list.pt")
    #         torch.save(all_embeddings, os.path.join(model_dir, f"stage{self.stage_num}_code_embeddings.pth"))
    #     model.save_pretrained(model_dir)
    #     self.tokenizer.save_pretrained(model_dir)
    #     # export_for_inference(model_dir)
    #     print(f"Stage {self.stage_num}: Epoch {epoch} model saved at {model_dir}")

    def on_epoch_end(self, args, state, control, model=None, tokenizer=None, **kwargs):
        epoch = int(state.epoch)
        if epoch in self.save_epochs:
            self.save_code_embeddings(model, epoch)

    def save_code_embeddings(
        self,
        model,
        epoch: int,
        shard_every: int = 1000,                 # 每多少个 batch 存一片
        keep_keys=("cls", "fc1_linear", "fc1_act", "fc2_linear", "fc2_act"),# 只保留这些 key
        use_half: bool = True                   # 半精度存储，显存减半
    ):
        """
        窗口式在 GPU 累积少量 batch 的指定层 embedding，达到 shard_every 就分片落盘并清空，
        最终合并成一个与原来一致的单文件：stage{stage_num}_code_embeddings.pth
        """
        import gc
        model_dir = os.path.join(self.base_dir, f"epoch_{epoch}")
        os.makedirs(model_dir, exist_ok=True)
        shard_dir = os.path.join(model_dir, f"stage{self.stage_num}_emb_shards")
        os.makedirs(shard_dir, exist_ok=True)

        # 确保缓存好的 batch 在 CPU（cache_inputs 内不要 .to(cuda)）
        if self.cached_batches is None:
            self.cache_inputs()

        device = next(model.parameters()).device
        was_training = model.training
        model.eval()

        use_cuda = torch.cuda.is_available() and (device.type == "cuda")
        # 自动混精仅在 CUDA 下启用
        amp_dtype = torch.float16 if (use_cuda and use_half) else torch.float32

        all_embeddings = []  # 窗口式缓存，定期清空
        shard_idx = 0

        with torch.inference_mode():
            ctx = torch.cuda.amp.autocast(dtype=amp_dtype) if (use_cuda and use_half) else torch.autocast("cpu", enabled=False)
            with ctx:
                for b, batch_inputs in enumerate(self.cached_batches):
                    # —— 临时把本 batch 搬到 GPU 做前向 ——
                    batch_cuda = {k: v.to(device, non_blocking=True) for k, v in batch_inputs.items()}

                    outputs = model.custom_inference(**batch_cuda)

                    # 只保留需要的 key，并切断梯度；如需进一步省显存，可转半精度
                    filtered = {}
                    for k in keep_keys:
                        t = outputs[k].detach()
                        if use_half and t.is_floating_point():
                            # 保持在 GPU 上的半精度张量；torch.save 支持 CUDA 张量
                            t = t.to(torch.float16) if t.dtype != torch.float16 else t
                        filtered[k] = t

                    all_embeddings.append(filtered)

                    # 释放临时变量，减少碎片
                    del outputs, batch_cuda
                    if use_cuda:
                        torch.cuda.empty_cache()

                    # —— 到达一个分片：保存并清空窗口缓存 —— 
                    if (b + 1) % shard_every == 0:
                        shard_path = os.path.join(shard_dir, f"shard_{shard_idx:05d}.pt")
                        torch.save(all_embeddings, shard_path)  # 允许直接保存 CUDA 张量
                        del all_embeddings
                        all_embeddings = []
                        shard_idx += 1
                        if use_cuda:
                            torch.cuda.empty_cache()
                        gc.collect()

                # 收尾：剩余不足一个分片的部分也保存
                if len(all_embeddings) > 0:
                    shard_path = os.path.join(shard_dir, f"shard_{shard_idx:05d}.pt")
                    torch.save(all_embeddings, shard_path)
                    del all_embeddings
                    if use_cuda:
                        torch.cuda.empty_cache()
                    gc.collect()

        # —— 合并所有分片到“原来的单文件名” —— 
        final_list = []
        for fname in sorted(os.listdir(shard_dir)):
            if not fname.endswith(".pt"):
                continue
            part = torch.load(os.path.join(shard_dir, fname), map_location="cuda" if use_cuda else "cpu")
            # part 是一个 list[dict[str, Tensor]]
            final_list.extend(part)
            # 及时释放当前分片
            del part
            if use_cuda:
                torch.cuda.empty_cache()

        final_path = os.path.join(model_dir, f"code_embeddings.pth")
        torch.save(final_list, final_path)
        # 可选：合并后删除分片，节省磁盘
        # import shutil; shutil.rmtree(shard_dir, ignore_errors=True)

        # 释放 CPU/GPU 内存
        del final_list
        if use_cuda:
            torch.cuda.empty_cache()
        gc.collect()

        # 恢复训练状态
        if was_training:
            model.train()

        # 保存模型与导出
        model.save_pretrained(model_dir)
        self.tokenizer.save_pretrained(model_dir)
        export_for_inference(model_dir)

        print(f"Stage {self.stage_num}: Epoch {epoch} model saved at {model_dir}")
        print(f"Embeddings merged to: {final_path}")



def build_training_args(
    out_dir: str,
    epochs: int,
    per_device_bs: int,
    fp16: bool,
    bf16: bool,
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=per_device_bs,
        fp16=fp16,
        bf16=bf16,
        logging_strategy=IntervalStrategy.STEPS,  # 按 step 记录训练日志
        logging_steps=TRAIN_LOGGING_STEPS,        # 每 1000 step 记录一次
        evaluation_strategy=IntervalStrategy.EPOCH,  # 每个 epoch 评估一次（验证集）
        save_strategy=SAVE_STRATEGY,              # 每个 epoch 保存（与早停配合）
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=METRIC_FOR_SAVE,
        greater_is_better=True,
        report_to="none",
        seed=SEED,
        lr_scheduler_type="linear",
        warmup_ratio=WARMUP_RATIO,
        gradient_accumulation_steps=GRAD_ACCUM,
        dataloader_num_workers=DATALOADER_WORKERS,
        max_grad_norm=MAX_GRAD_NORM,
        dataloader_pin_memory=True,
    )


def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    logger = setup_logging(OUTPUT_ROOT)

    logger.info("========== 启动训练 ==========")
    logger.info(f"预训练模型目录: {PRETRAINED_DIR}")
    logger.info(f"数据CSV: {DATA_CSV}")
    logger.info(f"输出根目录: {OUTPUT_ROOT}")

    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_DIR, use_fast=True)
    model = RobertaForSequenceClassificationWithExtraFC.from_pretrained(
        PRETRAINED_DIR, num_labels=NUM_LABELS
    )
    # print(next(model.parameters))

    if GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()
        logger.info("已启用 gradient checkpointing")

    # 数据载入与划分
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

    # >>> NEW: 载入并预处理 TEST_CSV（仅用于每个 epoch 结束时的额外评估）
    raw_test = load_dataset("csv", data_files=TEST_CSV, split="train")
    test_ds = raw_test.map(preprocess_fn, batched=True, num_proc=NUM_PROC)
    test_ds.set_format(type="torch", columns=columns)

    data_collator = None
    if USE_DYNAMIC_PADDING:
        data_collator = DataCollatorWithPadding(
            tokenizer=tokenizer,
            pad_to_multiple_of=8 if FP16 else None
        )
        logger.info("使用动态 padding (DataCollatorWithPadding)")

    # 混合精度设置
    use_bf16 = (not FP16) and bf16_supported()
    use_fp16 = FP16 and not use_bf16
    logger.info(f"混合精度: bf16={use_bf16}, fp16={use_fp16}")

    # ===== 阶段 1：冻结编码器，只训练分类头 =====
    stage1_dir = os.path.join(OUTPUT_ROOT, "stage1")
    os.makedirs(stage1_dir, exist_ok=True)

    for p in model.roberta.parameters():
        p.requires_grad = False
    logger.info("阶段1：已冻结编码器参数，仅训练分类头")

    head_params = list(model.classifier.parameters())
    optimizer_stage1 = AdamW(head_params, lr=LR_HEAD_STAGE1, weight_decay=WEIGHT_DECAY)

    args1 = build_training_args(stage1_dir, EPOCHS_STAGE1, BATCH_SIZE_STAGE1, use_fp16, use_bf16)


    import pandas as pd
    dataset = pd.read_pickle("/data/YX/dataset/csedm/csedm_dataset.pkl")
    code_txt_lst = dataset['Code'].tolist()
    # this block added by yx

    save_model_callback = SaveModelAtEpochCallback(tokenizer, stage1_dir, stage_num=1, save_epochs=[5,10,15,20], code_txt_lst=code_txt_lst)
    
    train_csv_logger1 = TrainCSVLogger(csv_path=os.path.join(stage1_dir, "train_logs.csv"), stage_name="stage1")
    eval_csv_logger1 = EvalCSVLogger(csv_path=os.path.join(stage1_dir, "eval_logs.csv"), stage_name="stage1")

    # >>> NEW: 测试集记录回调（每个 epoch 一次）
    test_csv_logger1 = TestCSVLogger(csv_path=os.path.join(stage1_dir, "test_logs.csv"), stage_name="stage1")

    trainer1 = Trainer(
        model=model,
        args=args1,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        data_collator=data_collator,
        optimizers=(optimizer_stage1, None),  # scheduler 由 Trainer 根据 args 创建
        callbacks=[train_csv_logger1, eval_csv_logger1, test_csv_logger1, save_model_callback],  # >>> NEW
    )

    # >>> NEW: 注入 Trainer 与 test_ds
    test_csv_logger1.trainer = trainer1
    test_csv_logger1.test_dataset = test_ds

    logger.info("======== 阶段 1 开始训练 ========")
    trainer1.train()
    best1, epoch1 = save_best_and_epoch(trainer1, stage1_dir, tokenizer)
    logger.info(f"阶段 1 保存完成：best_dir={best1} | epoch_dir={epoch1}")

    # 加载第一阶段第10轮与第15轮模型的最佳模型路径
    # best_model_5_epoch = os.path.join(stage1_dir, "epoch_5")
    # best_model_10_epoch = os.path.join(stage1_dir, "epoch_10")
    # best_model_15_epoch = os.path.join(stage1_dir, "epoch_15")
    # best_model_20_epoch = os.path.join(stage1_dir, "epoch_20")
    # 第二阶段训练配置
    # stage2_dir_5 = os.path.join(OUTPUT_ROOT, "stage2_epoch10")
    # stage2_dir_10 = os.path.join(OUTPUT_ROOT, "stage2_epoch10")
    # stage2_dir_15 = os.path.join(OUTPUT_ROOT, "stage2_epoch15")
    # stage2_dir_20 = os.path.join(OUTPUT_ROOT, "stage2_epoch20")

    # ===== 阶段 2：解冻编码器，训练全模型 =====
    # stage2_dir = os.path.join(OUTPUT_ROOT, "stage2")
    for EPOCH in [5, 10, 20]:
        stage2_dir=os.path.join(OUTPUT_ROOT, f"stage2_epoch{EPOCH}")
        os.makedirs(stage2_dir, exist_ok=True)
        best_model=os.path.join(stage1_dir, f"epoch_{EPOCH}")
        model = RobertaForSequenceClassificationWithExtraFC.from_pretrained(best_model, num_labels=NUM_LABELS)

        logger.info("======== 阶段 2：解冻编码器，训练全模型 ========")
        for p in model.roberta.parameters():
            p.requires_grad = True

        # 分组学习率（编码器小、分类头大）
        encoder_params, head_params = [], []
        for name, p in model.named_parameters():
            if name.startswith("roberta."):
                encoder_params.append(p)
            else:
                head_params.append(p)

        optimizer_stage2 = AdamW(
            [
                {"params": encoder_params, "lr": ENCODER_LR_STAGE2, "weight_decay": WEIGHT_DECAY},
                {"params": head_params,    "lr": HEAD_LR_STAGE2,    "weight_decay": WEIGHT_DECAY},
            ]
        )

        args2 = build_training_args(stage2_dir, EPOCHS_STAGE2, BATCH_SIZE_STAGE2, use_fp16, use_bf16)

        train_csv_logger2 = TrainCSVLogger(csv_path=os.path.join(stage2_dir, "train_logs.csv"), stage_name="stage2")
        eval_csv_logger2 = EvalCSVLogger(csv_path=os.path.join(stage2_dir, "eval_logs.csv"), stage_name="stage2")

        # >>> NEW: 测试集记录回调（每个 epoch 一次）
        test_csv_logger2 = TestCSVLogger(csv_path=os.path.join(stage2_dir, "test_logs.csv"), stage_name="stage2")
        
        save_model_callback = SaveModelAtEpochCallback(tokenizer, stage2_dir, stage_num=2, save_epochs=[3, 5, 7], code_txt_lst=code_txt_lst)
        trainer2 = Trainer(
            model=model,
            args=args2,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
            data_collator=data_collator,
            optimizers=(optimizer_stage2, None),
            callbacks=[train_csv_logger2, eval_csv_logger2, test_csv_logger2,save_model_callback],  # >>> NEW
        )

        # >>> NEW: 注入 Trainer 与 test_ds
        test_csv_logger2.trainer = trainer2
        test_csv_logger2.test_dataset = test_ds

        trainer2.train()
        best2, epoch2 = save_best_and_epoch(trainer2, stage2_dir, tokenizer)
        logger.info(f"阶段 2 保存完成：best_dir={best2} | epoch_dir={epoch2}")

        # ===== 训练+验证合并评估（注意：非独立测试集） =====
        # full_train_val_ds = concatenate_datasets([train_ds, val_ds])
        # logger.info("使用训练集 + 验证集评估模型（非最终测试指标，仅供参考）")
        # eval_res = trainer2.evaluate(full_train_val_ds)
        # logger.info("Final Eval on train+val: %s", json.dumps(eval_res,/ ensure_ascii=False, indent=2))

        logger.info("训练完成！各阶段 CSV 已分别写入：train_logs.csv / eval_logs.csv / test_logs.csv")


if __name__ == "__main__":
    main()
