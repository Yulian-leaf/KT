# utils.py
import os
import logging
import hashlib
import unicodedata
import numpy as np
import torch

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
    logger.addHandler(ch); logger.addHandler(fh)
    return logger

def bf16_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        for i in range(torch.cuda.device_count()):
            major, _ = torch.cuda.get_device_capability(i)
            if major < 8:
                return False
        return True
    except Exception:
        return False

def normalize_ids(ids, attn=None, pad_id=None):
    arr = np.asarray(ids, dtype=np.int64)
    if attn is not None:
        alen = int(np.asarray(attn, dtype=np.int64).sum())
        arr = arr[:alen]
    elif pad_id is not None:
        i = len(arr)
        while i > 0 and arr[i - 1] == pad_id:
            i -= 1
        arr = arr[:i]
    return tuple(arr.tolist())

def normalize_code(text: str) -> str:
    if text is None:
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = unicodedata.normalize("NFC", t)
    t = "\n".join([ln.rstrip() for ln in t.split("\n")]).strip("\n")
    return t

def code_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()

def save_best_and_epoch(trainer, base_dir: str, tokenizer, epoch_prefix="epoch"):
    best_dir = os.path.join(base_dir, "best_model")
    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir); tokenizer.save_pretrained(best_dir)
    epoch_tag = f"{epoch_prefix}{int(round(trainer.state.epoch))}" if trainer.state.epoch else f"{epoch_prefix}_unknown"
    epoch_dir = os.path.join(base_dir, epoch_tag)
    os.makedirs(epoch_dir, exist_ok=True)
    trainer.save_model(epoch_dir); tokenizer.save_pretrained(epoch_dir)
    return best_dir, epoch_dir
