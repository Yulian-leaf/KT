# -*- coding: utf-8 -*-
from __future__ import annotations
import os, pickle, time
from typing import List, Tuple
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

# ================== Paths & basic config (EDIT AS NEEDED) ==================
PRETRAINED_DIR   = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
DATASET_PKL      = "/data/YCH/related_data/csedm_dataset.pkl"               # has SubjectID, ProblemID, Code, Score_y, prompt-embedding
PRO_ID_DICT_PATH = "/data/YCH/related_data/pro_id_dict.pickle"              # maps ProblemID -> idx
EMB_NPZ_PATH     = "/data/YCH/related_data/embedding_300.npz"               # key: 'pro_final_repre' (N_problems x 300)
OUTPUT_ROOT      = "/data/YCH/process_4to_endpkl_model(three2one)/3part_simplified"

# Sequence packing
SEQ_TARGET_LENGTH = 200
BATCH_SIZE        = 64
MAX_LENGTH        = 512
DEVICE            = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE             = torch.float16 if DEVICE == "cuda" else torch.float32

# ================== Small utilities ==================
def pad_tensor_list(tensors: List[torch.Tensor], T: int, pad_value: float = 0.0) -> torch.Tensor:
    """Pad list of 1D tensors to [T, D]."""
    assert len(tensors) > 0
    d = tensors[0].shape[-1] if tensors[0].ndim == 1 else None
    if d is None: raise ValueError("Only 1D tensors supported")
    out = torch.full((T, d), pad_value, dtype=tensors[0].dtype)
    L = min(len(tensors), T)
    out[:L] = torch.stack(tensors[:L])
    return out

def create_pad_mask(seq_len: int, T: int) -> torch.Tensor:
    """True for padding, False for valid."""
    mask = torch.ones(T, dtype=torch.bool)
    mask[:min(seq_len, T)] = False
    return mask

def chunk_subject_ids(df: pd.DataFrame, subject_col="SubjectID", max_len=200) -> pd.Series:
    """Split each SubjectID into chunks of size max_len: id_1, id_2, ..."""
    order = df.groupby(subject_col).cumcount()
    chunk = (order // max_len) + 1
    return df[subject_col].astype(str) + "_" + chunk.astype(str)

def tqdm_wrap(seq, desc: str, total: int | None = None):
    """Use tqdm if available; otherwise return seq."""
    try:
        from tqdm import tqdm as _tqdm
        return _tqdm(seq, desc=desc, total=total, ncols=100)
    except Exception:
        try:
            import tqdm as _tqdm_mod
            if hasattr(_tqdm_mod, "tqdm"): return _tqdm_mod.tqdm(seq, desc=desc, total=total, ncols=100)
        except Exception:
            pass
    return seq

# ================== Core steps ==================
def load_inputs() -> Tuple[pd.DataFrame, dict, np.ndarray]:
    df = pd.read_pickle(DATASET_PKL).copy()
    needed = ["SubjectID", "ProblemID", "Code", "Score_y", "prompt-embedding"]
    miss = [c for c in needed if c not in df.columns]
    if miss: raise KeyError(f"Missing columns in DATASET_PKL: {miss}")
    df["Code"] = df["Code"].fillna("")
    df["Score"] = (df["Score_y"] >= 2).astype(int)

    with open(PRO_ID_DICT_PATH, "rb") as f:
        pro_id_dict = pickle.load(f)

    npz = np.load(EMB_NPZ_PATH)
    print(npz)
    if "pro_final_repre" not in npz:
        raise KeyError(f"'pro_final_repre' not found in {EMB_NPZ_PATH}")
    pebg_mat = np.asarray(npz["pro_final_repre"], dtype=np.float32) 
    return df, pro_id_dict, pebg_mat

@torch.no_grad()
def extract_codebert_cls(df: pd.DataFrame) -> List[torch.Tensor]:
    """Encoder-only forward to get CLS embedding per row in df['Code']."""
    tok = AutoTokenizer.from_pretrained(PRETRAINED_DIR)
    mdl = AutoModel.from_pretrained(PRETRAINED_DIR).to(DEVICE)
    mdl.eval()

    cls_list: List[torch.Tensor] = []
    texts = df["Code"].tolist()
    it = tqdm_wrap(range(0, len(texts), BATCH_SIZE), desc="forward(CLS)")
    for i in it:
        batch_texts = texts[i:i+BATCH_SIZE]
        enc = tok(batch_texts, truncation=True, max_length=MAX_LENGTH,
                  padding=True, return_tensors="pt")
        enc = {k: v.to(DEVICE, non_blocking=True) for k, v in enc.items()}
        with torch.autocast(DEVICE if DEVICE=="cuda" else "cpu", enabled=(DEVICE=="cuda"), dtype=DTYPE):
            out = mdl(**enc)  # last_hidden_state [B, L, H]
            cls = out.last_hidden_state[:, 0, :].detach().to("cpu", dtype=torch.float32)
        cls_list.extend([row for row in cls])
    if len(cls_list) != len(df):
        raise RuntimeError("CLS count mismatch")
    return cls_list  # list of 1D tensors (H)

def write_seq_pkl(
    df: pd.DataFrame,
    pro_id_dict: dict,
    pebg_mat: np.ndarray,
    code_vectors: List[torch.Tensor],
    outfile: str
):
    """Pack sequences and write a DataFrame pickle."""
    # Precompute aligned side arrays for speed
    pro_idx_all = [int(pro_id_dict[p]) for p in df["ProblemID"].tolist()]
    pebg_all    = [torch.from_numpy(pebg_mat[j]).to(torch.float32) for j in pro_idx_all]      # [N,128]
    prompt_all  = [torch.as_tensor(x, dtype=torch.float32) for x in df["prompt-embedding"]]   # [N,768]
    score_all   = [torch.tensor(int(v), dtype=torch.int64) for v in df["Score"].tolist()]

    # Split subjects into fixed-length chunks
    df2 = df.copy()
    df2["SubjectID"] = chunk_subject_ids(df2, "SubjectID", SEQ_TARGET_LENGTH)

    groups = df2.groupby("SubjectID", sort=False)
    seqs = []
    it = tqdm_wrap(groups, desc=f"pack({os.path.basename(outfile)})", total=groups.ngroups)
    for sid, sub in it:
        rows = sub.index.tolist()
        pebg_seq   = [pebg_all[k]    for k in rows]
        prompt_seq = [prompt_all[k]  for k in rows]
        code_seq   = [code_vectors[k] for k in rows]          # <- goes into code_emb (fc2_act slot)
        score_seq  = [score_all[k]   for k in rows]
        proj_seq   = [torch.tensor(pro_idx_all[k], dtype=torch.int64) for k in rows]

        mask    = create_pad_mask(len(rows), SEQ_TARGET_LENGTH)
        pebg_p  = pad_tensor_list(pebg_seq,   SEQ_TARGET_LENGTH, 0.0)
        topic_p = pad_tensor_list(prompt_seq, SEQ_TARGET_LENGTH, 0.0)
        code_p  = pad_tensor_list(code_seq,   SEQ_TARGET_LENGTH, 0.0)
        score_p = torch.full((SEQ_TARGET_LENGTH,), 0, dtype=torch.int64); score_p[:min(len(rows), SEQ_TARGET_LENGTH)] = torch.stack(score_seq)[:SEQ_TARGET_LENGTH]
        idx_p   = torch.full((SEQ_TARGET_LENGTH,), 0, dtype=torch.int64); idx_p[:min(len(rows), SEQ_TARGET_LENGTH)]   = torch.stack(proj_seq)[:SEQ_TARGET_LENGTH]

        seqs.append({
            "student_id": sid,
            "problem_proj_id": idx_p,           # [T]
            "problem_pebg_emb": pebg_p,         # [T,300]
            "topic_emb": topic_p,               # [T,768]
            "code_emb": code_p,                 # [T,H]  <-- saved at fc2_act slot downstream
            "mask": mask,                       # [T] bool
            "score": score_p,                   # [T]
            "origin_length": len(rows),
        })

    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    pd.DataFrame(seqs).to_pickle(outfile)
    print(f"[saved] {outfile}")

# ================== Orchestrate ==================
def main():
    # 1) Load data & resources
    df, pro_id_dict, pebg_mat = load_inputs()

    # 2) Prepare three sources for code_emb (fc2_act slot)
    # 2.1 CodeBERT CLS (encoder-only)
    codebert_cls = extract_codebert_cls(df)  # list[torch.Tensor]
    # 2.2 prompt embedding (already in df)
    prompt_vecs  = [torch.as_tensor(x, dtype=torch.float32) for x in df["prompt-embedding"]]
    # 2.3 PEBG embedding (per row via ProblemID)
    pebg_vecs = [torch.from_numpy(pebg_mat[int(pro_id_dict[p])]).to(torch.float32) for p in df["ProblemID"]]

    # 3) Write three PKLs, each named mlm5_fc2_act.pkl in separate folders
    out1 = os.path.join(OUTPUT_ROOT, "fc2_act_codecls",  "mlm5_fc2_act.pkl")
    out2 = os.path.join(OUTPUT_ROOT, "fc2_act_prompt",   "mlm5_fc2_act.pkl")
    out3 = os.path.join(OUTPUT_ROOT, "fc2_act_pebg",     "mlm5_fc2_act.pkl")

    write_seq_pkl(df, pro_id_dict, pebg_mat, codebert_cls, out1)
    write_seq_pkl(df, pro_id_dict, pebg_mat, prompt_vecs,  out2)
    write_seq_pkl(df, pro_id_dict, pebg_mat, pebg_vecs,    out3)


def lookup_dataset():
    # 1) 加载 ProblemID -> idx 字典
    with open(PRO_ID_DICT_PATH, "rb") as f:
        pro_id_dict = pickle.load(f)

    print("=== pro_id_dict 基本信息 ===")
    print(f"类型: {type(pro_id_dict)}, 总数: {len(pro_id_dict)}")
    print("前 10 个键值对示例:")
    for i, (k,v) in enumerate(pro_id_dict.items()):
        print(f"  {k} -> {v}")
        if i >= 60: break

    # 2) 加载 PEBG 矩阵
    npz = np.load(EMB_NPZ_PATH)
    if "pro_final_repre" not in npz:
        raise KeyError("'pro_final_repre' not found in npz file")

    pro_repre = npz["pro_repre"]
    pro_final_repre = npz["pro_final_repre"]

    print("=== 基本信息 ===")
    print(f"pro_repre       shape={pro_repre.shape}, dtype={pro_repre.dtype}")
    print(f"pro_final_repre shape={pro_final_repre.shape}, dtype={pro_final_repre.dtype}")

    print("=== 第 1 个题目的 embedding 对比 ===")
    print(f"pro_repre[0] shape={pro_repre[0].shape}")
    print("前 20 个元素:", pro_repre[0])

    print(f"\npro_final_repre[0] shape={pro_final_repre[0].shape}")
    print("前 20 个元素:", pro_final_repre[0])

    pebg = np.asarray(npz["pro_final_repre"], dtype=np.float32)
    print("文件里的所有键：", list(npz.keys()))
    print("\n=== pebg 矩阵基本信息 ===")
    print(f"类型: {type(pebg)}, 形状: {pebg.shape}, dtype: {pebg.dtype}")
    print("前 3 行向量 (每行只显示前 10 个元素):")
    for i in range(min(3, len(pebg))):
        print(f"row {i}: {pebg[i][:20]}")



if __name__ == "__main__":
    main()
    # lookup_dataset()

