import pandas as pd
import numpy as np
import pickle
import re
from pathlib import Path
from typing import List

# ===== 路径（使用你给的路径风格）=====
MAIN_PKL = '/data/YCH/related_data/csedm_dataset.pkl'          # 主数据
ID_TXT   = '/data/YCH/related_data/total.txt'              # 需要的 SubjectID 列表（逗号/换行）
NPZ_EMB  = '/data/YCH/related_data/embedding_300.npz'           # pebg 向量矩阵
PRO_DICT = '/data/YCH/related_data/pro_id_dict.pickle'          # ID <-> index 映射
OUT_PKL = '/data/YCH/related_data/filtered_all_with_pebg.pkl'
     # 输出

# 可能的嵌入键名候选（从 npz 里取）
EMB_KEY_CANDIDATES = ['emb']

def read_ids_from_txt(path: str):
    text = Path(path).read_text(encoding='utf-8', errors='ignore')
    tokens = re.split(r'[,\n\r]+', text)
    print(text)
    print(tokens)
    print(len(tokens))
    return [t.strip() for t in tokens if t.strip()]

def load_embedding_matrix(npz_path: str, key_candidates=EMB_KEY_CANDIDATES) -> np.ndarray:
    f = np.load(npz_path, allow_pickle=True)
    # 标准 npz 访问方式：f.files
    if hasattr(f, 'files'):
        for k in key_candidates:
            if k in f.files:
                arr = f[k]
                print(arr)
                if isinstance(arr, np.ndarray):
                    return arr
        # 如果没找到候选键，退而取第一个
        if f.files:
            return f[f.files[0]]
    # 少数场景（不常见）有人写 e.f.xxx，这里做个兜底
    if hasattr(f, 'f'):
        for k in key_candidates:
            if hasattr(f.f, k):
                arr = getattr(f.f, k)
                if isinstance(arr, np.ndarray):
                    return arr
    raise KeyError(f"在 {npz_path} 中找不到候选键：{key_candidates}；可先打印 f.files 查看实际键名。")

def normalize_id_to_index(mapping: dict, emb_len: int) -> dict:
    """
    将 pro_id_dict 规范化为 ID->index 的 dict。
    支持两种常见格式：
    - ID -> index
    - index -> ID（会自动反转）
    会尽量容忍 int / np.int64 / str(index) 等类型。
    """
    if not isinstance(mapping, dict) or len(mapping) == 0:
        raise ValueError("pro_id_dict.pickle 不是非空 dict。")

    keys = list(mapping.keys())
    vals = list(mapping.values())

    def pct_int_in_range(seq):
        ok = 0
        for x in seq:
            try:
                xi = int(x)
                if 0 <= xi < emb_len:
                    ok += 1
            except Exception:
                pass
        return ok / max(1, len(seq))

    # 情况 A：值像索引（ID->index）
    if pct_int_in_range(vals) >= 0.5:
        return {k: int(v) for k, v in mapping.items() if str(v).isdigit() or isinstance(v, (int, np.integer))}

    # 情况 B：键像索引（index->ID） -> 反转
    if pct_int_in_range(keys) >= 0.5:
        return {v: int(k) for k, v in mapping.items() if str(k).isdigit() or isinstance(k, (int, np.integer))}

    raise ValueError("无法判断 pro_id_dict 的方向（既不像 ID->index 也不像 index->ID）。")

def coerce_series_to_mapping_keys(s: pd.Series, id_to_idx: dict) -> pd.Series:
    """
    将待映射列的类型对齐到 mapping 的键类型：
    - 若 mapping 的键大多是字符串 -> 转成 str
    - 若大多是整数 -> 转成整数（可空的 Int64）
    """
    keys = list(id_to_idx.keys())
    if not keys:
        return s.astype(object)

    # 简单判断键类型“主流”
    n_str = sum(isinstance(k, str) for k in keys[:1000])
    n_int = sum(isinstance(k, (int, np.integer)) for k in keys[:1000])

    if n_int >= n_str:
        return pd.to_numeric(s, errors='coerce').astype('Int64')
    else:
        return s.astype(str)

def pick_best_join_col(df: pd.DataFrame, id_to_idx: dict) :
    """
    在 df 的候选列中挑一个与 id_to_idx 最“对得上”的列。
    候选按优先级：ProblemID > AssignmentID > SubjectID
    """
    candidates = [c for c in ['ProblemID'] if c in df.columns]
    if not candidates:
        raise KeyError("主数据中找不到 ProblemID/AssignmentID/SubjectID 任何一列用于映射。")

    best_col, best_hits, best_coerced = None, -1, None
    for col in candidates:
        s = coerce_series_to_mapping_keys(df[col], id_to_idx)
        hits = s.map(id_to_idx).notna().sum()
        if hits > best_hits:
            best_col, best_hits, best_coerced = col, hits, s
    if best_hits <= 0:
        raise ValueError("无法在主数据任何 ID 列上与 pro_id_dict 对齐。请检查两侧 ID 制式是否一致。")
    return best_col, best_coerced

def main():
    # 1) 读取主数据（只留必要列；ProblemID 如存在会用于映射）
    base_cols = ['SubjectID', 'ProblemID', 'AssignmentID', 'Code', 'prompt','code-embedding', 'prompt-embedding','Score_x']
    df = pd.read_pickle(MAIN_PKL)
    keep_cols = [c for c in base_cols if c in df.columns]
    if 'SubjectID' not in keep_cols:
        raise KeyError("主数据缺少 SubjectID 列。")
    df = df[keep_cols].copy()

    # 2) 用 other_rows.txt 按 SubjectID 过滤
    ids = set(map(str, read_ids_from_txt(ID_TXT)))
    df['SubjectID'] = df['SubjectID'].astype(str)
    df = df[df['SubjectID'].isin(ids)].copy()

    # 3) 载入 pebg 嵌入矩阵
    emb_mat = load_embedding_matrix(NPZ_EMB)
    if emb_mat.ndim != 2:
        raise ValueError(f"嵌入矩阵形状异常：{emb_mat.shape}，期望二维 (N, D)。")
    n_rows, n_dim = emb_mat.shape
    print(f"[info] embedding_300.npz -> shape={emb_mat.shape}")

    # 4) 载入并规范化映射为 ID->index
    with open(PRO_DICT, 'rb') as f:
        raw_map = pickle.load(f)
    id_to_idx = normalize_id_to_index(raw_map, emb_len=n_rows)

    # 5) 自动挑选最佳映射列（优先 ProblemID）
    join_col, join_series = pick_best_join_col(df, id_to_idx)
    print(f"[info] 使用列 `{join_col}` 与 pebg 映射对齐")

    # 6) 根据映射取出每行的向量
    idx_series = join_series.map(id_to_idx)          # 行 -> 索引
    def take_vec(i):
        if pd.isna(i):
            return None
        ii = int(i)
        if 0 <= ii < n_rows:
            return emb_mat[ii].tolist()              # 存成 list，便于序列化到 CSV
        return None

    df['pebg-embedding'] = idx_series.apply(take_vec)

    # 7) 只保留最终需要的列
    final_cols = [c for c in ['SubjectID', 'Code', 'prompt', 'pebg-embedding','code-embedding', 'prompt-embedding','Score_x', 'ProblemID'] if c in df.columns]
    out = df[final_cols].copy()

    # 8) 保存（CSV 会把向量序列化为字符串；如需保真，可另存 pkl/parquet）
    out.to_pickle(OUT_PKL)
    print(f"✅ 已保存：{OUT_PKL}，行数={len(out)}")

    # 也可：out.to_pickle(OUT_CSV.replace('.csv', '.pkl'))
    # 或：out.to_parquet(OUT_CSV.replace('.csv', '.parquet'))

    # print(f"✅ 已保存：{OUT_CSV}，行数={len(out)}，向量维度={n_dim}")
    print(out.head())
    print(out.columns)

if __name__ == "__main__":
    main()
