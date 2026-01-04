import re
import numpy as np
import pandas as pd
from pathlib import Path

# -------- 路径 --------
TXT_PATH = Path("/data/YCH/related_data/first_row.txt")
PKL_PATH = Path("/data/YCH/related_data/csedm_dataset.pkl")
OUT_CSV  = Path("/data/YCH/related_data/code_test_label_3.csv")

# -------- 1) 读取 SubjectID 列表（支持逗号/换行/空白混合分隔）--------
raw = TXT_PATH.read_text(encoding="utf-8", errors="ignore")
subject_ids = [t.strip() for t in re.split(r"[\s,]+", raw) if t.strip()]
# 去重但保持顺序
subject_ids = list(dict.fromkeys(subject_ids))
print(f"SubjectID 数量：{len(subject_ids)}")

# -------- 2) 读 pkl 并过滤出只包含这些 SubjectID 的行 --------
df = pd.read_pickle(PKL_PATH)
# 保险起见转成字符串比较（避免数值/字符串混合导致匹配失败）
filtered = df[df["SubjectID"].astype(str).isin(subject_ids)].copy()
print(f"按 SubjectID 过滤后形状：{filtered.shape}")

# -------- 3) 构造 label（Score_x==1 → 1，否则 0），并提取 Code/label 两列 --------
# 转为 float；无法转换变 NaN
# 先转 float
filtered["_scorex_float"] = pd.to_numeric(filtered["Score_x"], errors="coerce")

# 自定义逻辑
def label_func(x):
    if np.isclose(x, 1.0, atol=1e-8):
        return 2
    elif np.isclose(x, 0.0, atol=1e-8):
        return 0
    elif 0 < x < 1:
        return 1
    else:
        return 0  # 其他情况（比如 NaN 或不在范围内），默认给 0

filtered["label"] = filtered["_scorex_float"].apply(label_func)


out_df = filtered[["Code", "label"]].rename(columns={"Code": "code"})
print(out_df.head())

# -------- 4) 保存结果 --------
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
out_df.to_csv(OUT_CSV, index=False, encoding="utf-8")
print(f"已保存：{OUT_CSV}")
print(f"正样本(label=1)数量：{int((out_df['label']==1).sum())} / 总数：{len(out_df)}")
