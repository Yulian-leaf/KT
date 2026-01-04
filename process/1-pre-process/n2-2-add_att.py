import os
import pandas as pd
from transformers import RobertaTokenizer, RobertaConfig

# 配置
PRETRAINED_DIR = "/data/YCH/process_2to_onlymlm_model/plcodebert-mlm-5"
IN_PKL  = "/data/YCH/related_data/filtered_all_with_pebg.pkl"                # 你的原始 pkl
OUT_PKL = "/data/YCH/related_data/filtered_all_with_pebg_att.pkl"  # 训练脚本要用的 pkl
MAX_LEN = 512  # 一般 RoBERTa/CodeBERT 最大 512

# 1. 加载 tokenizer
tokenizer = RobertaTokenizer.from_pretrained(PRETRAINED_DIR)

# 2. 读原始 pkl
df = pd.read_pickle(IN_PKL)
print("原始数据列：", df.columns)

# 3. 对 Code 列做编码
codes = df["Code"].fillna("").astype(str).tolist()
enc = tokenizer(
    codes,
    padding="max_length",
    truncation=True,
    max_length=MAX_LEN,
    return_attention_mask=True,
)

df["code-token"]     = enc["input_ids"]
df["attention_mask"] = enc["attention_mask"]
if "code-embedding" in df.columns:
    df = df.drop(columns=["code-embedding"])
# 4. 检查长度一致性
lens = set(map(len, df["code-token"]))
mask_lens = set(map(len, df["attention_mask"]))
print("编码后序列长度：", lens)
assert len(lens) == 1 and len(mask_lens) == 1, "长度不一致，请检查！"

# 5. 保存为新的 pkl
os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
df.to_pickle(OUT_PKL)
print(f"已保存：{OUT_PKL}")
