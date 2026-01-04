import pandas as pd
import pickle
from pathlib import Path

# ===== 使用你的路径 =====
MAIN_PKL = '/data/YCH/related_data/your_data_file.pkl'
PEBG_PKL = '/data/YCH/related_data/pebg.pkl'
ID_TXT   = '/data/YCH/related_data/other_rows.txt'
PRO_DICT = '/data/YCH/related_data/pro_id_dict.pickle'
OUT_CSV  = '/data/YCH/related_data/filtered_with_pebg.csv'

JOIN_KEY = 'SubjectID'  # 合并键，按需要调整

# 读取映射字典
with open(PRO_DICT, 'rb') as f:
    pro_id_dict = pickle.load(f)   # 一般是 {旧id: 新id}

# 1) 读取主数据
df = pd.read_pickle(MAIN_PKL)

# 如果需要把 ProblemID/AssignmentID 转成 SubjectID
if 'ProblemID' in df.columns:
    df['MappedID'] = df['ProblemID'].map(pro_id_dict)
    # 如果你要用这个映射后的 ID 替换 SubjectID
    df['SubjectID'] = df['MappedID'].fillna(df['SubjectID'])

# 2) 读取需要的列
need_cols = ['SubjectID', 'Code', 'code-embedding', 'prompt-embedding', 'prompt']
df_small = df[[c for c in need_cols if c in df.columns]].copy()

# 3) 读取 ID 文件
ids = Path(ID_TXT).read_text(encoding='utf-8', errors='ignore')
ids = ids.replace('\n', ',').split(',')
ids = [i.strip() for i in ids if i.strip()]
df_small['SubjectID'] = df_small['SubjectID'].astype(str)
df_small = df_small[df_small['SubjectID'].isin(map(str, ids))]

# 4) 读取 pebg
pebg = pd.read_pickle(PEBG_PKL)
if isinstance(pebg, dict):
    pebg_df = pd.DataFrame(list(pebg.items()), columns=[JOIN_KEY, 'pebg-embedding'])
else:
    # 假设它是个 DataFrame
    emb_col = [c for c in pebg.columns if 'emb' in c.lower()][0]
    pebg_df = pebg[[JOIN_KEY, emb_col]].rename(columns={emb_col: 'pebg-embedding'})

# 如果 pebg 的 SubjectID 也需要映射
pebg_df[JOIN_KEY] = pebg_df[JOIN_KEY].map(pro_id_dict).fillna(pebg_df[JOIN_KEY])

# 5) 合并
out = df_small.merge(pebg_df, on=JOIN_KEY, how='left')

# 6) 只保留最终需要的列
final_cols = [c for c in [JOIN_KEY, 'Code', 'prompt', 'pebg-embedding'] if c in out.columns]
out = out[final_cols]

# 7) 保存
out.to_csv(OUT_CSV, index=False, encoding='utf-8')
print(f"✅ 已保存：{OUT_CSV} ；形状：{out.shape}")
print(out.head())
