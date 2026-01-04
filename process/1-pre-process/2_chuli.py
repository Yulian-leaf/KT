import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_pickle('/data/YCH/super_iice_pkt/data/raw/csedm_dataset.pkl')

# 只要非空代码行
df = df[df["Code"].notna()].copy()
df["code"]  = df["Code"].astype(str)
df["label"] = df["Score_x"].astype("float32") 
df2 = df[['Code', 'label']].rename(columns={'Code': 'code'})
df2.to_csv('/data/YCH/code_classify_score.csv', index=False)
# def my_label(row):
#     if row['Score_x'] ==0:
#         return 0
#     elif row['Score_x'] == 1:
#         return 2
#     else:
#         return 1

# df['label'] = df.apply(my_label, axis=1)
# df = df[df['Code'].notna()]   # 去掉NaN
# df['Code'] = df['Code'].astype(str)   # 全部转字符串

# # 数据集划分：比如9:1的比例
# train_df, test_df = train_test_split(df[['Code', 'label']], test_size=0.1, random_state=42)

# # 重命名列名
# train_df = train_df.rename(columns={'Code': 'code'})
# test_df = test_df.rename(columns={'Code': 'code'})

# 保存为csv
# df2.to_csv('/data/YCH/code_classify.csv', index=False)
# df2.to_csv('/data/YCH/code_classify_3.csv', index=False)
# train_df.to_csv('code_classify_train.csv', index=False)
# test_df.to_csv('code_classify_test.csv', index=False)
