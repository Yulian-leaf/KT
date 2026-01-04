import pandas as pd

# 读取pkl
df = pd.read_pickle('super_iice_pkt/data/raw/csedm_dataset.pkl')

# 取出'Code'列并保存为txt，每行为一份代码
df['Code'].to_csv('student_code.txt', index=False, header=False)
