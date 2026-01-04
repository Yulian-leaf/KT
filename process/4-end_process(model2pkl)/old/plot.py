import pandas as pd
import matplotlib.pyplot as plt

# 设定文件路径
file_path_stage1 = '/data/YCH/process_3to_finetuninged_model/firstfreeze_secondtot_splitdataset/stage1/test_logs.csv'
file_path_stage2 = '/data/YCH/process_3to_finetuninged_model/firstfreeze_secondtot_splitdataset/stage2/test_logs.csv'

# 读取 stage1 和 stage2 数据
df_stage1 = pd.read_csv(file_path_stage1)
df_stage2 = pd.read_csv(file_path_stage2)

# 获取 stage1 的最大 epoch 值
max_epoch_stage1 = df_stage1['epoch'].max()

# 调整 stage2 的 epoch，使其从 stage1 的最大 epoch 开始
df_stage2['epoch'] = df_stage2['epoch'] + max_epoch_stage1

# 将 stage2 的 'stage' 字段修改为 'stage1'（或者也可以直接改为 stage2）
df_stage2['stage'] = df_stage2['stage'].replace('stage2', 'stage1')

# 合并 stage1 和 stage2 的数据
df_combined = pd.concat([df_stage1, df_stage2], ignore_index=True)

# 过滤出 epoch 为整数的行
df_filtered = df_combined[df_combined['epoch'] == df_combined['epoch'].astype(int)]
out_path = "/data/YCH/process_3to_finetuninged_model/firstfreeze_secondtot_splitdataset"
# 绘制 'epoch' 与 'test_auc' 的关系图
plt.figure(figsize=(10, 6))
plt.plot(df_filtered['epoch'], df_filtered['test_auc'], marker='o', color='b')
plt.title('Epoch vs Test AUC')
plt.xlabel('Epoch')
plt.ylabel('Test AUC')
plt.grid(True)
plt.savefig(out_path, dpi=150)
plt.close()
# plt.show()
