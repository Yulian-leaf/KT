import numpy as np
data = np.load('train_students_array.npy', allow_pickle=True)

# 计算节点数量
unique_nodes = set(data)  # 找到所有唯一的节点
node_count = len(unique_nodes)

# 计算路径数量
# 假设路径由标识符的前缀（例如 '8db66f2fc805310b86589bd1aeaa2cd7'）组成，且路径对由标识符后缀（'1' 和 '2'）区分
path_count = len(set([x.split('_')[0] for x in data]))  # 计算路径数量

print(f"Node Count: {node_count}")
print(f"Path Count: {path_count}")
