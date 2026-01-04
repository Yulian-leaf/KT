import torch
import pandas as pd
import pickle
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm
import numpy as np
from model_pnn import PNN  # 你自己的模型
import random
# 固定随机种子
def set_random_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def pad_tensor_list(tensor_list, target_length, pad_value=0):
    feature_dim = tensor_list[0].shape[-1] if len(tensor_list[0].shape) > 0 else 0
    if feature_dim > 0:
        padded_tensor = torch.full((target_length, feature_dim), fill_value=pad_value)
    else:
        padded_tensor = torch.full((target_length,), fill_value=pad_value)
    seq_len = min(len(tensor_list), target_length)
    padded_tensor[:seq_len] = torch.stack(tensor_list[:seq_len])
    return padded_tensor

def create_mask(tensor_list, target_length):
    mask = torch.ones(target_length, dtype=torch.bool)
    valid_length = min(len(tensor_list), target_length)
    mask[:valid_length] = False
    return mask
# 加载之前保存的模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 重新创建模型架构
pnn = PNN(embed_dim=128, hidden_dim=768, keep_prob=0.5).to(device)
codebert = AutoModel.from_pretrained("/data/zeng03/chf/OKT-main/codebert/").to(device)
model_name = "1e-5_1e-4"
# 加载保存的模型权重
checkpoint = torch.load(f"/data/YCH/ckpt_static_{model_name}/model")

# 加载模型参数
pnn.load_state_dict(checkpoint['state1'])
codebert.load_state_dict(checkpoint['state2'])

# 切换到评估模式
pnn.eval()
codebert.eval()

# 加载其他资源
e = np.load("/data/YCH/super_iice_pkt/data/processed/embedding_300.npz")
emb = e.f.pro_final_repre  # 假设这是你需要的嵌入

with open("/data/YCH/super_iice_pkt/data/raw/pro_id_dict.pickle", 'rb') as file:
    loaded_dict = pickle.load(file)

dataset = pd.read_pickle('/data/YCH/super_iice_pkt/data/raw/csedm_dataset.pkl')
dataset['Code'] = dataset['Code'].fillna('')

# 数据字段处理
scores_y = []
for item in dataset['Score_y']:
    if item >= 2:
        scores_y.append(1)
    else:
        scores_y.append(0)
dataset['Score'] = scores_y
dataset['prompt-embedding'] = dataset['prompt-embedding'].apply(lambda x: torch.tensor(x))

mp1 = {}
for id, data in dataset.iterrows():
    mp1.setdefault(data['SubjectID'], 0)
    mp1[data['SubjectID']] += 1

max_len = 200
prev_subject_id = 0
subjectid_appedix = []
timesteps = []
record_lengths = []

for i in tqdm(range(len(dataset)), desc="splitting students' records ..."):
    if prev_subject_id != dataset.iloc[i].SubjectID:
        prev_subject_id = dataset.iloc[i].SubjectID
        accumulated = 0
        id_appendix = 1
    else:
        accumulated += 1
        if accumulated >= max_len:
            id_appendix += 1
            accumulated = 0
    record_lengths.append(mp1[dataset.iloc[i].SubjectID])
    subjectid_appedix.append(id_appendix)

dataset['SubjectID'] = [dataset.iloc[i].SubjectID + \
            '_{}'.format(subjectid_appedix[i]) for i in range(len(dataset))]

# 为每个学生处理数据
mp2 = {}
for row, data in dataset.iterrows():
    if data['SubjectID'] not in mp2:
        mp2[data['SubjectID']] = record_lengths[row]

student_ids = dataset['SubjectID'].unique()

lstm_dataset = []
target_length = 200

# Tokenizer for PLCodeBERT
tokenizer = AutoTokenizer.from_pretrained("/data/zeng03/chf/OKT-main/codebert/")

for student_id in tqdm(student_ids, desc="Processing items", total=len(student_ids)):
    subset = dataset[dataset.SubjectID == student_id]
    
    # 获取 ProblemID 和对应的 proj_id
    ProblemID_seq = subset.ProblemID.tolist()
    problem_proj_id_seq = [loaded_dict[i] for i in ProblemID_seq]
    
    # 获取 PEBG 嵌入
    problem_pebg_emb = [torch.tensor(emb[i]).to(device) for i in problem_proj_id_seq]
    
    # 使用 PLCodeBERT 对代码进行编码
    code_list = subset['Code'].astype(str).tolist()
    code_emb = []
    for code in code_list:
        inputs = tokenizer(code, return_tensors='pt', max_length=512, truncation=True, padding='max_length').to(device)
        with torch.no_grad():
            outputs = codebert(**inputs)
            emb_vec = outputs.last_hidden_state[:, 0, :].squeeze(0).to(device)
        code_emb.append(emb_vec)
    # 获取 topic embedding 和 score
    topic_emb = subset['prompt-embedding'].tolist()
    problem_proj_id_seq = [torch.tensor(i).to(device) for i in problem_proj_id_seq]
    score = subset.Score.tolist()
    score = [torch.tensor(i).to(device) for i in score]

    # 计算 PNN 输出
    with torch.no_grad():
        three2one = [pnn([x.unsqueeze(0), p.unsqueeze(0).to(device), c.unsqueeze(0).to(device)])[0][0]
                     for x, c, p in zip(problem_pebg_emb, code_emb, topic_emb)]

    # 创建掩码和填充
    masks = create_mask(tensor_list=score, target_length=target_length)
    three2one = pad_tensor_list(three2one, target_length, pad_value=0.0)
    problem_pebg_emb = pad_tensor_list(problem_pebg_emb, target_length, pad_value=0.0)
    code_emb = pad_tensor_list(code_emb, target_length, pad_value=0.0)
    topic_emb = pad_tensor_list(topic_emb, target_length, pad_value=0.0)
    score = pad_tensor_list(score, target_length)
    problem_proj_id_seq = pad_tensor_list(problem_proj_id_seq, target_length)

    # 确保所有序列的长度一致
    assert(len(masks) == len(three2one) == len(problem_pebg_emb) == len(code_emb) == len(topic_emb) == len(score) == target_length)

    lstm_dataset.append(
        {
            'student_id': student_id,
            'problem_proj_id': problem_proj_id_seq,
            'problem_pebg_emb': problem_pebg_emb,
            'topic_emb': topic_emb,
            'code_emb': code_emb,  # 这是新的PLCodeBERT特征
            'three2one': three2one,
            'mask': masks,
            'score': score,
            'origin_length': mp2[student_id]
        }
    )

# 将结果保存为 DataFrame 并存储为 pickle 文件
pd.DataFrame(lstm_dataset).to_pickle(f"/data/YCH/super_iice_pkt/data/new/origin_plcodebert_mlm0_orifintuning_{model_name}.pkl")
