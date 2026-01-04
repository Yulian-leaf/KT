import os
import pandas as pd
import numpy as np
import torch
import pickle
from tqdm import tqdm
# from transformers import RobertaTokenizer, RobertaForSequenceClassification
from load_roberta import build_encoder, encode_code_embeddings
# 固定随机种子
def set_random_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# padding 函数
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

# ========== 路径配置 ==========
mlmtrain = 5
finetuning = "10-3-1"
# /data/YCH/process_3to_finetuninged_model/orgin_firstfreeze_secondtot/15-30/mlm5-2stage/stage2_epoch10/epoch_3
MODEL_NAME = "orgin_firstfreeze_secondtot"
NEW_MODEL_DIR = f"/data/YCH/process_3to_finetuninged_model/{MODEL_NAME}/{finetuning}/mlm{mlmtrain}-2stage-cls2fc/final_fullfit/"

DATASET_PKL = "/data/YCH/related_data/csedm_dataset.pkl"
PRO_ID_DICT_PATH = "/data/YCH/related_data/pro_id_dict.pickle"
EMB_NPZ_PATH = "/data/YCH/related_data/embedding_300.npz"

EMB_SOURCE = "fc1_linear" #  "cls" or "fc1_linear" or "fc_activated"

OUTPUT_PKL = f"/data/YCH/process_4to_endpkl_model(codeemb)/binary_old/mlm{mlmtrain}_ft{finetuning}_use_end_of_fc_{EMB_SOURCE}.pkl"
OUTPUT_DIR = f"/data/YCH/process_4to_endpkl_model(codeemb)/binary_old"
os.makedirs(OUTPUT_DIR,exist_ok=True)
# ========== 加载资源 ==========
set_random_seed(42)

# 加载embedding字典
e = np.load(EMB_NPZ_PATH)
emb = e.f.pro_final_repre

with open(PRO_ID_DICT_PATH, 'rb') as file:
    loaded_dict = pickle.load(file)

# 加载数据
dataset = pd.read_pickle(DATASET_PKL)
dataset['Code'] = dataset['Code'].fillna('')

# Label 二值化
dataset['Score'] = (dataset['Score_y'] >= 2).astype(int)
dataset['prompt-embedding'] = dataset['prompt-embedding'].apply(lambda x: torch.tensor(x))


tokenizer, fc1_model = build_encoder(NEW_MODEL_DIR, num_labels=2) 

# 学生记录拆分
mp1 = {}
for id, data in dataset.iterrows():
    mp1.setdefault(data['SubjectID'], 0)
    mp1[data['SubjectID']] += 1

max_len = 200
prev_subject_id = 0
subjectid_appedix = []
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

dataset['SubjectID'] = [
    dataset.iloc[i].SubjectID + '_{}'.format(subjectid_appedix[i])
    for i in range(len(dataset))
]

mp2 = {}
for row, data in dataset.iterrows():
    if data['SubjectID'] not in mp2:
        mp2[data['SubjectID']] = record_lengths[row]

student_ids = dataset['SubjectID'].unique()

# ========== 生成 LSTM 输入数据 ==========
lstm_dataset = []
target_length = 200

for student_id in tqdm(student_ids, desc="Processing items", total=len(student_ids)):
    subset = dataset[dataset.SubjectID == student_id]

    ProblemID_seq = subset.ProblemID.tolist()
    problem_proj_id_seq = [loaded_dict[i] for i in ProblemID_seq]
    problem_pebg_emb = [torch.tensor(emb[i]).to("cpu") for i in problem_proj_id_seq]

    code_list = subset['Code'].astype(str).tolist()
    code_emb = encode_code_embeddings(
        texts=code_list,
        tokenizer=tokenizer,
        model=fc1_model,
        emb_source = EMB_SOURCE, 
        batch_size=16,
        max_length=512,
        device="cuda"
    )

    topic_emb = subset['prompt-embedding'].tolist()
    problem_proj_id_seq = [torch.tensor(i).to("cpu") for i in problem_proj_id_seq]
    score = [torch.tensor(i).to("cpu") for i in subset.Score.tolist()]

    masks = create_mask(tensor_list=score, target_length=target_length)
    problem_pebg_emb = pad_tensor_list(problem_pebg_emb, target_length, pad_value=0.0)
    code_emb = pad_tensor_list(code_emb, target_length, pad_value=0.0)
    topic_emb = pad_tensor_list(topic_emb, target_length, pad_value=0.0)
    score = pad_tensor_list(score, target_length)
    problem_proj_id_seq = pad_tensor_list(problem_proj_id_seq, target_length)

    lstm_dataset.append(
        {
            'student_id': student_id,
            'problem_proj_id': problem_proj_id_seq,
            'problem_pebg_emb': problem_pebg_emb,
            'topic_emb': topic_emb,
            'code_emb': code_emb,
            'mask': masks,
            'score': score,
            'origin_length': mp2[student_id]
        }
    )

# 保存
pd.DataFrame(lstm_dataset).to_pickle(OUTPUT_PKL)
print(f"保存完成: {OUTPUT_PKL}")







import os
import pandas as pd
import numpy as np
import torch
import pickle
from tqdm import tqdm
# from transformers import RobertaTokenizer, RobertaForSequenceClassification
from load_roberta import build_encoder, encode_code_embeddings
# 固定随机种子
def set_random_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# padding 函数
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

# ========== 路径配置 ==========
mlmtrain = 5
finetuning = "10-3-1"
# /data/YCH/process_3to_finetuninged_model/orgin_firstfreeze_secondtot/15-30/mlm5-2stage/stage2_epoch10/epoch_3
MODEL_NAME = "orgin_firstfreeze_secondtot"
NEW_MODEL_DIR = f"/data/YCH/process_3to_finetuninged_model/{MODEL_NAME}/{finetuning}/mlm{mlmtrain}-2stage-cls2fc/final_fullfit/"

DATASET_PKL = "/data/YCH/related_data/csedm_dataset.pkl"
PRO_ID_DICT_PATH = "/data/YCH/related_data/pro_id_dict.pickle"
EMB_NPZ_PATH = "/data/YCH/related_data/embedding_300.npz"

EMB_SOURCE = "fc1_linear" #  "cls" or "fc1_linear" or "fc_activated"

OUTPUT_PKL = f"/data/YCH/process_4to_endpkl_model(codeemb)/binary_old/mlm{mlmtrain}_ft{finetuning}_use_end_of_fc.pkl"
OUTPUT_DIR = f"/data/YCH/process_4to_endpkl_model(codeemb)/binary_old"
os.makedirs(OUTPUT_DIR,exist_ok=True)
# ========== 加载资源 ==========
set_random_seed(42)

# 加载embedding字典
e = np.load(EMB_NPZ_PATH)
emb = e.f.pro_final_repre

with open(PRO_ID_DICT_PATH, 'rb') as file:
    loaded_dict = pickle.load(file)

# 加载数据
dataset = pd.read_pickle(DATASET_PKL)
dataset['Code'] = dataset['Code'].fillna('')

# Label 二值化
dataset['Score'] = (dataset['Score_y'] >= 2).astype(int)
dataset['prompt-embedding'] = dataset['prompt-embedding'].apply(lambda x: torch.tensor(x))


tokenizer, fc1_model = build_encoder(NEW_MODEL_DIR, num_labels=2) 

# 学生记录拆分
mp1 = {}
for id, data in dataset.iterrows():
    mp1.setdefault(data['SubjectID'], 0)
    mp1[data['SubjectID']] += 1

max_len = 200
prev_subject_id = 0
subjectid_appedix = []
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

dataset['SubjectID'] = [
    dataset.iloc[i].SubjectID + '_{}'.format(subjectid_appedix[i])
    for i in range(len(dataset))
]

mp2 = {}
for row, data in dataset.iterrows():
    if data['SubjectID'] not in mp2:
        mp2[data['SubjectID']] = record_lengths[row]

student_ids = dataset['SubjectID'].unique()

# ========== 生成 LSTM 输入数据 ==========
lstm_dataset = []
target_length = 200

for student_id in tqdm(student_ids, desc="Processing items", total=len(student_ids)):
    subset = dataset[dataset.SubjectID == student_id]

    ProblemID_seq = subset.ProblemID.tolist()
    problem_proj_id_seq = [loaded_dict[i] for i in ProblemID_seq]
    problem_pebg_emb = [torch.tensor(emb[i]).to("cpu") for i in problem_proj_id_seq]

    code_list = subset['Code'].astype(str).tolist()
    code_emb = encode_code_embeddings(
        texts=code_list,
        tokenizer=tokenizer,
        model=fc1_model,
        emb_source = EMB_SOURCE, 
        batch_size=16,
        max_length=512,
        device="cuda"
    )

    topic_emb = subset['prompt-embedding'].tolist()
    problem_proj_id_seq = [torch.tensor(i).to("cpu") for i in problem_proj_id_seq]
    score = [torch.tensor(i).to("cpu") for i in subset.Score.tolist()]

    masks = create_mask(tensor_list=score, target_length=target_length)
    problem_pebg_emb = pad_tensor_list(problem_pebg_emb, target_length, pad_value=0.0)
    code_emb = pad_tensor_list(code_emb, target_length, pad_value=0.0)
    topic_emb = pad_tensor_list(topic_emb, target_length, pad_value=0.0)
    score = pad_tensor_list(score, target_length)
    problem_proj_id_seq = pad_tensor_list(problem_proj_id_seq, target_length)

    lstm_dataset.append(
        {
            'student_id': student_id,
            'problem_proj_id': problem_proj_id_seq,
            'problem_pebg_emb': problem_pebg_emb,
            'topic_emb': topic_emb,
            'code_emb': code_emb,
            'mask': masks,
            'score': score,
            'origin_length': mp2[student_id]
        }
    )

# 保存
pd.DataFrame(lstm_dataset).to_pickle(OUTPUT_PKL)
print(f"保存完成: {OUTPUT_PKL}")
