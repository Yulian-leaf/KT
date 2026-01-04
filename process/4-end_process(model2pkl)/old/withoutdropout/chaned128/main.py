# make_lstm_dataset_three2one.py
# 作用：用 three2one 模型导出 code_emb，生成供 LSTM 使用的序列化样本 PKL。

import os
import pandas as pd
import numpy as np
import torch
import pickle
from tqdm import tqdm

from transformers import RobertaTokenizer, RobertaConfig
from load_model import (
    RobertaForSequenceClassificationThree2One,
    encode_code_features_three2one,
)

# ========== 路径与配置（按需修改）==========
# 预训练目录（与你 three2one 的预训练/微调底座一致）

# three2one 训练时使用的 side 配置（必须与训练一致，尤其是 side_source、维度）
PROMPT_DIM = 768
PEBG_DIM   = 128     # 如果你的 pebg 是 300 维，改为 300
SIDE_SOURCE = "prompt" # "none" | "prompt" | "pebg" | "both"
FUSION_MODE = "concat"  # or "sum"
CONCAT_AT   = "post_extra"
SECOND_FC_DIM = 768     # 你的 three2one 分类头 dense 的维度；决定 "post_extra"/"dense" 特征维度
PRETRAINED_DIR = f"/data/YCH/process_3to_finetuninged_model/three2one_beforeadd_fc/{SIDE_SOURCE}_postExtra_2fc_dense{SECOND_FC_DIM}/stage2/best_model"

# 要导出的特征点位（对应你要给 LSTM 的 code_emb）
FEATURE_SOURCE = "post_extra"   # "cls" | "post_extra" | "dense"

# 输入数据（你先前的序列样本数据表）
DATASET_PKL = "/data/YCH/related_data/csedm_dataset.pkl"   # 需含至少：SubjectID, ProblemID, Code, Score_y, prompt-embedding
PRO_ID_DICT_PATH = "/data/YCH/related_data/pro_id_dict.pickle"
EMB_NPZ_PATH     = "/data/YCH/related_data/embedding_300.npz"  # 里头有 pro_final_repre（pebg）

# 输出
OUTPUT_DIR = "/data/YCH/process_4to_endpkl_model(three2one)/three2one_addfc_128"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_PKL = os.path.join(OUTPUT_DIR, f"three2one_{SIDE_SOURCE}_{FEATURE_SOURCE}_{SECOND_FC_DIM}.pkl")

# 其它参数
MAX_LEN_PER_STUDENT = 200
TARGET_LENGTH = 200
BATCH_SIZE = 16
MAX_SEQ_LEN = 512
SEED = 42

# ========== 工具函数 ==========
def set_random_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def pad_tensor_list(tensor_list, target_length, pad_value=0):
    if len(tensor_list) == 0:
        return torch.full((target_length,), fill_value=pad_value)
    feature_dim = tensor_list[0].shape[-1] if tensor_list[0].ndim > 0 else 0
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

# ========== 主流程 ==========
def main():
    set_random_seed(SEED)

    # 载入外部 pebg（按 ProblemID 转换）
    e = np.load(EMB_NPZ_PATH)
    emb = e.f.pro_final_repre  # shape [N_item, PEBG_DIM]
    with open(PRO_ID_DICT_PATH, 'rb') as f:
        pro_id_map = pickle.load(f)  # ProblemID -> index

    # 读取数据
    dataset = pd.read_pickle(DATASET_PKL)
    # 必要列检查/处理
    if "Code" not in dataset.columns:
        dataset["Code"] = ""
    dataset['Code'] = dataset['Code'].fillna('')
    if 'Score_y' not in dataset.columns:
        raise ValueError("缺少 Score_y 列")
    if 'prompt-embedding' not in dataset.columns:
        raise ValueError("缺少 prompt-embedding 列（每条样本一个 768 向量）")

    # 二值化标签（与你旧逻辑一致）
    dataset['Score'] = (dataset['Score_y'] >= 2).astype(int)
    dataset['prompt-embedding'] = dataset['prompt-embedding'].apply(lambda x: torch.tensor(x))

    # three2one 配置与加载
    config = RobertaConfig.from_pretrained(PRETRAINED_DIR)
    config.num_labels      = 2
    config.concat_at       = CONCAT_AT
    config.side_source     = SIDE_SOURCE
    config.side_dim_prompt = PROMPT_DIM
    config.side_dim_pebg   = PEBG_DIM
    config.fusion_mode     = FUSION_MODE
    config.second_fc_dim   = SECOND_FC_DIM

    tokenizer = RobertaTokenizer.from_pretrained(PRETRAINED_DIR)
    model = RobertaForSequenceClassificationThree2One.from_pretrained(PRETRAINED_DIR, config=config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    # 统计每个学生的记录数，按 MAX_LEN_PER_STUDENT 切块
    mp_counts = {}
    for _, row in dataset.iterrows():
        mp_counts.setdefault(row['SubjectID'], 0)
        mp_counts[row['SubjectID']] += 1

    prev_sid = None
    subjectid_appendix = []
    record_lengths = []
    acc = 0
    suffix = 1
    for i in tqdm(range(len(dataset)), desc="splitting students' records ..."):
        sid = dataset.iloc[i].SubjectID
        if prev_sid != sid:
            prev_sid = sid
            acc = 0
            suffix = 1
        else:
            acc += 1
            if acc >= MAX_LEN_PER_STUDENT:
                suffix += 1
                acc = 0
        record_lengths.append(mp_counts[sid])
        subjectid_appendix.append(suffix)

    dataset['SubjectID'] = [
        f"{dataset.iloc[i].SubjectID}_{subjectid_appendix[i]}"
        for i in range(len(dataset))
    ]

    mp_origin_len = {}
    for row, data in dataset.iterrows():
        if data['SubjectID'] not in mp_origin_len:
            mp_origin_len[data['SubjectID']] = record_lengths[row]

    student_ids = dataset['SubjectID'].unique()

    # ========== 生成 LSTM 输入数据 ==========
    lstm_dataset = []
    for student_id in tqdm(student_ids, desc="Processing items", total=len(student_ids)):
        subset = dataset[dataset.SubjectID == student_id]

        # ----- pebg（按 ProblemID 映射）-----
        ProblemID_seq = subset.ProblemID.tolist()
        problem_proj_id_seq = [pro_id_map[i] for i in ProblemID_seq]
        problem_pebg_emb = [torch.tensor(emb[i]).to("cpu") for i in problem_proj_id_seq]  # [PEBG_DIM]

        # ----- side 向量 -----
        topic_emb_raw_list = subset['prompt-embedding'].tolist()  # 每条 [PROMPT_DIM]
        side_prompts = [
            t.numpy() if isinstance(t, torch.Tensor) else np.asarray(t, dtype=np.float32)
            for t in topic_emb_raw_list
        ]
        side_pebgs = [
            problem_pebg_emb[k].numpy() for k in range(len(problem_pebg_emb))
        ] if SIDE_SOURCE in ("pebg", "both") else None

        # ----- code -> three2one 特征 -----
        code_list = subset['Code'].astype(str).tolist()
        code_feat = encode_code_features_three2one(
            texts=code_list,
            tokenizer=tokenizer,
            model=model,
            side_prompts=side_prompts if SIDE_SOURCE in ("prompt","both") else None,
            side_pebgs=side_pebgs if SIDE_SOURCE in ("pebg","both") else None,
            batch_size=BATCH_SIZE,
            max_length=MAX_SEQ_LEN,
            device=device,
            feature_source=FEATURE_SOURCE,
            already_tokenized=False,   # 若你有 input_ids/attention_mask，可改 True 并传列表
        )
        code_emb = [t for t in code_feat]  # List[Tensor[D]]

        # ----- 其它字段 -----
        topic_emb = [torch.as_tensor(x) for x in topic_emb_raw_list]
        problem_proj_id_seq_t = [torch.tensor(i).to("cpu") for i in problem_proj_id_seq]
        score = [torch.tensor(i).to("cpu") for i in subset.Score.tolist()]

        # ----- padding & mask -----
        masks = create_mask(tensor_list=score, target_length=TARGET_LENGTH)
        problem_pebg_emb_pad = pad_tensor_list(problem_pebg_emb, TARGET_LENGTH, pad_value=0.0)
        code_emb_pad         = pad_tensor_list(code_emb,         TARGET_LENGTH, pad_value=0.0)
        topic_emb_pad        = pad_tensor_list(topic_emb,        TARGET_LENGTH, pad_value=0.0)
        score_pad            = pad_tensor_list(score,            TARGET_LENGTH)
        problem_proj_id_pad  = pad_tensor_list(problem_proj_id_seq_t, TARGET_LENGTH)

        lstm_dataset.append(
            {
                'student_id': student_id,
                'problem_proj_id': problem_proj_id_pad,
                'problem_pebg_emb': problem_pebg_emb_pad,
                'topic_emb': topic_emb_pad,
                'code_emb': code_emb_pad,
                'mask': masks,
                'score': score_pad,
                'origin_length': mp_origin_len[student_id]
            }
        )

    pd.DataFrame(lstm_dataset).to_pickle(OUTPUT_PKL)
    print(f"保存完成: {OUTPUT_PKL}")


if __name__ == "__main__":
    main()
