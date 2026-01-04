import os
import pandas as pd
import numpy as np
import torch
import pickle
from tqdm import tqdm
from load_model import build_encoder, encode_code_embeddings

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

# ========== 路径与配置 ==========
mlmtrain  = 5
finetuning = "20-10"
# MODEL_NAME = f"3fc_splitdataset_bottleneck_256"
# MODEL_NAME = f"3fc_splitdataset_everyepochs-yx_test""pebg_postExtra_2fc_dense128",
# /data/YCH/process_3to_finetuninged_model/three2one/3fc_splitdataset_128_3part/both_postExtra_3fc_dense128
for MODEL_NAME in ["both_postExtra_3fc_dense128"]:
    for first_stage in [5,10,20]:
        for second_stage in [3, 5, 7]:
            # /data/YCH/process_3to_finetuninged_model/code_emb/3fc/20-10/mlm5-2stage/stage2/best_model
            if second_stage == 0:
                NEW_MODEL_DIR = f"/data/YCH/process_3to_finetuninged_model/three2one/3fc_splitdataset_128_3part/{MODEL_NAME}/stage1/epoch_{first_stage}"
            else:
                NEW_MODEL_DIR = f"/data/YCH/process_3to_finetuninged_model/three2one/3fc_splitdataset_128_3part/{MODEL_NAME}/stage2_epoch{first_stage}/epoch_{second_stage}"

            DATASET_PKL = "/data/YCH/related_data/csedm_dataset.pkl"
            PRO_ID_DICT_PATH = "/data/YCH/related_data/pro_id_dict.pickle"
            EMB_NPZ_PATH = "/data/YCH/related_data/embedding_300.npz"

            # 你现在可以任选下列之一：
            # 可选: 'cls','fc1_linear','fc1_act','fc1_act_ln','fc2_linear','fc2_act','logits'

            EMB_SOURCES = ['cls', 'fc1_act', 'fc2_act']
            for EMB_SOURCE in EMB_SOURCES:
                # 选择各处激活（仅在相应 emb_source 需要时生效）
                ACT_CLS = "identity"   # 可选: identity/tanh/relu/gelu/sigmoid
                ACT_FC1 = "tanh"       # 通常与训练保持一致
                ACT_FC2 = "tanh"   # 一般不激活

                OUTPUT_DIR = f"/data/YCH/process_4to_endpkl_model(three2one)/3part/{MODEL_NAME}-{first_stage}-{second_stage}"
                
                os.makedirs(OUTPUT_DIR, exist_ok=True)
                OUTPUT_PKL = os.path.join(OUTPUT_DIR, f"mlm{mlmtrain}_{EMB_SOURCE}.pkl")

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
                # code_emb_list = torch.load("/data/YCH/process_3to_finetuninged_model/code_emb/3fc_splitdataset_everyepochs-yx_test/stage1/epoch_5/stage1_code_embeddings_by_yx.pth")
                code_emb_list = torch.load(os.path.join(NEW_MODEL_DIR, f"code_embeddings.pth"))
            
                # 确保所有张量都在CPU上
                code_emb_tensors = []
                for batch_dict in code_emb_list:
                    cls_tensors = batch_dict[EMB_SOURCE]
                    if cls_tensors.is_cuda:
                        cls_tensors = cls_tensors.cpu()
                    # 将每个batch中的所有样本展开
                    for tensor in cls_tensors:
                        code_emb_tensors.append(tensor)

                print(code_emb_tensors[0].shape)
                dataset['code_emb'] = code_emb_tensors
                # 构建编码器（激活可配）
                # print(NEW_MODEL_DIR)
                # tokenizer, fc_model = build_encoder(
                #     NEW_MODEL_DIR,
                #     num_labels=2,
                #     act_cls=ACT_CLS,
                #     act_fc1=ACT_FC1,
                #     act_fc2=ACT_FC2
                # )

                # 放在 build_encoder 之后
                import hashlib, sys

                def weight_fp(m):
                    h = hashlib.blake2b(digest_size=16, person=b'model_v1')
                    for k, v in m.state_dict().items():
                        h.update(k.encode())
                        h.update(v.detach().cpu().numpy().tobytes())
                    return h.hexdigest()

                # assert os.path.isdir(NEW_MODEL_DIR), f"missing {NEW_MODEL_DIR}"
                # print("CKPT:", NEW_MODEL_DIR, "files:", os.listdir(NEW_MODEL_DIR))
                # print("model_fp:", weight_fp(fc_model))





                # 学生记录拆分
                mp1 = {}
                for _, data in dataset.iterrows():
                    mp1.setdefault(data['SubjectID'], 0)
                    mp1[data['SubjectID']] += 1

                max_len = 200
                prev_subject_id = None
                subjectid_appendix = []
                record_lengths = []

                accumulated = 0
                id_appendix = 1
                for i in tqdm(range(len(dataset)), desc="splitting students' records ..."):
                    sid = dataset.iloc[i].SubjectID
                    if prev_subject_id != sid:
                        prev_subject_id = sid
                        accumulated = 0
                        id_appendix = 1
                    else:
                        accumulated += 1
                        if accumulated >= max_len:
                            id_appendix += 1
                            accumulated = 0
                    record_lengths.append(mp1[sid])
                    subjectid_appendix.append(id_appendix)

                dataset['SubjectID'] = [
                    f"{dataset.iloc[i].SubjectID}_{subjectid_appendix[i]}"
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

                    # code_list = subset['Code'].astype(str).tolist()
                    code_emb = subset['code_emb'].tolist()
                    # code_emb = encode_code_embeddings(
                    #     texts=code_list,
                    #     tokenizer=tokenizer,
                    #     model=fc_model,
                    #     emb_source=EMB_SOURCE,
                    #     batch_size=16,
                    #     max_length=512,
                    #     device="cuda"
                    # )

                    # # 放在 code_emb = encode_code_embeddings(...) 之后
                    # efp = (float(code_emb[0].mean()), float(code_emb[0].std()))
                    # print("embed_fp_first_step:", efp)


                    topic_emb = subset['prompt-embedding'].tolist()
                    problem_proj_id_seq_t = [torch.tensor(i).to("cpu") for i in problem_proj_id_seq]
                    score = [torch.tensor(i).to("cpu") for i in subset.Score.tolist()]

                    masks = create_mask(tensor_list=score, target_length=target_length)
                    problem_pebg_emb = pad_tensor_list(problem_pebg_emb, target_length, pad_value=0.0)
                    code_emb = pad_tensor_list(code_emb, target_length, pad_value=0.0)
                    topic_emb = pad_tensor_list(topic_emb, target_length, pad_value=0.0)
                    score = pad_tensor_list(score, target_length)
                    problem_proj_id_seq_t = pad_tensor_list(problem_proj_id_seq_t, target_length)

                    lstm_dataset.append(
                        {
                            'student_id': student_id,
                            'problem_proj_id': problem_proj_id_seq_t,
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
