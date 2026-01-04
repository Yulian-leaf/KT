# -*- coding: utf-8 -*-
"""
universal_model_and_pkl_export.py
---------------------------------
目标：
- 单文件整合：上游模型（可粘贴你的自定义类） + 下游特征导出（倒数第二层） + 写 LSTM 用 PKL
- 默认用“倒数第二层”特征（最终线性层的前一层），无需改你上游模型 forward
- 若模型支持 return_feat（如 three2one），也可指定 feature_point="cls"/"post_extra"/"dense"

使用步骤：
1) 将你的上游模型类（如 RobertaForSequenceClassificationPNN/PNNHead）粘贴到“可粘贴自定义模型区域”
2) 修改“配置区域”的路径/列名/维度/开关
3) 运行该脚本 -> 会在 OUTPUT_PKL 写出 PKL

"""

import os
import json
import pickle
from typing import Optional, List, Union, Dict, Any, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers.modeling_outputs import SequenceClassifierOutput
import torch
import torch.nn as nn
from transformers import (
    RobertaTokenizer,
    RobertaConfig,
    RobertaForSequenceClassification,
)

# =========================
# 配置区域（按需修改）
# =========================

# 你的微调好权重目录（stage2/best_model）
for MM in ["prompt_postExtra_2fc_dense768"]:
    CES=f"three2one_beforeadd_fc/{MM}"
    PRETRAINED_DIR =f"/data/YCH/process_3to_finetuninged_model/{CES}/stage2/best_model"

    # 数据输入：与 make_lstm_dataset_three2one.py 一致
    DATASET_PKL = "/data/YCH/related_data/csedm_dataset.pkl"   # 需含至少：SubjectID, ProblemID, Code, Score_y, prompt-embedding
    PRO_ID_DICT_PATH = "/data/YCH/related_data/pro_id_dict.pickle"
    EMB_NPZ_PATH     = "/data/YCH/related_data/embedding_300.npz"  # 里头有 pro_final_repre（pebg）

    # 输出
    OUTPUT_DIR = f"/data/YCH/process_4to_endpkl_model(three2one)/{CES}"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    OUTPUT_PKL = os.path.join(OUTPUT_DIR, "lstm_input_export.pkl")

    # three2one/PNN 侧信息配置（要与训练时一致）
    SIDE_SOURCE = "prompt"       # "none" | "prompt" | "pebg" | "both"
    if MM =="pebg_postExtra_2fc_dense768":
      SIDE_SOURCE = "pebg"       # "none" | "prompt" | "pebg" | "both"
    if MM =="both_postExtra_2fc_dense768":
      SIDE_SOURCE = "both"   
    PROMPT_DIM = 768
    PEBG_DIM   = 128
    FUSION_MODE = "concat"     # "concat" | "sum"  —— three2one 专用；PNN 忽略
    CONCAT_AT   = "post_extra" # "cls" | "post_extra" —— three2one 专用；PNN 忽略
    SECOND_FC_DIM = 768        # three2one/PNN 的中间维（影响倒数第二层维度）

    # 导出特征点：
    #   - "auto-penultimate": 对任意模型，都用 hook 抓分类层前一层（推荐，通用）
    #   - 如果你的模型（如 three2one）支持 return_feat，可选 "cls"|"post_extra"|"dense"
    FEATURE_POINT = "auto-penultimate"

    # 序列切分 & 生成 LSTM 输入
    MAX_LEN_PER_STUDENT = 200
    TARGET_LENGTH = 200
    BATCH_SIZE = 16
    MAX_SEQ_LEN = 512
    SEED = 42

    # 选择要实例化的模型类名（在本文件里寻找这个名字）
    # - 默认用下面提供的 three2one 模型
    # - 想用你之前的 PNN：把你的 PNN 类粘过来，并把此名字改成 "RobertaForSequenceClassificationPNN"
    MODEL_CLASS_NAME = "RobertaForSequenceClassificationThree2One"

    # =========================
    # 可粘贴自定义模型区域（如 PNNHead + RobertaForSequenceClassificationPNN）
    # 你第一条消息里的 PNN 代码粘贴在这里即可；无需修改 forward。
    # =========================
    # ====== Side 合成（自动维度）======
    class SideFusion(nn.Module):
        """
        mode="concat": 直接拼接（默认）
        mode="sum":    按元素相加（要求维度相等）
        返回张量的最后一维就是“合成后维度”（自动决定）
        """
        def __init__(self, mode: str = "concat"):
            super().__init__()
            assert mode in ("concat", "sum")
            self.mode = mode

        def forward(self, prompt: Optional[torch.Tensor], pebg: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if prompt is None and pebg is None:
                return None
            if prompt is None: return pebg
            if pebg   is None: return prompt
            if self.mode == "concat":
                return torch.cat([prompt, pebg], dim=-1)
            # sum
            if prompt.size(-1) != pebg.size(-1):
                raise ValueError(f"sum 模式要求同维度：prompt={prompt.size(-1)}, pebg={pebg.size(-1)}")
            return prompt + pebg
    class RobertaConcatClassificationHead(nn.Module):
        """
        Dropout -> (可在 CLS 前拼接) -> extra_fc+tanH -> (可在此拼接) -> dense(second_fc_dim)+tanH -> Dropout -> out
        concat_at: "cls" | "post_extra"
        side_dim:  侧向量维度（自动得出）
        second_fc_dim: 倒数第二层隐藏维度（你唯一需要调的）
        """
        def __init__(self, config, side_dim: int, concat_at: str, second_fc_dim: int):
            super().__init__()
            assert concat_at in ("cls", "post_extra")
            self.concat_at = concat_at
            self.side_dim = side_dim
            self.second_fc_dim = second_fc_dim

            self.dropout = nn.Dropout(config.hidden_dropout_prob)

            in_dim_extra = (config.hidden_size + side_dim) if (side_dim > 0 and concat_at == "cls") else config.hidden_size
            self.extra_fc = nn.Linear(in_dim_extra, config.hidden_size)

            in_dim_dense = (config.hidden_size + side_dim) if (side_dim > 0 and concat_at == "post_extra") else config.hidden_size
            self.dense = nn.Linear(in_dim_dense, second_fc_dim)

            self.out_proj = nn.Linear(second_fc_dim, config.num_labels)

        def forward(self, sequence_output: torch.Tensor, side_fused: Optional[torch.Tensor] = None):
            x = sequence_output[:, 0, :]  # CLS
            x = self.dropout(x)
            if self.side_dim > 0 and self.concat_at == "cls":
                if side_fused is None:
                    raise ValueError("concat_at='cls' 需提供 side_fused")
                x = torch.cat([x, side_fused], dim=-1)
            x = torch.tanh(self.extra_fc(x))
            if self.side_dim > 0 and self.concat_at == "post_extra":
                if side_fused is None:
                    raise ValueError("concat_at='post_extra' 需提供 side_fused")
                x = torch.cat([x, side_fused], dim=-1)
            x = torch.tanh(self.dense(x))
            x = self.dropout(x)
            return self.out_proj(x)

    class RobertaForSequenceClassificationThree2One(RobertaForSequenceClassification):
        """
        - codeemb = CLS
        - side_source: "none" | "prompt" | "pebg" | "both"
        - concat_at:   "cls" | "post_extra"
        - fusion:      "concat"（默认）或 "sum"（可选）
        - second_fc_dim: 倒数第二层隐藏维度
        """
        def __init__(self, config):
            super().__init__(config)
            self.concat_at     = getattr(config, "concat_at", "post_extra")
            self.side_source   = getattr(config, "side_source", "none")
            self.side_dim_prompt = getattr(config, "side_dim_prompt", 768)
            self.side_dim_pebg   = getattr(config, "side_dim_pebg", 128)
            self.fusion_mode     = getattr(config, "fusion_mode", "concat")
            self.second_fc_dim   = getattr(config, "second_fc_dim", config.hidden_size)

            self.fusion = SideFusion(mode=self.fusion_mode)

            # 自动确定 side_dim（合成后维度）
            if self.side_source == "none":
                side_dim_effective = 0
            elif self.side_source == "prompt":
                side_dim_effective = self.side_dim_prompt
            elif self.side_source == "pebg":
                side_dim_effective = self.side_dim_pebg
            elif self.side_source == "both":
                if self.fusion_mode == "concat":
                    side_dim_effective = self.side_dim_prompt + self.side_dim_pebg
                else:  # sum
                    if self.side_dim_prompt != self.side_dim_pebg:
                        raise ValueError("sum 模式要求 prompt 与 pebg 维度一致")
                    side_dim_effective = self.side_dim_prompt
            else:
                raise ValueError(f"未知 side_source: {self.side_source}")

            self.classifier = RobertaConcatClassificationHead(
                config=config,
                side_dim=side_dim_effective,
                concat_at=self.concat_at,
                second_fc_dim=self.second_fc_dim,
            )
            self.post_init()

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            token_type_ids=None,
            labels=None,
            side_prompt=None,   # [B, PROMPT_DIM]
            side_pebg=None,     # [B, PEBG_DIM]
            **kwargs
        ):
            outputs = self.roberta(
                input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                **kwargs
            )
            sequence_output = outputs.last_hidden_state

            fused = None
            if self.side_source != "none":
                p_t  = side_prompt.float() if (side_prompt is not None) else None
                e_t  = side_pebg.float()   if (side_pebg   is not None) else None
                if self.side_source == "prompt":
                    fused = self.fusion(p_t, None)
                elif self.side_source == "pebg":
                    fused = self.fusion(None, e_t)
                elif self.side_source == "both":
                    fused = self.fusion(p_t, e_t)

            logits = self.classifier(sequence_output, side_fused=fused)

            loss = None
            if labels is not None:
                loss = nn.CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))

            return SequenceClassifierOutput(
                loss=loss, logits=logits,
                hidden_states=outputs.hidden_states, attentions=outputs.attentions,
            )
    # =========================
    # 通用：抓“倒数第二层”的 hook 方案
    # =========================

    def _get_module_by_name(module: nn.Module, dotted: str) -> Optional[nn.Module]:
        cur = module
        for p in dotted.split("."):
            if not hasattr(cur, p):
                return None
            cur = getattr(cur, p)
        return cur

    def attach_penultimate_hook(model: nn.Module):
        """
        在“最后一层 nn.Linear”上注册 forward_pre_hook，抓它的输入（即倒数第二层特征）。
        选择策略（从强到弱）：
          1) 优先挑选路径名中包含 'classifier' 的线性层（通常是分类头）
          2) 再优先 out_features == num_labels 的线性层（通常是最终分类层）
          3) 深度更深的优先（越晚、越内层）
          4) 如果仍有并列，取遍历顺序上的最后一个
        返回：container, handle
        """
        # unwrap DataParallel / DDP
        m = model.module if hasattr(model, "module") else model
        num_labels = getattr(getattr(m, "config", None), "num_labels", None)

        # 遍历记录候选 linear
        candidates = []
        for idx, (name, mod) in enumerate(m.named_modules()):
            if isinstance(mod, nn.Linear):
                in_classifier = ("classifier" in name)  # 优先分类器域
                is_num_labels = (num_labels is not None and getattr(mod, "out_features", None) == num_labels)
                depth = name.count(".")
                # 打分：越大越优
                score = (
                    1 if in_classifier else 0,
                    1 if is_num_labels else 0,
                    depth,
                    idx,  # 最后出现的优先
                )
                candidates.append((score, name, mod))

        if not candidates:
            raise RuntimeError("未找到任何 nn.Linear；请确认模型以线性层收尾。")

        # 选择分数最高的 linear
        candidates.sort(key=lambda x: x[0])  # 先升序
        score, chosen_name, chosen_mod = candidates[-1]

        container: Dict[str, torch.Tensor] = {}

        def pre_hook(mod, inputs):
            # inputs 是传入该 Linear 的张量（即倒数第二层特征）
            container["feat"] = inputs[0].detach()

        handle = chosen_mod.register_forward_pre_hook(pre_hook)
        # 你也可以打印一下确认挂钩位置：
        # print(f"[hook] attached on Linear: {chosen_name} (in_features={chosen_mod.in_features}, out_features={chosen_mod.out_features})")
        return container, handle


    # =========================
    # 通用特征编码：支持 return_feat 或自动 penultimate
    # =========================

    @torch.no_grad()
    def encode_code_features_generic(
        model: nn.Module,
        tokenizer: RobertaTokenizer,
        texts: Optional[List[str]] = None,
        already_tokenized: bool = False,
        input_ids_list: Optional[List[Union[np.ndarray, torch.Tensor]]] = None,
        attention_mask_list: Optional[List[Union[np.ndarray, torch.Tensor]]] = None,
        side_prompts: Optional[List[Union[np.ndarray, torch.Tensor]]] = None,
        side_pebgs:   Optional[List[Union[np.ndarray, torch.Tensor]]] = None,
        batch_size: int = 16,
        max_length: int = 512,
        device: Optional[torch.device] = None,
        feature_point: str = "auto-penultimate",   # or "cls"|"post_extra"|"dense" （模型若支持）
    ) -> torch.Tensor:
        """
        返回 [N, D] 特征张量。优先尝试模型的 return_feat；否则自动 hook 倒数第二层。
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.eval().to(device)

        if already_tokenized:
            assert input_ids_list is not None and attention_mask_list is not None, "already_tokenized=True 需提供 input_ids_list/attention_mask_list"
            N = len(input_ids_list)
        else:
            assert texts is not None, "already_tokenized=False 需提供 texts"
            N = len(texts)

        out_list = []
        i = 0
        while i < N:
            j = min(i + batch_size, N)

            if already_tokenized:
                input_ids = torch.nn.utils.rnn.pad_sequence(
                    [torch.as_tensor(x) for x in input_ids_list[i:j]],
                    batch_first=True, padding_value=tokenizer.pad_token_id
                )
                attention_mask = torch.nn.utils.rnn.pad_sequence(
                    [torch.as_tensor(x) for x in attention_mask_list[i:j]],
                    batch_first=True, padding_value=0
                )
            else:
                toks = tokenizer(
                    texts[i:j],
                    return_tensors="pt",
                    truncation=True,
                    padding="max_length",
                    max_length=max_length,
                )
                input_ids = toks["input_ids"]
                attention_mask = toks["attention_mask"]

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            sp = None
            se = None
            if side_prompts is not None:
                sp = torch.as_tensor(np.stack(side_prompts[i:j], axis=0), dtype=torch.float32, device=device)
            if side_pebgs is not None:
                se = torch.as_tensor(np.stack(side_pebgs[i:j], axis=0), dtype=torch.float32, device=device)

            # 路径 A：模型自身支持 return_feat
            used_return_feat = False
            if feature_point in ("cls", "post_extra", "dense"):
                try:
                    feats = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        side_prompt=sp,
                        side_pebg=se,
                        return_feat=feature_point,
                    )
                    if isinstance(feats, dict):
                        # 兼容某些返回 dict 的实现
                        feats = feats["features"] if "features" in feats else feats["last_hidden_state"]
                    out_list.append(feats.detach().cpu())
                    used_return_feat = True
                except TypeError:
                    used_return_feat = False  # 模型不支持 return_feat

            # 路径 B：自动 penultimate（通用）
            if not used_return_feat:
                container, handle = attach_penultimate_hook(model)
                _ = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    side_prompt=sp,
                    side_pebg=se,
                    labels=None,  # 避免算 loss
                )
                handle.remove()
                feats = container["feat"].detach().cpu()
                out_list.append(feats)

            i = j

        return torch.cat(out_list, dim=0)


    # =========================
    # 工具：固定随机性、padding、mask
    # =========================

    def set_random_seed(seed: int = 42):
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


    # =========================
    # 主流程：加载模型 -> 读数据 -> 生成 LSTM PKL
    # =========================

    def load_model_and_tokenizer() -> Tuple[nn.Module, RobertaTokenizer, RobertaConfig]:
        # 根据类名从全局取类对象
        if MODEL_CLASS_NAME not in globals():
            raise RuntimeError(f"未找到模型类：{MODEL_CLASS_NAME}。请确保你已在本文件中粘贴该类定义。")
        ModelCls = globals()[MODEL_CLASS_NAME]

        # 载入 config 并覆盖关键 side 配置（保持与训练一致；若已写入 config，此处覆盖等价）
        config = RobertaConfig.from_pretrained(PRETRAINED_DIR)
        config.num_labels      = 2
        # three2one 相关（PNN 会忽略无关字段）
        config.concat_at       = CONCAT_AT
        config.side_source     = SIDE_SOURCE
        config.side_dim_prompt = PROMPT_DIM
        config.side_dim_pebg   = PEBG_DIM
        config.fusion_mode     = FUSION_MODE
        config.second_fc_dim   = SECOND_FC_DIM

        tokenizer = RobertaTokenizer.from_pretrained(PRETRAINED_DIR)
        model = ModelCls.from_pretrained(PRETRAINED_DIR, config=config)
        return model, tokenizer, config

    def main():
        set_random_seed(SEED)
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        # 载入模型 & tokenizer
        model, tokenizer, _ = load_model_and_tokenizer()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()

        # 载入 pebg & ProblemID 映射
        e = np.load(EMB_NPZ_PATH)
        emb = e.f.pro_final_repre  # shape [N_item, PEBG_DIM]
        with open(PRO_ID_DICT_PATH, 'rb') as f:
            pro_id_map = pickle.load(f)  # ProblemID -> index

        # 读取数据
        dataset = pd.read_pickle(DATASET_PKL)
        # 必要列检查/处理
        for col in ["SubjectID", "ProblemID", "Score_y"]:
            if col not in dataset.columns:
                raise ValueError(f"缺少必要列：{col}")
        if "Code" not in dataset.columns:
            dataset["Code"] = ""
        dataset["Code"] = dataset["Code"].fillna("")
        if "prompt-embedding" not in dataset.columns and SIDE_SOURCE in ("prompt", "both"):
            raise ValueError("SIDE_SOURCE 需要 prompt-embedding 列（每条样本一个 768 向量）")

        # 二值化标签（与旧逻辑保持一致）
        dataset["Score"] = (dataset["Score_y"] >= 2).astype(int)

        # 统计每个学生记录数并切块（每个学生最多 MAX_LEN_PER_STUDENT 条）
        mp_counts: Dict[Any, int] = {}
        for _, row in dataset.iterrows():
            sid = row["SubjectID"]
            mp_counts[sid] = mp_counts.get(sid, 0) + 1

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
        dataset['SubjectID'] = [f"{dataset.iloc[i].SubjectID}_{subjectid_appendix[i]}" for i in range(len(dataset))]

        mp_origin_len = {}
        for row, data in dataset.iterrows():
            if data['SubjectID'] not in mp_origin_len:
                mp_origin_len[data['SubjectID']] = record_lengths[row]
        student_ids = dataset['SubjectID'].unique()

        # === 生成 LSTM 输入数据 ===
        lstm_dataset = []
        for student_id in tqdm(student_ids, desc="Processing items", total=len(student_ids)):
            subset = dataset[dataset.SubjectID == student_id]

            # pebg（按 ProblemID -> 索引 -> 向量）
            ProblemID_seq = subset.ProblemID.tolist()
            try:
                problem_proj_id_seq = [pro_id_map[i] for i in ProblemID_seq]
            except KeyError as e:
                raise KeyError(f"ProblemID {e} 在 PRO_ID_DICT_PATH 中未找到映射。") from e
            problem_pebg_emb = [torch.tensor(emb[idx]).to("cpu") for idx in problem_proj_id_seq]  # [PEBG_DIM]

            # side：prompt / pebg
            if SIDE_SOURCE in ("prompt", "both"):
                topic_emb_raw_list = subset['prompt-embedding'].tolist()  # 每条 [PROMPT_DIM]
                side_prompts = [
                    (t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, dtype=np.float32))
                    for t in topic_emb_raw_list
                ]
            else:
                topic_emb_raw_list = []
                side_prompts = None

            side_pebgs = None
            if SIDE_SOURCE in ("pebg", "both"):
                side_pebgs = [problem_pebg_emb[k].numpy() for k in range(len(problem_pebg_emb))]

            # code -> 特征（倒数第二层 或 指定 return_feat）
            code_list = subset['Code'].astype(str).tolist()
            code_feat = encode_code_features_generic(
                model=model,
                tokenizer=tokenizer,
                texts=code_list,
                batch_size=BATCH_SIZE,
                max_length=MAX_SEQ_LEN,
                device=device,
                side_prompts=side_prompts,
                side_pebgs=side_pebgs,
                feature_point=FEATURE_POINT,
            )
            code_emb = [t for t in code_feat]  # List[Tensor[D]]

            # 其它字段
            topic_emb = [torch.as_tensor(x) for x in (topic_emb_raw_list if topic_emb_raw_list else [np.zeros((PROMPT_DIM,), dtype=np.float32)]*len(code_emb))]
            problem_proj_id_seq_t = [torch.tensor(i).to("cpu") for i in problem_proj_id_seq]
            score = [torch.tensor(i).to("cpu") for i in subset.Score.tolist()]

            # padding & mask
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
                    'code_emb': code_emb_pad,       # <<—— 倒数第二层/指定层特征
                    'mask': masks,
                    'score': score_pad,
                    'origin_length': mp_origin_len[student_id]
                }
            )

        pd.DataFrame(lstm_dataset).to_pickle(OUTPUT_PKL)
        print(f"[OK] 保存完成: {OUTPUT_PKL}")


    if __name__ == "__main__":
        main()
