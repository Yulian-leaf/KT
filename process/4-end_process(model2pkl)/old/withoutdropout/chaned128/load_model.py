# three2one_model.py
# =================================
# three2one（PKL版，自动合成维度，无投影）
# - 分类头内完成 side 预处理（等维 FC + tanh）与融合（concat/sum）
# - 支持特征导出：return_feat in {"cls", "post_extra", "dense"}
# =================================

import torch
import torch.nn as nn
from typing import Optional, List, Union
import numpy as np
from transformers import RobertaConfig, RobertaTokenizer, RobertaForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutput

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

# ====== 分类头（第二层隐藏维度可配；side 先等维 FC + tanh）======
class RobertaConcatClassificationHead(nn.Module):
    """
    - side_prompt_fc / side_pebg_fc：在拼接/融合前各自过一层 Linear (+tanh)，输出维度与输入相同（等维“非线性重标定”，不改变维度）
    - 内部完成 side 的融合（concat/sum），再按 concat_at=('cls'|'post_extra') 融到主干
    - 支持中间特征导出 return_feat: None | "cls" | "post_extra" | "dense"
    """
    def __init__(self, config, side_dim_prompt: int, side_dim_pebg: int,
                 side_source: str, fusion_mode: str, concat_at: str, second_fc_dim: int):
        super().__init__()
        assert concat_at in ("cls", "post_extra")
        assert fusion_mode in ("concat", "sum")
        assert side_source in ("none", "prompt", "pebg", "both")

        self.concat_at    = concat_at
        self.side_source  = side_source
        self.fusion_mode  = fusion_mode
        self.side_dim_prompt = side_dim_prompt
        self.side_dim_pebg   = side_dim_pebg
        self.second_fc_dim   = second_fc_dim

        # 侧向量等维预处理 FC（保持“无投影”语义）
        if side_source in ("prompt", "both"):
            self.side_prompt_fc = nn.Linear(768, 128)
        else:
            self.side_prompt_fc = None
        if side_source in ("pebg", "both"):
            self.side_pebg_fc   = nn.Linear(side_dim_pebg, side_dim_pebg)
        else:
            self.side_pebg_fc   = None

        # 计算融合后的有效 side 维度
        if side_source == "none":
            side_dim_effective = 0
        elif side_source == "prompt":
            side_dim_effective = side_dim_prompt
        elif side_source == "pebg":
            side_dim_effective = side_dim_pebg
        else:  # both
            if fusion_mode == "concat":
                side_dim_effective = side_dim_prompt + side_dim_pebg
            else:
                if side_dim_prompt != side_dim_pebg:
                    raise ValueError("sum 模式要求 prompt 与 pebg 维度一致")
                side_dim_effective = side_dim_prompt
        self.side_dim_effective = side_dim_effective

        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        # in_dim_extra = (config.hidden_size + side_dim_effective) if (side_dim_effective > 0 and concat_at == "cls") else config.hidden_size
        self.extra_fc = nn.Linear(768, 768)

        # in_dim_dense = (config.hidden_size + side_dim_effective) if (side_dim_effective > 0 and concat_at == "post_extra") else config.hidden_size
        self.dense = nn.Linear(896, second_fc_dim)

        self.out_proj = nn.Linear(second_fc_dim, config.num_labels)

    def _fuse_side(self, side_prompt: Optional[torch.Tensor], side_pebg: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        # 先分别过等维 FC + tanh
        p = None
        e = None
        if self.side_prompt_fc is not None and side_prompt is not None:
            p = torch.tanh(self.side_prompt_fc(side_prompt.float()))
        if self.side_pebg_fc is not None and side_pebg is not None:
            e = torch.tanh(self.side_pebg_fc(side_pebg.float()))

        # 按 side_source 取用
        if self.side_source == "none":
            return None
        if self.side_source == "prompt":
            return p
        if self.side_source == "pebg":
            return e
        # both
        if p is None and e is None:
            return None
        if self.fusion_mode == "concat":
            # 缺哪个就用另一个的 zeros_like 来对齐 concat
            if p is None and e is not None:
                p = torch.zeros_like(e)
            if e is None and p is not None:
                e = torch.zeros_like(p)
            return torch.cat([p, e], dim=-1)
        # sum
        if p is None or e is None:
            raise ValueError("sum 模式要求 prompt 与 pebg 同时提供")
        if p.size(-1) != e.size(-1):
            raise ValueError("sum 模式要求 prompt 与 pebg 维度一致")
        return p + e

    def forward(self, sequence_output: torch.Tensor,
                side_prompt: Optional[torch.Tensor] = None,
                side_pebg: Optional[torch.Tensor] = None,
                return_feat: Optional[str] = None):
        # 1) 取 CLS
        x = sequence_output[:, 0, :]  # CLS
        # x = self.dropout(x)

        # 2) 侧向量融合
        fused = self._fuse_side(side_prompt, side_pebg)

        # 3) 在 CLS 处拼
        if self.side_dim_effective > 0 and self.concat_at == "cls":
            if fused is None:
                raise ValueError("concat_at='cls' 需提供 side 向量")
            x = torch.cat([x, fused], dim=-1)

        # 4) extra_fc + tanh
        x = torch.tanh(self.extra_fc(x))
        if return_feat == "cls":
            return x  # fc1 激活后的“主干”特征（未经过 post_extra 拼）

        # 5) 在 post_extra 处再拼
        if self.side_dim_effective > 0 and self.concat_at == "post_extra":
            if fused is None:
                raise ValueError("concat_at='post_extra' 需提供 side 向量")
            x = torch.cat([x, fused], dim=-1)

        # 6) dense + tanh
        x = torch.tanh(self.dense(x))
        if return_feat == "post_extra":
            return x  # post_extra 拼接并过 dense(tanh) 后的特征

        # 7) dropout + out_proj -> logits
        x_drop = self.dropout(x)
        logits = self.out_proj(x_drop)

        if return_feat == "dense":
            # 返回 dense 后的特征（x）以及 logits；但上层 forward 会只取 feat
            return x, logits

        return logits


class RobertaForSequenceClassificationThree2One(RobertaForSequenceClassification):
    """
    把 side 的等维 FC 预处理和融合都放到 classifier 里。
    训练：正常返回 SequenceClassifierOutput
    导出：传 return_feat 返回中间特征（不算 loss）
    """
    def __init__(self, config: RobertaConfig):
        super().__init__(config)
        self.concat_at       = getattr(config, "concat_at", "post_extra")
        self.side_source     = getattr(config, "side_source", "none")
        self.side_dim_prompt = getattr(config, "side_dim_prompt", 768)
        self.side_dim_pebg   = getattr(config, "side_dim_pebg", 128)
        self.fusion_mode     = getattr(config, "fusion_mode", "concat")
        self.second_fc_dim   = getattr(config, "second_fc_dim", config.hidden_size)

        self.classifier = RobertaConcatClassificationHead(
            config=config,
            side_dim_prompt=self.side_dim_prompt,
            side_dim_pebg=self.side_dim_pebg,
            side_source=self.side_source,
            fusion_mode=self.fusion_mode,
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
        return_feat: Optional[str] = None,  # 新增
        **kwargs
    ):
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            **kwargs
        )
        sequence_output = outputs.last_hidden_state

        cls_out = self.classifier(
            sequence_output,
            side_prompt=side_prompt,
            side_pebg=side_pebg,
            return_feat=return_feat
        )

        # 训练路径：正常返回 logits (+ loss)
        if return_feat is None:
            logits = cls_out
            loss = None
            if labels is not None:
                loss = nn.CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))
            return SequenceClassifierOutput(
                loss=loss, logits=logits,
                hidden_states=outputs.hidden_states, attentions=outputs.attentions,
            )
        # 导出路径：返回特征
        elif return_feat == "dense":
            feat, _ = cls_out
            return feat
        else:
            feat = cls_out
            return feat


# ========= 批量导出特征的工具函数 =========
@torch.no_grad()
def encode_code_features_three2one(
    texts: Optional[List[str]],
    tokenizer: RobertaTokenizer,
    model: RobertaForSequenceClassificationThree2One,
    side_prompts: Optional[List[Union[np.ndarray, torch.Tensor]]] = None,
    side_pebgs:   Optional[List[Union[np.ndarray, torch.Tensor]]] = None,
    batch_size: int = 16,
    max_length: int = 512,
    device: Optional[torch.device] = None,
    feature_source: str = "post_extra",   # "cls" | "post_extra" | "dense"
    already_tokenized: bool = False,
    input_ids_list: Optional[List[Union[np.ndarray, torch.Tensor]]] = None,
    attention_mask_list: Optional[List[Union[np.ndarray, torch.Tensor]]] = None,
) -> torch.Tensor:
    """
    返回形状: [N, D] 的特征张量
    """
    assert feature_source in {"cls", "post_extra", "dense"}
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
    for i in range(0, N, batch_size):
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
            sp = torch.as_tensor(np.stack(side_prompts[i:j], axis=0), dtype=torch.float32).to(device)
        if side_pebgs is not None:
            se = torch.as_tensor(np.stack(side_pebgs[i:j], axis=0), dtype=torch.float32).to(device)

        feat = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            side_prompt=sp,
            side_pebg=se,
            return_feat=feature_source,
        )
        out_list.append(feat.detach().cpu())

    return torch.cat(out_list, dim=0)
