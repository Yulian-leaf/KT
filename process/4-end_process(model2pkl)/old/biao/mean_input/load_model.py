import os
from typing import List, Union, Optional, Tuple

import torch
from transformers import RobertaTokenizer, RobertaModel, AutoConfig
from safetensors.torch import load_file

# =========================
# MeanPooling + 2FC encoder
# =========================

class MeanPooler(torch.nn.Module):
    def forward(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        last_hidden_state: [B, L, H]
        attention_mask:   [B, L]
        returns:          [B, H]
        """
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)  # [B, L, 1]
        summed = (last_hidden_state * mask).sum(dim=1)                   # [B, H]
        denom = mask.sum(dim=1).clamp(min=1e-6)                          # [B, 1]
        return summed / denom                                            # [B, H]


class _MeanPoolClassifier(torch.nn.Module):
    """与训练时 RobertaClassificationHeadWithExtraFC 的结构/命名保持一致。
    暴露中间态以便下游选择 emb_source。
    """
    def __init__(self, config):
        super().__init__()
        self.dropout = torch.nn.Dropout(config.hidden_dropout_prob)
        self.extra_fc = torch.nn.Linear(config.hidden_size, config.hidden_size)
        self.dense = torch.nn.Linear(config.hidden_size, config.hidden_size)
        self.out_proj = torch.nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, pooled: torch.Tensor):
        x0 = self.dropout(pooled)
        x1 = self.extra_fc(x0)            # fc1_linear
        x2 = torch.tanh(x1)               # fc1_act
        x3 = self.dense(x2)               # fc2_linear
        x4 = torch.relu(x3)               # fc2_act
        x5 = self.dropout(x4)
        logits = self.out_proj(x5)
        return logits, (pooled, x1, x2, x3, x4)


class RobertaMean2FC(torch.nn.Module):
    """
    HuggingFace 权重目录 -> 可选中间表征导出：
    emb_source ∈ { 'pooled', 'fc1_linear', 'fc1_act', 'fc2_linear', 'fc2_act', 'logits' }
    """
    def __init__(self, pretrained_dir: str, num_labels: int = 2):
        super().__init__()
        self.config = AutoConfig.from_pretrained(pretrained_dir)
        self.roberta = RobertaModel.from_pretrained(pretrained_dir, config=self.config)
        self.pooler = MeanPooler()
        self.classifier = _MeanPoolClassifier(self.config)

    def forward(self, input_ids=None, attention_mask=None, mode: str = "fc1_act") -> torch.Tensor:
        out = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.pooler(out.last_hidden_state, attention_mask)
        logits, (pooled, fc1_linear, fc1_act, fc2_linear, fc2_act) = self.classifier(pooled)

        if   mode == "pooled":      return pooled
        elif mode == "fc1_linear":  return fc1_linear
        elif mode == "fc1_act":     return fc1_act
        elif mode == "fc2_linear":  return fc2_linear
        elif mode == "fc2_act":     return fc2_act
        elif mode == "logits":      return logits
        else:
            raise ValueError(f"Unknown mode={mode}")


# =========================
# Helper functions
# =========================

def _cap_max_length(tokenizer, max_length: int) -> int:
    if getattr(tokenizer, "model_max_length", None):
        return min(max_length, int(tokenizer.model_max_length))
    return max_length


def _load_state_dict_if_any(model_dir: str):
    for name in ("model.safetensors", "pytorch_model.safetensors"):
        p = os.path.join(model_dir, name)
        if os.path.isfile(p):
            return load_file(p)
    return None


# =========================
# Public API
# =========================

def build_encoder(
    model_dir: str,
    num_labels: int = 2,
    device: Union[str, torch.device] = None,
) -> Tuple[RobertaTokenizer, torch.nn.Module]:
    """只支持 MeanPooling 版。
    返回: (tokenizer, model)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = RobertaTokenizer.from_pretrained(model_dir)
    model = RobertaMean2FC(pretrained_dir=model_dir, num_labels=num_labels)

    sd = _load_state_dict_if_any(model_dir)
    if sd is not None:
        model.load_state_dict(sd, strict=False)

    model.eval().to(device)
    return tokenizer, model


def encode_code_embeddings(
    texts: List[str],
    tokenizer: RobertaTokenizer,
    model: torch.nn.Module,
    emb_source: str = "fc1_act",
    batch_size: int = 16,
    max_length: int = 512,
    device: Union[str, torch.device] = None,
) -> List[torch.Tensor]:
    """对输入代码列表批量编码，返回逐样本张量列表。
    emb_source ∈ { 'pooled','fc1_linear','fc1_act','fc2_linear','fc2_act','logits' }
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    valid = {"pooled","fc1_linear","fc1_act","fc2_linear","fc2_act","logits"}
    if emb_source not in valid:
        raise ValueError(f"Unknown emb_source={emb_source}, must be in {sorted(valid)}")

    max_length = _cap_max_length(tokenizer, max_length)

    embs: List[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
                padding="max_length",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            feats = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                mode=emb_source,
            )
            embs.extend(feats.detach().cpu().split(1, dim=0))
    return [t.squeeze(0) for t in embs]
