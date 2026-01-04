import os
from typing import List, Union, Optional, Tuple

import torch
from transformers import RobertaTokenizer, RobertaModel, AutoConfig
from safetensors.torch import load_file

# ======================================================
# Token-wise head + masked reductions for sentence export
# ======================================================

class _TokenWiseHead(torch.nn.Module):
    """与训练时 TokenWiseClassifier 的结构/命名保持一致。
    暴露中间态以便选择导出点。
    """
    def __init__(self, config):
        super().__init__()
        H = config.hidden_size
        C = config.num_labels
        self.dropout = torch.nn.Dropout(config.hidden_dropout_prob)
        self.fc1 = torch.nn.Linear(H, H)
        self.fc2 = torch.nn.Linear(H, H)
        self.out = torch.nn.Linear(H, C)

    def forward(self, token_hidden: torch.Tensor):  # [B, L, H]
        x0 = self.dropout(token_hidden)
        x1 = self.fc1(x0)                 # fc1_linear  [B, L, H]
        x2 = torch.tanh(x1)               # fc1_act     [B, L, H]
        x3 = self.fc2(x2)                 # fc2_linear  [B, L, H]
        x4 = torch.relu(x3)               # fc2_act     [B, L, H]
        x5 = self.dropout(x4)
        token_logits = self.out(x5)       # [B, L, C]
        return token_logits, (x0, x1, x2, x3, x4)


class RobertaPerToken2FC(torch.nn.Module):
    """
    与训练时 RobertaForSCPerToken 对齐：
    - roberta backbone
    - token_head: _TokenWiseHead

    emb_source 供下游导出：
      Token级别（维度依次为 [B, L, H] / [B, L, C]）
        'token_hidden'   : roberta 最后一层隐状态
        'token_fc1_linear','token_fc1_act','token_fc2_linear','token_fc2_act'
        'token_logits'   : token 分类 logits
      句级别（沿 L 做掩码聚合，结果 [B, *]）
        'mean_hidden'    : 掩码 mean(last_hidden_state) → [B, H]
        'mean_fc2_act'   : 掩码 mean(fc2_act)          → [B, H]
        'max_fc2_act'    : 掩码 max(fc2_act)           → [B, H]
        'sent_logits'    : 掩码 max(token_logits)      → [B, C]
    """
    def __init__(self, pretrained_dir: str, num_labels: int = 2):
        super().__init__()
        self.config = AutoConfig.from_pretrained(pretrained_dir)
        self.roberta = RobertaModel.from_pretrained(pretrained_dir, config=self.config)
        self.token_head = _TokenWiseHead(self.config)

    @staticmethod
    def _masked_reduce(x: torch.Tensor, mask: torch.Tensor, mode: str):
        # x: [B, L, D], mask: [B, L]
        mask_ = mask.unsqueeze(-1).to(dtype=x.dtype)
        if mode == 'mean':
            summed = (x * mask_).sum(dim=1)
            denom = mask_.sum(dim=1).clamp(min=1e-6)
            return summed / denom
        elif mode == 'max':
            very_neg = torch.finfo(x.dtype).min
            x_masked = x.masked_fill(~mask.bool().unsqueeze(-1), very_neg)
            return x_masked.max(dim=1).values
        else:
            raise ValueError(f"Unknown reduce mode: {mode}")

    def forward(self, input_ids=None, attention_mask=None, mode: str = 'mean_fc2_act'):
        out = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        token_hidden = out.last_hidden_state                      # [B, L, H]
        token_logits, (x0, x1, x2, x3, x4) = self.token_head(token_hidden)

        if   mode == 'token_hidden':      return token_hidden
        elif mode == 'token_fc1_linear':  return x1
        elif mode == 'token_fc1_act':     return x2
        elif mode == 'token_fc2_linear':  return x3
        elif mode == 'token_fc2_act':     return x4
        elif mode == 'token_logits':      return token_logits
        elif mode == 'mean_hidden':       return self._masked_reduce(token_hidden, attention_mask, 'mean')
        elif mode == 'mean_fc2_act':      return self._masked_reduce(x4, attention_mask, 'mean')
        elif mode == 'max_fc2_act':       return self._masked_reduce(x4, attention_mask, 'max')
        elif mode == 'sent_logits':       # [B, C]
            very_neg = torch.finfo(token_logits.dtype).min
            mask = attention_mask.unsqueeze(-1).bool()
            masked = token_logits.masked_fill(~mask, very_neg)
            return masked.max(dim=1).values
        else:
            raise ValueError(f"Unknown mode={mode}")


# =========================
# Helper functions
# =========================

def _cap_max_length(tokenizer, max_length: int) -> int:
    if getattr(tokenizer, 'model_max_length', None):
        return min(max_length, int(tokenizer.model_max_length))
    return max_length


def _load_state_dict_if_any(model_dir: str):
    for name in ('model.safetensors', 'pytorch_model.safetensors'):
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
):
    """仅支持 Per-Token 版；返回 (tokenizer, model)。"""
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    tokenizer = RobertaTokenizer.from_pretrained(model_dir)
    model = RobertaPerToken2FC(pretrained_dir=model_dir, num_labels=num_labels)

    sd = _load_state_dict_if_any(model_dir)
    if sd is not None:
        model.load_state_dict(sd, strict=False)

    model.eval().to(device)
    return tokenizer, model


def encode_code_embeddings(
    texts: List[str],
    tokenizer: RobertaTokenizer,
    model: torch.nn.Module,
    emb_source: str = 'mean_fc2_act',
    batch_size: int = 16,
    max_length: int = 512,
    device: Union[str, torch.device] = None,
):
    """对输入代码批量编码，返回逐样本张量列表。
    注意：若选择 token_* 源，则每个样本返回 [L, D] 或 [L, C] 的可变长度张量。
         绝大多数下游（如你的 LSTM 序列样本）需要句级定长向量，推荐使用：
           - 'mean_fc2_act'（默认）或 'max_fc2_act'、'mean_hidden'（维度 H）
           - 'sent_logits'（维度 C）
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    valid = {
        'token_hidden','token_fc1_linear','token_fc1_act','token_fc2_linear','token_fc2_act','token_logits',
        'mean_hidden','mean_fc2_act','max_fc2_act','sent_logits'
    }
    if emb_source not in valid:
        raise ValueError(f'Unknown emb_source={emb_source}, must be in {sorted(valid)}')

    max_length = _cap_max_length(tokenizer, max_length)

    outs: List[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(
                batch,
                return_tensors='pt',
                max_length=max_length,
                truncation=True,
                padding='max_length',
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            feats = model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                mode=emb_source,
            )
            # feats: [B, D] 或 [B, L, D]
            if feats.dim() == 3:
                # 拆成单样本 [L, D]
                outs.extend(feats.detach().cpu().split(1, dim=0))
            else:
                outs.extend(feats.detach().cpu().split(1, dim=0))

    # squeeze batch 维
    return [t.squeeze(0) for t in outs]
