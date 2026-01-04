# load_roberta.py
import os
from typing import List, Union, Optional, Tuple
import torch
from transformers import RobertaTokenizer, RobertaModel, AutoConfig
from safetensors.torch import load_file

def get_activation(name: str):
    name = (name or "identity").lower()
    return {
        "tanh":    torch.nn.Tanh(),
        "relu":    torch.nn.ReLU(),
        "gelu":    torch.nn.GELU(),
        "sigmoid": torch.nn.Sigmoid(),
        "identity": torch.nn.Identity(),
        "none":     torch.nn.Identity(),
        "":         torch.nn.Identity(),
    }.get(name, None) or (_ for _ in ()).throw(ValueError(f"Unknown activation: {name}"))

class RobertaCLS2FC(torch.nn.Module):
    """
    roberta -> CLS -> (act_cls) -> fc1(extra_fc) -> tanh/act_fc1 -> fc2(dense) -> relu/act_fc2 -> out_proj
    可导出 mode:
      'cls' | 'cls_act'
      'fc1_linear' | 'fc1_act'
      'fc2_linear' | 'fc2_act'
      'logits'
    """
    def __init__(
        self,
        pretrained_dir: str,
        num_labels: int = 2,
        act_cls: str = "identity",
        act_fc1: str = "tanh",   # 与训练一致：tanh
        act_fc2: str = "relu",   # 与训练一致：relu
        dropout_prob: Optional[float] = None,
    ):
        super().__init__()
        self.config = AutoConfig.from_pretrained(pretrained_dir)
        self.roberta = RobertaModel.from_pretrained(pretrained_dir, config=self.config)
        hidden = self.config.hidden_size

        self.dropout = torch.nn.Dropout(
            dropout_prob if dropout_prob is not None else self.config.hidden_dropout_prob
        )
        self.fc1 = torch.nn.Linear(hidden, hidden)          # extra_fc
        self.fc2 = torch.nn.Linear(hidden*2, hidden)          # dense
        self.out = torch.nn.Linear(hidden, num_labels)      # out_proj

        self.act_cls = get_activation(act_cls)
        self.act_fc1 = get_activation(act_fc1)
        self.act_fc2 = get_activation(act_fc2)
    def forward(self, input_ids=None, attention_mask=None, mode: str = "fc1_act") -> torch.Tensor:
        out = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]                 # [B, H]

        # 可选 CLS 激活
        # cls_feat = self.act_cls(cls)
        # cls = self.dropout(cls)
        # fc1
        fc1_linear = self.fc1(cls)                      # 线性
        fc1_act    = self.act_fc1(fc1_linear)                # 激活（默认 tanh）
        zeros = torch.zeros_like(fc1_act)
        fc1_act = torch.cat([fc1_act, zeros], dim=-1)
        # fc2
        fc2_linear = self.fc2(fc1_act)
        fc2_act    = self.act_fc2(fc2_linear)                # 默认 relu

        # out
        logits = self.out(self.dropout(fc2_act))

        if   mode == "cls":         return cls
        elif mode == "fc1_linear":  return fc1_linear
        elif mode == "fc1_act":     return fc1_act
        elif mode == "fc2_linear":  return fc2_linear
        elif mode == "fc2_act":     return fc2_act
        elif mode == "logits":      return logits
        else:
            raise ValueError(f"Unknown mode={mode}")

def build_encoder(
    model_dir: str,
    num_labels: int = 2,
    device: Union[str, torch.device] = None,
    act_cls: str = "identity",
    act_fc1: str = "tanh",
    act_fc2: str = "relu",
    dropout_prob: Optional[float] = None,
) -> Tuple[RobertaTokenizer, RobertaCLS2FC]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = RobertaTokenizer.from_pretrained(model_dir)
    model = RobertaCLS2FC(
        pretrained_dir=model_dir,
        num_labels=num_labels,
        act_cls=act_cls,
        act_fc1=act_fc1,
        act_fc2=act_fc2,
        dropout_prob=dropout_prob,
    )

    # 优先 safetensors
    for name in ("model.safetensors", "pytorch_model.safetensors"):
        p = os.path.join(model_dir, name)
        if os.path.isfile(p):
            sd = load_file(p)
            model.load_state_dict(sd, strict=False)
            break

    model.eval().to(device)
    return tokenizer, model

def _cap_max_length(tokenizer, max_length: int) -> int:
    if getattr(tokenizer, "model_max_length", None):
        return min(max_length, int(tokenizer.model_max_length))
    return max_length

def encode_code_embeddings(
    texts: List[str],
    tokenizer: RobertaTokenizer,
    model: RobertaCLS2FC,
    emb_source: str = "fc1_act",   # 默认与训练结构最接近的中间表示
    batch_size: int = 16,
    max_length: int = 512,
    device: Union[str, torch.device] = None
) -> List[torch.Tensor]:
    """
    emb_source ∈ {'cls','cls_act','fc1_linear','fc1_act','fc2_linear','fc2_act','logits'}
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    valid = {"cls","cls_act","fc1_linear","fc1_act","fc2_linear","fc2_act","logits"}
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
