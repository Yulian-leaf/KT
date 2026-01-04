import os
import torch
from typing import List, Union
from transformers import RobertaTokenizer, RobertaModel, AutoConfig
from safetensors.torch import load_file

# ==== 自定义模型（与训练时一致）====
class RobertaCLS2FC(torch.nn.Module):
    def __init__(self, pretrained_dir: str, num_labels: int = 2):
        super().__init__()
        self.config = AutoConfig.from_pretrained(pretrained_dir)
        self.roberta = RobertaModel.from_pretrained(pretrained_dir, config=self.config)
        hidden = self.config.hidden_size
        self.dropout = torch.nn.Dropout(self.config.hidden_dropout_prob)
        self.fc1 = torch.nn.Linear(hidden, hidden)
        self.act = torch.nn.Tanh()
        self.fc2 = torch.nn.Linear(hidden, num_labels)

    def forward(self, input_ids=None, attention_mask=None,
                return_pre_act: bool = True,
                return_cls: bool = False,
                return_end_act: bool = False):
        out = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]  # [CLS]

        if return_cls:
            return cls  # 直接返回 CLS 向量

        fc1_linear = self.fc1(cls)
        if return_pre_act:
            return fc1_linear
        x = self.dropout(fc1_linear)
        x = self.act(x)
        if return_end_act:
            return x
        x = self.dropout(x)
        return x

# ==== 构建可用的编码器 ====
def build_encoder(model_dir: str,
                  num_labels: int = 2,
                  device: Union[str, torch.device] = None):
    """
    从目录加载 tokenizer 与自定义模型；优先加载单文件 safetensors：
    - model.safetensors 或 pytorch_model.safetensors
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = RobertaTokenizer.from_pretrained(model_dir)
    model = RobertaCLS2FC(model_dir, num_labels=num_labels)

    # 单文件 safetensors（两种常见命名）
    for name in ("model.safetensors", "pytorch_model.safetensors"):
        p = os.path.join(model_dir, name)
        if os.path.isfile(p):
            sd = load_file(p)                 # 读取 state_dict
            model.load_state_dict(sd, strict=False)  # 完全匹配可改 True
            model.eval().to(device)
            return tokenizer, model

    raise FileNotFoundError(
        f"未在 {model_dir} 找到 model.safetensors 或 pytorch_model.safetensors。"
    )

def _cap_max_length(tokenizer, max_length: int) -> int:
    # 兼容一些 tokenizer 的上限设定（过大可能报错）
    if hasattr(tokenizer, "model_max_length") and tokenizer.model_max_length and tokenizer.model_max_length > 0:
        return min(max_length, int(tokenizer.model_max_length))
    return max_length

# ==== 通用编码：texts -> 768 向量（'cls'|'fc1_linear'|'fc1_activated'）====
def encode_code_embeddings(texts: List[str],
                           tokenizer: RobertaTokenizer,
                           model: RobertaCLS2FC,
                           emb_source: str = "fc1_linear",
                           batch_size: int = 16,
                           max_length: int = 512,
                           device: Union[str, torch.device] = None) -> List[torch.Tensor]:
    """
    emb_source:
      - 'cls'           -> 直接 CLS
      - 'fc1_linear'    -> fc1 纯线性输出（推荐，稳定可复现）
      - 'fc1_activated' -> fc1 激活+dropout 后输出（与训练送入 fc2 的一致）
    返回与 texts 等长的列表，每个元素 shape=[768] 的张量（在 CPU 上）。
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if emb_source not in {"cls", "fc1_linear", "fc1_activated"}:
        raise ValueError(f"Unknown emb_source={emb_source}")

    use_return_cls = (emb_source == "cls")
    use_pre_act   = (emb_source == "fc1_linear")
    use_end_act   = (emb_source == "fc1_activated")
    max_length = _cap_max_length(tokenizer, max_length)

    embs: List[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():  # 比 no_grad 更严格地关闭 autograd
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
                padding="max_length",
            )
            # 如果 inputs 已经在目标 device，就不用重复搬运
            inputs = {k: (v.to(device) if v.device != torch.device(device) else v) for k, v in inputs.items()}

            feats = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                return_pre_act=use_pre_act,
                return_cls=use_return_cls,
                return_end_act=use_end_act
            )  # [bs, 768]

            embs.extend(feats.detach().cpu().split(1, dim=0))

    return [t.squeeze(0) for t in embs]
