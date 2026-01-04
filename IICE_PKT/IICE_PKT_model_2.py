import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from torch.nn.utils.rnn import pack_padded_sequence


class PDKT(nn.Module):
    def __init__(self, n_question, hidden_dim, seq_len, problem_pebg_emb_dim, code_embed_dim, device, lamda_val=0.4,):
        super(PDKT, self).__init__()
        self.n_question = n_question
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        assert( n_question == hidden_dim )
        self.problem_pebg_emb_dim = problem_pebg_emb_dim
        self.code_embed_dim = code_embed_dim
        self.fc = nn.Linear(problem_pebg_emb_dim, hidden_dim)
        self.score = nn.Linear( hidden_dim * 3, hidden_dim)
        self.rnn1 = nn.GRU(problem_pebg_emb_dim, hidden_dim)
        self.rnn2 = nn.GRU(code_embed_dim, hidden_dim)
        self.lamda_val = lamda_val
        self.device = device
        self.fc_pg = nn.Sequential(
            nn.Linear(problem_pebg_emb_dim + hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.fc_ph = nn.Sequential(
            nn.Linear(problem_pebg_emb_dim + hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.fc_out = nn.Linear(hidden_dim * 2, hidden_dim)  # 最终输出 logits
        self.decay_matrix = self.build_decay_matrix(seq_len, lamda_val)
    
    def build_decay_matrix(self, seq_len, lamda_val):    
        decay_matrix = torch.zeros(seq_len, seq_len, dtype=torch.float, device=self.device)
        for i in range(seq_len):
            t = 0
            for j in range(i, -1, -1):
                decay_matrix[i, j] = torch.exp( torch.tensor(-lamda_val * t) )
                t += 1
        return decay_matrix

    def compute_weighted_values_with_decay(self, attn, B, L, v, decay_matrix):
        """
        Args:
            attn: [B, L, L] - 注意力矩阵 (Q @ K.T)
            q: [B, L, H]
            v: [B, L, H]
            decay_matrix: [L, L] - 每个时间步的衰减因子
        Returns:
            output: [B, L, H] - 每个位置 i 的加权 v 向量
        """
        # 构建因果掩码（不允许看到未来信息）
        with torch.no_grad():
            causal_mask = torch.triu(torch.ones(L, L), diagonal=0).bool().to(self.device)  # [L, L]
            causal_mask = causal_mask.unsqueeze(0).expand(B, L, L).detach()  # [B, L, L]
            # 应用 decay matrix 到 attention 矩阵中
            decay_matrix_expanded = decay_matrix.unsqueeze(0).expand(B, L, L).detach()  # [B, L, L]
                        
        attn_with_decay = attn * decay_matrix_expanded  # [B, L, L]
        # 应用掩码到注意力矩阵        
        attn_masked = attn_with_decay.masked_fill(causal_mask, -np.inf)
        # Softmax 归一化
        attn_softmax = F.softmax(attn_masked, dim=-1)  # [B, L, L]
        # 加权求和
        attn_softmax = torch.where(torch.isnan(attn_softmax), torch.zeros_like(attn_softmax), attn_softmax)

        output = torch.bmm(attn_softmax, v)  # [B, L, H]
        return attn_softmax, output
    def forward(self, problem_pebg_embed, code_embed, topic_embed, batch_size, mask, part=10):
        false_counts = (~mask).sum(dim=-1).to("cpu")
        topic_embed = topic_embed.to(self.device)
        false_counts = [ min( math.ceil(i*part/10) , self.seq_len) for i in false_counts]
        # problem_pebg_embed: [batch_size, seq_len, topic_embed_dim]
        # code_embed: [batch_size, seq_len, code_embed_dim]
        # mask: [batch_size, seq_len]

        # # 通过 fc 将 problem_pebg_embed 映射到 hidden_dim 空间
        # topic_transformed = self.fc(problem_pebg_embed) # [batch_size, seq_len, hidden_dim]
        # # 使用 RNN 处理 problem_pebg_embed 和 code_embed
        # topic_h, _ = self.rnn1(problem_pebg_embed)    # [batch_size, seq_len, hidden_dim]
        # code_h, _  = self.rnn2(code_embed)     # [batch_size, seq_len, hidden_dim]
        pad_problem_pebg_embed = pack_padded_sequence(problem_pebg_embed, false_counts, batch_first=True, enforce_sorted=False)
        pad_code_embed = pack_padded_sequence(code_embed, false_counts, batch_first=True, enforce_sorted=False)

        topic_h_packed, _ = self.rnn1(pad_problem_pebg_embed)    # [batch_size, seq_len, hidden_dim]
        code_h_packed, _  = self.rnn2(pad_code_embed)     # [batch_size, seq_len, hidden_dim]
        
        topic_h, _ = torch.nn.utils.rnn.pad_packed_sequence(topic_h_packed, batch_first=True,total_length=self.seq_len)
        code_h, _ = torch.nn.utils.rnn.pad_packed_sequence(code_h_packed, batch_first=True,total_length=self.seq_len)
        pad_problem_pebg_embed = torch.nn.utils.rnn.pad_packed_sequence(pad_problem_pebg_embed, batch_first=True,total_length=self.seq_len)
        # # 通过 fc 将 problem_pebg_embed 映射到 hidden_dim 空间  
        topic_transformed = self.fc(problem_pebg_embed) # [batch_size, seq_len, hidden_dim]

        # attn = get_attention(q=topic_h, k=code_h, v=code_h, mask=mask)
        attn1 = torch.bmm(topic_transformed, topic_h.transpose(1, 2)) # [batch_size, seq_len, seq_len]
        attn2 = torch.bmm(topic_transformed, code_h.transpose(1, 2))  # [batch_size, seq_len, seq_len]
        _, o_g = self.compute_weighted_values_with_decay(attn=attn1,B=batch_size,
                                                         L=self.seq_len,v=topic_h,decay_matrix=self.decay_matrix)
        # o_g [batch_size, seq_len, seq_hidden_size]
        _, o_h = self.compute_weighted_values_with_decay(attn=attn2,B=batch_size,
                                                         L=self.seq_len,v=code_h,decay_matrix=self.decay_matrix)
        concatenated = torch.cat([o_g, o_h, topic_embed], dim=-1)
        logits = self.score(concatenated)
         # 结构图：分别拼接 p_t ⊕ o_g_t 和 p_t ⊕ o_h_t
        # pt_og = torch.cat([problem_pebg_embed, o_g], dim=-1)  # [B, L, D+H]
        # pt_oh = torch.cat([problem_pebg_embed, o_h], dim=-1)  # [B, L, D+H]

        # z1 = self.fc_pg(pt_og)  # [B, L, H]
        # z2 = self.fc_ph(pt_oh)  # [B, L, H]

        # final_input = torch.cat([z1, z2], dim=-1)  # [B, L, 2H]
        # logits = self.fc_out(final_input)         # [B, L, H]

        return logits

