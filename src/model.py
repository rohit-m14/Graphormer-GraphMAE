import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool

class GraphormerAttentionHead(nn.Module):
    def __init__(self, dim_in, dim_q, dim_k, attn_bias):
        super().__init__()
        self.q = nn.Linear(dim_in, dim_q)
        self.k = nn.Linear(dim_in, dim_k)
        self.v = nn.Linear(dim_in, dim_k)
        self.attn_bias = attn_bias

    def forward(self, x, spatial_encoding):
        # spatial_encoding is the bias (b) from the paper
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (k.size(-1) ** 0.5)
        
        # Add spatial encoding bias
        attn_scores_with_bias = attn_scores + spatial_encoding
        
        attn_probs = F.softmax(attn_scores_with_bias, dim=-1)
        output = torch.matmul(attn_probs, v)
        return output

class GraphTransformerLayer(nn.Module):
    def __init__(self, dim_model, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.dim_head = dim_model // num_heads

        self.attn_bias_net = nn.Embedding(10, num_heads, padding_idx=0) # For spatial encoding
        self.attention = nn.ModuleList([
            GraphormerAttentionHead(dim_model, self.dim_head, self.dim_head, self.attn_bias_net)
            for _ in range(num_heads)
        ])
        
        self.out_proj = nn.Linear(dim_model, dim_model)
        self.ffn = nn.Sequential(
            nn.Linear(dim_model, dim_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_model * 2, dim_model)
        )
        self.norm1 = nn.LayerNorm(dim_model)
        self.norm2 = nn.LayerNorm(dim_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, spatial_encoding):
        # Multi-head attention
        attn_output = []
        spatial_bias = self.attn_bias_net(spatial_encoding) # (N, N, num_heads)
        for i in range(self.num_heads):
            attn_output.append(self.attention[i](x, spatial_bias[:, :, i]))
        
        x_attn = self.out_proj(torch.cat(attn_output, dim=-1))
        x = x + self.dropout(x_attn)
        x = self.norm1(x)

        # Feed-forward network
        x_ffn = self.ffn(x)
        x = x + self.dropout(x_ffn)
        x = self.norm2(x)
        return x

class GraphormerEncoder(nn.Module):
    def __init__(self, num_node_features, num_centrality, dim_model, num_layers, num_heads):
        super().__init__()
        self.node_emb = nn.Linear(num_node_features, dim_model)
        self.centrality_emb = nn.Embedding(num_centrality, dim_model, padding_idx=0)
        
        self.layers = nn.ModuleList([
            GraphTransformerLayer(dim_model, num_heads) for _ in range(num_layers)
        ])

    def forward(self, x, centrality_encoding, spatial_encoding):
        x = self.node_emb(x) + self.centrality_emb(centrality_encoding)
        for layer in self.layers:
            x = layer(x, spatial_encoding)
        return x