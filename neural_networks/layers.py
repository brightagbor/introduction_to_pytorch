import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Manual Implementation
def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_training: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes Scaled Dot-Product Attention.
    """
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(query, key.transpose(-2, -1)) * scale
    
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(attn_mask, float('-inf'))
        else:
            scores = scores + attn_mask
            
    attn_weights = F.softmax(scores, dim=-1)
    
    if dropout_p > 0.0 and is_training:
        attn_weights = F.dropout(attn_weights, p=dropout_p, training=True)
        
    output = torch.matmul(attn_weights, value)
    return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    Manual implementation of Multi-Head Attention.
    """
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout_p = dropout
        
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        
        if self.q_proj.bias is not None:
            nn.init.zeros_(self.q_proj.bias)
            nn.init.zeros_(self.k_proj.bias)
            nn.init.zeros_(self.v_proj.bias)
            nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        need_weights: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, l, _ = query.shape
        s = key.size(1)
        
        # Project and reshape for multi-head: (B, L, D) -> (B, H, L, d_h)
        q = self.q_proj(query).reshape(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_output, attn_weights = scaled_dot_product_attention(
            q, k, v, 
            attn_mask=attn_mask, 
            dropout_p=self.dropout_p,
            is_training=self.training
        )
        
        # Reshape back: (B, H, L, d_h) -> (B, L, D)
        # .reshape() automatically handles the non-contiguous memory created by .transpose()
        attn_output = attn_output.transpose(1, 2).reshape(b, l, self.embed_dim)
        output = self.out_proj(attn_output)
        
        if need_weights:
            attn_weights = attn_weights.mean(dim=1)
            return output, attn_weights
            
        return output, None


# Multi-Head Attention with PyTorch SDPA (PyTorch 2.0+)
class MultiHeadAttentionSDPA(nn.Module):
    """
    Multi-Head Attention utilizing PyTorch's optimized `scaled_dot_product_attention`.
    """
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout_p = dropout
        
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        
        if self.q_proj.bias is not None:
            nn.init.zeros_(self.q_proj.bias)
            nn.init.zeros_(self.k_proj.bias)
            nn.init.zeros_(self.v_proj.bias)
            nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        need_weights: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, l, _ = query.shape
        s = key.size(1)
        
        q = self.q_proj(query).reshape(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=is_causal
        )
        
        attn_output = attn_output.transpose(1, 2).reshape(b, l, self.embed_dim)
        output = self.out_proj(attn_output)
        
        if need_weights:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            
            if is_causal:
                causal_mask = torch.tril(torch.ones(l, s, device=query.device, dtype=torch.bool))
                scores = scores.masked_fill(~causal_mask, float('-inf'))
                
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    scores = scores.masked_fill(attn_mask, float('-inf'))
                else:
                    scores = scores + attn_mask
                    
            attn_weights = F.softmax(scores, dim=-1).mean(dim=1)
            return output, attn_weights
            
        return output, None


# Multi-Head Attention with PyTorch nn.MultiheadAttention Layer
class NativeMultiHeadAttention(nn.Module):
    """
    Production wrapper around PyTorch's native `nn.MultiheadAttention`.
    """
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias,
            batch_first=True,
            kdim=None,
            vdim=None
        )
        
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        need_weights: bool = True,
        is_causal: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_output, attn_weights = self.mha(
            query=query,
            key=key,
            value=value,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=need_weights,
            average_attn_weights=True,
            is_causal=is_causal
        )
        
        return attn_output, attn_weights