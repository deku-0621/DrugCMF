import torch.nn as nn
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import einsum


class BidirectionalCrossAttention(nn.Module):
    """
    A neural network module that implements bidirectional cross-attention between two input sequences.

    Attributes:
        - drug_norm: Layer normalization for the drug sequence.
        - prot_norm: Layer normalization for the protein sequence.
        - heads: Number of attention heads.
        - scale: Scaling factor for attention scores.
        - drug_to_qk: Linear layer for computing queries and keys for the drug sequence.
        - prot_to_qk: Linear layer for computing queries and keys for the protein sequence.
        - drug_to_v: Linear layer for computing values for the drug sequence.
        - prot_to_v: Linear layer for computing values for the protein sequence.
        - to_out: Linear layer for combining attention outputs for the drug sequence.
        - prot_to_out: Linear layer for combining attention outputs for the protein sequence.
        - pre_talking_heads: Optional talking heads mechanism before attention computation.
        - post_talking_heads: Optional talking heads mechanism after attention computation for the drug sequence.
        - post_prot_talking_heads: Optional talking heads mechanism after attention computation for the protein sequence.
    """

    def __init__(self, d_model, n_heads, dim_head, dropout, talking_heads):
        """
        Initializes the BidirectionalCrossAttention module.

        :param drug_dim: Dimension of the drug sequence features.
        :param prot_dim: Dimension of the protein sequence features.
        :param n_heads: Number of attention heads.
        :param dim_head: Dimension of each attention head.
        :param dropout: Dropout rate for attention weights.
        :param talking_heads: Whether to use talking heads mechanism.
        :param prenorm: Whether to apply layer normalization before attention computation.
        """
        super().__init__()

        self.drug_norm = nn.LayerNorm(d_model)
        self.prot_norm = nn.LayerNorm(d_model)

        self.heads = n_heads
        self.scale = (d_model // n_heads) ** -0.5
        inner_dim = dim_head * n_heads

        self.drug_attn_dropout = nn.Dropout(dropout)
        self.prot_attn_dropout = nn.Dropout(dropout)

        self.drug_to_qk = nn.Linear(d_model, inner_dim, bias=False)
        self.prot_to_qk = nn.Linear(d_model, inner_dim, bias=False)

        self.drug_to_v = nn.Linear(d_model, inner_dim, bias=False)
        self.prot_to_v = nn.Linear(d_model, inner_dim, bias=False)

        self.to_out = nn.Linear(inner_dim, d_model)
        self.prot_to_out = nn.Linear(inner_dim, d_model)

        self.pre_talking_heads = (
            nn.Conv2d(n_heads, n_heads, 1, bias=False) if talking_heads else nn.Identity()
        )
        self.post_drug_talking_heads = (
            nn.Conv2d(n_heads, n_heads, 1, bias=False) if talking_heads else nn.Identity()
        )
        self.post_prot_talking_heads = (
            nn.Conv2d(n_heads, n_heads, 1, bias=False) if talking_heads else nn.Identity()
        )

    def forward(
        self,
        drug,
        prot,
        drug_mask,
        prot_mask,
        return_attn=False,
    ):
        """
        Forward pass of the BidirectionalCrossAttention module.

        :param drug: Drug sequence tensor of shape (batch, drug_len, drug_dim).
        :param prot: Protein sequence tensor of shape (batch, prot_len, prot_dim).
        :param drug_mask: Optional mask for the drug sequence.
        :param prot_mask: Optional mask for the protein sequence.
        :param return_attn: Whether to return attention weights.

        :return: A tuple containing:
                 - drug_out: Attention output for the drug sequence.
                 - prot_out: Attention output for the protein sequence.
                 - drug_attn (optional): Attention weights for the drug sequence.
                 - prot_attn (optional): Attention weights for the protein sequence.
        """
        # prenorm layer normalization
        drug = self.drug_norm(drug)
        prot = self.prot_norm(prot)

        # Compute queries, keys, and values
        drug_qk, drug_v = self.drug_to_qk(drug), self.drug_to_v(drug)
        prot_qk, prot_v = self.prot_to_qk(prot), self.prot_to_v(prot)

        # Reshape for multi-head attention
        drug_qk, prot_qk, drug_v, prot_v = map(
            lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads),
            (drug_qk, prot_qk, drug_v, prot_v),
        )

        # Compute attention scores
        sim = einsum("b h i d, b h j d -> b h i j", drug_qk, prot_qk) * self.scale

        # Apply pre-talking heads mechanism
        sim = self.pre_talking_heads(sim)

        # Apply masks
        attn_mask = rearrange(drug_mask, "b i -> b 1 i 1") * rearrange(
            prot_mask, "b j -> b 1 1 j"
        )
        sim = sim.masked_fill(~attn_mask, -torch.finfo(sim.dtype).max)

        # Compute attention weights
        drug_attn = sim.softmax(dim=-1)
        prot_attn = sim.softmax(dim=-2)

        # Apply dropout
        drug_attn = self.drug_attn_dropout(drug_attn)
        prot_attn = self.prot_attn_dropout(prot_attn)

        # Apply post-talking heads mechanism
        drug_attn = self.post_drug_talking_heads(drug_attn)
        prot_attn = self.post_prot_talking_heads(prot_attn)

        # Compute attention outputs
        drug_out = einsum("b h i j, b h j d -> b h i d", drug_attn, prot_v)
        prot_out = einsum("b h j i, b h j d -> b h i d", prot_attn, drug_v)

        # Reshape outputs and combine heads
        drug_out, prot_out = map(
            lambda t: rearrange(t, "b h n d -> b n (h d)"), (drug_out, prot_out)
        )

        drug_out = self.to_out(drug_out)
        prot_out = self.prot_to_out(prot_out)

        if return_attn:
            return drug_out, prot_out, drug_attn, prot_attn

        return drug_out, prot_out
    
class AttentionalPooler(nn.Module):
    def __init__(
            self,
            d_model, 
            context_dim, 
            n_heads=4, 
            n_queries=1,
            dropout=0.1
        ):
        super().__init__()
        self.context_dim = context_dim
        self.d_model = d_model
        self.num_heads = n_heads
        
        # Ensure output dimension is divisible by number of heads
        assert d_model % n_heads == 0, "output_dim must be divisible by num_heads"
        self.head_dim = d_model // n_heads
        
        # Projection matrix for each head
        self.key_proj = nn.Linear(context_dim, d_model)
        self.value_proj = nn.Linear(context_dim, d_model)
        
        # Global query vector - one query per head
        self.global_queries = nn.Parameter(torch.empty(n_queries, n_heads, self.head_dim))
        nn.init.normal_(self.global_queries, mean=0, std=1/d_model**0.5)
        
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)
        
        # Layer normalization
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    

    def forward(self, x, mask=None):
        """
        Args:
            x: Input features [B, L, D_in]
            mask: Sequence mask [B, L] (optional, 1 for valid positions)
        Returns:
            pooled: Pooled features [B, D_out]
            attn_weights: Attention weights [B, H, L], where H is number of heads
        """
        batch_size, seq_len, _ = x.shape
        
        # 1. Project to multi-head space
        keys = self.key_proj(x)  # [B, L, D_out]
        values = self.value_proj(x)  # [B, L, D_out]
        
        # 2. Split into multiple heads
        keys = keys.view(batch_size, seq_len, self.num_heads, self.head_dim)
        keys = keys.permute(0, 2, 1, 3)  # [B, H, L, D_h]
        
        values = values.view(batch_size, seq_len, self.num_heads, self.head_dim)
        values = values.permute(0, 2, 1, 3)  # [B, H, L, D_h]
        
        # 3. Expand query vectors
        queries = self.global_queries.expand(batch_size, -1, -1)  # [B, H, D_h]
        queries = F.normalize(queries, dim=-1)  # normalize
        
        # 4. Compute attention scores
        attn_scores = torch.matmul(queries.unsqueeze(2), keys.transpose(-2, -1))  # [B, H, 1, L]
        attn_scores = attn_scores / (self.head_dim ** 0.5)  # scale
        attn_scores = attn_scores.squeeze(2)  # [B, H, L]
        
        # 5. Apply mask (if provided)
        if mask is not None:
            mask = mask.unsqueeze(1)  # [B, 1, L]
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        # 6. Softmax normalization to get attention weights
        attn_weights = F.softmax(attn_scores, dim=-1)  # [B, H, L]
        attn_weights = self.dropout(attn_weights)
        
        # 7. Weighted aggregation
        context = torch.matmul(attn_weights.unsqueeze(2), values)  # [B, H, 1, D_h]
        context = context.squeeze(2)  # [B, H, D_h]
        
        # 8. Merge multi-head outputs
        context = context.view(batch_size, self.d_model)  # [B, D_out]
        
        # 9. Output projection
        out = self.out_proj(context)
        
        pooled = self.norm(out)
        
        return pooled, attn_weights