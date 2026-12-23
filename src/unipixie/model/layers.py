"""Attention, conditioning and normalization layers shared by the physical decoders."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm32(nn.LayerNorm):
    """Layer normalization that computes statistics in float32 for stability."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply layer normalization in float32 and cast back to the input dtype."""
        return super().forward(x.float()).type_as(x)


class RMSNorm(nn.Module):
    """RMS normalization with float32 accumulation for numerical stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = F.rms_norm(x.float(), (x.shape[-1],), eps=self.eps)
        return normalized.type_as(x) * self.weight


class FourierPositionalEncoding3D(nn.Module):
    """Append the checkpoint's log-spaced sine and cosine features to each position."""

    def __init__(self, num_frequencies: int = 16) -> None:
        super().__init__()
        self.output_dim = 3 + 6 * num_frequencies
        frequencies = 2.0 ** torch.linspace(0, num_frequencies - 1, num_frequencies)
        self.register_buffer("freq_bands", frequencies, persistent=False)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        if coords.ndim < 2 or coords.shape[-1] != 3:
            raise ValueError(f"Expected input of shape [..., 3], but got {coords.shape}")
        # Flatten before encoding to keep the same gradient layout for strided queries.
        points = coords.reshape(-1, 3)
        angles = points.unsqueeze(-1) * (self.freq_bands.view(1, 1, -1) * math.pi)
        encoding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        features = torch.cat((points, encoding.flatten(1)), dim=-1)
        return features.reshape(*coords.shape[:-1], self.output_dim)


class TimeEncoder(nn.Module):
    """Encode scalar time steps into latent embeddings using Fourier features."""

    def __init__(self, d_model: int, use_stable_freqs: bool = False) -> None:
        super().__init__()
        if use_stable_freqs:
            frequencies = torch.pi * torch.logspace(0, 6, steps=16, base=2.0)
        else:
            frequencies = 2 * torch.pi * torch.logspace(0, 8, steps=16, base=2.0)
        self.register_buffer("freqs", frequencies, persistent=False)
        n_freqs = len(frequencies)
        self.linear1 = nn.Linear(2 * n_freqs, 256)
        self.act = nn.SiLU()
        self.linear2 = nn.Linear(256, d_model)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_unsqueezed = t.unsqueeze(-1)
        emb = torch.cat([torch.sin(self.freqs * t_unsqueezed), torch.cos(self.freqs * t_unsqueezed)], dim=-1)
        return self.linear2(self.act(self.linear1(emb)))


def encode_material_alpha(alpha: torch.Tensor, style_dim: int) -> torch.Tensor:
    """Encode the interpolation weight between material endpoints as a sinusoidal embedding."""
    if alpha.ndim == 1:
        alpha = alpha.unsqueeze(-1)

    half_dim = style_dim // 2
    spacing = math.log(10000) / (half_dim - 1)
    frequencies = torch.exp(torch.arange(half_dim, device=alpha.device) * -spacing)
    angles = alpha * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if style_dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class EncoderTransformerBlock(nn.Module):
    """Pre-normalized attention and a residual MLP for the encoder tokens."""

    def __init__(self, d_model: int, n_heads: int, *, cross_attention: bool = False) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.head_shape = (n_heads, d_model // n_heads)

        # The checkpoint has separate norms for token queries and grid features.
        if cross_attention:
            self.layernorm_q = LayerNorm32(d_model)
            self.layernorm_kv = LayerNorm32(d_model)
        else:
            self.layernorm = LayerNorm32(d_model)
        self.rmsnorm_q = RMSNorm(d_model)
        self.rmsnorm_k = RMSNorm(d_model)
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_o = nn.Linear(d_model, d_model)
        self.mlp_norm = LayerNorm32(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, tokens: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        if context is None:
            query = context = self.layernorm(tokens)
        else:
            query = self.layernorm_q(tokens)
            context = self.layernorm_kv(context)

        q = self.rmsnorm_q(self.linear_q(query)).unflatten(-1, self.head_shape).transpose(1, 2)
        k = self.rmsnorm_k(self.linear_k(context)).unflatten(-1, self.head_shape).transpose(1, 2)
        v = self.linear_v(context).unflatten(-1, self.head_shape).transpose(1, 2)
        attention = F.scaled_dot_product_attention(q, k, v)
        tokens = tokens + self.linear_o(attention.transpose(1, 2).contiguous().view_as(tokens))
        return self.mlp(self.mlp_norm(tokens)) + tokens


class TokenizerBlock(nn.Module):
    """Transformer block used inside the grid encoder."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.cross_attn = EncoderTransformerBlock(d_model, n_heads, cross_attention=True)
        self.self_attn1 = EncoderTransformerBlock(d_model, n_heads)
        self.self_attn2 = EncoderTransformerBlock(d_model, n_heads)

    def forward(self, tokens: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        tokens = self.cross_attn(tokens, context)
        tokens = self.self_attn1(tokens)
        tokens = self.self_attn2(tokens)
        return tokens


class SwiGLU(nn.Module):
    """Gated feed-forward network for a decoder block."""

    def __init__(self, in_features: int):
        super().__init__()
        hidden_features = int((in_features * 4) * (2 / 3))

        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(in_features, hidden_features)
        self.act = nn.SiLU()
        self.w3 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.w3(self.act(self.w1(x)) * self.w2(x))


class PhysicsDiTBlock(nn.Module):
    """Modulate decoder features and attend to the visual tokens."""

    def __init__(self, feature_dim: int, latent_dim: int, n_heads: int,
                 use_qk_norm: bool = False):
        super().__init__()
        self.use_qk_norm = use_qk_norm
        self.norm1 = LayerNorm32(feature_dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=n_heads,
            kdim=latent_dim,
            vdim=latent_dim,
            batch_first=True,
        )
        if self.use_qk_norm:
            self.q_norm = RMSNorm(feature_dim, eps=1e-6)
            self.k_norm = RMSNorm(latent_dim, eps=1e-6)

        self.norm2 = LayerNorm32(feature_dim, elementwise_affine=False)
        self.mlp = SwiGLU(feature_dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(latent_dim, 6 * feature_dim)
        )

        # Start each residual block with both gates closed.
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, h: torch.Tensor, latent_emb: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: [B, N, feature_dim] - Input features
            latent_emb: [B, num_tokens, latent_dim] - Global context
            cond_emb: [B, latent_dim] - Conditioning vector
        """
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(cond_emb).chunk(6, dim=-1)
        )
        h_res = h
        h_attn = self.norm1(h)
        h_attn = h_attn * (1 + scale_attn.unsqueeze(1)) + shift_attn.unsqueeze(1)

        q_in = h_attn
        k_in = latent_emb
        if self.use_qk_norm:
            q_in = self.q_norm(q_in)
            k_in = self.k_norm(k_in)

        attn_out, _ = self.attn(query=q_in, key=k_in, value=latent_emb)
        h = h_res + gate_attn.unsqueeze(1) * attn_out
        h_res = h
        h_mlp = self.norm2(h)
        h_mlp = h_mlp * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        mlp_out = self.mlp(h_mlp)
        h = h_res + gate_mlp.unsqueeze(1) * mlp_out

        return h
