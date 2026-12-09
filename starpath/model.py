# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/facebookresearch/DiT
# which is released under NonCommercial-4.0 license
# Part of this implementation is adapted from https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
# which is released under MIT license
# Part of this implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license
# The rotary embedding is adapted from https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/layers/rotary.py#L20
# which is released under BSD-3 license
"""DDiT transformer shared by the AR and NAR (masked diffusion) models, and the Mamba AR baseline.

The two models differ only in `is_causal`: the AR model uses causal attention
and is always called with time t = 0.
"""

import math
from typing import Tuple

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import Tensor, nn


class Rotary(nn.Module):
    def __init__(self, dim: int, base: int = 10_000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x: Tensor, seq_dim: int = 1) -> Tuple[Tensor, Tensor]:
        seq_len = x.shape[seq_dim]
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            t = torch.arange(x.shape[seq_dim], device=x.device).type_as(self.inv_freq)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq.clone())
            emb = torch.cat((freqs, freqs), dim=-1).to(x.device)

            # dims are: batch, seq_len, qkv, head, dim
            self.cos_cached = emb.cos()[None, :, None, None, :].repeat(1, 1, 3, 1, 1)
            self.sin_cached = emb.sin()[None, :, None, None, :].repeat(1, 1, 3, 1, 1)

            # This makes the transformation on v an identity.
            self.cos_cached[:, :, 2, :, :].fill_(1.0)
            self.sin_cached[:, :, 2, :, :].fill_(0.0)

        return self.cos_cached, self.sin_cached


def rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    cos = cos[0, :, 0, 0, : cos.shape[-1] // 2]
    sin = sin[0, :, 0, 0, : sin.shape[-1] // 2]

    ro_dim = cos.shape[-1] * 2
    assert ro_dim <= x.shape[-1]
    cos = repeat(cos, "... d -> ... 1 (2 d)")
    sin = repeat(sin, "... d -> ... 1 (2 d)")

    return x[..., :ro_dim] * cos + rotate_half(x[..., :ro_dim]) * sin


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale) + shift


def bias_dropout_add_scale(x: Tensor, scale: Tensor, residual: Tensor, prob: float, training: bool) -> Tensor:
    return residual + scale * F.dropout(x, p=prob, training=training)


class LayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = F.layer_norm(x.float(), [self.dim])
        return x * self.weight[None, None, :]


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(time: Tensor, dim: int, max_period: int = 10000) -> Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=time.device)
        args = time[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, time: Tensor) -> Tensor:
        return self.mlp(self.timestep_embedding(time=time, dim=self.frequency_embedding_size))


class DDiTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, cond_dim: int, mlp_ratio: int = 4,
                 dropout: float = 0.1, is_causal: bool = False):
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"

        self.n_heads = n_heads
        self.dim = dim
        self.dropout = dropout
        self.is_causal = is_causal
        self.head_dim = dim // n_heads

        self.norm1 = LayerNorm(dim=dim)
        self.qw = nn.Linear(dim, dim, bias=False)
        self.kw = nn.Linear(dim, dim, bias=False)
        self.vw = nn.Linear(dim, dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = LayerNorm(dim=dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_ratio * dim, dim, bias=True),
        )

        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim, bias=True)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(self, x: Tensor, rotary_cos_sin: Tuple[Tensor, Tensor], c: Tensor) -> Tensor:
        batch_size, seq_len = x.shape[0], x.shape[1]

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c)[:, None].chunk(6, dim=2)
        )

        x_skip = x
        x = modulate(x=self.norm1(x), shift=shift_msa, scale=scale_msa)

        q, k, v = (
            w(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
            for w in (self.qw, self.kw, self.vw)
        )

        with torch.amp.autocast("cuda", enabled=False):
            cos, sin = rotary_cos_sin
            original_dtype = q.dtype
            q = apply_rotary_emb(x=q.float(), cos=cos.float(), sin=sin.float()).to(original_dtype)
            k = apply_rotary_emb(x=k.float(), cos=cos.float(), sin=sin.float()).to(original_dtype)

        q, k, v = (item.transpose(1, 2) for item in (q, k, v))
        x = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        x = rearrange(x, "b h s d -> b s (h d)", b=batch_size)

        x = bias_dropout_add_scale(self.attn_out(x), gate_msa, x_skip, self.dropout, self.training)
        x = bias_dropout_add_scale(
            self.mlp(modulate(x=self.norm2(x), shift=shift_mlp, scale=scale_mlp)),
            gate_mlp, x, self.dropout, self.training,
        )
        return x


class DDitFinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int, cond_dim: int):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.linear.weight.data.zero_()
        self.linear.bias.data.zero_()

        self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
        return self.linear(modulate(x=self.norm_final(x), shift=shift, scale=scale))


class Transformer(nn.Module):
    """Input vocabulary: vertex ids 0..vocab_size-1 plus the [MASK] token (id = vocab_size)."""

    def __init__(self, vocab_size: int, hidden_size: int, cond_dim: int, n_blocks: int,
                 n_heads: int, dropout: float, is_causal: bool):
        super().__init__()
        self.vocab_size = vocab_size
        num_tokens = vocab_size + 1  # + [MASK]

        self.vocab_embed = nn.Embedding(num_tokens, hidden_size)
        self.time_embedding = TimestepEmbedder(hidden_size=cond_dim)
        self.rotary_emb = Rotary(dim=hidden_size // n_heads)
        self.blocks = nn.ModuleList([
            DDiTBlock(dim=hidden_size, n_heads=n_heads, cond_dim=cond_dim, dropout=dropout, is_causal=is_causal)
            for _ in range(n_blocks)
        ])
        self.output_layer = DDitFinalLayer(hidden_size=hidden_size, out_channels=num_tokens, cond_dim=cond_dim)

    def forward(self, x_t: Tensor, time: Tensor, return_hidden: bool = False):
        """Returns logits [B, L, vocab_size + 1]; with return_hidden, also each block's output."""
        x = self.vocab_embed(x_t)
        c = F.silu(self.time_embedding(time=time))
        rotary_cos_sin = self.rotary_emb(x=x)

        hidden = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for block in self.blocks:
                x = block(x=x, rotary_cos_sin=rotary_cos_sin, c=c)
                if return_hidden:
                    hidden.append(x.detach().cpu())
            x = self.output_layer(x=x, c=c)

        return (x, hidden) if return_hidden else x


class MambaAR(nn.Module):
    """AR baseline with a Mamba backbone (HuggingFace transformers), same interface as Transformer.

    The default size (hidden 384, 22 layers) matches the 12-block transformer
    (21.3M vs. 21.5M parameters). `time` is ignored.
    """

    def __init__(self, vocab_size: int, hidden_size: int, n_layers: int, state_size: int,
                 expand: int, conv_kernel: int):
        super().__init__()
        from transformers import MambaConfig, MambaForCausalLM
        from transformers.utils.import_utils import is_causal_conv1d_available, is_mamba_ssm_available

        self.vocab_size = vocab_size
        self.backbone = MambaForCausalLM(MambaConfig(
            vocab_size=vocab_size + 1,  # + [MASK], as in the transformer
            hidden_size=hidden_size,
            num_hidden_layers=n_layers,
            state_size=state_size,
            expand=expand,
            conv_kernel=conv_kernel,
            use_cache=False,
            tie_word_embeddings=False,  # the transformer does not tie them either
        ))
        # Without the fused mamba_ssm / causal_conv1d kernels the sequential
        # scan does not fit a batch of 1024 in memory; checkpointing bounds it.
        if not (is_mamba_ssm_available() and is_causal_conv1d_available()):
            self.backbone.gradient_checkpointing_enable()

    def forward(self, x_t: Tensor, time: Tensor = None, return_hidden: bool = False):
        out = self.backbone(input_ids=x_t, output_hidden_states=return_hidden)
        if return_hidden:
            # hidden_states[0] is the embedding layer; keep the block outputs
            return out.logits, [h.detach().cpu() for h in out.hidden_states[1:]]
        return out.logits


def build_model(cfg, vocab_size: int) -> nn.Module:
    if cfg.model.arch == "mamba":
        assert cfg.training.model_type == "ar", "The Mamba backbone is only used as an AR model."
        m = cfg.model.mamba
        return MambaAR(vocab_size=vocab_size, hidden_size=cfg.model.hidden_size, n_layers=m.n_layers,
                       state_size=m.state_size, expand=m.expand, conv_kernel=m.conv_kernel)
    return Transformer(
        vocab_size=vocab_size,
        hidden_size=cfg.model.hidden_size,
        cond_dim=cfg.model.cond_dim,
        n_blocks=cfg.model.n_blocks,
        n_heads=cfg.model.n_heads,
        dropout=cfg.model.dropout,
        is_causal=(cfg.training.model_type == "ar"),
    )
