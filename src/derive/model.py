"""Modern Decoder-Only Transformer written from scratch in pure PyTorch.

Architecture:
- Pre-norm RMSNorm (fp32 variance for bf16 stability)
- Rotary Positional Embeddings (RoPE) with explicit position_ids support
- Grouped-Query Attention (GQA) with PyTorch SDPA + batched KV-cache
- SwiGLU feed-forward blocks (bias-free)
- Tied token embedding & LM head weights
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 35
    n_layers: int = 4
    d_model: int = 128
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 384
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    pad_id: int = 0

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        return self.d_model // self.n_heads

    @classmethod
    def from_preset(cls, preset: str, vocab_size: int = 35, pad_id: int = 0) -> "ModelConfig":
        presets = {
            "nano": dict(n_layers=4, d_model=128, n_heads=4, n_kv_heads=2, d_ff=384, max_seq_len=256),
            "small": dict(n_layers=6, d_model=256, n_heads=8, n_kv_heads=2, d_ff=768, max_seq_len=384),
            "base": dict(n_layers=8, d_model=512, n_heads=8, n_kv_heads=2, d_ff=1536, max_seq_len=512),
        }
        if preset not in presets:
            raise ValueError(f"Unknown preset {preset!r}. Choose from {list(presets)}.")
        return cls(vocab_size=vocab_size, pad_id=pad_id, **presets[preset])


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(x.dtype) * self.weight


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos and sin tables for Rotary Positional Embeddings: shape (max_seq_len, head_dim // 2)."""
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)  # (T, D/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary embeddings to Q or K tensor of shape (B, H, T, D).

    position_ids has shape (B, T) with non-negative integer positions.
    """
    # Gather (B, T, D/2) -> unsqueeze head dim -> (B, 1, T, D/2)
    pos = position_ids.clamp(min=0, max=cos.size(0) - 1)
    c = cos[pos].unsqueeze(1).to(x.dtype)
    s = sin[pos].unsqueeze(1).to(x.dtype)

    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads (B, H_kv, T, D) -> (B, H_kv * n_rep, T, D)."""
    if n_rep == 1:
        return x
    b, h_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)


KVCache = tuple[torch.Tensor, torch.Tensor]


class GroupedQueryAttention(nn.Module):
    """Multi-head / Grouped-Query Self-Attention with RoPE and explicit KV-cache."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.n_heads % cfg.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        past_kv: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin, position_ids)
        k = apply_rope(k, cos, sin, position_ids)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present_kv = (k, v) if use_cache else None

        k_exp = repeat_kv(k, self.n_rep)
        v_exp = repeat_kv(v, self.n_rep)

        use_causal = attn_mask is None and past_kv is None and t > 1
        out = F.scaled_dot_product_attention(
            q,
            k_exp,
            v_exp,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=use_causal,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.wo(out), present_kv


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        past_kv: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        h, present_kv = self.attn(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            position_ids=position_ids,
            attn_mask=attn_mask,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x, present_kv


class DeriveTransformer(nn.Module):
    """From-scratch modern decoder-only Transformer with KV-cached rollout generation."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layers) (GPT-2 / Llama convention)
        residual_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        past_key_values: list[KVCache] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[KVCache] | None]:
        b, t = input_ids.shape
        device = input_ids.device

        if position_ids is None:
            past_len = past_key_values[0][0].size(2) if past_key_values is not None else 0
            position_ids = (
                torch.arange(past_len, past_len + t, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(b, t)
            )

        x = self.tok_emb(input_ids)
        next_kvs: list[KVCache] | None = [] if use_cache else None

        for idx, block in enumerate(self.blocks):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            x, present_kv = block(
                x,
                cos=self.rope_cos,
                sin=self.rope_sin,
                position_ids=position_ids,
                attn_mask=attn_mask,
                past_kv=layer_past,
                use_cache=use_cache,
            )
            if use_cache and next_kvs is not None and present_kv is not None:
                next_kvs.append(present_kv)

        logits = self.lm_head(self.final_norm(x))
        return logits, next_kvs

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[list[int]],
        max_new_tokens: int = 80,
        eos_id: int = 2,
        temperature: float = 0.8,
        top_p: float = 0.95,
        greedy: bool = False,
    ) -> tuple[list[list[int]], torch.Tensor]:
        """Batched left-padded KV-cached generation.

        Returns:
          - completions: list of generated token ID lists (excluding prompt, stopping at eos_id)
          - full_sequences: padded tensor (B, prompt_max_len + gen_len)
        """
        was_training = self.training
        self.eval()
        device = self.tok_emb.weight.device
        pad_id = self.cfg.pad_id
        b = len(prompt_ids)
        max_p = max(len(p) for p in prompt_ids)
        max_new = min(max_new_tokens, self.cfg.max_seq_len - max_p)
        if max_new <= 0:
            if was_training:
                self.train()
            return [[] for _ in range(b)], torch.full((b, max_p), pad_id, device=device, dtype=torch.long)

        # Left-pad prompts so all sequences end at index max_p - 1
        padded = torch.full((b, max_p), pad_id, device=device, dtype=torch.long)
        valid_mask = torch.zeros((b, max_p), device=device, dtype=torch.bool)
        pos_ids = torch.zeros((b, max_p), device=device, dtype=torch.long)
        for i, seq in enumerate(prompt_ids):
            offset = max_p - len(seq)
            padded[i, offset:] = torch.tensor(seq, device=device, dtype=torch.long)
            valid_mask[i, offset:] = True
            pos_ids[i, offset:] = torch.arange(len(seq), device=device, dtype=torch.long)

        # Causal + key-padding boolean mask for prefill: (B, 1, max_p, max_p)
        causal = torch.tril(torch.ones((max_p, max_p), device=device, dtype=torch.bool))
        prefill_mask = causal.unsqueeze(0).unsqueeze(0) & valid_mask[:, None, None, :]
        # Guard against all-False rows on left-padding positions (avoids NaN in softmax)
        diag_eye = torch.eye(max_p, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        prefill_mask = prefill_mask | (~valid_mask[:, None, :, None] & diag_eye)

        logits, kvs = self.forward(
            padded,
            position_ids=pos_ids,
            attn_mask=prefill_mask,
            use_cache=True,
        )
        next_logits = logits[:, -1, :]
        cur_pos = torch.tensor([len(p) for p in prompt_ids], device=device, dtype=torch.long).unsqueeze(1)

        finished = torch.zeros(b, device=device, dtype=torch.bool)
        generated_cols: list[torch.Tensor] = []

        for _ in range(max_new):
            logits_fp32 = next_logits.float()
            if greedy or temperature <= 0.0:
                next_tok = torch.argmax(logits_fp32, dim=-1)
            else:
                scaled = logits_fp32 / temperature
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cumprobs = torch.cumsum(probs, dim=-1)
                    cutoff = cumprobs - probs > top_p
                    sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))
                    probs = F.softmax(sorted_logits, dim=-1)
                    sampled_pos = torch.multinomial(probs, num_samples=1)
                    next_tok = sorted_idx.gather(-1, sampled_pos).squeeze(-1)
                else:
                    probs = F.softmax(scaled, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

            next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
            generated_cols.append(next_tok)
            finished = finished | (next_tok == eos_id)
            if bool(finished.all()):
                break

            # Append validity for newly generated token and decode 1 step with KV-cache
            valid_mask = torch.cat([valid_mask, torch.ones((b, 1), device=device, dtype=torch.bool)], dim=1)
            step_mask = valid_mask[:, None, None, :]  # (B, 1, 1, T_total)
            logits, kvs = self.forward(
                next_tok.unsqueeze(1),
                position_ids=cur_pos,
                attn_mask=step_mask,
                past_key_values=kvs,
                use_cache=True,
            )
            next_logits = logits[:, -1, :]
            cur_pos = cur_pos + 1

        gen_tensor = torch.stack(generated_cols, dim=1) if generated_cols else torch.empty((b, 0), device=device, dtype=torch.long)
        completions: list[list[int]] = []
        for i in range(b):
            row = gen_tensor[i].tolist()
            trimmed: list[int] = []
            for tid in row:
                if tid == pad_id:
                    break
                trimmed.append(tid)
                if tid == eos_id:
                    break
            completions.append(trimmed)

        full_seqs = torch.cat([padded, gen_tensor], dim=1)
        if was_training:
            self.train()
        return completions, full_seqs


def save_checkpoint(
    path: str | Path,
    model: DeriveTransformer,
    metadata: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(model.cfg),
            "model_state": model.state_dict(),
            "metadata": metadata or {},
        },
        out,
    )
    return out


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[DeriveTransformer, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = DeriveTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt.get("metadata", {})
