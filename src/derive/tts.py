"""Test-time compute scaling: Best-of-N verifier search & token-level confidence inspection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from derive.analyze import audit_trace
from derive.env import CountdownPuzzle, VerificationResult, verify_completion
from derive.model import DeriveTransformer
from derive.tokenizer import MathTokenizer


@dataclass
class BestOfNResult:
    best_completion: str
    best_verification: VerificationResult
    attempts_run: int
    solved_count: int
    latency_ms: float
    total_tokens: int


@torch.no_grad()
def best_of_n_solve(
    model: DeriveTransformer,
    tok: MathTokenizer,
    puzzle: CountdownPuzzle,
    n: int = 8,
    temperature: float = 0.8,
    max_new_tokens: int = 64,
) -> BestOfNResult:
    """Sample N rollouts in a single KV-cached batch and select the highest-reward verified trace."""
    t0 = time.perf_counter()
    prompt_ids = tok.encode(puzzle.format_prompt(), add_bos=True, add_eos=False)
    greedy = (n == 1 and temperature <= 0.0)
    comps, _ = model.generate(
        [prompt_ids] * n,
        max_new_tokens=max_new_tokens,
        eos_id=tok.eos_id,
        temperature=temperature if not greedy else 0.0,
        top_p=0.95,
        greedy=greedy,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    best_text = ""
    best_res: VerificationResult | None = None
    solved_count = 0
    total_toks = 0

    for comp_ids in comps:
        total_toks += len(comp_ids)
        text = tok.decode(comp_ids, skip_special=True)
        vres = verify_completion(puzzle, text)
        if vres.exact_match:
            solved_count += 1
        if best_res is None or vres.reward > best_res.reward:
            best_res = vres
            best_text = text

    assert best_res is not None
    return BestOfNResult(
        best_completion=best_text,
        best_verification=best_res,
        attempts_run=n,
        solved_count=solved_count,
        latency_ms=round(elapsed_ms, 1),
        total_tokens=total_toks,
    )


@torch.no_grad()
def score_completion_token_probs(
    model: DeriveTransformer,
    tok: MathTokenizer,
    prompt_ids: list[int],
    completion_ids: list[int],
) -> list[dict[str, Any]]:
    """Compute exact per-token softmax probability and entropy for visual Arena highlighting."""
    if not completion_ids:
        return []
    device = model.tok_emb.weight.device
    full = prompt_ids + completion_ids
    seq = torch.tensor([full], device=device, dtype=torch.long)
    logits, _ = model(seq[:, :-1])
    probs = F.softmax(logits[0].float(), dim=-1)

    start_idx = len(prompt_ids) - 1
    out: list[dict[str, Any]] = []
    for offset, tid in enumerate(completion_ids):
        if tid in (tok.eos_id, tok.pad_id):
            continue
        pos = start_idx + offset
        if pos < 0 or pos >= probs.size(0):
            continue
        p_row = probs[pos]
        p_val = float(p_row[tid].item())
        entropy = float(-(p_row * torch.log(p_row.clamp(min=1e-9))).sum().item())
        out.append(
            {
                "token": tok.decode([tid], skip_special=False),
                "prob": round(p_val, 3),
                "entropy": round(entropy, 3),
            }
        )
    return out
