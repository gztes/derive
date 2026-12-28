"""Reasoning trace diagnostics: failure-mode taxonomy & Chain-of-Thought (CoT) faithfulness.

Audits *how* models reason and fail on Countdown puzzles:
1. Step-level arithmetic verification inside <think>: checks every 'a op b = c' step.
2. CoT faithfulness: does the final step inside <think> match the evaluated <answer>?
3. Failure taxonomy: broken_format | invalid_numbers | cot_arithmetic_error | wrong_target | exact_solve.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

from derive.env import CountdownPuzzle, VerificationResult, _safe_eval_ast, verify_completion


_STEP_RE = re.compile(r"^\s*(?P<lhs>[0-9+\-*/() ]+?)\s*=\s*(?P<rhs>-?\d+)\s*$")


@dataclass
class TraceAudit:
    category: str
    num_think_steps: int
    valid_think_steps: int
    all_think_steps_correct: bool
    cot_faithful_to_answer: bool | None
    has_backtracking: bool


def _eval_plain_expr(expr: str) -> Fraction | None:
    try:
        tree = ast.parse(expr.strip(), mode="eval")
        return _safe_eval_ast(tree, [])
    except Exception:
        return None


def audit_trace(puzzle: CountdownPuzzle, completion_text: str, vres: VerificationResult | None = None) -> TraceAudit:
    """Analyze a single model completion for CoT step correctness, faithfulness, and failure mode."""
    vres = vres or verify_completion(puzzle, completion_text)

    raw_steps = [s.strip() for s in vres.think_text.split(";") if s.strip()]
    parsed_steps = 0
    correct_steps = 0
    last_rhs_val: int | None = None
    has_backtracking = "!=" in vres.think_text

    for seg in raw_steps:
        # Handle backtracking marker like '17*3=51!=57' by taking the left equation
        eq_part = seg.split("!=", 1)[0].strip()
        m = _STEP_RE.match(eq_part)
        if not m:
            continue
        parsed_steps += 1
        lhs_val = _eval_plain_expr(m.group("lhs"))
        rhs_int = int(m.group("rhs"))
        last_rhs_val = rhs_int
        if lhs_val is not None and lhs_val.denominator == 1 and lhs_val.numerator == rhs_int:
            correct_steps += 1

    all_steps_ok = parsed_steps > 0 and correct_steps == parsed_steps

    faithful: bool | None = None
    if last_rhs_val is not None and vres.evaluated_value is not None:
        faithful = abs(float(last_rhs_val) - vres.evaluated_value) < 1e-6

    if vres.exact_match:
        category = "exact_solve"
    elif not vres.valid_format:
        category = "broken_format"
    elif not vres.valid_numbers:
        category = "invalid_numbers"
    elif parsed_steps > 0 and not all_steps_ok:
        category = "cot_arithmetic_error"
    else:
        category = "wrong_target_valid_math"

    return TraceAudit(
        category=category,
        num_think_steps=parsed_steps,
        valid_think_steps=correct_steps,
        all_think_steps_correct=all_steps_ok,
        cot_faithful_to_answer=faithful,
        has_backtracking=has_backtracking,
    )


def summarize_audits(audits: list[TraceAudit]) -> dict[str, Any]:
    """Aggregate failure taxonomy, step arithmetic accuracy, and CoT faithfulness across a test set."""
    n = max(1, len(audits))
    counts = Counter(a.category for a in audits)
    total_steps = sum(a.num_think_steps for a in audits)
    valid_steps = sum(a.valid_think_steps for a in audits)
    faithful_known = [a.cot_faithful_to_answer for a in audits if a.cot_faithful_to_answer is not None]

    return {
        "num_examples": len(audits),
        "taxonomy_counts": dict(counts),
        "taxonomy_rates": {k: round(v / n, 4) for k, v in counts.items()},
        "step_arithmetic_accuracy": round(valid_steps / max(1, total_steps), 4),
        "cot_faithfulness_rate": (
            round(sum(1 for x in faithful_known if x) / len(faithful_known), 4)
            if faithful_known
            else 0.0
        ),
        "backtracking_rate": round(sum(1 for a in audits if a.has_backtracking) / n, 4),
    }


def model_architecture_report(cfg) -> dict[str, Any]:
    """Compute exact parameter count, GQA KV-cache compression ratio, and per-token attention stats."""
    head_dim = cfg.head_dim
    # KV cache bytes per token per layer in bf16 (2 tensors K & V, 2 bytes each)
    gqa_kv_bytes_per_tok = cfg.n_layers * 2 * cfg.n_kv_heads * head_dim * 2
    mha_kv_bytes_per_tok = cfg.n_layers * 2 * cfg.n_heads * head_dim * 2
    kv_savings_pct = round((1.0 - (gqa_kv_bytes_per_tok / max(1, mha_kv_bytes_per_tok))) * 100.0, 1)

    return {
        "n_layers": cfg.n_layers,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_kv_heads": cfg.n_kv_heads,
        "head_dim": head_dim,
        "d_ff": cfg.d_ff,
        "max_seq_len": cfg.max_seq_len,
        "vocab_size": cfg.vocab_size,
        "gqa_ratio": f"{cfg.n_heads}:{cfg.n_kv_heads}",
        "kv_cache_bytes_per_token_bf16": gqa_kv_bytes_per_tok,
        "mha_kv_cache_bytes_per_token_bf16": mha_kv_bytes_per_tok,
        "gqa_kv_memory_savings_pct": kv_savings_pct,
    }
