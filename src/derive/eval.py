"""4-way held-out evaluator: pass@1, pass@4, pass@8, format rate, think tokens, and tok/s."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from derive.analyze import TraceAudit, audit_trace, summarize_audits
from derive.env import CountdownPuzzle, load_split, verify_completion
from derive.model import DeriveTransformer, load_checkpoint
from derive.tokenizer import MathTokenizer


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. (2021) pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


@dataclass
class CheckpointEvalResult:
    name: str
    checkpoint: str
    params: int
    num_puzzles: int
    pass_at_1_greedy: float
    pass_at_1_sampled: float
    pass_at_4: float
    pass_at_8: float
    format_rate: float
    valid_numbers_rate: float
    step_arithmetic_accuracy: float
    cot_faithfulness_rate: float
    mean_think_tokens: float
    tokens_per_sec: float
    failure_taxonomy: dict[str, int]


@torch.no_grad()
def evaluate_checkpoint(
    name: str,
    ckpt_path: str | Path,
    test_path: str | Path,
    n_samples: int = 8,
    temperature: float = 0.8,
    max_new_tokens: int = 64,
    batch_size: int = 32,
    device: str | None = None,
) -> tuple[CheckpointEvalResult, list[dict[str, Any]]]:
    """Evaluate a checkpoint on held-out test puzzles with greedy pass@1 and sampled pass@k."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tok = MathTokenizer()
    model, _ = load_checkpoint(ckpt_path, device=dev)
    model.eval()

    rows = load_split(test_path)
    puzzles = [CountdownPuzzle(tuple(r["numbers"]), r["target"]) for r in rows]
    prompts = [tok.encode(p.format_prompt(), add_bos=True, add_eos=False) for p in puzzles]

    # 1. Greedy pass@1 + latency / tok/s measurement
    greedy_exact = 0
    greedy_fmt = 0
    greedy_nums = 0
    think_lens: list[int] = []
    audits: list[TraceAudit] = []
    total_gen_tokens = 0
    examples: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for start in range(0, len(prompts), batch_size):
        batch_p = prompts[start : start + batch_size]
        batch_puz = puzzles[start : start + batch_size]
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            comps, _ = model.generate(
                batch_p,
                max_new_tokens=max_new_tokens,
                eos_id=tok.eos_id,
                greedy=True,
            )
        for puz, comp_ids in zip(batch_puz, comps):
            total_gen_tokens += len(comp_ids)
            text = tok.decode(comp_ids, skip_special=True)
            vres = verify_completion(puz, text)
            audit = audit_trace(puz, text, vres=vres)
            audits.append(audit)
            if vres.exact_match:
                greedy_exact += 1
            if vres.valid_format:
                greedy_fmt += 1
            if vres.valid_numbers:
                greedy_nums += 1
            think_lens.append(len(tok.encode(vres.think_text)) if vres.think_text else len(comp_ids))
            if len(examples) < 12:
                examples.append(
                    {
                        "numbers": list(puz.numbers),
                        "target": puz.target,
                        "think": vres.think_text,
                        "answer": vres.answer_text,
                        "exact_match": vres.exact_match,
                        "category": audit.category,
                        "cot_faithful": audit.cot_faithful_to_answer,
                        "error": vres.error,
                    }
                )
    elapsed_greedy = max(time.perf_counter() - t0, 1e-6)

    # 2. Sampled pass@k (k=1, 4, 8)
    pass1_scores: list[float] = []
    pass4_scores: list[float] = []
    pass8_scores: list[float] = []

    if n_samples > 0:
        prompts_per_chunk = max(1, batch_size // n_samples)
        for start in range(0, len(prompts), prompts_per_chunk):
            chunk_p = prompts[start : start + prompts_per_chunk]
            chunk_puz = puzzles[start : start + prompts_per_chunk]
            rep_p: list[list[int]] = []
            for p_ids in chunk_p:
                rep_p.extend([p_ids] * n_samples)

            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                comps, _ = model.generate(
                    rep_p,
                    max_new_tokens=max_new_tokens,
                    eos_id=tok.eos_id,
                    temperature=temperature,
                    top_p=0.95,
                    greedy=False,
                )
            for idx, puz in enumerate(chunk_puz):
                group = comps[idx * n_samples : (idx + 1) * n_samples]
                correct = sum(
                    1
                    for c_ids in group
                    if verify_completion(puz, tok.decode(c_ids, skip_special=True)).exact_match
                )
                pass1_scores.append(estimate_pass_at_k(n_samples, correct, 1))
                pass4_scores.append(estimate_pass_at_k(n_samples, correct, min(4, n_samples)))
                pass8_scores.append(estimate_pass_at_k(n_samples, correct, min(8, n_samples)))

    n = max(1, len(puzzles))
    audit_summary = summarize_audits(audits)
    summary = CheckpointEvalResult(
        name=name,
        checkpoint=str(ckpt_path),
        params=model.num_parameters(),
        num_puzzles=len(puzzles),
        pass_at_1_greedy=round(greedy_exact / n, 4),
        pass_at_1_sampled=round(sum(pass1_scores) / max(1, len(pass1_scores)), 4),
        pass_at_4=round(sum(pass4_scores) / max(1, len(pass4_scores)), 4),
        pass_at_8=round(sum(pass8_scores) / max(1, len(pass8_scores)), 4),
        format_rate=round(greedy_fmt / n, 4),
        valid_numbers_rate=round(greedy_nums / n, 4),
        step_arithmetic_accuracy=audit_summary["step_arithmetic_accuracy"],
        cot_faithfulness_rate=audit_summary["cot_faithfulness_rate"],
        mean_think_tokens=round(sum(think_lens) / n, 2),
        tokens_per_sec=round(total_gen_tokens / elapsed_greedy, 1),
        failure_taxonomy=audit_summary["taxonomy_counts"],
    )
    return summary, examples


def evaluate_four_way(
    checkpoints: dict[str, str | Path],
    test_path: str | Path,
    output_json: str | Path,
    n_samples: int = 8,
    max_new_tokens: int = 64,
    device: str | None = None,
) -> list[CheckpointEvalResult]:
    """Run held-out test evaluation across Base, SFT, Pure GRPO, and SFT+GRPO checkpoints."""
    summaries: list[CheckpointEvalResult] = []
    all_examples: dict[str, list[dict[str, Any]]] = {}

    for name, ckpt in checkpoints.items():
        if not Path(ckpt).exists():
            continue
        res, ex = evaluate_checkpoint(
            name=name,
            ckpt_path=ckpt,
            test_path=test_path,
            n_samples=n_samples,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        summaries.append(res)
        all_examples[name] = ex

    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "summaries": [asdict(s) for s in summaries],
                "sample_outputs": all_examples,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summaries
