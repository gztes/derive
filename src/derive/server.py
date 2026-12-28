"""FastAPI Reasoning Arena: compare Base, SFT, Pure GRPO, and SFT+GRPO side-by-side on CPU."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from derive.analyze import audit_trace, model_architecture_report
from derive.env import CountdownPuzzle, load_split, solve_countdown, verify_completion
from derive.model import DeriveTransformer, load_checkpoint
from derive.tokenizer import MathTokenizer
from derive.tts import best_of_n_solve, score_completion_token_probs


UI_HTML_PATH = Path(__file__).parent / "ui.html"


class SolveRequest(BaseModel):
    numbers: list[int] = Field(min_length=2, max_length=6)
    target: int = Field(ge=1, le=2000)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    best_of_n: int = Field(default=1, ge=1, le=16)
    max_new_tokens: int = Field(default=64, ge=16, le=200)


def create_app(
    checkpoint_dir: str | Path = "checkpoints",
    test_path: str | Path = "data/test.jsonl",
) -> FastAPI:
    app = FastAPI(title="derive — Reasoning Arena", version="0.1.0")
    tok = MathTokenizer()
    ckpt_root = Path(checkpoint_dir)

    ordered_names = [
        ("base", "Base (Pretrain)"),
        ("sft", "SFT (Oracle)"),
        ("grpo_pure", "Pure GRPO (RLVR)"),
        ("sft_grpo", "SFT + GRPO"),
    ]

    loaded_models: dict[str, tuple[str, DeriveTransformer, dict[str, Any]]] = {}
    for slug, label in ordered_names:
        p = ckpt_root / f"{slug}.pt"
        if p.exists():
            model, meta = load_checkpoint(p, device="cpu")
            model.eval()
            loaded_models[slug] = (label, model, meta)

    test_rows = load_split(test_path) if Path(test_path).exists() else []

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/api/models")
    def list_models() -> list[dict[str, Any]]:
        return [
            {
                "slug": slug,
                "label": label,
                "params": model.num_parameters(),
                "architecture": model_architecture_report(model.cfg),
                "metadata": meta,
            }
            for slug, (label, model, meta) in loaded_models.items()
        ]

    @app.get("/api/random-puzzle")
    def random_puzzle() -> dict[str, Any]:
        if test_rows:
            row = random.choice(test_rows)
            return {"numbers": row["numbers"], "target": row["target"], "source": "held-out test split"}
        return {"numbers": [12, 5, 3], "target": 57, "source": "example"}

    @app.post("/api/solve")
    def solve(req: SolveRequest) -> dict[str, Any]:
        if not loaded_models:
            raise HTTPException(
                status_code=503,
                detail="No trained checkpoints found in checkpoints/. Run `derive run-all` first.",
            )

        puzzle = CountdownPuzzle(tuple(req.numbers), req.target)
        prompt_ids = tok.encode(puzzle.format_prompt(), add_bos=True, add_eos=False)
        oracle = solve_countdown(puzzle)

        outputs: list[dict[str, Any]] = []
        for slug, (label, model, _meta) in loaded_models.items():
            if req.best_of_n > 1:
                temp = req.temperature if req.temperature > 0.0 else 0.8
                bon = best_of_n_solve(
                    model,
                    tok,
                    puzzle,
                    n=req.best_of_n,
                    temperature=temp,
                    max_new_tokens=req.max_new_tokens,
                )
                text = bon.best_completion
                vres = bon.best_verification
                comp_ids = tok.encode(text) if text else []
                elapsed_ms = bon.latency_ms
                n_toks = bon.total_tokens
                solved_of_n = bon.solved_count
            else:
                t0 = time.perf_counter()
                comps, _ = model.generate(
                    [prompt_ids],
                    max_new_tokens=req.max_new_tokens,
                    eos_id=tok.eos_id,
                    temperature=req.temperature,
                    greedy=(req.temperature <= 0.0),
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                comp_ids = comps[0]
                text = tok.decode(comp_ids, skip_special=True)
                vres = verify_completion(puzzle, text)
                n_toks = len(comp_ids)
                solved_of_n = 1 if vres.exact_match else 0

            audit = audit_trace(puzzle, text, vres=vres)
            token_probs = score_completion_token_probs(model, tok, prompt_ids, comp_ids)
            tok_s = n_toks / max(elapsed_ms / 1000.0, 1e-6)

            outputs.append(
                {
                    "slug": slug,
                    "label": label,
                    "params": model.num_parameters(),
                    "think": vres.think_text,
                    "answer": vres.answer_text,
                    "raw": text,
                    "valid_format": vres.valid_format,
                    "valid_numbers": vres.valid_numbers,
                    "exact_match": vres.exact_match,
                    "evaluated_value": vres.evaluated_value,
                    "reward": vres.reward,
                    "error": vres.error,
                    "category": audit.category,
                    "step_math_ok": audit.all_think_steps_correct,
                    "cot_faithful": audit.cot_faithful_to_answer,
                    "best_of_n": req.best_of_n,
                    "solved_of_n": solved_of_n,
                    "token_probs": token_probs,
                    "tokens": n_toks,
                    "latency_ms": round(elapsed_ms, 1),
                    "tokens_per_sec": round(tok_s, 1),
                }
            )

        return {
            "puzzle": puzzle.to_dict(),
            "prompt": puzzle.format_prompt(),
            "oracle": oracle.expression if oracle else None,
            "outputs": outputs,
        }

    return app
