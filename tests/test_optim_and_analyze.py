"""Unit tests for Newton-Schulz Muon optimizer, CoT faithfulness analyzer, and Best-of-N TTS."""

import torch

from derive.analyze import audit_trace, model_architecture_report, summarize_audits
from derive.env import CountdownPuzzle
from derive.model import DeriveTransformer, ModelConfig
from derive.optim import MuonAdamW, build_optimizer, zeropower_via_newtonschulz5
from derive.tokenizer import MathTokenizer
from derive.tts import best_of_n_solve, score_completion_token_probs


def test_newton_schulz_compresses_singular_values():
    torch.manual_seed(0)
    # Ill-conditioned random matrix
    g = torch.randn(16, 32)
    g[0] *= 8.0
    s_before = torch.linalg.svdvals(g)
    cond_before = (s_before.max() / s_before.min()).item()

    orth = zeropower_via_newtonschulz5(g, steps=5)
    assert orth.shape == g.shape
    s_after = torch.linalg.svdvals(orth)
    cond_after = (s_after.max() / s_after.min()).item()

    # Keller Jordan's 5-step quintic Newton-Schulz compresses singular values near ~0.85-1.15
    assert s_after.min().item() > 0.55
    assert s_after.max().item() < 1.35
    assert cond_after < cond_before / 4.0


def test_muon_adamw_optimizer_groups_and_step():
    cfg = ModelConfig(vocab_size=35, n_layers=2, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32)
    model = DeriveTransformer(cfg)
    opt = build_optimizer(model, name="muon", lr=1e-3, muon_lr=1e-2)
    assert isinstance(opt, MuonAdamW)
    # Must have a Muon group (2D hidden matrices) and non-Muon groups (embeddings + norms)
    assert any(g.get("use_muon") for g in opt.param_groups)
    assert any(not g.get("use_muon") for g in opt.param_groups)

    x = torch.tensor([[1, 5, 6, 7]], dtype=torch.long)
    logits, _ = model(x)
    logits.pow(2).mean().backward()
    opt.step()
    opt.zero_grad()


def test_cot_faithfulness_and_failure_taxonomy():
    puz = CountdownPuzzle(numbers=(12, 5, 3), target=57)

    # 1. Exact solve with faithful CoT
    a1 = audit_trace(puz, "12*5=60; 60-3=57</think><answer>(12*5)-3</answer>")
    assert a1.category == "exact_solve"
    assert a1.all_think_steps_correct is True
    assert a1.cot_faithful_to_answer is True

    # 2. Arithmetic slip inside <think> leading to wrong answer
    a2 = audit_trace(puz, "12*5=65; 65-3=62</think><answer>(12+5)*3</answer>")
    assert a2.category == "cot_arithmetic_error"
    assert a2.all_think_steps_correct is False
    assert a2.cot_faithful_to_answer is False

    # 3. Valid math inside <think> and faithful answer, just wrong target
    a3 = audit_trace(puz, "12+5=17; 17*3=51</think><answer>(12+5)*3</answer>")
    assert a3.category == "wrong_target_valid_math"
    assert a3.all_think_steps_correct is True
    assert a3.cot_faithful_to_answer is True

    summary = summarize_audits([a1, a2, a3])
    assert summary["num_examples"] == 3
    assert summary["taxonomy_counts"]["exact_solve"] == 1
    assert summary["cot_faithfulness_rate"] > 0.6


def test_architecture_report_and_tts_helpers():
    cfg = ModelConfig.from_preset("small")
    rep = model_architecture_report(cfg)
    assert rep["gqa_ratio"] == "8:2"
    assert rep["gqa_kv_memory_savings_pct"] == 75.0

    tiny = DeriveTransformer(
        ModelConfig(vocab_size=35, n_layers=2, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=64)
    ).eval()
    tok = MathTokenizer()
    puz = CountdownPuzzle(numbers=(12, 5, 3), target=57)
    bon = best_of_n_solve(tiny, tok, puz, n=4, temperature=0.8, max_new_tokens=16)
    assert bon.attempts_run == 4
    assert bon.total_tokens > 0

    p_ids = tok.encode(puz.format_prompt(), add_bos=True)
    c_ids = tok.encode("12*5=60</think><answer>12*5</answer>", add_eos=True)
    scored = score_completion_token_probs(tiny, tok, p_ids, c_ids)
    assert len(scored) == len(c_ids) - 1  # excludes <eos>
    assert all(0.0 <= row["prob"] <= 1.0 for row in scored)
