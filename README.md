# derive

A modern reasoning Transformer, **Muon** optimizer, and pure **GRPO / RLVR** (Group Relative Policy Optimization with Verifiable Rewards) pipeline written 100% from scratch in pure PyTorch — zero Hugging Face model code, zero TRL black boxes.

`derive` trains a decoder-only Transformer (pre-norm RMSNorm, RoPE, SwiGLU, Grouped-Query Attention, left-padded batched KV-cache) on **Countdown** arithmetic reasoning puzzles (`N:3,12,2 T:17 → <think>2+12=14; 14+3=17</think><answer>((2+12)+3)</answer>`), compares 4 controlled regimes on strictly held-out zero-leakage test puzzles, and audits **Chain-of-Thought (CoT) faithfulness**, **RLVR sharpening**, and **AdamW vs. Muon** optimization.

![derive Reasoning Arena UI](docs/arena_ui.png)
*Live FastAPI Reasoning Arena comparing all 4 local PyTorch checkpoints side-by-side on CPU (~50–100 ms per puzzle) with per-token softmax confidence heatmaps, Best-of-N verifier test-time compute, and automated CoT math/faithfulness auditing.*

---

## Architecture

```mermaid
flowchart LR
    A[Countdown Prompt<br/>N:3,12,2 T:17] --> B[Exact Single-Digit Tokenizer<br/>35 tokens]
    B --> C[DeriveTransformer<br/>RMSNorm · RoPE · GQA · SwiGLU · KV-Cache]
    C -->|Batched G=8 rollouts| D[Safe AST Verifier<br/>Format + Multiplicity + Exact Match]
    D -->|Group Advantages A_i| E[Pure PyTorch GRPO<br/>Clipped Surrogate + Schulman KL]
    E -->|Update policy| C
```

Full mathematical derivations (RoPE, GQA KV-cache compression, 5-step quintic Newton-Schulz Muon, GRPO clipped objective + unbiased Schulman KL, and anti-reward-hacking AST verification) live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Component | File | Details |
|---|---|---|
| Tokenizer | `src/derive/tokenizer.py` | 35-token deterministic vocabulary: atomic `<think>` / `<answer>` tags + single-digit tokenization (avoids BPE multi-digit splitting bugs). |
| Transformer | `src/derive/model.py` | Pure PyTorch pre-norm RMSNorm, RoPE, Grouped-Query Attention (GQA) with PyTorch SDPA, bias-free SwiGLU, tied embeddings, and **left-padded batched KV-cache** numerically verified against full causal forward to `< 1e-5`. Presets: `nano` (0.79M), `small` (4.8M), `base` (19.5M). |
| Optimizer | `src/derive/optim.py` | Pure PyTorch **Muon** (5-step quintic Newton-Schulz orthogonalization on 2D hidden Transformer matrices + AdamW on embeddings/1D norms) alongside standard AdamW. |
| Verifiable Env | `src/derive/env.py` | Countdown generator with canonical zero-leakage splits `(sorted(numbers), target)`, recursive oracle solver, noisy exploratory Base traces, and safe AST verifier (`Counter` multiplicity check prevents reward hacking). |
| Base & SFT | `src/derive/train_sft.py` | Cosine LR with warmup, completion-only loss masking, `AdamW` or `Muon`. |
| Pure GRPO | `src/derive/train_grpo.py` | Batched KV-cached rollout sampling (`96` rollouts in `0.45s` on CPU), zero-variance-safe group advantages, completion-only token masking, PPO clipped surrogate + unbiased Schulman KL penalty against frozen reference policy. |
| Diagnostics & TTS | `src/derive/eval.py`, `src/derive/analyze.py`, `src/derive/tts.py` | Unbiased Chen et al. `pass@1/4/8`, step-level `<think>` arithmetic check, **CoT faithfulness**, failure taxonomy, Best-of-N verifier search, and per-token softmax/entropy scoring. |
| Reasoning Arena | `src/derive/server.py`, `src/derive/ui.html` | FastAPI side-by-side checkpoint arena with token-level confidence heatmaps and live Best-of-N scaling. |
| L4 GPU Scaling | `training/hf_job.py` | Self-contained PEP 723 script to run the 19.5M `base` preset on a single Hugging Face Jobs L4 GPU. |

---

## Experimental Results (`nano` · 0.79M params · 200 strictly held-out test puzzles)

Every split (`base`: 3,000, `sft`: 1,200, `rl`: 1,500, `val`: 150, `test`: 200) is strictly disjoint by canonical `(sorted(numbers), target)` key — zero test leakage. Trained end-to-end locally on an 8-thread CPU (`Base` 1,000 steps with Muon, `SFT` 400 steps, `Pure GRPO` 120 steps × 96 rollouts = 11,520 verifiable rollouts, `SFT + GRPO` 120 steps).

### 1. 4-Way Reasoning Benchmark (Held-Out Test Set, `n = 200`)

| Model | Params | pass@1 (greedy) | pass@4 | pass@8 | Format % | CoT Math % | CoT Faithful % | Think Toks | CPU tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (Pretrain, Muon) | 0.79M | 7.0% | 25.4% | 39.5% | 100.0% | 94.4% | 91.5% | 10.4 | 2,787 |
| **Pure GRPO (Base → RLVR)** | 0.79M | **18.0% (+2.6×)** | 24.1% | 26.5% | 100.0% | 61.9% | 61.9% | 6.4 | 3,685 |
| SFT (Oracle) | 0.79M | **30.0%** | 41.8% | 47.5% | 100.0% | 92.7% | 86.5% | 12.0 | 2,683 |
| **SFT + GRPO** | 0.79M | 29.0% | **42.4%** | **48.0%** | 100.0% | 90.4% | 84.0% | 11.2 | 3,042 |

![4-Way Held-Out Countdown Benchmark](results/four_way_eval.png)

![GRPO RLVR Accuracy Emergence and Think-Length Curves](results/emergence_curve.png)

### 2. Controlled Optimizer Ablation: AdamW vs. Muon (1,000 Base Steps, Identical Seed & Compute)

| Optimizer | Steps | Wall-Clock (CPU) | Final Train Loss | Held-Out Val Loss |
|---|---:|---:|---:|---:|
| AdamW (`lr=1.5e-3`) | 1,000 | 156.3 s | 0.4606 | 0.2677 |
| **Muon + AdamW (`muon_lr=1e-2`)** | 1,000 | 157.1 s | **0.3881** | **0.2302 (-14.0%)** |

![AdamW vs Muon Base Pretraining Loss Curves](results/muon_vs_adamw.png)

---

## Three Honest Empirical Findings

Running real end-to-end RLVR at 0.79M scale organically reproduced three phenomena widely studied in frontier reasoning research:

1. **RLVR sharpens `pass@1` (+2.6×) while compressing `pass@8` (-13.0 pts).** Starting purely from Base with zero oracle SFT traces, GRPO lifted held-out greedy `pass@1` from **7.0% → 18.0%** (and validation `pass@1` from `15.0% → 25.0%`). However, `pass@8` *dropped* from `39.5%` to `26.5%`: outcome-only RL sharpened probability mass onto high-certainty 1-step patterns rather than expanding exploration beyond Base's support.
2. **Outcome-only RLVR induces CoT shortcutting / unfaithfulness.** Because GRPO rewarded only the final `<answer>`, Pure GRPO compressed `<think>` traces from `10.4 → 6.4` tokens and let intermediate arithmetic slip (`CoT Math: 94.4% → 61.9%`, `CoT Faithfulness: 91.5% → 61.9%`, with `cot_arithmetic_error` jumping from `14` to `61` out of 200) even as `<answer>` accuracy more than doubled. Warm-starting with SFT (`SFT + GRPO`) prevented collapse, preserving `90.4%` step math accuracy while achieving the highest `pass@4` (`42.4%`) and `pass@8` (`48.0%`).
3. **Newton-Schulz Muon beats AdamW cleanly even at sub-1M scale.** At identical wall-clock time (`157s`), orthogonalizing 2D hidden weight updates cut held-out validation loss by **14.0%** (`0.2677 → 0.2302`).

---

## Quick start

Requires Python 3.11+ and PyTorch 2.2+.

```bash
git clone https://github.com/gztes/derive && cd derive
python -m pip install -e ".[dev]"

# 1. Run all 18 offline unit tests (KV-cache <1e-5 equivalence, anti-cheat AST, GRPO math, Muon, Arena API)
pytest -v

# 2. Reproduce the complete 4-way experiment locally on CPU (~0.79M nano preset, ~6-8 mins)
derive run-all --preset nano --optimizer muon --base-steps 1000 --sft-steps 400 --grpo-steps 120

# 3. Launch the interactive Reasoning Arena UI (all 4 checkpoints side-by-side on CPU)
derive serve
# Open http://127.0.0.1:8001

# 4. Scale to the 19.5M parameter `base` preset on 4-number Countdown (single HF Jobs L4 GPU, ~$0.40/hr)
hf jobs uv run training/hf_job.py --flavor l4x1 --timeout 1h --secrets HF_TOKEN \
    -- --preset base --num-count 4 --max-target 250 --repo gztes/derive-base-19m
```

## Honest Limitations & Next Steps

- **Model capacity on CPU (`0.79M`):** The bundled results run on CPU in minutes for full reproducibility, which limits capacity to 3-number Countdown (`max_target=99`). Scaling to the `19.5M` `base` preset on an L4 GPU (`training/hf_job.py`) is the natural next experiment for 4-number Countdown (`max_target=250`) and deeper multi-step backtracking.
- **Process rewards vs. outcome rewards:** Adding a lightweight step-level arithmetic reward (using `analyze.py`'s existing `<think>` step verifier) to test whether process-supervised GRPO eliminates Pure GRPO's CoT unfaithfulness (`61.9% → 90%+`) is an immediate next ablation.

## Tests

```bash
pytest -v   # 18 offline tests (~4.8s): tokenizer, RoPE/GQA/KV-cache exactness, AST anti-cheat, GRPO, Muon, CoT audit, Arena API
```

MIT licensed.
