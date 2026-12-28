# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.2",
#   "numpy>=1.26",
#   "matplotlib>=3.8",
#   "rich>=13.7",
#   "fastapi>=0.115",
#   "uvicorn>=0.30",
#   "huggingface_hub>=0.27",
#   "derive @ git+https://github.com/gztes/derive.git",
# ]
# ///
"""Run the flagship 19.5M-parameter (`base` preset) 4-way RLVR + Muon-vs-AdamW experiment on an HF Jobs L4 GPU.

Usage:
    hf jobs uv run training/hf_job.py --flavor l4x1 --timeout 45m --secrets HF_TOKEN \
        -- --preset base --num-count 4 --max-num 25 --max-target 250 --repo gztes/derive-base-19m
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from huggingface_hub import HfApi

from derive.env import generate_splits
from derive.eval import evaluate_four_way
from derive.plots import plot_emergence_curves, plot_four_way_eval
from derive.train_grpo import GRPOConfig, train_grpo
from derive.train_sft import SFTConfig, train_supervised


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="base", choices=["nano", "small", "base"])
    p.add_argument("--num-count", type=int, default=4)
    p.add_argument("--max-num", type=int, default=25)
    p.add_argument("--max-target", type=int, default=250)
    p.add_argument("--base-steps", type=int, default=2500)
    p.add_argument("--sft-steps", type=int, default=1000)
    p.add_argument("--grpo-steps", type=int, default=150)
    p.add_argument("--repo", default="gztes/derive-base-19m")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    print(f"Device: cuda={torch.cuda.is_available()} name={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    d_dir = Path("data_gpu")
    c_dir = Path("checkpoints_gpu")
    r_dir = Path("results_gpu")
    r_dir.mkdir(parents=True, exist_ok=True)

    print("1/6 Generating zero-leakage 4-number Countdown splits...", flush=True)
    counts = generate_splits(
        output_dir=d_dir,
        n_base=8000,
        n_sft=3000,
        n_rl=3000,
        n_val=200,
        n_test=250,
        num_count=args.num_count,
        max_num=args.max_num,
        max_target=args.max_target,
        seed=args.seed,
    )
    print(f"Splits: {counts}", flush=True)

    print(f"2/6 Pretraining {args.preset} Base with Muon + AdamW ({args.base_steps} steps)...", flush=True)
    train_supervised(
        stage_name="base",
        train_path=d_dir / "base.jsonl",
        val_path=d_dir / "val.jsonl",
        output_ckpt=c_dir / "base.pt",
        metrics_path=r_dir / "base_metrics.jsonl",
        preset=args.preset,
        cfg=SFTConfig(
            steps=args.base_steps,
            batch_size=64,
            optimizer="muon",
            lr=1e-3,
            muon_lr=8e-3,
            min_lr=1e-4,
            warmup_steps=100,
            completion_only_loss=False,
            log_every=100,
            seed=args.seed,
        ),
    )

    print(f"3/6 Controlled AdamW baseline pretraining ({args.base_steps} steps)...", flush=True)
    train_supervised(
        stage_name="base_adamw",
        train_path=d_dir / "base.jsonl",
        val_path=d_dir / "val.jsonl",
        output_ckpt=c_dir / "base_adamw.pt",
        metrics_path=r_dir / "base_adamw_metrics.jsonl",
        preset=args.preset,
        cfg=SFTConfig(
            steps=args.base_steps,
            batch_size=64,
            optimizer="adamw",
            lr=1e-3,
            min_lr=1e-4,
            warmup_steps=100,
            completion_only_loss=False,
            log_every=100,
            seed=args.seed,
        ),
    )

    # Plot AdamW vs Muon comparison
    muon = _load_jsonl(r_dir / "base_metrics.jsonl")
    adamw = _load_jsonl(r_dir / "base_adamw_metrics.jsonl")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    ax1.plot([r["step"] for r in adamw], [r["train_loss"] for r in adamw], label="AdamW (lr=1e-3)", color="#3b82f6", linewidth=2.2)
    ax1.plot([r["step"] for r in muon], [r["train_loss"] for r in muon], label="Muon + AdamW (muon_lr=8e-3)", color="#10b981", linewidth=2.2)
    ax1.set_title(f"Base Pretraining Loss ({args.preset} GPU)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Step"); ax1.set_ylabel("Cross-Entropy Loss"); ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False); ax1.legend(frameon=False, fontsize=8.5)
    ax2.plot([r["step"] for r in adamw], [r["val_loss"] for r in adamw], label=f"AdamW (final {adamw[-1]['val_loss']:.3f})", color="#3b82f6", linewidth=2.2)
    ax2.plot([r["step"] for r in muon], [r["val_loss"] for r in muon], label=f"Muon + AdamW (final {muon[-1]['val_loss']:.3f})", color="#10b981", linewidth=2.2)
    ax2.set_title("Held-Out Validation Loss (Oracle Traces)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Step"); ax2.set_ylabel("Completion-Only Val Loss"); ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False); ax2.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(r_dir / "muon_vs_adamw.png")
    plt.close(fig)
    print(f"AdamW final val={adamw[-1]['val_loss']:.4f} | Muon final val={muon[-1]['val_loss']:.4f}", flush=True)

    print(f"4/6 Oracle SFT ({args.sft_steps} steps from Muon Base)...", flush=True)
    train_supervised(
        stage_name="sft",
        train_path=d_dir / "sft.jsonl",
        val_path=d_dir / "val.jsonl",
        output_ckpt=c_dir / "sft.pt",
        metrics_path=r_dir / "sft_metrics.jsonl",
        init_ckpt=c_dir / "base.pt",
        cfg=SFTConfig(
            steps=args.sft_steps,
            batch_size=64,
            optimizer="muon",
            lr=3e-4,
            muon_lr=3e-3,
            min_lr=3e-5,
            warmup_steps=50,
            completion_only_loss=True,
            log_every=100,
            seed=args.seed + 1,
        ),
    )

    print(f"5/6 Running Pure GRPO and SFT+GRPO ({args.grpo_steps} steps each, 16x8=128 rollouts/step)...", flush=True)
    train_grpo(
        stage_name="grpo_pure",
        init_ckpt=c_dir / "base.pt",
        rl_path=d_dir / "rl.jsonl",
        val_path=d_dir / "val.jsonl",
        output_ckpt=c_dir / "grpo_pure.pt",
        metrics_path=r_dir / "grpo_pure_metrics.jsonl",
        cfg=GRPOConfig(
            steps=args.grpo_steps,
            prompts_per_step=16,
            group_size=8,
            ppo_epochs=2,
            lr=1e-4,
            kl_beta=0.02,
            max_new_tokens=96,
            eval_every=25,
            eval_samples=100,
            seed=args.seed + 2,
        ),
    )
    train_grpo(
        stage_name="sft_grpo",
        init_ckpt=c_dir / "sft.pt",
        rl_path=d_dir / "rl.jsonl",
        val_path=d_dir / "val.jsonl",
        output_ckpt=c_dir / "sft_grpo.pt",
        metrics_path=r_dir / "sft_grpo_metrics.jsonl",
        cfg=GRPOConfig(
            steps=args.grpo_steps,
            prompts_per_step=16,
            group_size=8,
            ppo_epochs=2,
            lr=5e-5,
            kl_beta=0.02,
            max_new_tokens=96,
            eval_every=25,
            eval_samples=100,
            seed=args.seed + 3,
        ),
    )

    print("6/6 Evaluating all 4 checkpoints on 250 held-out 4-number puzzles & plotting...", flush=True)
    summaries = evaluate_four_way(
        checkpoints={
            "Base (Pretrain)": c_dir / "base.pt",
            "SFT (Oracle)": c_dir / "sft.pt",
            "Pure GRPO (RLVR)": c_dir / "grpo_pure.pt",
            "SFT + GRPO": c_dir / "sft_grpo.pt",
        },
        test_path=d_dir / "test.jsonl",
        output_json=r_dir / "eval_summary.json",
        n_samples=8,
        max_new_tokens=96,
    )
    plot_emergence_curves(
        {
            "Pure GRPO (Base -> RLVR)": r_dir / "grpo_pure_metrics.jsonl",
            "SFT + GRPO": r_dir / "sft_grpo_metrics.jsonl",
        },
        r_dir / "emergence_curve.png",
    )
    plot_four_way_eval(r_dir / "eval_summary.json", r_dir / "four_way_eval.png")

    for s in summaries:
        print(
            f"{s.name:18s} | {s.params/1e6:.2f}M | pass@1={s.pass_at_1_greedy*100:5.1f}% | "
            f"pass@4={s.pass_at_4*100:5.1f}% | pass@8={s.pass_at_8*100:5.1f}% | "
            f"CoT math={s.step_arithmetic_accuracy*100:5.1f}% | faithful={s.cot_faithfulness_rate*100:5.1f}% | "
            f"think={s.mean_think_tokens:.1f}",
            flush=True,
        )

    if args.repo and os.getenv("HF_TOKEN"):
        api = HfApi(token=os.getenv("HF_TOKEN"))
        api.create_repo(args.repo, exist_ok=True, repo_type="model", private=True)
        api.upload_folder(folder_path=str(r_dir), repo_id=args.repo, path_in_repo="results_gpu")
        api.upload_folder(folder_path=str(c_dir), repo_id=args.repo, path_in_repo="checkpoints_gpu")
        print(f"Uploaded results_gpu + checkpoints_gpu to private repo https://huggingface.co/{args.repo}", flush=True)


if __name__ == "__main__":
    main()
