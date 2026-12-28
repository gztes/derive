# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.2",
#   "numpy>=1.26",
#   "matplotlib>=3.8",
#   "rich>=13.7",
#   "huggingface_hub",
# ]
# ///
"""Run the flagship 19M-parameter (`base` preset) 4-way RLVR experiment on a Hugging Face Jobs L4 GPU.

Usage:
    hf jobs uv run training/hf_job.py --flavor l4x1 --timeout 1h --secrets HF_TOKEN \
        -- --preset base --num-count 4 --max-target 250 --repo gztes/derive-base-19m
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="base", choices=["nano", "small", "base"])
    p.add_argument("--num-count", type=int, default=4)
    p.add_argument("--max-num", type=int, default=25)
    p.add_argument("--max-target", type=int, default=250)
    p.add_argument("--base-steps", type=int, default=3000)
    p.add_argument("--sft-steps", type=int, default=1200)
    p.add_argument("--grpo-steps", type=int, default=250)
    p.add_argument("--repo", default="", help="Optional HF Hub repo to upload checkpoints + results")
    args = p.parse_args()

    # Install local derive package if running inside repo checkout
    repo_root = Path(__file__).resolve().parents[1]
    if (repo_root / "pyproject.toml").exists():
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps", "-e", str(repo_root)])

    from derive.cli import run_full_experiment

    run_full_experiment(
        preset=args.preset,
        data_dir="data_gpu",
        ckpt_dir="checkpoints_gpu",
        results_dir="results_gpu",
        num_count=args.num_count,
        max_num=args.max_num,
        max_target=args.max_target,
        base_steps=args.base_steps,
        sft_steps=args.sft_steps,
        grpo_steps=args.grpo_steps,
    )

    if args.repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.repo, exist_ok=True, repo_type="model")
        api.upload_folder(folder_path="checkpoints_gpu", repo_id=args.repo, path_in_repo="checkpoints")
        api.upload_folder(folder_path="results_gpu", repo_id=args.repo, path_in_repo="results")
        print(f"Uploaded checkpoints and results to https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
