"""CLI entry point for derive: data generation, Base/SFT/GRPO training, eval, and Arena UI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from derive.env import generate_splits
from derive.eval import evaluate_four_way
from derive.plots import plot_emergence_curves, plot_four_way_eval
from derive.train_grpo import GRPOConfig, train_grpo
from derive.train_sft import SFTConfig, train_supervised


console = Console()


def run_full_experiment(
    preset: str = "nano",
    optimizer: str = "adamw",
    data_dir: str | Path = "data",
    ckpt_dir: str | Path = "checkpoints",
    results_dir: str | Path = "results",
    num_count: int = 3,
    max_num: int = 15,
    max_target: int = 99,
    base_steps: int = 600,
    sft_steps: int = 300,
    grpo_steps: int = 80,
    grpo_group_size: int = 8,
    grpo_prompts_per_step: int = 12,
    seed: int = 42,
) -> None:
    """Execute the full 4-way controlled experiment: Base, SFT, Pure GRPO, SFT + GRPO."""
    d_dir = Path(data_dir)
    c_dir = Path(ckpt_dir)
    r_dir = Path(results_dir)
    r_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold cyan]1/5 Generating zero-leakage Countdown splits ({num_count} numbers, max target {max_target})...[/bold cyan]")
    counts = generate_splits(
        output_dir=d_dir,
        num_count=num_count,
        max_num=max_num,
        max_target=max_target,
        seed=seed,
    )
    console.print(f"Splits generated: {counts}")

    console.print(f"[bold cyan]2/5 Pretraining Base Transformer ({preset}, {optimizer}, {base_steps} steps)...[/bold cyan]")
    train_supervised(
        stage_name="base",
        train_path=d_dir / "base.jsonl",
        val_path=d_dir / "val.jsonl",
        output_ckpt=c_dir / "base.pt",
        metrics_path=r_dir / "base_metrics.jsonl",
        preset=preset,
        cfg=SFTConfig(steps=base_steps, optimizer=optimizer, completion_only_loss=False, seed=seed),
    )

    console.print(f"[bold cyan]3/5 Running Oracle SFT ({sft_steps} steps from Base)...[/bold cyan]")
    train_supervised(
        stage_name="sft",
        train_path=d_dir / "sft.jsonl",
        val_path=d_dir / "val.jsonl",
        output_ckpt=c_dir / "sft.pt",
        metrics_path=r_dir / "sft_metrics.jsonl",
        init_ckpt=c_dir / "base.pt",
        cfg=SFTConfig(
            steps=sft_steps,
            optimizer=optimizer,
            lr=5e-4,
            muon_lr=5e-3,
            min_lr=5e-5,
            warmup_steps=20,
            completion_only_loss=True,
            seed=seed + 1,
        ),
    )

    console.print(f"[bold cyan]4/5 Running Pure GRPO (Base -> GRPO) and SFT + GRPO ({grpo_steps} steps each)...[/bold cyan]")
    grpo_cfg = GRPOConfig(
        steps=grpo_steps,
        prompts_per_step=grpo_prompts_per_step,
        group_size=grpo_group_size,
        seed=seed + 2,
    )
    train_grpo(
        stage_name="grpo_pure",
        init_ckpt=c_dir / "base.pt",
        rl_path=d_dir / "rl.jsonl",
        val_path=d_dir / "val.jsonl",
        output_ckpt=c_dir / "grpo_pure.pt",
        metrics_path=r_dir / "grpo_pure_metrics.jsonl",
        cfg=grpo_cfg,
    )
    train_grpo(
        stage_name="sft_grpo",
        init_ckpt=c_dir / "sft.pt",
        rl_path=d_dir / "rl.jsonl",
        val_path=d_dir / "val.jsonl",
        output_ckpt=c_dir / "sft_grpo.pt",
        metrics_path=r_dir / "sft_grpo_metrics.jsonl",
        cfg=GRPOConfig(
            steps=grpo_steps,
            prompts_per_step=grpo_prompts_per_step,
            group_size=grpo_group_size,
            lr=1e-4,
            seed=seed + 3,
        ),
    )

    console.print("[bold cyan]5/5 Evaluating all 4 checkpoints on held-out test set & plotting charts...[/bold cyan]")
    summaries = evaluate_four_way(
        checkpoints={
            "Base (Pretrain)": c_dir / "base.pt",
            "SFT (Oracle)": c_dir / "sft.pt",
            "Pure GRPO (RLVR)": c_dir / "grpo_pure.pt",
            "SFT + GRPO": c_dir / "sft_grpo.pt",
        },
        test_path=d_dir / "test.jsonl",
        output_json=r_dir / "eval_summary.json",
    )

    plot_emergence_curves(
        {
            "Pure GRPO (Base -> RLVR)": r_dir / "grpo_pure_metrics.jsonl",
            "SFT + GRPO": r_dir / "sft_grpo_metrics.jsonl",
        },
        r_dir / "emergence_curve.png",
    )
    plot_four_way_eval(r_dir / "eval_summary.json", r_dir / "four_way_eval.png")

    table = Table(title="derive 4-Way Held-Out Countdown Benchmark")
    table.add_column("Model")
    table.add_column("Params", justify="right")
    table.add_column("pass@1 (greedy)", justify="right")
    table.add_column("pass@4", justify="right")
    table.add_column("pass@8", justify="right")
    table.add_column("Format %", justify="right")
    table.add_column("CoT Math %", justify="right")
    table.add_column("Faithful %", justify="right")
    table.add_column("Think Toks", justify="right")
    table.add_column("tok/s", justify="right")

    for s in summaries:
        table.add_row(
            s.name,
            f"{s.params / 1e6:.2f}M",
            f"{s.pass_at_1_greedy * 100:.1f}%",
            f"{s.pass_at_4 * 100:.1f}%",
            f"{s.pass_at_8 * 100:.1f}%",
            f"{s.format_rate * 100:.1f}%",
            f"{s.step_arithmetic_accuracy * 100:.1f}%",
            f"{s.cot_faithfulness_rate * 100:.1f}%",
            f"{s.mean_think_tokens:.1f}",
            f"{s.tokens_per_sec:.0f}",
        )
    console.print(table)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="derive",
        description="From-scratch modern reasoning Transformer + pure GRPO/RLVR in PyTorch.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_data = sub.add_parser("generate-data", help="Generate zero-leakage Countdown splits.")
    p_data.add_argument("--output", default="data")
    p_data.add_argument("--num-count", type=int, default=3)
    p_data.add_argument("--max-num", type=int, default=15)
    p_data.add_argument("--max-target", type=int, default=99)
    p_data.add_argument("--seed", type=int, default=42)

    p_all = sub.add_parser("run-all", help="Run full 4-way experiment (Base, SFT, Pure GRPO, SFT+GRPO).")
    p_all.add_argument("--preset", default="nano", choices=["nano", "small", "base"])
    p_all.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"])
    p_all.add_argument("--base-steps", type=int, default=600)
    p_all.add_argument("--sft-steps", type=int, default=300)
    p_all.add_argument("--grpo-steps", type=int, default=80)
    p_all.add_argument("--num-count", type=int, default=3)
    p_all.add_argument("--max-num", type=int, default=15)
    p_all.add_argument("--max-target", type=int, default=99)

    p_srv = sub.add_parser("serve", help="Launch the FastAPI Reasoning Arena UI.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8001)
    p_srv.add_argument("--checkpoints", default="checkpoints")
    p_srv.add_argument("--test-path", default="data/test.jsonl")

    args = parser.parse_args(argv)
    if args.command == "generate-data":
        counts = generate_splits(
            output_dir=args.output,
            num_count=args.num_count,
            max_num=args.max_num,
            max_target=args.max_target,
            seed=args.seed,
        )
        console.print(f"[green]Generated zero-leakage splits: {counts}[/green]")
        return 0
    if args.command == "run-all":
        run_full_experiment(
            preset=args.preset,
            optimizer=args.optimizer,
            base_steps=args.base_steps,
            sft_steps=args.sft_steps,
            grpo_steps=args.grpo_steps,
            num_count=args.num_count,
            max_num=args.max_num,
            max_target=args.max_target,
        )
        return 0
    if args.command == "serve":
        import uvicorn
        from derive.server import create_app

        app = create_app(checkpoint_dir=args.checkpoints, test_path=args.test_path)
        console.print(f"[green]Serving derive Reasoning Arena at http://{args.host}:{args.port}[/green]")
        uvicorn.run(app, host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
