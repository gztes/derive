"""Publication-grade charts for GRPO RLVR emergence curves and 4-way pass@k benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        return rows
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _moving_avg(vals: list[float], window: int = 5) -> list[float]:
    if len(vals) <= 1:
        return vals
    out: list[float] = []
    for i in range(len(vals)):
        lo = max(0, i - window + 1)
        out.append(sum(vals[lo : i + 1]) / (i - lo + 1))
    return out


def plot_emergence_curves(
    grpo_runs: dict[str, str | Path],
    output_path: str | Path,
) -> Path:
    """Plot 2-panel GRPO RLVR emergence: (left) exact solve rate & val pass@1, (right) mean think tokens & KL."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=160)
    palette = ["#2563eb", "#10b981", "#f59e0b", "#7c3aed"]

    for idx, (label, metrics_path) in enumerate(grpo_runs.items()):
        rows = _load_jsonl(metrics_path)
        if not rows:
            continue
        color = palette[idx % len(palette)]
        train_rows = [r for r in rows if r["step"] > 0]
        steps = [r["step"] for r in train_rows]
        exact = [r["exact_solve_rate"] * 100 for r in train_rows]
        smooth_exact = _moving_avg(exact, window=5)
        think_toks = _moving_avg([r["mean_think_tokens"] for r in train_rows], window=5)

        ax1.plot(steps, exact, color=color, alpha=0.22, linewidth=1.2)
        ax1.plot(steps, smooth_exact, color=color, linewidth=2.2, label=f"{label} (rollout solve %)")

        val_pts = [(r["step"], r["val_pass1"] * 100) for r in rows if r.get("val_pass1") is not None]
        if val_pts:
            ax1.plot(
                [p[0] for p in val_pts],
                [p[1] for p in val_pts],
                marker="o",
                linestyle="--",
                markersize=5,
                color=color,
                label=f"{label} (val pass@1)",
            )

        ax2.plot(steps, think_toks, color=color, linewidth=2.2, label=f"{label} (think tokens)")

    ax1.set_title("GRPO RLVR Accuracy Emergence", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("GRPO Step")
    ax1.set_ylabel("Exact Solve Rate (%)")
    ax1.set_ylim(0, 75)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8, loc="upper left")

    ax2.set_title("Reasoning Trace Length Over RL Steps", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("GRPO Step")
    ax2.set_ylabel("Mean <think> Tokens")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_four_way_eval(
    eval_summary_json: str | Path,
    output_path: str | Path,
) -> Path:
    """Plot Base vs SFT vs Pure GRPO vs SFT+GRPO across pass@1 (greedy), pass@4, and pass@8."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    data = json.loads(Path(eval_summary_json).read_text(encoding="utf-8"))
    summaries = data.get("summaries", [])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    labels = [s["name"] for s in summaries]
    p1 = [s["pass_at_1_greedy"] * 100 for s in summaries]
    p4 = [s["pass_at_4"] * 100 for s in summaries]
    p8 = [s["pass_at_8"] * 100 for s in summaries]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=160)
    b1 = ax.bar(x - width, p1, width, label="pass@1 (greedy)", color="#10b981")
    b2 = ax.bar(x, p4, width, label="pass@4 (sampled)", color="#3b82f6")
    b3 = ax.bar(x + width, p8, width, label="pass@8 (sampled)", color="#8b5cf6")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#1e293b",
            )

    n_test = summaries[0]["num_puzzles"] if summaries else 0
    params_m = (summaries[0]["params"] / 1e6) if summaries else 0.0
    ax.set_title(
        f"derive Held-Out Countdown Benchmark ({n_test} test puzzles · {params_m:.2f}M params)",
        fontsize=11,
        fontweight="bold",
        pad=28,
    )
    ax.set_ylabel("Exact Solve Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=False,
        fontsize=8.5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=3,
    )
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
