"""Run controlled AdamW vs. Muon Base pretraining ablation and capture Arena UI screenshot."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import uvicorn
from playwright.sync_api import sync_playwright

from derive.plots import plot_emergence_curves
from derive.server import create_app
from derive.train_sft import SFTConfig, train_supervised


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    # 1. Re-plot emergence curve with clean upper-left legend
    plot_emergence_curves(
        {
            "Pure GRPO (Base -> RLVR)": "results/grpo_pure_metrics.jsonl",
            "SFT + GRPO": "results/sft_grpo_metrics.jsonl",
        },
        "results/emergence_curve.png",
    )

    # 2. Controlled AdamW vs Muon Base pretraining (same seed=42, 1000 steps, same data/base.jsonl)
    train_supervised(
        stage_name="base_adamw",
        train_path="data/base.jsonl",
        val_path="data/val.jsonl",
        output_ckpt="checkpoints/base_adamw.pt",
        metrics_path="results/base_adamw_metrics.jsonl",
        preset="nano",
        cfg=SFTConfig(steps=1000, optimizer="adamw", completion_only_loss=False, seed=42),
    )

    muon = load_jsonl("results/base_metrics.jsonl")
    adamw = load_jsonl("results/base_adamw_metrics.jsonl")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    ax1.plot([r["step"] for r in adamw], [r["train_loss"] for r in adamw], label="AdamW (lr=1.5e-3)", color="#3b82f6", linewidth=2.2)
    ax1.plot([r["step"] for r in muon], [r["train_loss"] for r in muon], label="Muon + AdamW (muon_lr=1e-2)", color="#10b981", linewidth=2.2)
    ax1.set_title("Base Pretraining Loss (0.79M nano)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.5)

    ax2.plot([r["step"] for r in adamw], [r["val_loss"] for r in adamw], label=f"AdamW (final {adamw[-1]['val_loss']:.3f})", color="#3b82f6", linewidth=2.2)
    ax2.plot([r["step"] for r in muon], [r["val_loss"] for r in muon], label=f"Muon + AdamW (final {muon[-1]['val_loss']:.3f})", color="#10b981", linewidth=2.2)
    ax2.set_title("Held-Out Validation Loss (Oracle Traces)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Completion-Only Val Loss")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig("results/muon_vs_adamw.png")
    plt.close(fig)
    print("AdamW final:", adamw[-1])
    print("Muon final:", muon[-1])

    # 3. Pick a clean held-out test puzzle where Base misses and SFT/GRPO solve it for Arena UI screenshot
    eval_data = json.loads(Path("results/eval_summary.json").read_text(encoding="utf-8"))
    base_samples = eval_data["sample_outputs"].get("Base (Pretrain)", [])
    grpo_samples = eval_data["sample_outputs"].get("Pure GRPO (RLVR)", [])
    sft_samples = eval_data["sample_outputs"].get("SFT (Oracle)", [])
    sft_grpo_samples = eval_data["sample_outputs"].get("SFT + GRPO", [])

    chosen_nums, chosen_target = [11, 2, 1], 13
    for i in range(min(len(base_samples), len(grpo_samples), len(sft_samples), len(sft_grpo_samples))):
        if (not base_samples[i]["exact_match"]) and sft_grpo_samples[i]["exact_match"] and (grpo_samples[i]["exact_match"] or sft_samples[i]["exact_match"]):
            chosen_nums = base_samples[i]["numbers"]
            chosen_target = base_samples[i]["target"]
            break
    print(f"Capturing Arena UI on held-out puzzle N:{chosen_nums} T:{chosen_target}")

    Path("docs").mkdir(exist_ok=True)
    app = create_app(checkpoint_dir="checkpoints", test_path="data/test.jsonl")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8771, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    time.sleep(1.5)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto("http://127.0.0.1:8771", wait_until="networkidle")
            page.fill("#numsInput", ", ".join(str(x) for x in chosen_nums))
            page.fill("#targetInput", str(chosen_target))
            page.click("#runBtn")
            page.wait_for_selector(".card", timeout=10000)
            page.wait_for_timeout(800)
            page.screenshot(path="docs/arena_ui.png", full_page=False)
            browser.close()
        print("Saved docs/arena_ui.png")
    finally:
        server.should_exit = True
        t.join(timeout=3)


if __name__ == "__main__":
    main()
