"""Supervised training loops shared by Base pretraining and Oracle SFT."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from derive.env import load_split
from derive.model import DeriveTransformer, ModelConfig, load_checkpoint, save_checkpoint
from derive.optim import build_optimizer
from derive.tokenizer import MathTokenizer


@dataclass
class SFTConfig:
    steps: int = 600
    batch_size: int = 32
    optimizer: str = "adamw"
    lr: float = 1.5e-3
    muon_lr: float = 1e-2
    min_lr: float = 1e-4
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    warmup_steps: int = 40
    completion_only_loss: bool = True
    log_every: int = 50
    seed: int = 42


def _collate_supervised(
    rows: list[dict[str, Any]],
    tok: MathTokenizer,
    max_seq_len: int,
    completion_only: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build right-padded (input_ids, target_ids) with -100 ignore_index on pads (and prompts)."""
    seqs: list[list[int]] = []
    prompt_lens: list[int] = []

    for r in rows:
        p_ids = tok.encode(r["prompt"], add_bos=True, add_eos=False)
        c_ids = tok.encode(r["completion"], add_bos=False, add_eos=True)
        full = (p_ids + c_ids)[:max_seq_len]
        seqs.append(full)
        prompt_lens.append(min(len(p_ids), len(full)))

    max_len = max(len(s) for s in seqs)
    b = len(seqs)
    x = torch.full((b, max_len - 1), tok.pad_id, device=device, dtype=torch.long)
    y = torch.full((b, max_len - 1), -100, device=device, dtype=torch.long)

    for i, (seq, p_len) in enumerate(zip(seqs, prompt_lens)):
        t = len(seq) - 1
        if t <= 0:
            continue
        x[i, :t] = torch.tensor(seq[:-1], device=device, dtype=torch.long)
        targets = torch.tensor(seq[1:], device=device, dtype=torch.long)
        if completion_only:
            # Targets at positions < (p_len - 1) predict prompt tokens -> mask out
            mask_until = max(0, p_len - 1)
            targets[:mask_until] = -100
        y[i, :t] = targets

    return x, y


def _cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def train_supervised(
    stage_name: str,
    train_path: str | Path,
    val_path: str | Path,
    output_ckpt: str | Path,
    metrics_path: str | Path,
    preset: str = "nano",
    init_ckpt: str | Path | None = None,
    cfg: SFTConfig | None = None,
    device: str | None = None,
) -> tuple[DeriveTransformer, list[dict[str, Any]]]:
    """Train Base (from scratch) or SFT (from Base checkpoint) with cosine LR schedule."""
    cfg = cfg or SFTConfig()
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tok = MathTokenizer()

    if init_ckpt is not None:
        model, _ = load_checkpoint(init_ckpt, device=dev)
    else:
        mcfg = ModelConfig.from_preset(preset, vocab_size=tok.vocab_size, pad_id=tok.pad_id)
        model = DeriveTransformer(mcfg).to(dev)

    train_rows = load_split(train_path)
    val_rows = load_split(val_path)

    optimizer = build_optimizer(
        model,
        name=cfg.optimizer,
        lr=cfg.lr,
        muon_lr=cfg.muon_lr,
        weight_decay=cfg.weight_decay,
    )

    use_amp = dev.type == "cuda"
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    model.train()
    for step in range(1, cfg.steps + 1):
        lr = _cosine_lr(step - 1, cfg.steps, cfg.lr, cfg.min_lr, cfg.warmup_steps)
        muon_lr = _cosine_lr(step - 1, cfg.steps, cfg.muon_lr, cfg.muon_lr * 0.1, cfg.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
            if pg.get("use_muon"):
                pg["muon_lr"] = muon_lr

        batch = [train_rows[rng.randrange(len(train_rows))] for _ in range(cfg.batch_size)]
        x, y = _collate_supervised(
            batch,
            tok,
            max_seq_len=model.cfg.max_seq_len,
            completion_only=cfg.completion_only_loss,
            device=dev,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        if step == 1 or step % cfg.log_every == 0 or step == cfg.steps:
            model.eval()
            with torch.no_grad():
                val_sample = val_rows[: min(64, len(val_rows))]
                vx, vy = _collate_supervised(
                    val_sample,
                    tok,
                    max_seq_len=model.cfg.max_seq_len,
                    completion_only=True,
                    device=dev,
                )
                v_logits, _ = model(vx)
                v_loss = F.cross_entropy(
                    v_logits.reshape(-1, v_logits.size(-1)),
                    vy.reshape(-1),
                    ignore_index=-100,
                ).item()
            model.train()

            row = {
                "stage": stage_name,
                "step": step,
                "train_loss": round(float(loss.item()), 4),
                "val_loss": round(float(v_loss), 4),
                "lr": round(lr, 6),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            history.append(row)

    metrics_out = Path(metrics_path)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_out.open("w", encoding="utf-8") as fh:
        for r in history:
            fh.write(json.dumps(r) + "\n")

    save_checkpoint(
        output_ckpt,
        model,
        metadata={
            "stage": stage_name,
            "steps": cfg.steps,
            "params": model.num_parameters(),
            "final_train_loss": history[-1]["train_loss"],
            "final_val_loss": history[-1]["val_loss"],
        },
    )
    return model, history
