"""Pure PyTorch GRPO (Group Relative Policy Optimization) with verifiable rewards (RLVR).

Zero TRL / Hugging Face dependencies — every step is explicit and readable:
1. Sample G rollouts per prompt using batched KV-cached generation.
2. Score every rollout with the deterministic AST verifier (format + valid_numbers + exact).
3. Compute group-normalized advantages A_i = (r_i - mean_g) / (std_g + eps).
4. Update policy with PPO-style clipped surrogate + Schulman unbiased KL penalty
   over completion tokens only (prompt tokens strictly masked out).
"""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from derive.env import CountdownPuzzle, load_split, verify_completion
from derive.model import DeriveTransformer, load_checkpoint, save_checkpoint
from derive.tokenizer import MathTokenizer


@dataclass
class GRPOConfig:
    steps: int = 80
    prompts_per_step: int = 12
    group_size: int = 8
    ppo_epochs: int = 2
    lr: float = 2e-4
    clip_eps: float = 0.2
    kl_beta: float = 0.02
    temperature: float = 0.9
    top_p: float = 0.95
    max_new_tokens: int = 64
    grad_clip: float = 1.0
    eval_every: int = 20
    eval_samples: int = 60
    seed: int = 42


def compute_group_advantages(rewards: torch.Tensor, group_size: int, eps: float = 1e-4) -> torch.Tensor:
    """Compute group-relative advantages A_{g,i} = (r_{g,i} - mean_g) / (std_g + eps).

    Zero-variance groups receive advantage 0.0 (no gradient noise when all rollouts tie).
    """
    grouped = rewards.view(-1, group_size)
    mean = grouped.mean(dim=-1, keepdim=True)
    std = grouped.std(dim=-1, unbiased=False, keepdim=True)
    adv = torch.where(
        std > 1e-6,
        (grouped - mean) / (std + eps),
        torch.zeros_like(grouped),
    )
    return adv.reshape(-1)


def per_token_logprobs(
    model: DeriveTransformer,
    seqs: torch.Tensor,
) -> torch.Tensor:
    """Compute log pi(seqs[:, t+1] | seqs[:, :t+1]) for all positions t in [0, T-2]."""
    dev = seqs.device
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        logits, _ = model(seqs[:, :-1])
    log_probs = F.log_softmax(logits.float(), dim=-1)
    targets = seqs[:, 1:].unsqueeze(-1)
    return log_probs.gather(-1, targets).squeeze(-1)


def schulman_kl(logp_policy: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Unbiased non-negative per-token KL estimator: exp(logp_ref - logp_pol) - (logp_ref - logp_pol) - 1."""
    diff = (logp_ref - logp_policy).clamp(min=-10.0, max=10.0)
    return torch.exp(diff) - diff - 1.0


def build_rollout_batch(
    prompt_ids_list: list[list[int]],
    completion_ids_list: list[list[int]],
    pad_id: int,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad prompt+completion sequences and return (seqs, completion_mask) for next-token positions."""
    full_seqs: list[list[int]] = []
    prompt_lens: list[int] = []
    for p_ids, c_ids in zip(prompt_ids_list, completion_ids_list):
        combined = (p_ids + c_ids)[:max_seq_len]
        full_seqs.append(combined)
        prompt_lens.append(min(len(p_ids), len(combined)))

    max_len = max(len(s) for s in full_seqs)
    b = len(full_seqs)
    seqs = torch.full((b, max_len), pad_id, device=device, dtype=torch.long)
    # Mask aligns with next-token logprobs of shape (B, max_len - 1)
    comp_mask = torch.zeros((b, max_len - 1), device=device, dtype=torch.float32)

    for i, (seq, p_len) in enumerate(zip(full_seqs, prompt_lens)):
        t = len(seq)
        seqs[i, :t] = torch.tensor(seq, device=device, dtype=torch.long)
        start = max(0, p_len - 1)
        end = max(start, t - 1)
        comp_mask[i, start:end] = 1.0

    return seqs, comp_mask


@torch.no_grad()
def _quick_val_pass1(
    model: DeriveTransformer,
    val_rows: list[dict[str, Any]],
    tok: MathTokenizer,
    max_new_tokens: int,
) -> tuple[float, float]:
    """Greedy pass@1 exact solve rate and format rate on a validation slice."""
    puzzles = [CountdownPuzzle(tuple(r["numbers"]), r["target"]) for r in val_rows]
    prompts = [tok.encode(p.format_prompt(), add_bos=True, add_eos=False) for p in puzzles]
    dev = model.tok_emb.weight.device
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        completions, _ = model.generate(
            prompts,
            max_new_tokens=max_new_tokens,
            eos_id=tok.eos_id,
            greedy=True,
        )
    solved = 0
    formatted = 0
    for puz, comp_ids in zip(puzzles, completions):
        res = verify_completion(puz, tok.decode(comp_ids, skip_special=True))
        if res.exact_match:
            solved += 1
        if res.valid_format:
            formatted += 1
    n = max(1, len(puzzles))
    return solved / n, formatted / n


def train_grpo(
    stage_name: str,
    init_ckpt: str | Path,
    rl_path: str | Path,
    val_path: str | Path,
    output_ckpt: str | Path,
    metrics_path: str | Path,
    cfg: GRPOConfig | None = None,
    device: str | None = None,
) -> tuple[DeriveTransformer, list[dict[str, Any]]]:
    """Run pure PyTorch GRPO with verifiable Countdown rewards starting from init_ckpt."""
    cfg = cfg or GRPOConfig()
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tok = MathTokenizer()

    policy, init_meta = load_checkpoint(init_ckpt, device=dev)
    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    rl_rows = load_split(rl_path)
    val_rows = load_split(val_path)[: cfg.eval_samples]

    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.01)

    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    # Step 0 baseline validation
    init_pass1, init_fmt = _quick_val_pass1(policy, val_rows, tok, cfg.max_new_tokens)
    history.append(
        {
            "stage": stage_name,
            "step": 0,
            "mean_reward": round(init_pass1, 4),
            "exact_solve_rate": round(init_pass1, 4),
            "format_rate": round(init_fmt, 4),
            "mean_think_tokens": 0.0,
            "nonzero_groups_frac": 0.0,
            "policy_loss": 0.0,
            "kl_div": 0.0,
            "val_pass1": round(init_pass1, 4),
            "elapsed_s": 0.0,
        }
    )

    best_val_pass1 = init_pass1
    best_state = copy.deepcopy(policy.state_dict())

    for step in range(1, cfg.steps + 1):
        # 1. Sample B prompts and repeat each G times
        batch_rows = [rl_rows[rng.randrange(len(rl_rows))] for _ in range(cfg.prompts_per_step)]
        puzzles_rep: list[CountdownPuzzle] = []
        prompts_rep: list[list[int]] = []

        for r in batch_rows:
            puz = CountdownPuzzle(tuple(r["numbers"]), r["target"])
            p_ids = tok.encode(puz.format_prompt(), add_bos=True, add_eos=False)
            for _ in range(cfg.group_size):
                puzzles_rep.append(puz)
                prompts_rep.append(p_ids)

        # 2. Generate B * G rollouts with batched KV-cache
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            completions, _ = policy.generate(
                prompts_rep,
                max_new_tokens=cfg.max_new_tokens,
                eos_id=tok.eos_id,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                greedy=False,
            )

        # 3. Deterministic verification -> rewards
        rewards_list: list[float] = []
        exact_hits = 0
        fmt_hits = 0
        think_lens: list[int] = []

        for puz, comp_ids in zip(puzzles_rep, completions):
            text = tok.decode(comp_ids, skip_special=True)
            vres = verify_completion(puz, text)
            rewards_list.append(vres.reward)
            if vres.exact_match:
                exact_hits += 1
            if vres.valid_format:
                fmt_hits += 1
            think_lens.append(len(tok.encode(vres.think_text)) if vres.think_text else len(comp_ids))

        rewards = torch.tensor(rewards_list, device=dev, dtype=torch.float32)
        advantages = compute_group_advantages(rewards, group_size=cfg.group_size)

        # Track how many prompt groups had non-zero reward variance (learning signal)
        grouped_std = rewards.view(-1, cfg.group_size).std(dim=-1, unbiased=False)
        nonzero_frac = float((grouped_std > 1e-6).float().mean().item())

        active_idx = [i for i, a in enumerate(advantages.tolist()) if abs(a) > 1e-7 and len(completions[i]) > 0]
        last_loss = 0.0
        last_kl = 0.0

        if active_idx:
            act_prompts = [prompts_rep[i] for i in active_idx]
            act_comps = [completions[i] for i in active_idx]
            act_adv = advantages[active_idx]

            seqs, comp_mask = build_rollout_batch(
                act_prompts,
                act_comps,
                pad_id=tok.pad_id,
                max_seq_len=policy.cfg.max_seq_len,
                device=dev,
            )

            with torch.no_grad():
                old_logps = per_token_logprobs(policy, seqs)
                ref_logps = per_token_logprobs(ref_model, seqs)

            # 4. GRPO clipped surrogate + Schulman KL inner updates
            policy.train()
            denom = comp_mask.sum().clamp(min=1.0)
            for _ in range(cfg.ppo_epochs):
                new_logps = per_token_logprobs(policy, seqs)
                log_ratio = (new_logps - old_logps).clamp(min=-10.0, max=10.0)
                ratio = torch.exp(log_ratio)

                adv_exp = act_adv.unsqueeze(1)
                surr1 = ratio * adv_exp
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_exp
                kl = schulman_kl(new_logps, ref_logps)

                token_obj = torch.minimum(surr1, surr2) - cfg.kl_beta * kl
                loss = -(token_obj * comp_mask).sum() / denom

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
                optimizer.step()

                last_loss = float(loss.item())
                last_kl = float((kl * comp_mask).sum().item() / denom.item())

        val_pass1: float | None = None
        if step % cfg.eval_every == 0 or step == cfg.steps:
            val_pass1, _ = _quick_val_pass1(policy, val_rows, tok, cfg.max_new_tokens)
            if val_pass1 >= best_val_pass1:
                best_val_pass1 = val_pass1
                best_state = copy.deepcopy(policy.state_dict())

        n_tot = len(rewards_list)
        history.append(
            {
                "stage": stage_name,
                "step": step,
                "mean_reward": round(float(rewards.mean().item()), 4),
                "exact_solve_rate": round(exact_hits / n_tot, 4),
                "format_rate": round(fmt_hits / n_tot, 4),
                "mean_think_tokens": round(sum(think_lens) / max(1, len(think_lens)), 2),
                "nonzero_groups_frac": round(nonzero_frac, 4),
                "policy_loss": round(last_loss, 5),
                "kl_div": round(last_kl, 5),
                "val_pass1": round(val_pass1, 4) if val_pass1 is not None else None,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
        )

    # Restore best validation checkpoint to guard against late-stage RL drift
    policy.load_state_dict(best_state)

    metrics_out = Path(metrics_path)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_out.open("w", encoding="utf-8") as fh:
        for r in history:
            fh.write(json.dumps(r) + "\n")

    save_checkpoint(
        output_ckpt,
        policy,
        metadata={
            "stage": stage_name,
            "init_from": str(init_ckpt),
            "init_stage": init_meta.get("stage"),
            "grpo_steps": cfg.steps,
            "group_size": cfg.group_size,
            "kl_beta": cfg.kl_beta,
            "best_val_pass1": round(best_val_pass1, 4),
            "params": policy.num_parameters(),
        },
    )
    return policy, history
