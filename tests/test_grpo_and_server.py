"""Unit tests for pure PyTorch GRPO math: group advantages, Schulman KL, masking, and Arena API."""

import torch
from fastapi.testclient import TestClient

from derive.eval import estimate_pass_at_k
from derive.model import DeriveTransformer, ModelConfig, save_checkpoint
from derive.server import create_app
from derive.train_grpo import (
    build_rollout_batch,
    compute_group_advantages,
    per_token_logprobs,
    schulman_kl,
)


def test_group_advantages_zero_variance_safe():
    # Group 1: mixed rewards -> normalized zero-mean unit-ish variance
    # Group 2: all tied -> exact zeros (no NaN or division noise)
    rewards = torch.tensor([1.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    adv = compute_group_advantages(rewards, group_size=4)
    assert adv[0] > 1.0
    assert torch.allclose(adv[:4].mean(), torch.tensor(0.0), atol=1e-4)
    assert torch.allclose(adv[4:], torch.zeros(4))


def test_schulman_kl_non_negative():
    lp_pol = torch.tensor([-0.5, -1.2, -0.1, -3.0])
    lp_ref = torch.tensor([-0.5, -0.8, -0.9, -1.0])
    kl = schulman_kl(lp_pol, lp_ref)
    assert kl[0].item() == 0.0
    assert bool((kl >= -1e-6).all())


def test_rollout_batch_masks_prompts_and_padding():
    seqs, mask = build_rollout_batch(
        prompt_ids_list=[[1, 10, 11], [1, 10, 11, 12, 13]],
        completion_ids_list=[[20, 21, 2], [22, 2]],
        pad_id=0,
        max_seq_len=32,
        device=torch.device("cpu"),
    )
    assert seqs.shape == (2, 7)
    assert mask.shape == (2, 6)
    # Row 0: prompt len 3 -> completion predicts indices 2, 3, 4 (3 tokens)
    assert mask[0].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    # Row 1: prompt len 5 -> completion predicts indices 4, 5 (2 tokens)
    assert mask[1].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]


def test_pass_at_k_estimator():
    assert estimate_pass_at_k(8, 0, 1) == 0.0
    assert estimate_pass_at_k(8, 8, 1) == 1.0
    assert estimate_pass_at_k(8, 1, 8) == 1.0
    assert 0.45 < estimate_pass_at_k(8, 1, 4) < 0.55


def test_grpo_logprobs_and_fastapi_arena(tmp_path):
    cfg = ModelConfig(vocab_size=35, n_layers=2, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=64)
    model = DeriveTransformer(cfg)

    seqs = torch.tensor([[1, 5, 6, 7, 8, 2]], dtype=torch.long)
    logps = per_token_logprobs(model, seqs)
    assert logps.shape == (1, 5)
    assert bool((logps <= 0.0).all())
    logps.sum().backward()
    assert model.tok_emb.weight.grad is not None

    # Save checkpoint and test FastAPI Arena endpoints
    save_checkpoint(tmp_path / "base.pt", model, metadata={"stage": "base"})
    app = create_app(checkpoint_dir=tmp_path, test_path=tmp_path / "missing.jsonl")
    client = TestClient(app)

    assert client.get("/").status_code == 200
    models = client.get("/api/models").json()
    assert len(models) == 1
    assert models[0]["slug"] == "base"

    resp = client.post("/api/solve", json={"numbers": [12, 5, 3], "target": 57, "temperature": 0.0, "max_new_tokens": 16})
    assert resp.status_code == 200
    data = resp.json()
    assert data["oracle"] is not None
    assert len(data["outputs"]) == 1
