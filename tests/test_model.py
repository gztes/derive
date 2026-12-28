"""Unit tests for DeriveTransformer: RoPE, GQA, SwiGLU, weight tying, and exact KV-cache equivalence."""

import torch

from derive.model import DeriveTransformer, ModelConfig, load_checkpoint, save_checkpoint


def _tiny_model() -> DeriveTransformer:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=35,
        n_layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=64,
        pad_id=0,
    )
    return DeriveTransformer(cfg).eval()


def test_kv_cache_matches_full_forward_numerically():
    """Step-by-step KV-cached decoding must produce identical logits to a full causal forward pass."""
    model = _tiny_model()
    tokens = torch.tensor([[1, 8, 12, 5, 19, 7, 3, 21, 9]], dtype=torch.long)

    with torch.no_grad():
        full_logits, _ = model(tokens)

        # Prefill first 5 tokens, then decode remaining 4 tokens one at a time via KV-cache
        logits_pre, kvs = model(tokens[:, :5], use_cache=True)
        assert torch.allclose(full_logits[:, :5, :], logits_pre, atol=1e-5)

        for t in range(5, tokens.size(1)):
            step_logits, kvs = model(tokens[:, t : t + 1], past_key_values=kvs, use_cache=True)
            assert torch.allclose(full_logits[:, t : t + 1, :], step_logits, atol=1e-5), (
                f"KV-cache mismatch at position {t}"
            )


def test_left_padded_batched_generation_matches_unbatched():
    """Left-padded batched greedy generation must match unbatched greedy generation bit-for-bit."""
    model = _tiny_model()
    p1 = [1, 10, 11, 12]
    p2 = [1, 8, 9, 10, 11, 12, 13]

    c_batch, _ = model.generate([p1, p2], max_new_tokens=10, eos_id=2, greedy=True)
    c1_single, _ = model.generate([p1], max_new_tokens=10, eos_id=2, greedy=True)
    c2_single, _ = model.generate([p2], max_new_tokens=10, eos_id=2, greedy=True)

    assert c_batch[0] == c1_single[0]
    assert c_batch[1] == c2_single[0]


def test_weight_tying_and_checkpoint_roundtrip(tmp_path):
    model = _tiny_model()
    assert model.lm_head.weight is model.tok_emb.weight

    ckpt_path = save_checkpoint(tmp_path / "m.pt", model, metadata={"stage": "unit"})
    loaded, meta = load_checkpoint(ckpt_path)
    assert meta["stage"] == "unit"
    assert loaded.num_parameters() == model.num_parameters()

    x = torch.tensor([[1, 5, 6, 7]], dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(model(x)[0], loaded(x)[0], atol=1e-6)
