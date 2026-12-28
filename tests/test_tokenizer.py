"""Unit tests for the exact single-digit + special-tag math tokenizer."""

import pytest

from derive.tokenizer import MathTokenizer


def test_roundtrip_and_atomic_tags():
    tok = MathTokenizer()
    text = "N:12,5,3 T:57\n<think>12*5=60; 60-3=57</think><answer>(12*5)-3</answer>"
    ids = tok.encode(text, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    assert tok.think_start_id in ids
    assert tok.think_end_id in ids
    assert tok.answer_start_id in ids
    assert tok.answer_end_id in ids
    assert tok.decode(ids, skip_special=True) == text


def test_single_digit_tokenization():
    tok = MathTokenizer()
    ids = tok.encode("172")
    assert len(ids) == 3
    assert [tok.decode([i]) for i in ids] == ["1", "7", "2"]


def test_unknown_character_raises():
    tok = MathTokenizer()
    with pytest.raises(ValueError):
        tok.encode("hello")
