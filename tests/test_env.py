"""Unit tests for Countdown environment, oracle solver, safe AST verifier, and zero-leakage splits."""

from derive.env import (
    CountdownPuzzle,
    generate_splits,
    load_split,
    solve_countdown,
    verify_completion,
)


def test_verifier_exact_solve_and_anti_reward_hacking():
    puz = CountdownPuzzle(numbers=(12, 5, 3), target=57)

    # Exact valid solve
    ok = verify_completion(puz, "12*5=60; 60-3=57</think><answer>(12*5)-3</answer>")
    assert ok.exact_match is True
    assert ok.valid_format is True
    assert ok.valid_numbers is True
    assert ok.reward == 1.0

    # Reward-hacking attempt #1: inventing the target directly
    hack1 = verify_completion(puz, "57</think><answer>57</answer>")
    assert hack1.exact_match is False
    assert hack1.valid_numbers is False
    assert hack1.reward == 0.1

    # Reward-hacking attempt #2: reusing a number beyond its multiplicity
    hack2 = verify_completion(puz, "12+12+12+12+12-3</think><answer>12+12+12+12+12-3</answer>")
    assert hack2.exact_match is False
    assert hack2.valid_numbers is False
    assert hack2.reward == 0.1

    # Reward-hacking attempt #3: code injection
    hack3 = verify_completion(puz, "bad</think><answer>__import__('os').system('echo hi')</answer>")
    assert hack3.exact_match is False
    assert hack3.valid_numbers is False
    assert hack3.reward == 0.1

    # Valid numbers but wrong arithmetic result
    wrong = verify_completion(puz, "12+5=17</think><answer>(12+5)*3</answer>")
    assert wrong.valid_format is True
    assert wrong.valid_numbers is True
    assert wrong.exact_match is False
    assert wrong.reward == 0.2

    # Broken tags
    broken = verify_completion(puz, "12*5=60")
    assert broken.valid_format is False
    assert broken.reward == 0.0


def test_oracle_solver_produces_verified_solution():
    puz = CountdownPuzzle(numbers=(25, 7, 3, 2), target=172)
    sol = solve_countdown(puz)
    assert sol is not None
    res = verify_completion(puz, sol.format_completion())
    assert res.exact_match is True


def test_splits_have_zero_canonical_leakage(tmp_path):
    counts = generate_splits(
        output_dir=tmp_path,
        n_base=40,
        n_sft=20,
        n_rl=20,
        n_val=10,
        n_test=10,
        seed=7,
    )
    assert counts["test"] == 10
    assert counts["val"] == 10

    def keys(name: str) -> set[tuple[tuple[int, ...], int]]:
        return {
            CountdownPuzzle(tuple(r["numbers"]), r["target"]).canonical_key()
            for r in load_split(tmp_path / f"{name}.jsonl")
        }

    all_splits = [keys(n) for n in ("base", "sft", "rl", "val", "test")]
    total_unique = set().union(*all_splits)
    assert len(total_unique) == sum(len(s) for s in all_splits), "Leakage detected across splits!"
