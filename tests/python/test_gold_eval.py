"""Gold reporting, boss-clear indexing and the opt-in last-hand comparison."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import train_policy as tp
from balatro_meta import last_hand
from balatro_meta.env import VecEnv


def test_temporary_windows_lock_retries_and_only_viewer_updates_can_be_skipped(tmp_path, monkeypatch):
    real_replace = tp.os.replace
    calls = []

    def locked(tmp, path):
        calls.append(path)
        if len(calls) < 3:
            raise PermissionError
        real_replace(tmp, path)

    monkeypatch.setattr(tp.time, "sleep", lambda _: None)
    monkeypatch.setattr(tp.os, "replace", locked)
    target = tmp_path / "report.json"
    tp.write_json(target, {"ok": True})
    assert json.loads(target.read_text()) == {"ok": True} and len(calls) == 3

    def blocked(tmp, path):
        raise PermissionError

    monkeypatch.setattr(tp.os, "replace", blocked)
    watch = tp.Watch(tmp_path, "eval", stakes=[8])
    watch.report(tp.new_stats(), done=True)
    assert watch.progress_locked
    with pytest.raises(PermissionError):
        tp.write_json(target, {"ok": False})
    assert json.loads(target.read_text()) == {"ok": True}
    monkeypatch.setattr(tp.os, "replace", real_replace)
    watch.report(tp.new_stats(), done=True)
    assert not watch.progress_locked
    assert json.loads((tmp_path / "progress.json").read_text())["stake"] == "Gold Stake"


def test_stake_and_skipped_blind_results():
    assert tp.stake_label([8]) == "Gold Stake"
    assert tp.stake_label([1]) == "White Stake"
    for slot, name in enumerate(("Small Blind", "Big Blind", "Violet Vessel")):
        assert tp.evaluation_stage({"ante": 8, "lost_to": name, "won": False}, 13) == 21 + slot
    assert tp.evaluation_stage({"won": True}, 17) == 24
    assert tp.evaluation_stage({"won": False, "ante": 4, "lost_to": tp.CUT}, 10) == 10


def test_evaluation_guard_requires_matching_control_and_two_consecutive_drops():
    seeds = [str(i) for i in range(100)]
    ref = {"run_stages": "Y" * 20 + "A" * 80, "seed_base": tp.EVAL_BASE, "eval_stake": 8,
           "deck": "Red Deck", "greedy": True, "seed_sha256": hashlib.sha256("\n".join(seeds).encode()).hexdigest()}
    assert tp.evaluation_reference(ref, 8, seeds) is ref
    for other in (dict(ref, eval_stake=7), dict(ref, seed_sha256="bad"), dict(ref, engine_rounds=True)):
        with pytest.raises(ValueError):
            tp.evaluation_reference(other, 8, seeds)
    loss = {"run_stages": "A" * 100, "eval_stake": 8, "seed_base": tp.EVAL_BASE}
    first = dict(loss, updates=10)
    assert not tp.evaluation_regression(ref, first, None, 1)
    assert not tp.evaluation_regression(ref, dict(loss, updates=10), first, 1)
    assert tp.evaluation_regression(ref, dict(loss, updates=20), first, 1)
    recovered = dict(ref, updates=20)
    assert not tp.evaluation_regression(ref, recovered, first, 1)
    assert not tp.evaluation_regression(ref, dict(loss, updates=30), recovered, 1)


def test_reroll_uses_probability_instead_of_margin(monkeypatch):
    torch = pytest.importorskip("torch")
    model = tp.build_model(torch, d=32, layers=1, heads=2, ff=64)
    pp = tp.Parts(torch, model)
    start = model.lay["learner"][0]
    x = torch.zeros(2, model.n_in)
    x[:, start + 4:start + 6] = torch.tensor([[0.9, 0.25], [0.2, 1.0]])
    legal = torch.zeros(2, tp.N_KINDS, dtype=torch.bool)
    legal[:, [tp.SELECT_BLIND, tp.REROLL_BOSS]] = True
    monkeypatch.setattr(tp, "RULES", True)
    assert pp.refine_legal(x, legal)[:, tp.REROLL_BOSS].tolist() == [True, False]
    monkeypatch.setattr(tp, "RULES", False)
    assert pp.refine_legal(x, legal)[:, tp.REROLL_BOSS].all()


def test_masks_and_paired_confirmation():
    assert len(last_hand.play_masks(8, 0)) == 218
    assert all(m & 4 and 1 <= m.bit_count() <= 5 for m in last_hand.play_masks(8, 4))
    base = np.zeros(32, dtype=bool)
    assert not last_hand.better(base, base)
    assert not last_hand.better(base, np.arange(32) < 4)
    assert last_hand.better(base, np.arange(32) < 5)
    assert not last_hand.better(~base, base)


def test_round_search_respects_confirmation_and_live_slots(monkeypatch):
    from balatro_meta.round_search import RoundSearch

    search = RoundSearch(tp.layout(), 8, None)
    x = np.zeros((3, tp.engine().OBS_LEN), dtype=np.float32)
    g = search.layout["global"][0]
    x[:, g + 1] = 1
    x[:, g + 6] = 1
    x[:, g + 10] = 0.5
    x[:, g + 11] = [0.25, 0.0, 0.25]
    dc = search.layout["dcands"][0]
    x[:, dc] = x[:, dc + tp.DCAND_CARDS] = 1
    calls = []

    def simulate(env, i, choices, salts, width):
        assert i == 0
        calls.append(set(salts))
        results = [[kind == tp.DISCARD] * len(salts) for kind, arg in choices]
        return np.array(results), np.ones(len(choices), bool)

    monkeypatch.setattr(search, "clears", simulate)
    kinds = np.full(3, tp.PLAY)
    args = np.full(3, 7, dtype=np.uint64)
    search.check(None, x, kinds, args, [0, 1, -1])
    assert calls[0] == calls[1] and calls[0].isdisjoint(calls[2])
    assert kinds.tolist() == [tp.DISCARD, tp.PLAY, tp.PLAY]
    assert args.tolist() == [1, 7, 7]


def test_round_search_continuation_does_not_mutate_live_game():
    from balatro_meta.round_search import RoundSearch

    def play_one(obs, legal):
        assert legal[:, tp.PLAY].all()
        return np.full(len(obs), tp.PLAY, dtype=np.int64), np.ones(len(obs), dtype=np.uint64)

    env = VecEnv(1, seed=91, stake=8, auto=True, threads=1)
    env.step(np.array([tp.SELECT_BLIND]), np.array([0]))
    before = env.observe().copy()
    search = RoundSearch(tp.layout(), 1, play_one)
    moves = [(tp.PLAY, 1), (tp.DISCARD, 1)]
    a, ok = search.clears(env, 0, moves, range(6), before.shape[1])
    b, ok2 = search.clears(env, 0, moves[::-1], range(6), before.shape[1])
    assert ok.all() and ok2.all()
    np.testing.assert_array_equal(a, b[::-1])
    np.testing.assert_array_equal(before, env.observe())


def test_forks_leave_the_real_game_untouched():
    env = VecEnv(1, seed=99, stake=8, auto=True, threads=1)
    env.step(np.array([tp.SELECT_BLIND]), np.array([0]))
    before = env.observe().copy()
    masks = last_hand.play_masks(8, 0)
    a, good = last_hand.score_plays(env, 0, masks, range(4))
    b, valid = last_hand.score_plays(env, 0, masks[::-1], range(4))
    assert good.all() and valid.all()
    np.testing.assert_array_equal(a, b[::-1])
    np.testing.assert_array_equal(before, env.observe())


def test_last_hand_rechecks_on_new_worlds_only_for_live_games(monkeypatch):
    search = last_hand.LastHand(tp.layout(), 8)
    x = np.zeros((3, tp.engine().OBS_LEN), dtype=np.float32)
    x[:, search.gs + 1] = 1
    x[:, search.gs + 6] = [1, 0.875, 1]
    x[:, search.gs + 10] = 0.25
    x[:, search.gs + 16] = 0.25
    seen = []

    def fake(env, i, masks, salts):
        assert i == 0
        seen.append(set(salts))
        return np.array([[m == 3] * len(salts) for m in masks]), np.ones(len(masks), bool)

    monkeypatch.setattr(last_hand, "score_plays", fake)
    args = np.array([1, 1, 1], dtype=np.uint64)
    search.check(None, x, np.full(3, tp.PLAY), args, [0, 1, -1])
    assert args.tolist() == [3, 1, 1]
    assert seen[0] == seen[1] and seen[0].isdisjoint(seen[2])
    assert search.summary("YA")["wins_after_change"] == 1
