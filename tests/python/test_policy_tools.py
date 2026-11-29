"""Unit tests for curriculum annealing, bm-py fair_copy/policy_obs, diagnose_policy, and policy_search."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import diagnose_policy as dp
import policy_search as ps
import train_policy as tp


def test_scheduled_snapshot_prob_constant_and_annealed():
    # Off when start is 0
    assert tp.scheduled_snapshot_prob(0.0, None, 0, 600) == 0.0
    assert tp.scheduled_snapshot_prob(0.0, 0.0, 300, 600) == 0.0
    # Constant when end is None or total_updates is None
    assert tp.scheduled_snapshot_prob(0.20, None, 0, 600) == pytest.approx(0.20)
    assert tp.scheduled_snapshot_prob(0.20, None, 599, 600) == pytest.approx(0.20)
    assert tp.scheduled_snapshot_prob(0.20, 0.05, 50, None) == pytest.approx(0.20)
    # Linear annealing 0.20 -> 0.05 across 101 updates (0..100)
    assert tp.scheduled_snapshot_prob(0.20, 0.05, 0, 101) == pytest.approx(0.20)
    assert tp.scheduled_snapshot_prob(0.20, 0.05, 50, 101) == pytest.approx(0.125)
    assert tp.scheduled_snapshot_prob(0.20, 0.05, 100, 101) == pytest.approx(0.05)
    # Clamped past end
    assert tp.scheduled_snapshot_prob(0.20, 0.05, 200, 101) == pytest.approx(0.05)
    # Clamped to [0, 1]
    assert tp.scheduled_snapshot_prob(1.5, -0.2, 0, 10) == pytest.approx(1.0)
    assert tp.scheduled_snapshot_prob(1.5, -0.2, 9, 10) == pytest.approx(0.0)


def test_paired_stats_exact():
    # 10 seeds: A wins 2 (indices 0,1), B wins 6 (indices 0,2,3,4,5,6)
    sa = ["Y", "Y", "M", "M", "M", "M", "M", "A", "A", "A"]
    sb = ["Y", "M", "Y", "Y", "Y", "Y", "Y", "M", "M", "M"]
    res = dp.paired_stats(sa, sb)
    assert res["seeds"] == 10
    assert res["a_wins"] == 2
    assert res["b_wins"] == 6
    assert res["both_won"] == 1
    assert res["only_a_won"] == 1
    assert res["only_b_won"] == 5
    assert res["win_rate_diff"] == pytest.approx(0.4)
    assert 0.0 < res["p_value"] <= 1.0
    assert res["blinds_diff"] > 0.0


def test_game_fair_copy_and_policy_obs_parity():
    e = tp.engine()
    if not hasattr(e.Game, "fair_copy") or not hasattr(e.Game, "policy_obs"):
        pytest.skip("installed _engine predates Game.fair_copy / Game.policy_obs")

    from balatro_meta.env import VecEnv

    seed = "DIAGTEST"
    g = e.Game(seed, 1)
    g.auto_step(True)

    # Fair copy must preserve visible state (hand, ante, money) while resampling hidden seed
    fc = g.fair_copy(12345)
    assert fc.seed != g.seed
    assert fc.view()["ante"] == g.view()["ante"]
    assert fc.view()["money"] == g.view()["money"]
    assert [c["key"] for c in fc.view()["hand"]] == [c["key"] for c in g.view()["hand"]]

    # policy_obs and learner_kinds must match VecEnv(auto=True, skips=True) bit-for-bit
    env = VecEnv(1, seed=0, threads=1, auto=True, skips=True)
    env.set_seed(0, seed)
    obs_env = env.observe()[0]
    obs_game = np.asarray(g.policy_obs(g.position, True), dtype=np.float32)
    assert obs_game.shape == obs_env.shape
    np.testing.assert_allclose(obs_game, obs_env, atol=1e-6)

    leg_env = env.legal_kinds()[0]
    leg_game = np.asarray(g.learner_kinds(True, True), dtype=bool)
    np.testing.assert_array_equal(leg_game, leg_env)


def test_policy_search_tiny_model_runs_cleanly():
    e = tp.engine()
    if not hasattr(e.Game, "fair_copy") or not hasattr(e.Game, "policy_obs"):
        pytest.skip("installed _engine predates Game.fair_copy / Game.policy_obs")

    torch = tp.need_torch()
    torch.manual_seed(0)
    model = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True)
    model.eval()
    pp = tp.Parts(torch, model, value_detached=True)
    g = e.Game("SRCHTEST", 1)
    g.auto_step(False)

    cfg = ps.SearchConfig(top_k=3, copies=2, depth=1, conf_thresh=1.01, phases="all")
    assert cfg.skips is False
    assert cfg.shop_cap == tp.SHOP_CAP
    k, arg, searched = ps.choose_move_search(
        torch, pp, g, g.position, cfg, sig_win=1.0, sig_depth=0.25,
        salt_base=42, shop_moves=0, refused_kinds=set(),
    )
    assert isinstance(k, int) and isinstance(arg, int)
    assert isinstance(searched, bool)
    assert g.step(k, arg)


def test_play_one_seed_matches_vecenv_parity():
    e = tp.engine()
    if not hasattr(e.Game, "fair_copy") or not hasattr(e.Game, "policy_obs"):
        pytest.skip("installed _engine predates Game.fair_copy / Game.policy_obs")

    torch = tp.need_torch()
    torch.manual_seed(7)
    model = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True)
    model.eval()
    pp = tp.Parts(torch, model, value_detached=True)
    seeds = ["PARITY01", "PARITY02"]
    _, stages_vec, _ = tp.play_seeds(
        torch, pp, torch.device("cpu"), e, seeds, n_envs=2, threads=1,
        skips=False, shop_cap=tp.SHOP_CAP, greedy=True,
    )
    cfg = ps.SearchConfig(skips=False, shop_cap=tp.SHOP_CAP)
    rows = [ps.play_one_seed(torch, pp, e, s, cfg, 1.0, 0.25, use_search=False, seed_idx=i) for i, s in enumerate(seeds)]
    assert [r["stage"] for r in rows] == stages_vec


def test_match_candidate_slots_maps_exact_plays_and_discards():
    e = tp.engine()
    if not hasattr(e.Game, "policy_obs"):
        pytest.skip("installed _engine lacks Game.policy_obs")

    torch = tp.need_torch()
    torch.manual_seed(0)
    model = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True)
    g = e.Game("CANDTEST", 1)
    g.auto_step(False)
    obs = np.asarray(g.policy_obs(g.position, True), dtype=np.float32)
    x = torch.from_numpy(obs[None, :])
    pp = tp.Parts(torch, model)
    # Grab candidate 0's exact card bitmask for Play and Discard, then verify FREE_SLOT/D_FREE maps back to 0.
    p_cards = pp.candidate_cards(x, torch.tensor([tp.PLAY]), torch.tensor([0]))
    d_cards = pp.candidate_cards(x, torch.tensor([tp.DISCARD]), torch.tensor([0]))
    assert bool(p_cards.any().item())
    assert bool(d_cards.any().item())
    x2 = x.repeat(3, 1)
    kind = torch.tensor([tp.PLAY, tp.DISCARD, tp.PLAY])
    slot = torch.tensor([tp.FREE_SLOT, tp.D_FREE, tp.FREE_SLOT])
    unmatched = torch.zeros(1, tp.MAX_HAND, dtype=torch.bool)
    cards = torch.cat([p_cards, d_cards, unmatched], dim=0)
    mapped = tp.match_candidate_slots(torch, model, x2, kind, slot, cards)
    assert mapped.tolist() == [0, 0, tp.FREE_SLOT]
