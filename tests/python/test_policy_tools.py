"""Unit tests for curriculum annealing, bm-py fair_copy/policy_obs, diagnose_policy, and ppo_step."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import diagnose_policy as dp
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


def test_ppo_step_zero_sync_disjoint_critic_runs_cleanly():
    from balatro_meta import policy_schema as ps
    from balatro_meta import ppo_step

    torch = tp.need_torch()
    torch.manual_seed(0)
    actor = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True)
    critic = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True, stage_head=True)
    pp = tp.Parts(torch, actor, value_detached=True)
    B = 8
    obs_len = tp.engine().OBS_LEN
    x = torch.zeros(B, obs_len, dtype=torch.float16)
    leg = torch.ones(B, tp.N_KINDS, dtype=torch.bool)
    with torch.no_grad():
        k, sl, to, ca, lp, _ = pp.act(x.float(), leg, skip_value=True)
    adv = torch.randn(B)
    ret = torch.randn(B, tp.N_VALUES)
    sh = torch.tensor([True, False] * (B // 2))
    st = torch.tensor([0, 5, -1, 24, 3, -1, 10, 12], dtype=torch.int8)
    batch = (x, leg, k, sl, to, ca, lp, adv, ret, sh, st)
    mb = torch.arange(B)
    got = ppo_step.ppo_grads(
        torch, pp, batch, mb, micro=4, device=torch.device("cpu"),
        clip=0.2, value_coef=0.5, ent_coef=0.01, warm=False,
        shop_ent_mult=2.0, dual_clip=3.0, stage_coef=0.15, critic=critic,
    )
    assert isinstance(ps.DisjointCritic(critic), ps.DisjointCritic)
    assert abs(got["kl"]) < 1e-4
    assert got["value"] >= 0.0
    assert got["entropy_shop"] >= 0.0 and got["entropy_round"] >= 0.0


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


def test_scheduled_lr_constant_and_cosine():
    # Constant when end is None or total_updates is None
    assert tp.scheduled_lr(5e-5, None, 0, 1000) == pytest.approx(5e-5)
    assert tp.scheduled_lr(5e-5, None, 500, 1000) == pytest.approx(5e-5)
    assert tp.scheduled_lr(5e-5, 1e-5, 500, None) == pytest.approx(5e-5)
    # Half-cosine from 5e-5 -> 1e-5 over 101 updates (0..100)
    assert tp.scheduled_lr(5e-5, 1e-5, 0, 101) == pytest.approx(5e-5)
    assert tp.scheduled_lr(5e-5, 1e-5, 50, 101) == pytest.approx(3e-5)
    assert tp.scheduled_lr(5e-5, 1e-5, 100, 101) == pytest.approx(1e-5)
    # Clamped past end
    assert tp.scheduled_lr(5e-5, 1e-5, 250, 101) == pytest.approx(1e-5)


def test_parse_stakes_valid_and_invalid():
    assert tp.parse_stakes(1, None) == [1]
    assert tp.parse_stakes(8, None) == [8]
    assert tp.parse_stakes(1, "2, 4, 6, 8") == [2, 4, 6, 8]
    with pytest.raises(ValueError):
        tp.parse_stakes(0, None)
    with pytest.raises(ValueError):
        tp.parse_stakes(9, None)
    with pytest.raises(ValueError):
        tp.parse_stakes(1, "1,9")


def test_full_actions_unlocks_buy_and_use_and_reroll_boss():
    torch = tp.need_torch()
    torch.manual_seed(0)
    # Default Stage-0 model masks BUY_AND_USE and REROLL_BOSS
    model = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True)
    assert not model.full_actions
    assert not bool(model.allowed[tp.BUY_AND_USE].item())
    assert not bool(model.allowed[tp.REROLL_BOSS].item())
    assert not bool(model.allowed[tp.SORT_RANK].item())
    # Dynamic unlock (used when resuming a White Stake checkpoint into full-w256)
    model.set_full_actions(True)
    assert model.full_actions
    assert bool(model.allowed[tp.BUY_AND_USE].item())
    assert bool(model.allowed[tp.REROLL_BOSS].item())
    assert not bool(model.allowed[tp.SORT_RANK].item())
    assert not bool(model.allowed[tp.SORT_SUIT].item())
    # BUY_AND_USE maps to shop_row slot and round-trips through to_parts / to_moves
    assert tp.SLOT_GROUP[tp.BUY_AND_USE] == "shop_row"
    kinds = np.array([tp.BUY_AND_USE, tp.REROLL_BOSS], dtype=np.int64)
    slots = np.array([2, 0], dtype=np.int64)
    tos = np.array([0, 0], dtype=np.int64)
    cards = np.zeros((2, tp.MAX_HAND), dtype=bool)
    args = tp.to_moves(kinds, slots, tos, cards)
    assert args.tolist() == [2, 0]
    parts = tp.to_parts(kinds, args)
    assert parts["slot"].tolist() == [2, -1]
    assert parts["to"].tolist() == [-1, -1]
    assert not bool(parts["cards"].any())
    # Guard.allowed gates none_left fallback: if BUY_AND_USE is the only unblocked action,
    # Stage-0 Guard treats it as disallowed (falls back to full legal), whereas full_actions Guard keeps it.
    legal = np.zeros((1, tp.N_KINDS), dtype=bool)
    legal[0, [tp.BUY_AND_USE, tp.LEAVE_SHOP]] = True
    g_stage0 = tp.Guard(1, skips=False, full_actions=False)
    g_stage0.blocked[0, tp.LEAVE_SHOP] = True
    m0 = g_stage0.mask(legal)
    assert not g_stage0.allowed[tp.BUY_AND_USE] and not g_stage0.allowed[tp.REROLL_BOSS]
    assert bool(m0[0, tp.LEAVE_SHOP])  # fell back because BUY_AND_USE is disallowed in Stage 0
    g_full = tp.Guard(1, skips=False, full_actions=True)
    g_full.blocked[0, tp.LEAVE_SHOP] = True
    m1 = g_full.mask(legal)
    assert g_full.allowed[tp.BUY_AND_USE] and g_full.allowed[tp.REROLL_BOSS] and not g_full.allowed[tp.SORT_RANK]
    assert bool(m1[0, tp.BUY_AND_USE]) and not bool(m1[0, tp.LEAVE_SHOP])
    # Model kind_logits masks BUY_AND_USE / REROLL_BOSS only when full_actions=False
    cls = torch.zeros(1, 32)
    leg_t = torch.zeros(1, tp.N_KINDS, dtype=torch.bool)
    leg_t[0, [tp.BUY_AND_USE, tp.REROLL_BOSS, tp.LEAVE_SHOP]] = True
    model.set_full_actions(False)
    kl0 = model.kind_logits(cls, leg_t)
    assert kl0[0, tp.BUY_AND_USE].item() < -1e8 and kl0[0, tp.REROLL_BOSS].item() < -1e8
    assert kl0[0, tp.LEAVE_SHOP].item() > -1e4
    model.set_full_actions(True)
    kl1 = model.kind_logits(cls, leg_t)
    assert kl1[0, tp.BUY_AND_USE].item() > -1e4 and kl1[0, tp.REROLL_BOSS].item() > -1e4


def test_no_move_card_and_ent_coef_schedule():
    # Entropy annealing schedule
    assert tp.scheduled_ent_coef(0.002, None, 50, 101) == pytest.approx(0.002)
    assert tp.scheduled_ent_coef(0.002, 0.0005, 0, 101) == pytest.approx(0.002)
    assert tp.scheduled_ent_coef(0.002, 0.0005, 50, 101) == pytest.approx(0.00125)
    assert tp.scheduled_ent_coef(0.002, 0.0005, 100, 101) == pytest.approx(0.0005)
    assert tp.scheduled_ent_coef(0.002, 0.0005, 200, 101) == pytest.approx(0.0005)
    # no_move_card masks MOVE_CARD in both model.allowed and Guard
    torch = tp.need_torch()
    torch.manual_seed(0)
    model = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True, full_actions=True)
    assert bool(model.allowed[tp.MOVE_CARD].item())
    model.set_no_move_card(True)
    assert model.no_move_card and not bool(model.allowed[tp.MOVE_CARD].item())
    assert bool(model.allowed[tp.BUY_AND_USE].item())  # full_actions preserved
    g = tp.Guard(1, skips=True, full_actions=True, no_move_card=True)
    leg = np.zeros((1, tp.N_KINDS), dtype=bool)
    leg[0, [tp.PLAY, tp.DISCARD, tp.MOVE_CARD]] = True
    masked = g.mask(leg)
    assert not bool(masked[0, tp.MOVE_CARD]) and bool(masked[0, tp.PLAY]) and bool(masked[0, tp.DISCARD])


def test_depth_potential_linear_and_convex():
    pos = np.array([0, 6, 12, 18, 24], dtype=np.int64)
    lin = tp.depth_potential(pos, 1.0)
    np.testing.assert_allclose(lin, tp.W_BLIND * pos)
    # Convex depth_power=1.6 preserves endpoints (0 and 24*W_BLIND) while weighting late blinds higher
    cvx = tp.depth_potential(pos, 1.6)
    assert cvx[0] == pytest.approx(0.0)
    assert cvx[-1] == pytest.approx(tp.W_BLIND * 24.0)
    early_step = cvx[1] - cvx[0]
    late_step = cvx[4] - cvx[3]
    assert late_step > 2.5 * early_step


def test_rich_runbook_metrics_and_cohorts():
    t = tp.new_totals()
    base = {
        "won": True, "ante": 9, "lost_to": "", "money": 20, "moves": 200, "refused": 0,
        "rerolls": 8, "skips": 0, "packs": 14, "vouchers": 2, "blinds_beaten": 23,
        "hands": [10] + [0] * 11, "bosses": [], "shops": [], "order": [0, 0, 0],
        "money_earned": 120, "money_spent": 104, "planets_used": 6, "tarots_used": 4,
        "spectrals_used": 1, "jokers_sold": 3, "eternals_bought": 1, "perishables_bought": 2,
        "rentals_bought": 1, "deck_size": 49, "enhanced_cards": 7, "edition_cards": 2,
        "seal_cards": 3, "hand_levels_gained": 8, "max_hand_level": 6,
    }
    tp.add_end(t, {**base, "bought": ["Blueprint", "Hologram"], "held": ["Blueprint", "Hologram"]})
    tp.add_end(t, {**base, "won": False, "ante": 5, "lost_to": "Big Blind", "money": 60,
                   "bought": ["Hallucination", "Bull"], "held": ["Hallucination", "Bull"],
                   "tarots_used": 18, "money_earned": 100, "money_spent": 44, "deck_size": 55})
    bd = tp.breakdown(t, [f"H{i}" for i in range(12)])
    pr = bd["per_run"]
    assert pr["money_earned"] == pytest.approx(110.0)
    assert pr["money_spent"] == pytest.approx(74.0)
    assert pr["spend_ratio"] == pytest.approx(148.0 / (220.0 + 8.0))
    assert pr["deck_size"] == pytest.approx(52.0)
    assert pr["max_hand_level"] == pytest.approx(6.0)
    assert pr["hand_levels_gained"] == pytest.approx(8.0)
    co = bd["cohorts"]
    assert co["excl_hallucination"]["runs"] == 1
    assert co["excl_hallucination"]["tarots_used"] == pytest.approx(4.0)
    assert co["hallucination"]["runs"] == 1
    assert co["hallucination"]["tarots_used"] == pytest.approx(18.0)
    assert co["excl_hoarders"]["money_at_end"] == pytest.approx(20.0)
    assert co["hoarders"]["money_at_end"] == pytest.approx(60.0)


def test_aura_and_slot_legality_masks_and_act_eval_parity():
    torch = pytest.importorskip("torch")
    e = tp.engine()
    aura_idx = list(e.CONSUMABLE_KEYS).index("c_aura")
    assert e.CONSUMABLE_SEL_LIMITS[aura_idx] == (1, 1)

    torch.manual_seed(7)
    model = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True, full_actions=True)
    model.eval()
    pp = tp.Parts(torch, model)
    lay = dict(model.lay)

    # Craft a single observation in Round phase with:
    # - 2 jokers: slot 0 Eternal, slot 1 non-Eternal (editionless)
    # - 2 hand cards: slot 0 Foil (edition != None), slot 1 Edition::None
    # - 2 consumables: slot 0 Judgement (unusable: 5/5 jokers), slot 1 Aura (usable!)
    x = torch.zeros((1, model.n_in), dtype=torch.float32)
    gs = lay["global"][0]
    x[0, gs + 1] = 1.0          # Phase::Round
    x[0, gs + 13] = 5.0 / 5.0   # joker_slots = 5
    x[0, gs + 14] = 2.0 / 2.0   # consumable_slots = 2
    x[0, gs + 17] = 5.0 / 5.0   # n_jokers = 5 (full!)
    js, _, jw = lay["jokers"]
    x[0, js + 0] = 1.0          # joker 0 present
    x[0, js + 2] = 1.0          # Edition::None
    x[0, js + 7] = 1.0          # Eternal!
    x[0, js + jw + 0] = 1.0     # joker 1 present
    x[0, js + jw + 2] = 1.0     # Edition::None (sellable!)
    hs, _, hw = lay["hand"]
    x[0, hs + 0] = 1.0          # card 0 present
    x[0, hs + 28] = 1.0         # card 0 Foil (NOT Edition::None)
    x[0, hs + hw + 0] = 1.0     # card 1 present
    x[0, hs + hw + 27] = 1.0    # card 1 Edition::None (valid Aura target!)
    cs, _, cw = lay["consumables"]
    judg_idx = list(e.CONSUMABLE_KEYS).index("c_judgement")
    x[0, cs + 0] = 1.0
    x[0, cs + 1 + judg_idx] = 1.0
    x[0, cs + cw + 0] = 1.0
    x[0, cs + cw + 1 + aura_idx] = 1.0

    # 1. SellJoker must mask out Eternal slot 0 and pick slot 1.
    legal_sell = torch.zeros((1, tp.N_KINDS), dtype=torch.bool)
    legal_sell[0, tp.SELL_JOKER] = True
    k, sl, to, cards, lp_act, _ = pp.act(x, legal_sell, greedy=True)
    assert int(sl.item()) == 1
    lp_ev, _, _ = pp.evaluate(x, legal_sell, k, sl, to, cards)
    assert abs(float(lp_act.item()) - float(lp_ev.item())) < 1e-5

    # 2. UseConsumable must mask out Judgement (jokers full) -> pick Aura (slot 1),
    #    and Aura must mask out Foil card 0 -> pick editionless card 1!
    legal_use = torch.zeros((1, tp.N_KINDS), dtype=torch.bool)
    legal_use[0, tp.USE_CONSUMABLE] = True
    k, sl, to, cards, lp_act, _ = pp.act(x, legal_use, greedy=True)
    assert int(sl.item()) == 1
    assert bool(cards[0, 1].item()) and not bool(cards[0, 0].item())
    lp_ev, _, _ = pp.evaluate(x, legal_use, k, sl, to, cards)
    assert abs(float(lp_act.item()) - float(lp_ev.item())) < 1e-5

    # 3. Shop Buy / OpenBooster / RedeemVoucher mask unaffordable or slot-blocked items.
    xs = torch.zeros((1, model.n_in), dtype=torch.float32)
    xs[0, gs + 3] = 1.0          # Phase::Shop
    xs[0, gs + 9] = 4.0 / 25.0   # money = $4
    xs[0, gs + 13] = 5.0 / 5.0   # joker_slots = 5
    xs[0, gs + 14] = 2.0 / 2.0   # consumable_slots = 2
    xs[0, gs + 17] = 5.0 / 5.0   # n_jokers = 5 (full!)
    ss, _, sw = lay["shop_row"]
    # Slot 0: non-Negative Joker costing $3 (blocked by full joker slots)
    xs[0, ss + 0] = 1.0
    xs[0, ss + sw - 1] = 3.0 / 5.0
    # Slot 1: Consumable costing $3 (affordable + consumable room!)
    xs[0, ss + sw + 1] = 1.0
    xs[0, ss + sw + sw - 1] = 3.0 / 5.0
    legal_buy = torch.zeros((1, tp.N_KINDS), dtype=torch.bool)
    legal_buy[0, tp.BUY] = True
    k, sl, to, cards, lp_act, _ = pp.act(xs, legal_buy, greedy=True)
    assert int(sl.item()) == 1
    lp_ev, _, _ = pp.evaluate(xs, legal_buy, k, sl, to, cards)
    assert abs(float(lp_act.item()) - float(lp_ev.item())) < 1e-5

    bs, _, bw = lay["boosters"]
    # Booster 0: $6 (unaffordable), Booster 1: $4 (affordable!)
    xs[0, bs + 0] = 1.0
    xs[0, bs + bw - 1] = 6.0 / 5.0
    xs[0, bs + bw + 0] = 1.0
    xs[0, bs + bw + bw - 1] = 4.0 / 5.0
    legal_bo = torch.zeros((1, tp.N_KINDS), dtype=torch.bool)
    legal_bo[0, tp.OPEN_BOOSTER] = True
    k, sl, to, cards, lp_act, _ = pp.act(xs, legal_bo, greedy=True)
    assert int(sl.item()) == 1
    lp_ev, _, _ = pp.evaluate(xs, legal_bo, k, sl, to, cards)
    assert abs(float(lp_act.item()) - float(lp_ev.item())) < 1e-5

    # 4. Exact float32 (act) vs float16 buf_x (evaluate) parity on exact boundary dollars ($5, $10, $20).
    for exact_m in (5.0, 10.0, 20.0):
        xb = xs.clone()
        xb[0, gs + 9] = exact_m / 25.0
        xb[0, bs + bw - 1] = exact_m / 5.0
        xb[0, bs + bw + bw - 1] = (exact_m + 1.0) / 5.0
        k, sl, to, cards, lp_act, _ = pp.act(xb, legal_bo, greedy=True)
        assert int(sl.item()) == 0
        lp_ev, _, _ = pp.evaluate(xb.half().float(), legal_bo, k, sl, to, cards)
        assert abs(float(lp_act.item()) - float(lp_ev.item())) < 1e-3


def test_to_moves_prepacked_bits_parity():
    rng = np.random.default_rng(13)
    n = 64
    kind = rng.integers(0, tp.N_KINDS, size=n, dtype=np.int64)
    slot = rng.integers(-1, 8, size=n, dtype=np.int64)
    to = rng.integers(-1, 8, size=n, dtype=np.int64)
    cards = rng.random((n, tp.MAX_HAND)) > 0.7
    bits = (cards.astype(np.uint64) << np.arange(tp.MAX_HAND, dtype=np.uint64)[None, :]).sum(1).astype(np.uint64)
    np.testing.assert_array_equal(tp.to_moves(kind, slot, to, cards), tp.to_moves(kind, slot, to, bits))


def test_critic_bf16_disjoint_step_cpu_fallback():
    torch = pytest.importorskip("torch")
    from balatro_meta.env import VecEnv

    torch.manual_seed(11)
    actor = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True,
                           full_actions=True, stage_head=True)
    critic = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True,
                            full_actions=True, stage_head=True)
    pp = tp.Parts(torch, actor, value_detached=True)
    env = VecEnv(8, seed=91, stake=8, threads=1, auto=True, skips=True, full_actions=True)
    x = torch.from_numpy(env.observe().copy())
    leg = torch.from_numpy(env.legal_kinds().copy())
    with torch.no_grad():
        kd, sl, tt, cd, lp, _ = pp.act(x, leg, greedy=True, skip_value=True)
    adv = torch.randn(8)
    ret = torch.rand(8, 2)
    sh = torch.zeros(8, dtype=torch.bool)
    st = torch.full((8,), 5, dtype=torch.int8)
    batch = (x.half(), leg, kd, sl, tt, cd, lp, adv, ret, sh, st)
    mb = torch.arange(8)
    m0 = tp.ppo_grads(torch, pp, batch, mb, 4, torch.device("cpu"), 0.15, 0.5, 0.001, False,
                      stage_coef=0.15, critic=critic, critic_bf16=False)
    actor.zero_grad(set_to_none=True)
    critic.zero_grad(set_to_none=True)
    m1 = tp.ppo_grads(torch, pp, batch, mb, 4, torch.device("cpu"), 0.15, 0.5, 0.001, False,
                      stage_coef=0.15, critic=critic, critic_bf16=True)
    for k in ("policy", "value", "entropy", "kl"):
        assert m0[k] == pytest.approx(m1[k], abs=1e-6)


def test_telemetry_book_roundtrip_and_scaling_summary():
    from balatro_meta.telemetry import TelemetryBook

    tb = TelemetryBook()
    tb.add({
        "won": True,
        "jokers_offered": ["Ride the Bus", "Green Joker", "Blueprint"],
        "bought": ["Ride the Bus", "Blueprint"],
        "vouchers_offered": ["Grabber", "Overstock"],
        "vouchers_bought": ["Grabber"],
        "consumables_sold": 1,
        "consumables_used_in_pack": 2,
        "held_stacks": [
            ("Ride the Bus", 0.0, 24.0, 1.0, 12),
            ("Hologram", 0.0, 0.0, 3.5, 10),
        ],
    })
    tb.add({
        "won": False,
        "jokers_offered": ["Ride the Bus", "Blueprint"],
        "bought": ["Ride the Bus"],
        "vouchers_offered": ["Grabber"],
        "vouchers_bought": [],
        "consumables_sold": 3,
        "consumables_used_in_pack": 0,
        "held_stacks": [
            ("Ride the Bus", 0.0, 8.0, 1.0, 4),
        ],
    })
    restored = TelemetryBook.from_state(tb.state())
    rep = restored.summarize(min_offered=1)
    assert rep["runs"] == 2
    assert rep["win_rate"] == pytest.approx(0.5)
    assert rep["consumables_sold_per_run"] == pytest.approx(2.0)
    assert rep["consumables_used_in_pack_per_run"] == pytest.approx(1.0)
    assert rep["jokers"]["Ride the Bus"]["offered"] == 2
    assert rep["jokers"]["Ride the Bus"]["bought"] == 2
    assert rep["jokers"]["Ride the Bus"]["buy_rate"] == pytest.approx(1.0)
    assert rep["jokers"]["Ride the Bus"]["win_rate"] == pytest.approx(0.5)
    assert rep["jokers"]["Blueprint"]["buy_rate"] == pytest.approx(0.5)
    assert rep["vouchers"]["Grabber"]["buy_rate"] == pytest.approx(0.5)
    rtb = rep["scaling_jokers"]["Ride the Bus"]
    assert rtb["held"] == 2
    assert rtb["mean_rounds"] == pytest.approx(8.0)
    assert rtb["mean_mult"] == pytest.approx(16.0)
    assert rtb["mult_per_round"] == pytest.approx(2.0)
    assert rtb["win_mean_mult"] == pytest.approx(24.0)
    holo = rep["scaling_jokers"]["Hologram"]
    assert holo["mean_x_mult"] == pytest.approx(3.5)
    assert holo["x_mult_gain_per_round"] == pytest.approx(0.25)


def test_expanded_telemetry_and_card_hygiene_masks():
    from balatro_meta.telemetry import TelemetryBook
    torch = pytest.importorskip("torch")
    e = tp.engine()

    # 1. Expanded native TelemetryBook (consumables, packs, tags, seals, joker_diag)
    tb = TelemetryBook()
    tb.add({
        "won": True,
        "consumables_used": ["Death", "Mercury"],
        "consumables_sold_kinds": ["The Tower"],
        "unused_consumables": [],
        "packs_opened_by_kind": [2, 1, 0, 1, 0],
        "packs_skipped_no_red_card": [0, 0, 0, 1, 0],
        "packs_skipped_red_card": [0, 0, 0, 0, 0],
        "tags_offered": [("Investment Tag", 1), ("Charm Tag", 1)],
        "tags_skipped": [("Investment Tag", 1)],
        "seals": [3, 1, 2, 0, 4, 0, 2, 0],
        "joker_diag": [1, 0, 0, 0, 0, 1, 0, 0],
    })
    tb.add({
        "won": False,
        "consumables_used": ["Death"],
        "consumables_sold_kinds": [],
        "unused_consumables": ["Justice"],
        "packs_opened_by_kind": [1, 0, 0, 0, 0],
        "packs_skipped_no_red_card": [0, 0, 0, 0, 0],
        "packs_skipped_red_card": [1, 0, 0, 0, 0],
        "tags_offered": [("Investment Tag", 1)],
        "tags_skipped": [],
        "seals": [0, 0, 1, 1, 0, 0, 0, 0],
        "joker_diag": [0, 0, 1, 2, 0, 0, 0, 3],
    })
    rep = TelemetryBook.from_state(tb.state()).summarize(min_offered=1)
    assert rep["consumables"]["Death"]["used"] == 2
    assert rep["consumables"]["Death"]["win_rate"] == pytest.approx(0.5)
    assert rep["consumables"]["Justice"]["unused_at_loss"] == 1
    assert rep["packs"]["Arcana"]["opened"] == 3
    assert rep["packs"]["Buffoon"]["skipped_no_red_card"] == 1
    assert rep["tags"]["Investment Tag"]["skip_rate"] == pytest.approx(0.5)
    assert rep["tags"]["Investment Tag"]["win_rate"] == pytest.approx(1.0)
    assert rep["seals"]["blue_held_clear"] == 3
    assert rep["seals"]["purple_discarded"] == 3
    assert rep["joker_diag"]["luchador_sold_on_boss"] == 1
    assert rep["joker_diag"]["obelisk_resets"] == 2

    # 2. Branchless refine_card_logits hygiene: Deja Vu avoids already-sealed card, The Sun avoids Hearts,
    #    Justice avoids already-Glass card, and act() == evaluate() log-prob parity holds!
    torch.manual_seed(11)
    model = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True, full_actions=True)
    model.eval()
    pp = tp.Parts(torch, model)
    lay = dict(model.lay)
    gs = lay["global"][0]
    hs, _, hw = lay["hand"]
    cs, _, _ = lay["consumables"]
    ckeys = list(e.CONSUMABLE_KEYS)

    for c_key, bad_col, good_col in (
        ("c_deja_vu", 33, 32),   # card 0 has Red Seal (33), card 1 has No Seal (32)
        ("c_sun", 15, 14),       # card 0 is Hearts (15), card 1 is Spades (14)
        ("c_justice", 22, 18),   # card 0 is Glass (22), card 1 is No Enh (18)
    ):
        x = torch.zeros((1, model.n_in), dtype=torch.float32)
        x[0, gs + 1] = 1.0  # Phase::Round
        x[0, gs + 14] = 1.0
        x[0, hs + 0] = 1.0
        x[0, hs + bad_col] = 1.0
        x[0, hs + hw + 0] = 1.0
        x[0, hs + hw + good_col] = 1.0
        x[0, cs + 0] = 1.0
        x[0, cs + 1 + ckeys.index(c_key)] = 1.0
        legal = torch.zeros((1, tp.N_KINDS), dtype=torch.bool)
        legal[0, tp.USE_CONSUMABLE] = True
        k, sl, to, cards, lp_act, _ = pp.act(x, legal, greedy=True)
        assert bool(cards[0, 1].item()) and not bool(cards[0, 0].item()), f"{c_key} must target card 1"
        lp_ev, _, _ = pp.evaluate(x, legal, k, sl, to, cards)
        assert abs(float(lp_act.item()) - float(lp_ev.item())) < 1e-5


def test_obelisk_and_ride_the_bus_mask_free_play_with_parity():
    import math
    torch = pytest.importorskip("torch")
    from balatro_meta import policy_schema as SCHEMA

    e = tp.engine()
    jkeys = list(e.JOKER_KEYS)
    torch.manual_seed(17)
    model = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True, full_actions=True)
    model.eval()
    pp = tp.Parts(torch, model)
    lay = dict(model.lay)
    gs = lay["global"][0]
    js, _, jw = lay["jokers"]
    cs, _, cw = lay["cands"]
    a, _ = model.spans["cands"]

    def make_state(j_key: str, xmult: float = 1.0, extra_joker: str | None = None):
        x = torch.zeros((1, model.n_in), dtype=torch.float32)
        x[0, gs + 1] = 1.0  # Phase::Round
        # Joker 0
        x[0, js + SCHEMA.JOKER_PRESENT] = 1.0
        x[0, js + SCHEMA.JOKER_ID_SCALAR] = (2 + jkeys.index(j_key)) / float(len(jkeys) + 2)
        x[0, js + SCHEMA.JOKER_XMULT_SLOG] = math.log1p(xmult)
        if extra_joker is not None:
            x[0, js + jw + SCHEMA.JOKER_PRESENT] = 1.0
            x[0, js + jw + SCHEMA.JOKER_ID_SCALAR] = (2 + jkeys.index(extra_joker)) / float(len(jkeys) + 2)
        # Candidate 0 (allowed scoring play) + Free Play at slot 8
        x[0, cs + SCHEMA.CAND_PRESENT] = 1.0
        x[0, cs + 8 * cw + SCHEMA.CAND_PRESENT] = 1.0
        x[0, cs + 8 * cw + SCHEMA.CAND_IS_FREE] = 1.0
        return x

    kd = torch.tensor([tp.PLAY], dtype=torch.long)
    sl_in = torch.zeros((1, model.n_tokens), dtype=torch.float32)
    sok_in = torch.zeros((1, model.n_tokens), dtype=torch.bool)
    sok_in[0, a] = True
    sok_in[0, a + 8] = True

    # 1. Scaled Obelisk (x1.4) masks Free Play; unscaled Obelisk (x1.0) keeps Free Play open.
    _, ok_ob_scaled = pp.refine_slot_logits(make_state("j_obelisk", 1.4), kd, sl_in, sok_in)
    assert bool(ok_ob_scaled[0, a].item()) and not bool(ok_ob_scaled[0, a + 8].item())
    _, ok_ob_base = pp.refine_slot_logits(make_state("j_obelisk", 1.0), kd, sl_in, sok_in)
    assert bool(ok_ob_base[0, a + 8].item())

    # 2. Active Ride the Bus masks Free Play; Pareidolia alongside Ride the Bus keeps Free Play open.
    _, ok_rtb = pp.refine_slot_logits(make_state("j_ride_the_bus"), kd, sl_in, sok_in)
    assert bool(ok_rtb[0, a].item()) and not bool(ok_rtb[0, a + 8].item())
    _, ok_rtb_par = pp.refine_slot_logits(make_state("j_ride_the_bus", extra_joker="j_pareidolia"), kd, sl_in, sok_in)
    assert bool(ok_rtb_par[0, a + 8].item())

    # 3. Exact act() / evaluate() parity under scaled Obelisk.
    x_ob = make_state("j_obelisk", 1.6)
    legal = torch.zeros((1, tp.N_KINDS), dtype=torch.bool)
    legal[0, tp.PLAY] = True
    k, sl, to, cards, lp_act, _ = pp.act(x_ob, legal, greedy=True)
    assert int(sl.item()) == 0
    lp_ev, _, _ = pp.evaluate(x_ob, legal, k, sl, to, cards)
    assert abs(float(lp_act.item()) - float(lp_ev.item())) < 1e-5


def test_policy_v2_sdpa_mask_invariance_act_eval_parity_and_ppo(tmp_path):
    from balatro_meta import ppo_step
    from balatro_meta.env import VecEnv

    torch = tp.need_torch()
    torch.manual_seed(42)
    actor = tp.build_model(
        torch, d=64, layers=2, heads=4, ff=160, discards=True, effects=True,
        full_actions=True, no_move_card=True, arch="v2",
    )
    critic = tp.build_model(
        torch, d=64, layers=2, heads=4, ff=160, discards=True, effects=True,
        full_actions=True, no_move_card=True, stage_head=True, arch="v2",
    )
    assert actor.arch == "v2" and actor.is_flat
    assert actor.n_tokens == 85  # 5 global semantic tokens + 80 object tokens

    # 1. Verify SDPA attn_mask polarity: perturbing absent hand tokens changes ctx by 0.0
    env = VecEnv(8, seed=123, stake=8, threads=2, auto=True, skips=True, full_actions=True)
    x_np = env.observe()
    leg_np = env.legal_kinds()
    x1 = torch.from_numpy(x_np.copy())
    leg = torch.from_numpy(leg_np.copy())
    hs, hn, hw = actor.lay["hand"]
    x2 = x1.clone()
    hand_v = x2[:, hs:hs + hn * hw].reshape(8, hn, hw)
    absent = hand_v[:, :, 0] <= 0.5
    assert bool(absent.any().item())
    hand_v[:, :, 1:][absent] = 999.0  # massive noise on absent slots only
    actor.eval()
    with torch.no_grad():
        h1, pres1, ctx1 = actor.encode(x1)
        h2, pres2, ctx2 = actor.encode(x2)
    assert torch.equal(pres1, pres2)
    assert float((ctx1 - ctx2).abs().max().item()) < 1e-5

    # 2. Verify bit-exact act() == evaluate() logp parity on real Gold Stake states
    pp = tp.Parts(torch, actor, value_detached=True)
    with torch.no_grad():
        k, sl, to, ca, lp_act, _ = pp.act(x1, leg, greedy=False)
        lp_ev, ent, _ = pp.evaluate(x1, leg, k, sl, to, ca)
    assert float((lp_act - lp_ev).abs().max().item()) < 1e-5
    assert bool((ent >= 0.0).all().item())

    # 3. Verify zero-sync PPO step with Disjoint V2 Critic and shop_uni_coef floor
    actor.train()
    critic.train()
    adv = torch.randn(8)
    ret = torch.randn(8, tp.N_VALUES)
    sh = torch.tensor([True, False] * 4)
    st = torch.tensor([0, 5, -1, 24, 3, -1, 10, 12], dtype=torch.int8)
    batch = (x1.half(), leg, k, sl, to, ca, lp_act, adv, ret, sh, st)
    got = ppo_step.ppo_grads(
        torch, pp, batch, torch.arange(8), micro=4, device=torch.device("cpu"),
        clip=0.2, value_coef=0.5, ent_coef=0.003, warm=False,
        shop_ent_mult=2.0, dual_clip=3.0, stage_coef=0.15, critic=critic,
        shop_uni_coef=0.0002,
    )
    assert abs(got["kl"]) < 1e-3
    assert actor.act_token_mlp[0].weight.grad is not None
    assert critic.stage_head[0].weight.grad is not None

    # 4. Save/load round-trip preserves arch="v2" and exact outputs
    ckpt = tmp_path / "v2_test.pt"
    tp.save(torch, ckpt, actor)
    loaded, _ = tp.load_model(torch, ckpt, torch.device("cpu"))
    assert loaded.arch == "v2" and loaded.is_flat
    actor.eval()
    loaded.eval()
    with torch.no_grad():
        _, _, c_a = actor.encode(x1)
        _, _, c_b = loaded.encode(x1)
    assert float((c_a - c_b).abs().max().item()) < 1e-6


def test_distill_teacher_flat_probs_exact():
    import distill_policy as dist_mod
    from balatro_meta.env import VecEnv

    torch = tp.need_torch()
    torch.manual_seed(7)
    t_m = tp.build_model(
        torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True,
        full_actions=True, no_move_card=True, arch="v1",
    )
    s_m = tp.build_model(
        torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True,
        full_actions=True, no_move_card=True, arch="v2",
    )
    t_m.eval()
    s_m.eval()
    pp_t = tp.Parts(torch, t_m)
    pp_s = tp.Parts(torch, s_m)
    env = VecEnv(8, seed=321, stake=8, threads=2, auto=True, skips=True, full_actions=True)
    x = torch.from_numpy(env.observe().copy())
    leg = torch.from_numpy(env.legal_kinds().copy())
    with torch.no_grad():
        _, pres, _ = s_m.encode(x)
        fok = pp_s.flat_legal_mask(x, pp_s.refine_legal(x, leg), pres)
        k, sl, _, _, _, _ = pp_s.act(x, leg, greedy=True, skip_value=True)
        pf, _, _, _, _ = dist_mod.teacher_flat_probs(torch, [(t_m, pp_t)], pp_s, x, leg, fok, k, sl)
    assert pf.shape == (8, s_m.n_flat)
    assert float((pf.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
    assert float((pf * (~fok).float()).abs().max().item()) == 0.0


def test_az_search_eos_lockstep_runs_cleanly(tmp_path):
    import az_search as az

    # 1. Exact deterministic top-K card-subset enumeration (1-card Seals and 2-card Death/Hanged Man)
    cl = np.array([2.5, 1.0, -0.5, 0.2, -3.0], dtype=np.float32)
    ok = np.array([True, True, True, True, False])
    fo = np.zeros(5, dtype=bool)
    top1 = az._exact_top_k_card_masks(cl, ok, fo, lo_i=1, hi_i=1, k_max=4)
    assert [m for m, _ in top1] == [1 << 0, 1 << 1, 1 << 3, 1 << 2]
    top2 = az._exact_top_k_card_masks(cl, ok, fo, lo_i=1, hi_i=2, k_max=4)
    # Best subset is {0,1} (3.5), then {0,3} (2.7), then {0} (2.5), then {0,2} (2.0)
    assert [m for m, _ in top2] == [(1 << 0) | (1 << 1), (1 << 0) | (1 << 3), 1 << 0, (1 << 0) | (1 << 2)]

    # 2. Full-legal wide macro Sequential Halving + EOS lockstep search
    torch = tp.need_torch()
    torch.manual_seed(11)
    dev = torch.device("cpu")
    actor = tp.build_model(
        torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True,
        full_actions=True, no_move_card=True, arch="v1",
    ).to(dev)
    critic = tp.build_model(
        torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True,
        full_actions=True, no_move_card=True, stage_head=True, arch="v1",
    ).to(dev)
    actor.eval()
    critic.eval()
    pp = tp.Parts(torch, actor)
    seeds = tp.eval_seeds(tp.engine(), 123456, 4)
    rec_dir = tmp_path / "rec"
    res = az.run_search(
        torch, actor, pp, critic, seeds, stake=8, threads=2, device=dev,
        envs_n=4, eval_mode="eos", phases="macro", wide_macro=True,
        max_wide_cands=8, screen_m=2, halve_k=3, top_k=3, target_k=4,
        m_copies=2, m_det=1, min_prob=0.05, min_margin=0.01, prior_coef=0.005,
        min_t=0.0, full_from_ante=0, shop_depth=2, round_solver_hands=0,
        sig_win=0.5, value_source="blend", micro=64, record_dir=str(rec_dir),
    )
    assert res["n"] == 4
    assert len(res["won_by_seed"]) == 4
    shards = list(rec_dir.glob("shard_*.npz"))
    assert len(shards) == 1
    d = np.load(shards[0])
    assert d["obs"].shape[0] == res["total_decisions"]
    assert d["obs"].dtype == np.float16

    # 3. End-to-end AlphaZero Iteration-1 PolicyV2 trainer loads recorded shards & saves loadable checkpoint
    import train_az_iter as tai

    out_dir = tmp_path / "az_iter_out"
    tr_res = tai.train_az_iteration(
        torch, rec_dir, out_dir, dev, arch="v2", width=32, layers=1, heads=2, ff=64,
        epochs=1, batch=64, micro=32, lr=1e-3, eval_runs=2, eval_base=123456, threads=2, seed=7,
    )
    assert (out_dir / "best.pt").exists()
    assert len(tr_res["history"]) == 1
    m_loaded, pp_loaded, _, _ = az.load_policy_and_critic(torch, out_dir / "best.pt", dev)
    assert m_loaded.arch == "v2" and pp_loaded is not None
