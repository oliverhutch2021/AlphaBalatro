"""The network that learns to play (scripts/train_policy.py): moves as its parts and back, card picks as a proper
distribution, acting and judging agreeing, the loop guard, and imitation, PPO (with resume) and evaluation end to end
on a small recording, on the CPU.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import train_policy as tp
import train_value as tv
from balatro_meta._engine import Game

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def moves(tmp_path_factory):
    """60 greedy runs, every move recorded (the teacher's are recorded the same way)."""
    if not shutil.which("cargo"):
        pytest.skip("cargo is not installed")
    d = tmp_path_factory.mktemp("moves") / "greedy"
    r = subprocess.run(["cargo", "run", "--release", "-q", "-p", "bm-core", "--example", "baseline", "--",
                        "--runs", "60", "--threads", "2", "--seed", "9", "--record-moves", str(d)],
                       cwd=ROOT, capture_output=True, text=True, check=False, timeout=900,
                       env={k: v for k, v in os.environ.items() if k != "BM_WATCH_DIR"})
    assert r.returncode == 0, r.stdout + r.stderr
    return d


def test_recorded_moves_are_what_was_played(moves):
    man = json.loads((moves / "manifest.json").read_text())
    assert man["input"] == "screen" and man["inputs"] == tp.engine().SCREEN_LEN and man["runs"] == 60
    data, mov = tp.load_moves(moves, None)
    assert mov.shape == (data.rows, 3)
    assert all((m[2] >> m[0]) & 1 for m in mov), "every move's kind was allowed"
    # A run's moves replay with the engine to the end the recording gives.
    runs = json.loads(next(moves.glob("chunk-*-runs.json")).read_text())
    first = runs[0]
    rows = np.flatnonzero(data.lab[:, tv.RUN] == first["run"])
    g = Game(first["seed"])
    for k, a in mov[rows, :2]:
        assert g.step(int(k), int(a))
    assert g.over and g.view()["won"] == first["won"]


def test_moves_go_to_parts_and_back(moves):
    _data, mov = tp.load_moves(moves, None)
    parts = tp.to_parts(mov[:, 0], mov[:, 1])
    assert np.array_equal(tp.to_moves(parts["kind"], parts["slot"], parts["to"], parts["cards"]),
                          mov[:, 1].astype(np.uint64))
    # Every kind of argument.
    kinds = np.array([tp.PLAY, tp.MOVE_JOKER, tp.SELL_JOKER, tp.USE_CONSUMABLE, tp.PACK_CHOOSE, tp.LEAVE_SHOP,
                      tp.DISCARD])
    args = np.array([0b10110, 3 | 1 << 8, 2, 1 | 0b11 << 8, 4 | 0b1 << 8, 0, 0b1001], np.uint64)
    p = tp.to_parts(kinds, args)
    assert list(p["slot"]) == [tp.FREE_SLOT, 3, 2, 1, 4, -1, tp.D_FREE]
    assert list(p["to"]) == [-1, 1, -1, -1, -1, -1, -1]
    assert list(np.flatnonzero(p["cards"][6])) == [0, 3]
    assert list(np.flatnonzero(p["cards"][0])) == [1, 2, 4] and list(np.flatnonzero(p["cards"][3])) == [0, 1]
    assert np.array_equal(tp.to_moves(p["kind"], p["slot"], p["to"], p["cards"]), args)


def test_card_picks_are_a_distribution():
    torch.manual_seed(3)
    for n, lo, hi in [(6, 1, 3), (5, 0, 5), (7, 2, 2)]:
        logits = torch.randn(1, n) * 2
        here = torch.ones(1, n, dtype=torch.bool)
        total = 0.0
        for bits in itertools.product([0, 1], repeat=n):
            if lo <= sum(bits) <= hi:
                cards = torch.tensor([bits], dtype=torch.bool)
                total += math.exp(float(tp.cards_logp(torch, logits, here, cards, torch.tensor([lo]),
                                                      torch.tensor([hi]))))
        assert abs(total - 1) < 1e-5, (n, lo, hi, total)
    # Sampled picks always fit their range; a forced card is always picked.
    logits = torch.randn(500, 8)
    here = torch.ones(500, 8, dtype=torch.bool)
    lo, hi = torch.full((500,), 1), torch.full((500,), 5)
    for greedy in (False, True):
        pick = tp.sample_cards(torch, logits, here, lo, hi, greedy)
        assert ((pick.sum(1) >= 1) & (pick.sum(1) <= 5)).all()
    # High logits (past float32 sigmoid saturation at ~16.6) must stay exact in log-space.
    hi_l = torch.tensor([[25.0, 25.0, 25.0, 25.0, 25.0, 25.0, -5.0, -5.0]])
    hi_here = torch.ones(1, 8, dtype=torch.bool)
    five = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    lp5 = float(tp.cards_logp(torch, hi_l, hi_here, five, torch.tensor([1]), torch.tensor([5])))
    assert abs(lp5 - (-math.log(6))) < 1e-4, f"high-logit cards_logp saturated: {lp5}"
    gen = torch.Generator().manual_seed(7)
    s5 = tp.sample_cards(torch, hi_l.expand(200, 8), hi_here.expand(200, 8),
                         torch.full((200,), 1), torch.full((200,), 5), False, gen)
    assert (s5.sum(1) == 5).all() and (s5[:, :6].sum(1) == 5).all()


def test_sampled_picks_follow_the_probabilities_they_are_scored_by():
    # PPO's ratio needs the moves drawn from the distribution cards_logp scores. Eight cards each at 0.99 with one to
    # five to pick: nearly every independent draw picks too many, and a resample-then-fill sampler then takes the
    # five likeliest almost always (95%, against about 1.8% each for 56 five-card picks).
    gen = torch.Generator().manual_seed(11)
    for p, lo, hi in [([0.99] * 8, 1, 5), ([0.5, 0.9, 0.1, 0.7, 0.3, 0.6], 2, 3), ([0.2] * 7, 1, 5)]:
        n, N = len(p), 60000
        logits = torch.logit(torch.tensor([p])).expand(N, n).contiguous()
        here = torch.ones(N, n, dtype=torch.bool)
        L, H = torch.full((N,), lo), torch.full((N,), hi)
        pick = tp.sample_cards(torch, logits, here, L, H, False, gen)
        assert ((pick.sum(1) >= lo) & (pick.sum(1) <= hi)).all()
        seen = torch.bincount((pick.long() * 2 ** torch.arange(n)).sum(1), minlength=1 << n).double() / N
        for k in range(1 << n):
            bits = [(k >> i) & 1 for i in range(n)]
            if not lo <= sum(bits) <= hi:
                assert seen[k] == 0
                continue
            want = math.exp(float(tp.cards_logp(torch, logits[:1], here[:1], torch.tensor([bits], dtype=torch.bool),
                                                L[:1], H[:1])))
            tol = 5 * math.sqrt(want * (1 - want) / N) + 2e-4
            assert abs(float(seen[k]) - want) < tol, (p, bits, float(seen[k]), want)
    # Cards not present are never picked, and a row whose few cards can't reach lo is filled with what there is.
    logits = torch.zeros(2, 6)
    here = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    pick = tp.sample_cards(torch, logits, here, torch.tensor([1, 2]), torch.tensor([2, 3]), False, gen)
    assert not (pick & ~here).any() and 1 <= int(pick[0].sum()) <= 2 and pick[1].tolist() == here[1].tolist()


def test_the_network_acts_as_it_judges(moves):
    torch.manual_seed(0)
    data, mov = tp.load_moves(moves, None)
    model = tp.build_model(torch, 32, 1, 2, 64)
    pp = tp.Parts(torch, model)
    rows = np.arange(min(400, data.rows))
    x = torch.from_numpy(data.dense(rows))
    legal = torch.from_numpy(((mov[rows, 2:3] >> np.arange(tp.N_KINDS)[None]) & 1).astype(bool))
    with torch.no_grad():
        kind, slot, to, cards, logp, _ = pp.act(x, legal)
        lp, ent, _ = pp.evaluate(x, legal, kind, slot, to, cards)
    assert torch.allclose(logp, lp, atol=1e-4) and torch.isfinite(ent).all()
    assert legal[torch.arange(len(rows)), kind].all() and not set(kind.tolist()) & set(tp.NEVER)
    # Picked cards are cards in hand; slots point at objects there.
    hand = x[:, 320:320 + 24 * 40].reshape(len(rows), 24, 40)[..., 0] > 0
    assert not (cards & ~hand).any()
    plays = torch.isin(kind, torch.tensor([tp.PLAY, tp.DISCARD]))
    assert ((cards.sum(1) >= 1) & (cards.sum(1) <= 5))[plays].all()
    # The teacher's own moves have a probability.
    parts = {k: torch.from_numpy(v[rows]) for k, v in tp.to_parts(mov[:, 0], mov[:, 1]).items()}
    with torch.no_grad():
        lp_t, _, _ = pp.evaluate(x, legal, parts["kind"], parts["slot"], parts["to"], parts["cards"])
    assert torch.isfinite(lp_t).all()


def test_the_guard_breaks_loops():
    g = tp.Guard(2)
    legal = np.zeros((2, tp.N_KINDS), bool)
    legal[:, [tp.BUY, tp.LEAVE_SHOP, tp.MOVE_JOKER]] = True
    g.after(np.array([tp.BUY, tp.BUY]), np.array([True, False]), np.array([False, False]))
    m = g.mask(legal)
    assert not m[0, tp.BUY] and m[1, tp.BUY], "a refused kind waits for a move that goes through"
    g.after(np.array([tp.LEAVE_SHOP, tp.BUY]), np.array([False, False]), np.array([False, False]))
    assert g.mask(legal)[0, tp.BUY]
    for _ in range(tp.FREE_STREAK):
        g.after(np.array([tp.MOVE_JOKER, tp.LEAVE_SHOP]), np.array([False, False]), np.array([False, False]))
    m = g.mask(legal)
    assert not m[0, tp.MOVE_JOKER] and m[1, tp.MOVE_JOKER] and m[0, tp.LEAVE_SHOP]


def test_a_minibatch_in_pieces_gives_the_same_gradients():
    """PPO works a big minibatch out a few positions at a time to fit in the GPU's memory; the gradients must be the
    ones the whole minibatch gives at once."""
    from balatro_meta.env import VecEnv

    torch.manual_seed(1)
    model = tp.build_model(torch, 32, 1, 2, 64)
    pp = tp.Parts(torch, model)
    env, guard = VecEnv(16, seed=4), tp.Guard(16)
    rows = []
    for _ in range(3):
        x = torch.from_numpy(env.observe().copy())
        legal = torch.from_numpy(guard.mask(env.legal_kinds()))
        with torch.no_grad():
            kind, slot, to, cards, logp, _ = pp.act(x, legal)
        rows.append((x, legal, kind, slot, to, cards, logp.float()))
        k = kind.numpy()
        env.step(k, tp.to_moves(k, slot.numpy(), to.numpy(), cards.numpy()))
    cols = [torch.cat(c) for c in zip(*rows, strict=True)]
    n = cols[0].shape[0]
    batch = (*cols, torch.randn(n), torch.randn(n, tp.N_VALUES))
    mb = torch.randperm(n)[:40]

    def grads(micro):
        model.zero_grad(set_to_none=True)
        got = tp.ppo_grads(torch, pp, batch, mb, micro, torch.device("cpu"), 0.2, 0.5, 0.003, warm=False)
        return got, [q.grad.clone() for q in model.parameters() if q.grad is not None]

    whole, g1 = grads(40)
    parts, g2 = grads(7)
    assert len(g1) == len(g2) > 0
    assert all(torch.allclose(x, y, atol=1e-6, rtol=1e-4) for x, y in zip(g1, g2, strict=True))
    assert all(abs(whole[k] - parts[k]) < 1e-5 for k in whole)
    assert abs(whole["kl"]) < 1e-4, "the network that played and the one learning are the same so far"
    # The value head alone: everything else keeps no gradient, so the optimizer leaves it as it is.
    tp.value_only(model)
    heads = {id(q) for q in model.value_head.parameters()}
    assert all((q.grad is not None) == (id(q) in heads) for q in model.parameters())


def test_a_move_with_nothing_to_point_at_is_judged_as_it_was_played():
    """A buy when no shop card shows as present, or moving the only joker: act() picks no slot or no target, and
    evaluate() must leave out the same terms, or the training sees a move it never made."""
    from balatro_meta.env import VecEnv

    torch.manual_seed(3)
    model = tp.build_model(torch, 32, 1, 2, 64)
    model.eval()
    pp = tp.Parts(torch, model)
    x = torch.from_numpy(VecEnv(32, seed=5).observe().copy())
    lay = model.lay
    for kind, group, keep in ((tp.BUY, "shop_row", 0), (tp.MOVE_JOKER, "jokers", 1)):
        xx = x.clone()
        s0, n, w = lay[group]
        g = xx[:, s0:s0 + n * w].reshape(len(xx), n, w)
        g[:, keep:, :3] = 0.0  # no shop card present; or a single joker
        if keep:
            g[:, 0, 0] = 1.0
        legal = torch.zeros(len(xx), tp.N_KINDS, dtype=torch.bool)
        legal[:, kind] = True
        with torch.no_grad():
            k, slot, to, cards, logp, _ = pp.act(xx, legal)
            lp, _, _ = pp.evaluate(xx, legal, k, slot, to, cards)
        assert (k == kind).all()
        assert torch.allclose(lp, logp, atol=1e-5), (kind, (lp - logp).abs().max())


def test_a_play_candidate_plays_its_cards_and_is_judged_as_played():
    """Lab #38 (play candidates): in a round the engine shows its best plays; a play that points at one plays exactly
    that candidate's cards with no card term in its probability, the free pick picks cards as before, and act() and
    evaluate() agree either way."""
    from balatro_meta.env import VecEnv

    torch.manual_seed(5)
    env = VecEnv(24, seed=6, auto=True, skips=False)
    lay = tp.layout()
    s0, n, w = lay["cands"]
    assert n == tp.PLAY_CANDS + 1
    for _ in range(4):  # into the first round
        legal = env.legal_kinds().astype(bool)
        k = np.where(legal[:, tp.SELECT_BLIND], tp.SELECT_BLIND, np.argmax(legal, 1))
        env.step(k, np.zeros(24, np.uint64))
    x = torch.from_numpy(env.observe().copy())
    cands = x[:, s0:s0 + n * w].reshape(24, n, w)
    in_round = cands[:, tp.FREE_SLOT, 0] > 0
    assert in_round.all(), "every run is in its first round"
    assert (cands[:, 0, 0] > 0).all(), "with a first candidate"
    model = tp.build_model(torch, 32, 1, 2, 64)
    model.eval()
    pp = tp.Parts(torch, model)
    legal = torch.zeros(24, tp.N_KINDS, dtype=torch.bool)
    legal[:, tp.PLAY] = True
    seen = set()
    for _ in range(6):
        with torch.no_grad():
            kind, slot, to, cards, logp, _ = pp.act(x, legal)
            lp, _, _ = pp.evaluate(x, legal, kind, slot, to, cards)
        assert (kind == tp.PLAY).all() and torch.allclose(lp, logp, atol=1e-4)
        for i in range(24):
            sl = int(slot[i])
            seen.add(sl == tp.FREE_SLOT)
            if sl < tp.FREE_SLOT:
                want = cands[i, sl, tp.CAND_CARDS:tp.CAND_CARDS + tp.MAX_HAND] > 0.5
                assert cands[i, sl, 0] > 0 and torch.equal(cards[i], want)
            else:
                assert sl == tp.FREE_SLOT and 1 <= int(cards[i].sum()) <= 5
    assert seen == {True, False}, "both candidates and the free pick are played"
    # Discards (smoke-3): a candidate throws exactly its token's cards, the free pick throws its own, and act()
    # agrees with evaluate().
    d0, dn, dw = lay["dcands"]
    assert dn == tp.DISCARD_CANDS + 1
    dc = x[:, d0:d0 + dn * dw].reshape(24, dn, dw)
    assert (dc[:, tp.D_FREE, 0] > 0).all() and (dc[:, 0, 0] > 0).all()
    dlegal = torch.zeros(24, tp.N_KINDS, dtype=torch.bool)
    dlegal[:, tp.DISCARD] = True
    dseen = set()
    for _ in range(6):
        with torch.no_grad():
            dk, ds, dt, dcards, dlogp, _ = pp.act(x, dlegal)
            dlp, _, _ = pp.evaluate(x, dlegal, dk, ds, dt, dcards)
        assert (dk == tp.DISCARD).all() and torch.allclose(dlp, dlogp, atol=1e-4)
        for i in range(24):
            sl = int(ds[i])
            dseen.add(sl == tp.D_FREE)
            if sl < tp.D_FREE:
                want = dc[i, sl, tp.DCAND_CARDS:tp.DCAND_CARDS + tp.MAX_HAND] > 0.5
                assert dc[i, sl, 0] > 0 and torch.equal(dcards[i], want)
            else:
                assert 1 <= int(dcards[i].sum()) <= 5
    assert dseen == {True, False}, "both discard candidates and the free throw are chosen"
    # The candidates' moves go through the engine.
    k = kind.numpy()
    _, _, _, refused, _ = env.step(k, tp.to_moves(k, slot.numpy(), to.numpy(), cards.numpy()))
    assert not refused.any()


def test_in_ppo_the_value_cannot_change_how_it_plays():
    from balatro_meta.env import VecEnv

    model = tp.build_model(torch, 32, 1, 2, 64)
    # The head's last layer starts at zero, which passes no gradient back at all; give it weights to test the wiring.
    torch.nn.init.normal_(model.value_head[-1].weight)
    x = torch.from_numpy(VecEnv(8, seed=2).observe().copy())
    legal = torch.ones(8, tp.N_KINDS, dtype=torch.bool)
    for detached in (False, True):
        pp = tp.Parts(torch, model, value_detached=detached)
        with torch.no_grad():
            k, slot, to, cards, _, _ = pp.act(x, legal)
        model.zero_grad(set_to_none=True)
        _, _, v = pp.evaluate(x, legal, k, slot, to, cards)
        ((v - 1) ** 2).mean().backward()  # (the head starts at zero, so v ** 2 would give no gradient at all)
        moved = {n for n, q in model.named_parameters() if q.grad is not None and q.grad.abs().sum() > 0}
        assert moved and all(n.startswith("value_head.") for n in moved) == detached, moved


def test_the_training_keeps_its_best_network_and_spots_a_collapse():
    judge = tp.judge_progress
    assert judge(None, 0.01, 3.0, 1999, 2000, 1.0) == "", "too few runs to judge"
    assert judge(None, 0.01, 3.0, 2000, 2000, 1.0) == "best"
    best = {"win": 0.27, "ante": 6.36, "update": 100}
    assert judge(best, 0.28, 6.2, 2000, 2000, 1.0) == "best"
    assert judge(best, 0.24, 6.1, 2000, 2000, 1.0) == "", "a bit worse is noise, not a collapse"
    assert judge(best, 0.193, 5.34, 2000, 2000, 1.0) == "collapse", "final ante a whole ante lower (update 110 on the PC)"
    assert judge(best, 0.12, 5.9, 2000, 2000, 1.0) == "collapse", "under half the best win rate"
    assert judge({"win": 0.03, "ante": 3.0, "update": 5}, 0.0, 2.5, 2000, 2000, 1.0) == "", "too low to halve"


def test_a_network_that_cannot_compile_trains_as_before():
    """If PyTorch can't compile the network on this machine, its encode stays plain PyTorch and says why."""
    from balatro_meta.env import VecEnv

    class NoCompiler:
        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def compile(*_a, **_k):
            raise RuntimeError("no C compiler here")

    model = tp.build_model(torch, 32, 1, 2, 64)
    x = torch.from_numpy(VecEnv(4, seed=1).observe().copy())
    with torch.no_grad():
        want = model.encode(x)[2]
    how = tp.compile_encode(NoCompiler(), model, torch.device("cpu"), x, 2)
    assert how.startswith("not compiled (RuntimeError: no C compiler here)")
    with torch.no_grad():
        assert torch.equal(model.encode(x)[2], want)
    assert all(q.grad is None for q in model.parameters())


def ending(won=False, ante=2, lost_to="Big Blind", bought=(), held=(), hands=None, **counts) -> dict:
    """A finished run as the engine's VecEnv.take_endings gives it."""
    end = {"won": won, "ante": 9 if won else ante, "lost_to": "" if won else lost_to, "money": 10, "held": list(held),
           "bought": list(bought), "moves": 100, "refused": 0, "rerolls": 0, "skips": 0, "packs": 1, "vouchers": 0,
           "blinds_beaten": 3, "hands": hands or [1, 2] + [0] * 10, "best_hand": 50.0}
    return {**end, **counts}


def test_the_run_book_counts_all_runs_the_latest_and_blocks():
    names = [f"Hand {i}" for i in range(12)]
    book = tp.RunBook(names, block_runs=2, now_runs=3)
    runs = [ending(bought=["Joker"], held=["Joker"]), ending(lost_to="The Wall", rerolls=4),
            ending(won=True, bought=["Blueprint"], held=["Blueprint", "Joker"]), ending(lost_to=tp.CUT),
            ending(won=True, held=["Blueprint"], money=40)]
    for i, r in enumerate(runs):
        book.add(r, seconds=10.0 * i)
    f = book.fields()
    assert f["lost_to"] == [["Big Blind", 1], ["The Wall", 1], [tp.CUT, 1]]
    assert f["jokers_bought"] == [["Blueprint", 1, 0.2], ["Joker", 1, 0.2]]
    assert f["jokers_in_wins"] == [["Blueprint", 2, 1.0], ["Joker", 1, 0.5]], "share of the wins holding it at the end"
    assert f["hands_played"] == [["Hand 0", 5], ["Hand 1", 10]] and f["per_run"]["rerolls"] == 0.8
    assert "runs" not in f and "win_rate" not in f, "the job's own counters say those"
    now = f["now"]
    assert (now["runs"], now["wins"], now["label"]) == (3, 2, "last 3 runs"), "the latest runs only"
    assert now["ante_hist"] == [0, 1, 0, 0, 0, 0, 0, 0, 2] and now["lost_to"] == [[tp.CUT, 1]]
    # Two blocks of two runs; the fifth run waits in the next one.
    i = {k: n for n, k in enumerate(f["block_fields"])}
    assert [b[i["end_runs"]] for b in f["blocks"]] == [2, 4] and [b[i["wins"]] for b in f["blocks"]] == [0, 1]
    assert f["blocks"][1][i["cut"]] == 1 and f["blocks"][1][i["end_seconds"]] == 30.0
    # Its state carries on in a checkpoint.
    again = tp.RunBook(names, book.state(), block_runs=99)
    again.add(ending(), seconds=50.0)
    assert again.fields()["blocks"][-1][i["end_runs"]] == 6 and again.total["runs"] == 6
    # Beyond MAX_BLOCKS, blocks merge in pairs and new blocks are twice as long.
    many = [[2 * (k + 1), float(k), 2, 1, 4, 10, 0, 1, 1, 0, 5, 0] for k in range(5)]
    merged = tp.merge_blocks(many)
    assert [b[0] for b in merged] == [4, 8, 10] and merged[0][2:4] == [4, 2] and merged[2] == many[4]


def test_imitate_ppo_and_eval_end_to_end(moves, tmp_path):
    def run(*args, env=None):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_policy.py"), *args, "--cpu",
                            "--width", "32", "--layers", "1"],
                           cwd=ROOT, capture_output=True, text=True, check=False, timeout=900,
                           env={**os.environ, **(env or {})})
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    run("imitate", "--data", str(moves), "--out", str(tmp_path / "imitate.pt"), "--report",
        str(tmp_path / "imitate.json"), "--epochs", "1", "--batch", "256")
    rep = json.loads((tmp_path / "imitate.json").read_text())
    assert rep["train_moves"] > 0 and 0 <= rep["history"][-1]["same_move"] <= 1
    watch = tmp_path / "watch"
    out = run("ppo", "--init", str(tmp_path / "imitate.pt"), "--dir", str(tmp_path / "ppo"), "--max-updates", "4",
              "--envs", "16", "--steps", "8", "--minibatch", "64", "--save-minutes", "0", "--value-warmup", "1",
              "--block-runs", "2", env={"BM_WATCH_DIR": str(watch)})
    assert "Done:" in out and (tmp_path / "ppo" / "latest.pt").exists() and (tmp_path / "ppo" / "best.pt").exists()
    assert "The network: compiled" in out or "The network: not compiled" in out, out
    first = torch.load(tmp_path / "ppo" / "latest.pt", weights_only=False)["state"]
    prog = json.loads((watch / "progress.json").read_text())
    assert prog["runs"] == first["stats"]["runs"] > 0 and prog["bot"] == "network (PPO)"
    # The live numbers break the runs down as the teacher's jobs do, for all runs and the latest, block by block.
    assert first["book"]["total"]["runs"] == first["stats"]["runs"], "every finished run is counted once"
    assert sum(n for _, n in prog["lost_to"]) == prog["runs"] - prog["wins"]
    assert {"moves", "jokers_bought", "packs", "money_at_end", "refused"} <= set(prog["per_run"])
    assert prog["now"]["runs"] == min(prog["runs"], tp.NOW_RUNS) and prog["now"]["label"].startswith("last ")
    assert len(prog["blocks"]) == prog["runs"] // 2 and prog["block_fields"] == list(tp.BLOCK_FIELDS)
    out = run("ppo", "--dir", str(tmp_path / "ppo"), "--max-updates", "7", "--envs", "16", "--steps", "8",
              "--minibatch", "64", "--block-runs", "2", "--no-compile")
    assert "Resuming" in out
    # The brake (S's default, lab #38) never throws a batch away: every minibatch is learned from, at a lower rate
    # after a breach.
    log = [json.loads(line) for line in (tmp_path / "ppo" / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 7 and all(r["learned_share"] == 1.0 and 0 < r["rate_share"] <= 1.0 for r in log)
    second = torch.load(tmp_path / "ppo" / "latest.pt", weights_only=False)["state"]
    assert first["updates"] == 4 and second["updates"] == 7 and second["stats"]["runs"] > first["stats"]["runs"]
    assert second["book"]["total"]["runs"] == second["stats"]["runs"], "a resumed run carries on counting"
    # Saved runs replay with the engine to their recorded end.
    for f in sorted((watch / "samples").glob("typical-*.json"))[:5]:
        s = json.loads(f.read_text())
        g = Game(s["seed"])
        for k, a in s["moves"]:
            assert g.step(k, a)
        assert g.over and (9 if g.view()["won"] else g.view()["ante"]) == s["ante"]
    # While the copied network's value warms up, how it plays doesn't change at all: only the value head learns.
    run("ppo", "--init", str(tmp_path / "imitate.pt"), "--dir", str(tmp_path / "warm"), "--max-updates", "2",
        "--envs", "16", "--steps", "8", "--minibatch", "64", "--value-warmup", "5", "--no-compile")
    before = torch.load(tmp_path / "imitate.pt", weights_only=False)["model"]
    after = torch.load(tmp_path / "warm" / "latest.pt", weights_only=False)["model"]
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed and all(k.startswith("value_head.") for k in changed), changed
    # A collapse (here: any fall at all counts) takes it back to its best network, learning more slowly, and after
    # too many it stops with the best network kept.
    out = run("ppo", "--init", str(tmp_path / "imitate.pt"), "--dir", str(tmp_path / "roll"), "--max-updates", "30",
              "--envs", "16", "--steps", "8", "--minibatch", "64", "--value-warmup", "0", "--judge-runs", "2",
              "--rollback-drop", "-100", "--max-rollbacks", "1", "--no-compile")
    assert "Back to that network; learning rate now x0.5." in out, out
    assert "stopping here, with its best network kept" in out and (tmp_path / "roll" / "best.pt").exists()
    rolled = torch.load(tmp_path / "roll" / "latest.pt", weights_only=False)["state"]
    assert rolled["rollbacks"] == 2 and rolled["lr_scale"] == 0.25
    run("eval", "--model", str(tmp_path / "ppo" / "best.pt"), "--runs", "10", "--envs", "4", "--seed", "1",
        "--out", str(tmp_path / "eval.json"))
    ev = json.loads((tmp_path / "eval.json").read_text())
    assert ev["kind"] == "baseline" and ev["done"] and ev["runs"] == 10 and len(ev["run_stages"]) == 10
    assert "?" not in ev["run_stages"] and sum(ev["ante_hist"]) == 10
    assert sum(n for _, n in ev["lost_to"]) == 10 - ev["wins"] and ev["now"]["runs"] == 10 and ev["per_run"]["moves"] > 0


def test_the_potential_pays_position_once_and_keeps_it_at_a_loss():
    """Lab #38 (B's test 1): the shaping is a function of the high-water mark of position and the round's progress,
    so an ante sent back (Hieroglyph) and played again pays nothing more; a lost run keeps its potential; time is
    counted by blinds."""
    z = np.zeros(1)
    f = np.zeros(1, bool)
    t = np.ones(1, bool)

    def walk(positions, gamma=1.0):
        high, phi, total = np.zeros(1, np.int64), np.zeros(1), 0.0
        for p in positions:
            r, g, high, phi = tp.shaped(high, phi, np.array([p]), z, t, f, f, gamma)
            total += float(r[0])
        return total, high
    straight, _ = walk([1, 2, 3, 4, 5, 6])
    back, high = walk([1, 2, 3, 4, 5, 6, 3, 4, 5, 6])
    assert abs(straight - 6 * tp.W_BLIND) < 1e-12 and abs(back - straight) < 1e-12 and high[0] == 6
    # A loss keeps the potential (the reward at the last step is not taken back).
    r, g, _, _ = tp.shaped(np.array([6]), np.array([6 * tp.W_BLIND]), np.array([6]), z, f, t, f, 0.98)
    assert abs(r[0] - (0.98 * 6 * tp.W_BLIND - 6 * tp.W_BLIND)) < 1e-12 and g[0] == 0.98
    # A move that ends nothing is not discounted; round progress counts at W_SCORE.
    r, g, _, phi = tp.shaped(np.array([3]), np.array([3 * tp.W_BLIND]), np.array([3]), np.array([0.5]), f, f, f, 0.98)
    assert g[0] == 1.0 and abs(r[0] - 0.5 * tp.W_SCORE) < 1e-12
    # A loss at 90% of the target keeps that round's progress in the end potential (B, lab #38).
    _, _, _, phi = tp.shaped(np.array([6]), np.array([6 * tp.W_BLIND]), np.array([6]), np.array([0.9]), f, t, f, 0.98)
    assert abs(phi[0] - (6 * tp.W_BLIND + 0.9 * tp.W_SCORE)) < 1e-12
    # A win pays 1 on top.
    r, _, _, _ = tp.shaped(np.array([23]), np.array([23 * tp.W_BLIND]), np.array([24]), z, t, t, t, 1.0)
    assert abs(r[0] - (1 + tp.W_BLIND)) < 1e-12


def test_the_guard_turns_skips_off_and_caps_a_shop():
    """Lab #38 (B's test 2 and the shop cap): no skip is offered beside Select Blind; after the cap only leaving."""
    g = tp.Guard(2, skips=False, shop_cap=3)
    blind = np.zeros((2, tp.N_KINDS), bool)
    blind[:, [tp.SELECT_BLIND, tp.SKIP_BLIND]] = True
    m = g.mask(blind)
    assert m[:, tp.SELECT_BLIND].all() and not m[:, tp.SKIP_BLIND].any()
    assert tp.Guard(2).mask(blind)[:, tp.SKIP_BLIND].all(), "skips stay when asked for"
    shop = np.zeros((2, tp.N_KINDS), bool)
    shop[:, [tp.BUY, tp.REROLL, tp.LEAVE_SHOP]] = True
    for _ in range(3):
        g.count_shop(shop, np.array([False, True]))
    m = g.mask(shop)
    assert list(np.flatnonzero(m[0])) == [tp.LEAVE_SHOP], "capped: only leaving"
    assert m[1, tp.BUY], "a run that ended starts its count again"
    g.count_shop(blind, np.array([False, False]))
    assert g.mask(shop)[0, tp.BUY], "leaving the shop resets the count"


def test_survival_and_the_held_out_seeds():
    """Lab #38 (B's rules): alive after each ante from the endings; the evaluator's and the exam's seeds are disjoint
    and a training engine told to reject them never starts a run on one."""
    hist = [10, 0, 0, 0, 0, 0, 0, 0, 30]  # 10 lost at ante 1, 30 won
    assert tp.survival(hist) == [0.75] * 8
    e = tp.engine()
    ev, ex = tp.eval_seeds(e, tp.EVAL_BASE, 500), tp.eval_seeds(e, tp.EXAM_BASE, 500)
    assert not set(ev) & set(ex)
    from balatro_meta.env import VecEnv
    env = VecEnv(4, seed=3, auto=True, skips=False)
    upcoming = set(env.seeds())
    env.reject_seeds(sorted(upcoming))
    assert not set(env.seeds()) & upcoming, "runs on a rejected seed start again on another"


def test_an_input_switched_on_later_loads_without_a_restart(monkeypatch, tmp_path):
    """B (lab #38): inputs only grow at the end of their part; a checkpoint loads into the wider network with the new
    columns' weights at zero, so play is unchanged until they move."""
    torch.manual_seed(0)
    small = tp.build_model(torch, 32, 1, 2, 64)
    tp.save(torch, tmp_path / "m.pt", small)
    lay = tp.layout()
    wider = dict(lay)
    # The learner block and the hand's cards each grow by 3 columns at their end (offsets shift after them).
    shift, out = 0, {}
    for name, (start, n, w) in sorted(lay.items(), key=lambda kv: kv[1][0]):
        grow = 3 if name in ("learner", "hand") else 0
        out[name] = (start + shift, n, w + grow)
        shift += n * grow
    monkeypatch.setattr(tp, "layout", lambda: out)
    big, _ = tp.load_model(torch, tmp_path / "m.pt", torch.device("cpu"))
    # The same position in both layouts: the new columns hold anything at all.
    x_small = torch.randn(4, max(s + n * w for s, n, w in lay.values()))
    x_big = torch.randn(4, max(s + n * w for s, n, w in out.values()))
    for name, (s, n, w) in lay.items():
        bs, _, bw = out[name]
        x_big[:, bs:bs + n * bw].view(4, n, bw)[..., :w] = x_small[:, s:s + n * w].view(4, n, w)
    with torch.no_grad():
        _, _, c1 = small.encode(x_small)
        _, _, c2 = big.encode(x_big)
    assert torch.allclose(c1, c2, atol=1e-5), "play unchanged until the new weights move"
    assert torch.allclose(small.value(c1), big.value(c2), atol=1e-5)


def test_the_two_heads_spread_and_beta():
    """Lab #38 (S's ruling 1, B's rule): each head's spread follows its returns and the head's outputs in returns
    stay the same when it changes; beta steps down with the win rate, never up, and a step is undone on a fall."""
    torch.manual_seed(1)
    model = tp.build_model(torch, 16, 1, 2, 32)
    sp = tp.Spread()
    cls = torch.randn(5, 16)
    before = model.value(cls) * torch.tensor(sp.sigma())
    sp.update(torch, model, torch.tensor([[[0.5, 2.0]]]).repeat(10, 4, 1))
    after = model.value(cls) * torch.tensor(sp.sigma())
    assert torch.allclose(before, after, atol=1e-5) and abs(sp.sigma()[1] - 2.0) < 1e-6
    ev = {"win_rate": 0.1, "run_stages": "YYAA"}
    assert tp.next_beta(1.0, None, ev)[0] == 1.0, "under 20%: 1"
    b, _ = tp.next_beta(1.0, None, {"win_rate": 0.6})
    assert abs(b - 0.5) < 1e-9
    assert tp.next_beta(0.5, None, {"win_rate": 0.3})[0] == 0.5, "never up"
    prev = {"win_rate": 0.6, "run_stages": "Y" * 400, "beta_before": 0.9}
    back, why = tp.next_beta(0.5, prev, {"win_rate": 0.5, "run_stages": "Y" * 300 + "A" * 100})
    assert back == 0.9 and "fell" in why


def test_the_value_heads_start_at_zero_and_a_growth_must_be_at_an_end(tmp_path):
    """B (lab #38): an untrained head adds no noise to the advantage; a widened load refuses growth that isn't at the
    end of its projection's input, and a checkpoint of an older input layout."""
    torch.manual_seed(2)
    m = tp.build_model(torch, 16, 1, 2, 32)
    assert torch.equal(m.value(torch.randn(3, 16)), torch.zeros(3, tp.N_VALUES))
    lay = dict(m.lay)
    tp.check_growth(lay, lay)
    first = tp.GLOBAL_PARTS[0]
    s, n, w = lay[first]
    with pytest.raises(ValueError, match="inside the global token"):
        tp.check_growth(lay, {**lay, first: (s, n, w + 1)})
    s, n, w = lay["learner"]
    tp.check_growth(lay, {**lay, "learner": (s, n, w + 4)})
    s, n, w = lay["hand"]
    tp.check_growth(lay, {**lay, "hand": (s, n, w + 2)})
    with pytest.raises(ValueError, match="changed"):
        tp.check_growth(lay, {**lay, "hand": (s, n + 1, w)})
    tp.save(torch, tmp_path / "m.pt", m)
    ck = torch.load(tmp_path / "m.pt", weights_only=False)
    ck["layout_version"] = 1
    torch.save(ck, tmp_path / "old.pt")
    with pytest.raises(SystemExit, match="layout version"):
        tp.load_model(torch, tmp_path / "old.pt", torch.device("cpu"))


def test_an_undone_beta_step_is_held():
    """B (lab #38): after a step is undone, beta stays until the win rate passes that step's level by 2 SE."""
    prev = {"win_rate": 0.6, "run_stages": "Y" * 400, "beta_before": 0.9}
    ev = {"win_rate": 0.5, "run_stages": "Y" * 300 + "A" * 100}
    beta, _ = tp.next_beta(0.5, prev, ev)
    assert beta == 0.9 and ev["hold"]["win"] == 0.6
    ev2 = {"win_rate": 0.62, "run_stages": "Y" * 248 + "A" * 152}
    assert tp.next_beta(beta, ev, ev2)[0] == 0.9, "held: not yet past 60% by 2 SE"
    ev3 = {"win_rate": 0.9}
    assert tp.next_beta(beta, {**ev2, "hold": ev["hold"]}, ev3)[0] < 0.9


def test_the_readouts_count_bosses_the_economy_and_the_order_gap():
    """Lab #38's readouts: each boss faced and lost to, the economy at each shop by ante, B's hand-order gap."""
    t = tp.new_totals()
    base = {"won": False, "ante": 2, "money": 3, "held": [], "bought": [], "moves": 10, "refused": 0, "rerolls": 1,
            "skips": 0, "packs": 0, "vouchers": 0, "blinds_beaten": 4, "hands": [0] * 12}
    tp.add_end(t, {**base, "lost_to": "The Wall", "bosses": ["The Hook", "The Wall"],
                   "shops": [[1, 10, 2, 1], [1, 30, 26, 0]], "order": [5, 1, 0]})
    tp.add_end(t, {**base, "lost_to": "Big Blind", "bosses": ["The Wall"], "shops": [[2, 8, 0, 3]],
                   "order": [3, 2, 1]})
    out = tp.readouts(t)
    assert out["bosses"]["faced"] == 3 and out["bosses"]["lost"] == 1
    assert out["bosses"]["by_boss"][0] == ["The Wall", 2, 1, 0.5]
    assert out["economy"][0] == {"ante": 1, "shops": 2, "money_open": 20.0, "money_left": 14.0, "rerolls": 0.5,
                                 "left_with_25": 0.5}
    assert out["hand_order"] == {"hands": 8, "another_order_scores_more": 0.375, "it_would_have_won": 0.125}
    # Totals saved before the readouts existed still read.
    old = tp.new_totals()
    tp.add_end(old, {**base, "lost_to": "Small Blind"})
    assert tp.readouts(old)["bosses"]["faced"] == 0 and "hand_order" not in tp.readouts(old)


def test_hidden_discard_candidates_leave_discards_to_the_card_head():
    """S, lab #38: with --no-discard-cands (smoke-2's recipe on the layout-4 code) a discard never names a candidate:
    its cards come from the card head, and act() agrees with evaluate()."""
    from balatro_meta.env import VecEnv

    torch.manual_seed(2)
    env = VecEnv(16, seed=4, auto=True, skips=False)
    for _ in range(4):
        legal = env.legal_kinds().astype(bool)
        k = np.where(legal[:, tp.SELECT_BLIND], tp.SELECT_BLIND, np.argmax(legal, 1))
        env.step(k, np.zeros(16, np.uint64))
    x = torch.from_numpy(env.observe().copy())
    model = tp.build_model(torch, 32, 1, 2, 64, discards=False)
    model.eval()
    assert model.cfg["discards"] is False
    pp = tp.Parts(torch, model)
    legal = torch.zeros(16, tp.N_KINDS, dtype=torch.bool)
    legal[:, tp.DISCARD] = True
    with torch.no_grad():
        kind, slot, to, cards, logp, _ = pp.act(x, legal)
        lp, _, _ = pp.evaluate(x, legal, kind, slot, to, cards)
    assert (slot == -1).all() and torch.allclose(lp, logp, atol=1e-4)
    assert ((cards.sum(1) >= 1) & (cards.sum(1) <= 5)).all()


def test_a_layout_3_checkpoint_loads_with_discards_hidden_and_plays_the_same(tmp_path):
    """Lab #38: smoke-2's checkpoints (layout 3, before the discard candidates) load on layout-4 code with the
    discard tokens hidden and the global token's group row moved on; the network computes what it computed, and the
    optimiser's state follows its parameters. (A replay of smoke-2's update 300 on 400 evaluator seeds against the
    code that trained it ended every seed the same.)"""
    from balatro_meta.env import VecEnv

    torch.manual_seed(3)
    m = tp.build_model(torch, 32, 1, 2, 64, discards=False)
    m.eval()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    env = VecEnv(8, seed=5, auto=True, skips=False)
    x = torch.from_numpy(env.observe().copy())
    m.train()
    h, _, c = m.encode(x)
    (h.mean() + c.mean()).backward()
    opt.step()
    m.eval()
    # A layout-3 checkpoint of the same network: no dcands projection, the group embedding without dcands' row.
    gi = tp.GROUPS.index("dcands")
    names = [n for n, _ in m.named_parameters()]
    old_names = [n for n in names if not n.startswith("proj.dcands.")]
    sd = {k: v for k, v in m.state_dict().items() if not k.startswith("proj.dcands.")}
    ge = sd["group_emb.weight"]
    sd["group_emb.weight"] = torch.cat([ge[:gi], ge[gi + 1:]], 0)
    o = opt.state_dict()
    st = {}
    for i, n in enumerate(names):
        if n in old_names and i in o["state"]:
            s = dict(o["state"][i])
            if n == "group_emb.weight":
                s = {k: torch.cat([v[:gi], v[gi + 1:]], 0) if torch.is_tensor(v) and v.dim() == 2 else v
                     for k, v in s.items()}
            st[old_names.index(n)] = s
    lay = {k: v for k, v in m.lay.items() if k != "dcands"}
    cfg = {k: v for k, v in m.cfg.items() if k != "discards"}
    p = tmp_path / "v3.pt"
    torch.save({"cfg": cfg, "model": sd, "layout": lay, "layout_version": 3,
                "opt": {"state": st, "param_groups": [dict(o["param_groups"][0], params=list(range(len(old_names))))]},
                "state": {"updates": 1}}, p)
    m2, ck = tp.load_model(torch, p, torch.device("cpu"))
    m2.eval()
    assert ck["upgraded_from"] == 3 and m2.discards is False and ck["cfg"]["discards"] is False
    with torch.no_grad():
        a1, _, b1 = m.encode(x)
        a2, _, b2 = m2.encode(x)
    nd = tp.DISCARD_CANDS + 1  # the hidden discard tokens come last: masked, their fresh projection is never read
    assert torch.allclose(b1, b2, atol=1e-6) and torch.allclose(a1[:, :-nd], a2[:, :-nd], atol=1e-6)
    legal = torch.ones(8, tp.N_KINDS, dtype=torch.bool)
    torch.manual_seed(1)
    r1 = tp.Parts(torch, m).act(x, legal, greedy=True)
    r2 = tp.Parts(torch, m2).act(x, legal, greedy=True)
    assert all(torch.equal(u, v) for u, v in zip(r1[:4], r2[:4])) and torch.allclose(r1[4], r2[4], atol=1e-5)
    opt2 = torch.optim.Adam(m2.parameters(), lr=1e-3)
    opt2.load_state_dict(ck["opt"])
    first = dict(m.named_parameters())
    checked = 0
    for n, q in m2.named_parameters():
        if n in old_names and first[n] in opt.state:
            assert torch.allclose(opt2.state[q]["exp_avg"], opt.state[first[n]]["exp_avg"]), n
            checked += 1
    assert checked > 10 and "group_emb.weight" in [n for n in old_names if first[n] in opt.state]


def test_one_outlier_neither_trips_the_brake_nor_drives_the_step():
    """B, lab #38 (smoke-2's updates 230-300): a single sampled move whose probability rose x10^6, with a negative
    advantage, tripped the brake by itself (the minibatch's mean KL) and dominated the gradient (an unclipped r*A).
    With the brake reading the clamped KL and the dual clip it does neither; the old reading still shows it."""
    from balatro_meta.env import VecEnv

    torch.manual_seed(7)
    n = 256
    env = VecEnv(n, seed=8, auto=True, skips=False)
    x = torch.from_numpy(env.observe().copy())
    legal = torch.from_numpy(tp.Guard(n, skips=False, shop_cap=tp.SHOP_CAP).mask(env.legal_kinds()))
    model = tp.build_model(torch, 32, 1, 2, 64)
    model.eval()
    pp = tp.Parts(torch, model)
    with torch.no_grad():
        kind, slot, to, cards, logp, _ = pp.act(x, legal)
    adv = torch.randn(n) * 0.1
    def batch_with(outlier: bool):
        flp, a = logp.clone(), adv.clone()
        if outlier:
            flp[0] = logp[0] - math.log(1e6)  # the play that acted gave this move a millionth of today's chance
            a[0] = -1.0
        return (x.half(), legal, kind, slot, to, cards, flp, a, torch.zeros(n, tp.N_VALUES), torch.zeros(n, dtype=torch.bool))
    def run(outlier, dual, ):
        model.zero_grad(set_to_none=True)
        model.train()
        got = tp.ppo_grads(torch, pp, batch_with(outlier), torch.arange(n), n, torch.device("cpu"), 0.2, 0.0, 0.0,
                           False, 1.0, dual)
        g = math.sqrt(sum(float((p.grad ** 2).sum()) for p in model.parameters() if p.grad is not None))
        return got, g
    clean, g0 = run(False, 3.0)
    fixed, g1 = run(True, 3.0)
    old, g2 = run(True, 0.0)
    assert fixed["kl_brake"] < 1.5 * 0.02 and old["kl"] > 1.5 * 0.02, (fixed["kl_brake"], old["kl"])
    assert fixed["outliers_round"] + fixed["outliers_shop"] >= 1
    assert g1 < 2 * g0 and g2 > 10 * g0, (g0, g1, g2)


def test_the_gpu_memory_cap_takes_a_device_without_an_index(monkeypatch):
    """Preflight on the PC (c5ea422): `set_per_process_memory_fraction` refused torch.device("cuda") (no index) and
    both full-size runs failed at their start. The cap now passes the current GPU's index."""
    seen = {}
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, d=None: seen.update(f=f, d=d))
    assert tp.cap_gpu_memory(torch, torch.device("cuda"), 0.92) == 0 and seen == {"f": 0.92, "d": 0}
    assert tp.cap_gpu_memory(torch, torch.device("cuda", 1), 0.9) == 1 and seen == {"f": 0.9, "d": 1}


def test_outliers_split_by_move_kind_and_the_early_stop():
    """S and B, lab #38: outliers counted by move kind (play or discard, by candidate or free pick, the rest), the
    free-pick shares, and S's early stop on a brake held down."""
    k = torch.tensor([tp.PLAY, tp.PLAY, tp.DISCARD, tp.DISCARD, tp.BUY, tp.PLAY])
    sl = torch.tensor([2, tp.FREE_SLOT, 0, tp.D_FREE, 1, -1])
    masks = dict(tp.outlier_masks(k, sl))
    assert masks["outliers_play_candidate"].tolist() == [True, False, False, False, False, False]
    assert masks["outliers_play_free"].tolist() == [False, True, False, False, False, True]
    assert masks["outliers_discard_candidate"].tolist() == [False, False, True, False, False, False]
    assert masks["outliers_discard_free"].tolist() == [False, False, False, True, False, False]
    assert masks["outliers_other"].tolist() == [False, False, False, False, True, False]
    assert tp.free_pick_shares(k, sl) == {"free_play_share": round(2 / 3, 4), "free_discard_share": 0.5}
    assert tp.rate_share_stop([1.0] * 19, 20, 0.5) is None
    assert tp.rate_share_stop([1.0] * 10 + [0.14] * 10, 20, 0.5) is None   # mean 0.57
    assert abs(tp.rate_share_stop([0.14] * 20, 20, 0.5) - 0.14) < 1e-9
    assert tp.rate_share_stop([0.14] * 20, 20, 0.0) is None


def test_item_effects_cover_every_engine_item_and_zero_init_preserves_output():
    """Fixed item-effect tables must cover all 150 jokers, 52 consumables and 32 vouchers, and start zero-projected."""
    from balatro_meta.env import VecEnv
    from balatro_meta.item_effects import build_effect_tables

    e = tp.engine()
    tabs = build_effect_tables(list(e.JOKER_KEYS), list(e.CONSUMABLE_KEYS), list(e.VOUCHER_KEYS))
    assert tabs["joker"].shape[0] == len(e.JOKER_KEYS) + 3
    assert tabs["consumable"].shape[0] == len(e.CONSUMABLE_KEYS)
    assert tabs["voucher"].shape[0] == len(e.VOUCHER_KEYS)
    assert (tabs["joker"][2:-1].sum(1) > 0).all(), "every joker has at least one mechanic tag"
    assert (tabs["consumable"].sum(1) > 0).all(), "every consumable has at least one mechanic tag"
    assert (tabs["voucher"].sum(1) > 0).all(), "every voucher has at least one mechanic tag"
    # Zero-initialized effect projections match effects=False given the same base weights.
    torch.manual_seed(17)
    m_off = tp.build_model(torch, 32, 1, 2, 64, effects=False)
    m_on = tp.build_model(torch, 32, 1, 2, 64, effects=True)
    m_on.load_state_dict(m_off.state_dict(), strict=False)
    m_off.eval()
    m_on.eval()
    x = torch.from_numpy(VecEnv(8, seed=9, auto=True, skips=False).observe().copy())
    with torch.no_grad():
        h0, _, c0 = m_off.encode(x)
        h1, _, c1 = m_on.encode(x)
    assert torch.allclose(h0, h1, atol=1e-6) and torch.allclose(c0, c1, atol=1e-6)


def test_zero_target_consumables_skip_card_head_and_targeted_ones_use_exact_bounds():
    """0-target consumables (e.g. Hermit/Planet) get lo=hi=0 (no card-head term); Death gets exact (2, 2)."""
    from balatro_meta.env import VecEnv

    e = tp.engine()
    m = tp.build_model(torch, 32, 1, 2, 64)
    pp = tp.Parts(torch, m)
    x = torch.from_numpy(VecEnv(2, seed=1, auto=True, skips=False).observe().copy())
    cs, cn, cw = m.lay["consumables"]
    cons = x[:, cs:cs + cn * cw].reshape(2, cn, cw)
    cons.zero_()
    hermit = list(e.CONSUMABLE_KEYS).index("c_hermit")
    death = list(e.CONSUMABLE_KEYS).index("c_death")
    cons[0, 0, 0] = 1.0
    cons[0, 0, 1 + hermit] = 1.0
    cons[1, 0, 0] = 1.0
    cons[1, 0, 1 + death] = 1.0
    lo, hi = pp.lo_hi(torch.tensor([tp.USE_CONSUMABLE, tp.USE_CONSUMABLE]), x, torch.tensor([0, 0]))
    assert lo.tolist() == [0, 2] and hi.tolist() == [0, 2]


def test_snapshot_restarts_resample_and_report_positions():
    """Ante-start snapshot restarts collect fresh ante-1 states when min_ante=1 and mark snapshot episodes."""
    from balatro_meta.env import VecEnv

    env = VecEnv(16, seed=7, auto=True, skips=False)
    env.set_snapshots(1.0, min_ante=1, max_ante=2, cap=32)
    assert not env.is_snapshot().any()
    saw_snap = False
    for _ in range(80):
        k, a = env.random_moves()
        env.step(k, a)
        if env.is_snapshot().any():
            saw_snap = True
            assert (env.positions_now() >= 0).all()
            break
    assert saw_snap, "expected at least one finished episode to restart from a snapshot"
