"""Fair-play Policy-Guided Lookahead Search ("AlphaZero" bridge) for Balatro Meta.

Combines a trained PPO policy + dual-head value network with 100% fair-play lookahead search on
high-leverage / uncertain decisions:

  1. Strict Fair Play: every branch runs on independent `Game.fair_copy(salt)` clones whose undrawn
     deck order, face-down cards/jokers, future RNG streams, and unseen vouchers are resampled.
     The search NEVER sees the true future deck or shops.
  2. Adaptive Triggering: trivial/high-confidence moves (top-1 policy prob >= `--conf-thresh`)
     execute in 0 lookahead. Uncertain decisions expand the top-K distinct policy moves (`--top-k`)
     across M fair copies (`--copies`), optionally rolling out D greedy policy plies (`--depth`)
     in a single batched forward pass per ply, and scoring leaves with the network's calibrated
     value heads (`sigma_win * V_win + w_depth * sigma_depth * V_depth`).
  3. Paired Benchmark (`--benchmark`): evaluates Zero-Search Greedy PPO vs Policy-Guided Fair-Copy
     Search on the exact same held-out seeds with paired CI and exact sign-test p-value.

Example:
    python scripts/policy_search.py \\
        --model models/policy/smoke-5/eval-000600.pt \\
        --runs 100 --top-k 4 --copies 4 --depth 1 --phases shop+pack --benchmark --cpu
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import compare_runs
import train_policy as tp


U64_MASK = 0xFFFFFFFFFFFFFFFF


def _mix_salt(*parts: int) -> int:
    s = 0x9E3779B97F4A7C15
    for p in parts:
        s = ((s ^ (p & U64_MASK)) * 0xBF58476D1CE4E5B9) & U64_MASK
    return s


@dataclass
class SearchConfig:
    top_k: int = 4
    copies: int = 4
    depth: int = 1
    conf_thresh: float = 0.85
    phases: str = "all"  # all | shop | shop+pack | round | boss
    prior_weight: float = 0.08
    depth_weight: float = 1.0
    skips: bool = True
    shop_cap: int = 40


def _phase_matches_from_legal(leg: np.ndarray, mode: str, game=None) -> bool:
    if mode == "all":
        return True
    in_shop = bool(leg[tp.LEAVE_SHOP])
    in_pack = bool(leg[tp.PACK_SKIP] or leg[tp.PACK_CHOOSE])
    in_blind_sel = bool(leg[tp.SELECT_BLIND] or leg[tp.SKIP_BLIND])
    in_round = bool(leg[tp.PLAY] or leg[tp.DISCARD])
    if mode == "shop":
        return in_shop
    if mode == "shop+pack":
        return in_shop or in_pack or in_blind_sel
    if mode == "round":
        return in_round
    if mode == "boss":
        if in_shop or in_pack:
            return True
        if in_round and game is not None:
            return (game.view().get("blinds") or {}).get("boss", {}).get("status") == "CURRENT"
        return False
    return True


def _extract_top_k_moves(torch, pp: tp.Parts, x_1, legal_1, k: int) -> tuple[list[tuple[int, int, float]], float]:
    """Extract up to `k` distinct legal `(kind, arg, prob)` candidate moves from the factored policy heads.

    Also returns `p1` (top-1 candidate probability) for adaptive search triggering."""
    m = pp.m
    dev = x_1.device
    with torch.no_grad():
        h, present, cls = m.encode(x_1)
        kl = m.kind_logits(cls, legal_1)
        k_probs = torch.softmax(kl[0], dim=-1)
        legal_idx = legal_1[0].nonzero(as_tuple=True)[0].tolist()
        if not legal_idx:
            return [], 1.0

        # Gather (kind, slot, to, prob) candidates across all legal move kinds
        raw: list[tuple[int, int, int, float]] = []
        for ki in legal_idx:
            pk = float(k_probs[ki].item())
            if pk < 1e-4:
                continue
            kt = torch.tensor([ki], dtype=torch.long, device=dev)
            if ki in tp.SLOT_GROUP:
                sl, sok = m.slot_logits(h, present, cls, kt)
                if not bool(sok.any().item()):
                    continue
                s_probs = torch.softmax(sl[0], dim=-1)
                start, length = m.spans[tp.SLOT_GROUP[ki]]
                # Take top slots within this kind (at most k)
                sub = s_probs[start:start + length]
                n_take = min(k, int(sok[0, start:start + length].sum().item()))
                if n_take <= 0:
                    continue
                vals, idxs = torch.topk(sub, k=n_take)
                for pv, si in zip(vals.tolist(), idxs.tolist()):
                    p = pk * float(pv)
                    if p < 1e-4:
                        continue
                    to_idx = -1
                    if ki in tp.HAS_TO:
                        slot_tok = torch.tensor([start + si], dtype=torch.long, device=dev)
                        tl, tok = m.to_logits(h, present, cls, kt, slot_tok)
                        if bool(tok.any().item()):
                            to_idx = int(tl[0].argmax().item()) - start
                    raw.append((ki, si, to_idx, p))
            else:
                raw.append((ki, -1, -1, pk))

        if not raw:
            # Fallback to greedy Parts.act
            kind, slot, to, cards, _, _ = pp.act(x_1, legal_1, greedy=True)
            k_i = int(kind[0].item())
            arg_i = int(tp.to_moves(kind.cpu().numpy(), slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())[0])
            return [(k_i, arg_i, 1.0)], 1.0

        raw.sort(key=lambda item: item[3], reverse=True)
        # Resolve concrete card masks for the top 2*k raw options and deduplicate by (kind, arg)
        seen: dict[tuple[int, int], float] = {}
        ordered: list[tuple[int, int, float]] = []
        for ki, si, ti, prob in raw[: max(k * 2, 8)]:
            kt = torch.tensor([ki], dtype=torch.long, device=dev)
            st = torch.tensor([si], dtype=torch.long, device=dev)
            if bool(pp.is_candidate(kt, st).item()):
                cards = pp.candidate_cards(x_1, kt, st)
            else:
                lo, hi = pp.lo_hi(kt, x_1, st)
                if int(hi[0].item()) > 0:
                    slot_tok = pp.slot_token(kt, st)
                    cl, here = m.card_logits(h, present, cls, kt, slot_tok, pp.forced(x_1))
                    if bool(here.any().item()):
                        cards = tp.sample_cards(torch, cl, here, lo, hi, greedy=True)
                    else:
                        cards = torch.zeros(1, tp.MAX_HAND, dtype=torch.bool, device=dev)
                else:
                    cards = torch.zeros(1, tp.MAX_HAND, dtype=torch.bool, device=dev)
            arg_i = int(tp.to_moves(
                np.array([ki], dtype=np.int64),
                np.array([si], dtype=np.int64),
                np.array([ti], dtype=np.int64),
                cards.cpu().numpy(),
            )[0])
            key = (ki, arg_i)
            if key in seen:
                continue
            seen[key] = prob
            ordered.append((ki, arg_i, prob))
            if len(ordered) >= k:
                break

        p1 = ordered[0][2] if ordered else 1.0
        return ordered, p1


def _combined_value(torch, model, x_batch, sig_win: float, sig_depth: float, depth_weight: float) -> np.ndarray:
    """Calibrated scalar state value from PPO's dual value head:
       V(s) = sig_win * V_win(s) + depth_weight * sig_depth * V_depth(s)."""
    with torch.no_grad():
        _, _, cls = model.encode(x_batch)
        v = model.value(cls).float().cpu().numpy()
    return v[:, tp.WIN] * sig_win + depth_weight * v[:, tp.DEPTH] * sig_depth


def _legal_for_game(game, skips: bool, shop_moves: int, shop_cap: int,
                    refused_kinds: set[int]) -> np.ndarray:
    leg = np.array(game.learner_kinds(True, skips), dtype=bool)
    if shop_moves >= shop_cap and leg[tp.LEAVE_SHOP]:
        leg[:] = False
        leg[tp.LEAVE_SHOP] = True
    for rk in refused_kinds:
        if 0 <= rk < len(leg):
            leg[rk] = False
    if not leg.any():
        leg = np.array(game.learner_kinds(True, skips), dtype=bool)
    return leg


def choose_move_search(torch, pp: tp.Parts, game, high: int, cfg: SearchConfig,
                       sig_win: float, sig_depth: float, salt_base: int,
                       shop_moves: int, refused_kinds: set[int]) -> tuple[int, int, bool]:
    """Choose one move for `game`, triggering fair-copy policy-guided search when uncertain.

    Returns `(kind, arg, searched)`.
    """
    dev = next(pp.m.parameters()).device
    discards = getattr(pp.m, "discards", True)
    obs = np.asarray(game.policy_obs(high, discards), dtype=np.float32)
    leg = _legal_for_game(game, cfg.skips, shop_moves, cfg.shop_cap, refused_kinds)
    x_1 = torch.from_numpy(obs[None, :]).to(dev)
    legal_1 = torch.from_numpy(leg[None, :]).to(dev)

    cands, p1 = _extract_top_k_moves(torch, pp, x_1, legal_1, cfg.top_k)
    if len(cands) <= 1 or p1 >= cfg.conf_thresh or cfg.copies <= 0:
        return cands[0][0], cands[0][1], False

    if not _phase_matches_from_legal(leg, cfg.phases, game):
        return cands[0][0], cands[0][1], False

    in_shop_root = bool(leg[tp.LEAVE_SHOP])
    # Build K * M fair-copied branches (100% fair play: hidden deck/RNG resampled on every copy)
    branches = []  # (cand_idx, game_copy, b_high, b_shop_moves, terminal_val | None)
    valid_cands = []
    for ci, (ki, arg_i, prob) in enumerate(cands):
        # Quick feasibility check on one fair copy first so refused moves are dropped cleanly
        probe = game.fair_copy(_mix_salt(salt_base, ci + 1, 0))
        if not probe.step(ki, arg_i):
            continue
        valid_cands.append((ci, ki, arg_i, prob))
        probe.auto_step(cfg.skips)
        b_high = max(high, probe.position)
        b_sm = shop_moves + 1 if in_shop_root else 0
        term = _terminal_value(probe, sig_win, sig_depth, cfg.depth_weight)
        branches.append([len(valid_cands) - 1, probe, b_high, b_sm, term])
        for m_i in range(1, cfg.copies):
            g_c = game.fair_copy(_mix_salt(salt_base, ci + 1, m_i))
            if not g_c.step(ki, arg_i):
                continue
            g_c.auto_step(cfg.skips)
            branches.append([
                len(valid_cands) - 1,
                g_c,
                max(high, g_c.position),
                b_sm,
                _terminal_value(g_c, sig_win, sig_depth, cfg.depth_weight),
            ])

    if not valid_cands:
        return cands[0][0], cands[0][1], False
    if len(valid_cands) == 1:
        _, ki, arg_i, _ = valid_cands[0]
        return ki, arg_i, False

    # Batched greedy policy rollouts for `cfg.depth` additional plies across all live branches
    for _ply in range(cfg.depth):
        live = [b for b in branches if b[4] is None]
        if not live:
            break
        obs_b = np.stack([np.asarray(b[1].policy_obs(b[2], discards), dtype=np.float32) for b in live], axis=0)
        leg_b = np.stack([_legal_for_game(b[1], cfg.skips, b[3], cfg.shop_cap, set()) for b in live], axis=0)
        xb = torch.from_numpy(obs_b).to(dev)
        lb = torch.from_numpy(leg_b).to(dev)
        with torch.no_grad():
            kind_t, slot_t, to_t, cards_t, _, _ = pp.act(xb, lb, greedy=True)
        k_np = kind_t.cpu().numpy()
        a_np = tp.to_moves(k_np, slot_t.cpu().numpy(), to_t.cpu().numpy(), cards_t.cpu().numpy())
        for bi, (b, ki, ai) in enumerate(zip(live, k_np, a_np)):
            g_c = b[1]
            in_shop = bool(leg_b[bi, tp.LEAVE_SHOP])
            if not g_c.step(int(ki), int(ai)):
                # Fallback if greedy rollout move refused: leave shop or terminate branch valuation here
                if in_shop and g_c.step(tp.LEAVE_SHOP, 0):
                    g_c.auto_step(cfg.skips)
                else:
                    continue
            else:
                g_c.auto_step(cfg.skips)
            b[2] = max(b[2], g_c.position)
            b[3] = b[3] + 1 if in_shop else 0
            b[4] = _terminal_value(g_c, sig_win, sig_depth, cfg.depth_weight)

    # Evaluate all remaining live leaves in ONE batched forward pass
    live = [b for b in branches if b[4] is None]
    if live:
        obs_b = np.stack([np.asarray(b[1].policy_obs(b[2], discards), dtype=np.float32) for b in live], axis=0)
        vals = _combined_value(torch, pp.m, torch.from_numpy(obs_b).to(dev), sig_win, sig_depth, cfg.depth_weight)
        for b, val in zip(live, vals):
            b[4] = float(val)

    # Aggregate mean fair-copy Q-value per candidate + small policy prior regularizer
    sums = [0.0] * len(valid_cands)
    cnts = [0] * len(valid_cands)
    for ci, _, _, _, val in branches:
        sums[ci] += float(val)
        cnts[ci] += 1

    best_score = -1e18
    best_move = (valid_cands[0][1], valid_cands[0][2])
    for idx, (_, ki, arg_i, prob) in enumerate(valid_cands):
        q = sums[idx] / max(cnts[idx], 1)
        score = q + cfg.prior_weight * math.log(max(prob, 1e-6))
        if score > best_score:
            best_score = score
            best_move = (ki, arg_i)
    return best_move[0], best_move[1], True


def _terminal_value(game, sig_win: float, sig_depth: float, depth_weight: float) -> float | None:
    if not game.over:
        return None
    v = game.view()
    won = bool(v.get("won"))
    if won:
        return tp.WIN_REWARD + depth_weight * (tp.W_BLIND * 24.0)
    # Loss: 0 win reward, depth return is 0 future blinds from here
    return 0.0


def play_one_seed(torch, pp: tp.Parts, e, seed: str, cfg: SearchConfig,
                  sig_win: float, sig_depth: float, use_search: bool, seed_idx: int) -> dict:
    """Play a single seed to completion with either zero-search PPO or fair-copy policy-guided search."""
    game = e.Game(seed, 1)
    game.auto_step(cfg.skips)
    high = game.position
    moves = 0
    searched = 0
    shop_moves = 0
    refused_kinds: set[int] = set()
    discards = getattr(pp.m, "discards", True)
    dev = next(pp.m.parameters()).device

    while not game.over and moves < tp.MAX_MOVES:
        in_shop_now = bool(game.learner_kinds(True, cfg.skips)[tp.LEAVE_SHOP])
        if use_search:
            ki, ai, did_search = choose_move_search(
                torch, pp, game, high, cfg, sig_win, sig_depth,
                salt_base=_mix_salt(seed_idx + 1, moves),
                shop_moves=shop_moves, refused_kinds=refused_kinds,
            )
            if did_search:
                searched += 1
        else:
            obs = np.asarray(game.policy_obs(high, discards), dtype=np.float32)
            leg = _legal_for_game(game, cfg.skips, shop_moves, cfg.shop_cap, refused_kinds)
            with torch.no_grad():
                kind, slot, to, cards, _, _ = pp.act(
                    torch.from_numpy(obs[None, :]).to(dev),
                    torch.from_numpy(leg[None, :]).to(dev),
                    greedy=True,
                )
            ki = int(kind[0].item())
            ai = int(tp.to_moves(kind.cpu().numpy(), slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())[0])

        ok = game.step(ki, ai)
        moves += 1
        if ok:
            refused_kinds.clear()
            game.auto_step(cfg.skips)
            high = max(high, game.position)
            shop_moves = shop_moves + 1 if in_shop_now else 0
        else:
            refused_kinds.add(ki)
            if len(refused_kinds) >= 6:
                break

    v = game.view()
    won = bool(v.get("won"))
    ante = 9 if won else min(max(int(v.get("ante", 1)), 1), 8)
    pos = 24 if won else min(max(int(game.position), 0), 23)
    return {
        "seed": seed,
        "won": won,
        "ante": ante,
        "stage": chr(65 + pos),
        "moves": moves,
        "searched": searched,
    }


def _summarise_runs(rows: list[dict], elapsed: float) -> dict:
    n = max(len(rows), 1)
    wins = sum(1 for r in rows if r["won"])
    lo, hi = tp.wilson(wins, n)
    hist = [0] * 9
    for r in rows:
        hist[r["ante"] - 1] += 1
    mean_ante = sum(r["ante"] for r in rows) / n
    tot_moves = sum(r["moves"] for r in rows)
    tot_search = sum(r["searched"] for r in rows)
    return {
        "runs": n,
        "wins": wins,
        "win_rate": wins / n,
        "win_ci": [lo, hi],
        "mean_ante": round(mean_ante, 3),
        "survival_pct": [round(100.0 * s, 2) for s in tp.survival(hist)],
        "moves_per_run": round(tot_moves / n, 1),
        "search_trigger_pct": round(100.0 * tot_search / max(tot_moves, 1), 1),
        "ms_per_run": round(1000.0 * elapsed / n, 1),
        "elapsed_s": round(elapsed, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="trained PPO policy checkpoint (.pt)")
    ap.add_argument("--runs", type=int, default=100, help="number of held-out seeds to play (default 100)")
    ap.add_argument("--top-k", type=int, default=4, help="max policy candidates expanded per searched turn")
    ap.add_argument("--copies", type=int, default=4, help="fair-copied rollouts per candidate move")
    ap.add_argument("--depth", type=int, default=1, help="additional greedy policy plies per rollout (default 1)")
    ap.add_argument("--conf-thresh", type=float, default=0.85, help="skip search when top-1 policy prob >= this")
    ap.add_argument("--phases", choices=("all", "shop", "shop+pack", "round", "boss"), default="shop+pack",
                    help="which phases trigger lookahead search (default shop+pack)")
    ap.add_argument("--prior-weight", type=float, default=0.08, help="policy log-prob tie-breaker weight")
    ap.add_argument("--depth-weight", type=float, default=1.0, help="weight on depth value head relative to win head")
    ap.add_argument("--benchmark", action="store_true", help="also run zero-search PPO on identical seeds for A/B diff")
    ap.add_argument("--exam", action="store_true", help="use EXAM_BASE seeds instead of EVAL_BASE")
    ap.add_argument("--no-skips", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="force CPU inference (safe while GPU is training)")
    ap.add_argument("--torch-threads", type=int, default=4, help="PyTorch CPU intra-op threads (default 4)")
    ap.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    a = ap.parse_args(argv)

    torch = tp.need_torch()
    if a.cpu and a.torch_threads > 0:
        torch.set_num_threads(a.torch_threads)
    device = tp.device_of(torch, a.cpu)
    e = tp.engine()
    if not hasattr(e.Game, "fair_copy") or not hasattr(e.Game, "policy_obs"):
        print("Error: installed balatro_meta._engine lacks Game.fair_copy / Game.policy_obs. "
              "Rebuild bm-py (make build) or run with PYTHONPATH pointing to a fresh wheel.", file=sys.stderr)
        return 2

    model, ck = tp.load_model(torch, a.model, device)
    model.eval()
    pp = tp.Parts(torch, model, value_detached=True)
    spread_state = (ck.get("state") or {}).get("spread")
    spread = tp.Spread(state=spread_state)
    sig_win, sig_depth = spread.sigma()
    # When a checkpoint has no spread saved (older eval.pt), fall back to standard return scale (WIN=1.0, DEPTH=0.25)
    if spread_state is None:
        sig_win, sig_depth = 1.0, 0.25

    cfg = SearchConfig(
        top_k=a.top_k, copies=a.copies, depth=a.depth, conf_thresh=a.conf_thresh,
        phases=a.phases, prior_weight=a.prior_weight, depth_weight=a.depth_weight,
        skips=not a.no_skips,
    )
    base = tp.EXAM_BASE if a.exam else tp.EVAL_BASE
    seeds = tp.eval_seeds(e, base, a.runs)

    print(f"Policy-Guided Fair-Copy Search | model={a.model} | runs={a.runs} | "
          f"K={cfg.top_k}, M={cfg.copies}, D={cfg.depth}, conf<{cfg.conf_thresh}, phases={cfg.phases} | "
          f"sigma=({sig_win:.3f}, {sig_depth:.3f})", flush=True)

    t0 = time.time()
    search_rows = []
    for i, s in enumerate(seeds):
        search_rows.append(play_one_seed(torch, pp, e, s, cfg, sig_win, sig_depth, use_search=True, seed_idx=i))
        if (i + 1) % max(1, a.runs // 5) == 0 or i + 1 == a.runs:
            w = sum(r["won"] for r in search_rows)
            ma = sum(r["ante"] for r in search_rows) / len(search_rows)
            print(f"  [search {i + 1:4d}/{a.runs}] won={100 * w / len(search_rows):5.2f}%  "
                  f"ante={ma:.2f}  ({time.time() - t0:.1f}s)", flush=True)
    s_sum = _summarise_runs(search_rows, time.time() - t0)

    report: dict = {
        "kind": "policy_search",
        "model": tp.shown(a.model),
        "seed_base": base,
        "config": cfg.__dict__,
        "sigma": [round(sig_win, 4), round(sig_depth, 4)],
        "search": s_sum,
    }

    if a.benchmark:
        t1 = time.time()
        base_rows = [
            play_one_seed(torch, pp, e, s, cfg, sig_win, sig_depth, use_search=False, seed_idx=i)
            for i, s in enumerate(seeds)
        ]
        b_sum = _summarise_runs(base_rows, time.time() - t1)
        report["zero_search"] = b_sum
        # Paired stats
        sa = [r["stage"] for r in base_rows]
        sb = [r["stage"] for r in search_rows]
        wa = [r["won"] for r in base_rows]
        wb = [r["won"] for r in search_rows]
        only_a = sum(x and not y for x, y in zip(wa, wb))
        only_b = sum(y and not x for x, y in zip(wa, wb))
        n = len(seeds)
        diff = (only_b - only_a) / n
        se = math.sqrt(max((only_a + only_b) / n - diff * diff, 0.0) / n)
        pval = compare_runs.sign_test(only_b, only_a + only_b)
        ba = [compare_runs.LETTERS.index(c) for c in sa]
        bb = [compare_runs.LETTERS.index(c) for c in sb]
        bd = sum(y - x for x, y in zip(ba, bb)) / n
        report["paired_gain"] = {
            "win_rate_diff": diff,
            "win_rate_diff_ci": [diff - 1.96 * se, diff + 1.96 * se],
            "only_zero_search_won": only_a,
            "only_search_won": only_b,
            "p_value": pval,
            "blinds_diff": bd,
        }
        print("\n== Paired Benchmark (Fair-Copy Search vs Zero-Search PPO) ==")
        print(f"  Zero-search PPO : {100 * b_sum['win_rate']:5.2f}% won | ante {b_sum['mean_ante']:.2f} | "
              f"{b_sum['ms_per_run']:.0f} ms/run")
        print(f"  Fair-copy search: {100 * s_sum['win_rate']:5.2f}% won | ante {s_sum['mean_ante']:.2f} | "
              f"{s_sum['ms_per_run']:.0f} ms/run (triggered {s_sum['search_trigger_pct']:.1f}% of moves)")
        print(f"  Paired delta    : {100 * diff:+.2f} pp "
              f"(95% CI {100 * (diff - 1.96 * se):+.2f} to {100 * (diff + 1.96 * se):+.2f}, p = {pval:.3g}) | "
              f"{bd:+.3f} blinds/run | split +{only_b}/-{only_a}")

    if a.out:
        tp.write_json(a.out, report)
        print(f"Wrote search report: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
