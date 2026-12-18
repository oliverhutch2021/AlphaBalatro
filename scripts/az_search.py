"""AlphaBalatro Fair-Play Neural Search (Batched CRN Lookahead + Disjoint Critic).

100% fair play: every candidate branch is forked via `VecEnv.fork_fair`
(`bm_core::observe::fair_copy`), which resamples the unseen deck order, future
shops, packs, boss blinds, and RNG streams BEFORE applying the candidate move.
All candidates for a given decision share the exact same `M` fair salts
(Common Random Numbers), canceling ~90% of Balatro RNG variance.

Supports:
- Uncertainty-gated search (only searches when a runner-up action has prob >= --min-prob).
- Both PolicyV1 (w256) and PolicyV2 (w384) checkpoints.
- Three leaf evaluation modes:
    * `rollout`: full-run fair-copy Monte Carlo rollouts to Win/Loss (zero critic bias).
    * `critic`:  roll forward `--lookahead-blinds` blinds (or `--lookahead-steps` steps)
                 and evaluate surviving leaves with the checkpoint's Disjoint Critic V(s).
    * `hybrid`:  `critic` lookahead for ante < `--full-from-ante`, `rollout` for late antes.
- Macro-only (`Shop`/`Pack`/`BlindSelect`), Round-only, or Both (`--phases`).
- Paired zero-search greedy comparison on the exact same seeds with McNemar p-value.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))

import train_policy as tp  # noqa: E402
from balatro_meta.env import VecEnv  # noqa: E402


PHASE_BLIND_SELECT = 0
PHASE_ROUND = 1
PHASE_ROUND_EVAL = 2
PHASE_SHOP = 3
PHASE_PACK = 4
PHASE_GAME_OVER = 5


def two_sided_sign_p(k_plus: int, k_minus: int) -> float:
    n = k_plus + k_minus
    if n == 0:
        return 1.0
    m = min(k_plus, k_minus)
    log_half = -n * math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    p_tail = 0.0
    for i in range(m + 1):
        p_tail += math.exp(lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half)
    return min(1.0, 2.0 * p_tail)


def wilson_ci95(wins: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_policy_and_critic(torch, ckpt_path: Path, device):
    """Load actor `Parts` and optional disjoint critic from a checkpoint."""
    model, ck = tp.load_model(torch, ckpt_path, device)
    model.eval()
    pp = tp.Parts(torch, model)

    critic = None
    if isinstance(ck, dict) and ck.get("critic") is not None:
        cfg = dict(ck.get("critic_cfg") or ck["cfg"])
        cfg.setdefault("effects", False)
        cfg.setdefault("full_actions", False)
        cfg.setdefault("no_move_card", False)
        cfg.setdefault("stage_head", True)
        cfg.setdefault("arch", "v1")
        critic = tp.build_model(torch, **cfg).to(device)
        tp.load_widened(torch, critic, ck["critic"])
        critic.eval()
    return model, pp, critic


def critic_win_prob(torch, critic, model, x_t) -> np.ndarray:
    """Return estimated win probability in [0, 1] for batch `x_t`."""
    net = critic if critic is not None else model
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, _, cls = net.encode(x_t)
        v_raw = net.value(cls)
        v = (v_raw[:, 0] if v_raw.dim() == 2 else v_raw).float().clamp(0.0, 1.0)
    return v.cpu().numpy()


def _decode_candidate_move(
    torch,
    pp: tp.Parts,
    h,
    present,
    cls,
    x_t,
    kind_t,
    slot_t,
    has_slot_t,
) -> tuple[np.ndarray, np.ndarray]:
    """Given `(kind, slot)` tensors of shape `(B,)`, decode greedy `(to, cards)` and return `(k_np, args_np)`."""
    m = pp.m
    span_start, _, has_to_table = pp._tables(x_t.device)
    slot_tok = pp.slot_token(kind_t, slot_t)
    tl, tok = m.to_logits(h, present, cls, kind_t, slot_tok)
    has_to = has_to_table[kind_t] & tok.any(1)
    tt = tl.argmax(1)
    to = torch.where(has_to, tt - span_start[kind_t], -1)
    lo, hi = pp.lo_hi(kind_t, x_t, slot_t)
    cand = pp.is_candidate(kind_t, slot_t) & has_slot_t
    has_cards = (hi > 0) & ~cand
    cl, here = m.card_logits(h, present, cls, kind_t, slot_tok, pp.forced(x_t) & has_cards[:, None])
    cl, here = pp.refine_card_logits(x_t, kind_t, slot_t, cl, here)
    has_cards = has_cards & here.any(1)
    cards = tp.sample_cards(torch, cl, here & has_cards[:, None], lo, hi, greedy=True) & has_cards[:, None]
    cards = torch.where(cand[:, None], pp.candidate_cards(x_t, kind_t, slot_t), cards)
    k_np = kind_t.cpu().numpy().astype(np.int64)
    args_np = tp.to_moves(k_np, slot_t.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())
    return k_np, args_np


def propose_batch_candidates(
    torch,
    pp: tp.Parts,
    x_t,
    leg_t,
    phases_buf: np.ndarray,
    active_idx: np.ndarray,
    phases_mode: str,
    top_k: int,
    min_prob: float,
    round_samples: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, bool, list[tuple[int, int, float]]]]]:
    """Single-encode greedy action + uncertainty-gated top-K candidates for `active_idx`.
    Works identically for both `PolicyV2` (`is_flat=True`) and `PolicyV1` (`is_flat=False`).
    Returns `(def_k_all, def_args_all, search_jobs)`.
    """
    m = pp.m
    B = x_t.shape[0]
    span_start, has_slot_table, _ = pp._tables(x_t.device)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        leg_ref = pp.refine_legal(x_t, leg_t)
        h, present, cls = m.encode(x_t)

        is_flat = bool(getattr(m, "is_flat", False))
        if is_flat:
            flat_ok = pp.flat_legal_mask(x_t, leg_ref, present)
            fl = m.flat_logits(h, cls, flat_ok).float()
            f_probs = torch.softmax(fl, dim=-1)
            k_top = min(top_k + 2, fl.shape[1])
            top_p, top_fidx = torch.topk(f_probs, k=k_top, dim=-1)
            def_fidx = top_fidx[:, 0]
            def_k_t = m.flat_kind[def_fidx]
            def_s_t = m.flat_slot[def_fidx]
            def_hs_t = m.flat_is_slot[def_fidx]
            def_k_np, def_args_np = _decode_candidate_move(
                torch, pp, h, present, cls, x_t, def_k_t, def_s_t, def_hs_t
            )
            top_p_np = top_p.cpu().numpy()
            top_fidx_np = top_fidx.cpu().numpy()
            flat_kind_np = m.flat_kind.cpu().numpy()
            flat_slot_np = m.flat_slot.cpu().numpy()
            flat_hs_np = m.flat_is_slot.cpu().numpy()
        else:
            kl = m.kind_logits(cls, leg_ref).float()
            k_probs = torch.softmax(kl, dim=-1)
            def_k_t = kl.argmax(1)
            sl, sok = m.slot_logits(h, present, cls, def_k_t)
            sl, sok = pp.refine_slot_logits(x_t, def_k_t, sl, sok)
            def_hs_t = has_slot_table[def_k_t] & sok.any(1)
            st = torch.where(def_hs_t, sl.argmax(1), 0)
            def_s_t = torch.where(def_hs_t, st - span_start[def_k_t], -1)
            def_k_np, def_args_np = _decode_candidate_move(
                torch, pp, h, present, cls, x_t, def_k_t, def_s_t, def_hs_t
            )
            k_probs_np = k_probs.cpu().numpy()
            sl_probs = torch.softmax(sl.float(), dim=-1)

        search_jobs: list[tuple[int, bool, list[tuple[int, int, float]]]] = []

        # Helper to decode a batch of alternative (env_b, kind, slot, has_slot, prob)
        alt_env: list[int] = []
        alt_k: list[int] = []
        alt_s: list[int] = []
        alt_hs: list[bool] = []
        alt_p: list[float] = []
        alt_is_round: list[bool] = []

        want_macro = phases_mode in ("macro", "both")
        want_round = phases_mode in ("round", "both")

        if is_flat:
            for b in active_idx:
                bi = int(b)
                ph = int(phases_buf[bi])
                is_round = ph == PHASE_ROUND
                if is_round and not want_round:
                    continue
                if (not is_round) and (not want_macro or ph not in (PHASE_BLIND_SELECT, PHASE_SHOP, PHASE_PACK)):
                    continue
                added = 0
                for r in range(1, k_top):
                    if added >= top_k - 1:
                        break
                    pr = float(top_p_np[bi, r])
                    if pr < min_prob:
                        break
                    fi = int(top_fidx_np[bi, r])
                    alt_env.append(bi)
                    alt_k.append(int(flat_kind_np[fi]))
                    alt_s.append(int(flat_slot_np[fi]))
                    alt_hs.append(bool(flat_hs_np[fi]))
                    alt_p.append(pr)
                    alt_is_round.append(is_round)
                    added += 1
        else:
            # V1: collect runner-up slots of the winning kind AND runner-up kinds with prob >= min_prob
            sl_top_p, sl_top_tok = torch.topk(sl_probs, k=min(top_k + 1, sl_probs.shape[1]), dim=-1)
            sl_top_p_np = sl_top_p.cpu().numpy()
            sl_top_tok_np = sl_top_tok.cpu().numpy()
            span_start_np = span_start.cpu().numpy()
            has_slot_np = has_slot_table.cpu().numpy()
            def_hs_np = def_hs_t.cpu().numpy()
            def_s_np = def_s_t.cpu().numpy()

            # Runner-up kinds that need slot decoding
            rk_envs: list[int] = []
            rk_kinds: list[int] = []
            rk_probs: list[float] = []
            rk_rounds: list[bool] = []

            for b in active_idx:
                bi = int(b)
                ph = int(phases_buf[bi])
                is_round = ph == PHASE_ROUND
                if is_round and not want_round:
                    continue
                if (not is_round) and (not want_macro or ph not in (PHASE_BLIND_SELECT, PHASE_SHOP, PHASE_PACK)):
                    continue
                dk = int(def_k_np[bi])
                pk_def = float(k_probs_np[bi, dk])
                # Same-kind runner-up slots
                if def_hs_np[bi]:
                    for r in range(sl_top_tok_np.shape[1]):
                        tok_i = int(sl_top_tok_np[bi, r])
                        s_i = tok_i - int(span_start_np[dk])
                        if s_i == int(def_s_np[bi]) or s_i < 0:
                            continue
                        pr = pk_def * float(sl_top_p_np[bi, r])
                        if pr >= min_prob:
                            alt_env.append(bi)
                            alt_k.append(dk)
                            alt_s.append(s_i)
                            alt_hs.append(True)
                            alt_p.append(pr)
                            alt_is_round.append(is_round)
                # Runner-up kinds
                order_k = np.argsort(-k_probs_np[bi])
                for kk in order_k:
                    kk_i = int(kk)
                    if kk_i == dk:
                        continue
                    pr_k = float(k_probs_np[bi, kk_i])
                    if pr_k < min_prob:
                        break
                    rk_envs.append(bi)
                    rk_kinds.append(kk_i)
                    rk_probs.append(pr_k)
                    rk_rounds.append(is_round)

            if rk_envs:
                idx_t = torch.tensor(rk_envs, dtype=torch.long, device=x_t.device)
                kk_t = torch.tensor(rk_kinds, dtype=torch.long, device=x_t.device)
                sl2, sok2 = m.slot_logits(h[idx_t], present[idx_t], cls[idx_t], kk_t)
                sl2, sok2 = pp.refine_slot_logits(x_t[idx_t], kk_t, sl2, sok2)
                hs2 = has_slot_table[kk_t] & sok2.any(1)
                sp2 = torch.softmax(sl2.float(), dim=-1)
                best_p2, best_tok2 = sp2.max(dim=-1)
                hs2_np = hs2.cpu().numpy()
                best_p2_np = best_p2.cpu().numpy()
                best_tok2_np = best_tok2.cpu().numpy()
                for j in range(len(rk_envs)):
                    bi = rk_envs[j]
                    kk_i = rk_kinds[j]
                    if hs2_np[j]:
                        s_i = int(best_tok2_np[j]) - int(span_start_np[kk_i])
                        pr = rk_probs[j] * float(best_p2_np[j])
                        if s_i >= 0 and pr >= min_prob:
                            alt_env.append(bi)
                            alt_k.append(kk_i)
                            alt_s.append(s_i)
                            alt_hs.append(True)
                            alt_p.append(pr)
                            alt_is_round.append(rk_rounds[j])
                    else:
                        alt_env.append(bi)
                        alt_k.append(kk_i)
                        alt_s.append(-1)
                        alt_hs.append(False)
                        alt_p.append(rk_probs[j])
                        alt_is_round.append(rk_rounds[j])

        # Decode all proposed alternatives in one batched GPU call
        per_env: dict[int, tuple[bool, list[tuple[float, int, int]]]] = {}
        if alt_env:
            idx_t = torch.tensor(alt_env, dtype=torch.long, device=x_t.device)
            ak_t = torch.tensor(alt_k, dtype=torch.long, device=x_t.device)
            as_t = torch.tensor(alt_s, dtype=torch.long, device=x_t.device)
            ahs_t = torch.tensor(alt_hs, dtype=torch.bool, device=x_t.device)
            ak_np, aargs_np = _decode_candidate_move(
                torch, pp, h[idx_t], present[idx_t], cls[idx_t], x_t[idx_t], ak_t, as_t, ahs_t
            )
            for j, bi in enumerate(alt_env):
                ck = int(ak_np[j])
                ca = int(aargs_np[j])
                if ck == int(def_k_np[bi]) and ca == int(def_args_np[bi]):
                    continue
                if bi not in per_env:
                    per_env[bi] = (alt_is_round[j], [])
                per_env[bi][1].append((alt_p[j], ck, ca))

        # Optional extra round candidates via policy sampling (catches distinct card subsets when kind/cand is tied)
        if want_round and round_samples > 0:
            r_active = [int(b) for b in active_idx if phases_buf[b] == PHASE_ROUND]
            if r_active:
                r_idx_t = torch.tensor(r_active, dtype=torch.long, device=x_t.device)
                x_r = x_t[r_idx_t]
                leg_r = leg_t[r_idx_t]
                for _ in range(round_samples):
                    sk, ss, sto, sc, _, _ = pp.act(x_r, leg_r, greedy=False, skip_value=True)
                    sk_np = sk.cpu().numpy().astype(np.int64)
                    sa_np = tp.to_moves(sk_np, ss.cpu().numpy(), sto.cpu().numpy(), sc.cpu().numpy())
                    for j, bi in enumerate(r_active):
                        ck = int(sk_np[j])
                        ca = int(sa_np[j])
                        if ck == int(def_k_np[bi]) and ca == int(def_args_np[bi]):
                            continue
                        if bi not in per_env:
                            per_env[bi] = (True, [])
                        per_env[bi][1].append((min_prob, ck, ca))

        for bi, (is_round, raw_alts) in per_env.items():
            # Deduplicate keeping highest prob
            best_by_move: dict[tuple[int, int], float] = {}
            for pr, ck, ca in raw_alts:
                key = (ck, ca)
                if pr > best_by_move.get(key, -1.0):
                    best_by_move[key] = pr
            ranked = sorted(best_by_move.items(), key=lambda kv: kv[1], reverse=True)
            chosen: list[tuple[int, int, float]] = [(int(def_k_np[bi]), int(def_args_np[bi]), 1.0)]
            for (ck, ca), pr in ranked[: max(0, top_k - 1)]:
                chosen.append((ck, ca, pr))
            if len(chosen) >= 2:
                search_jobs.append((bi, is_round, chosen))

    return def_k_np, def_args_np, search_jobs


def evaluate_pool(
    torch,
    pp: tp.Parts,
    model,
    critic,
    pool,
    device,
    eval_mode: str,
    slot_antes: np.ndarray,
    full_from_ante: int = 5,
    lookahead_blinds: int = 1,
    lookahead_steps: int = 40,
    max_steps: int = 550,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate every slot in `pool` and return `(value_score, won_bool, refused_init)`."""
    n = pool.n
    obs_len = tp.engine().OBS_LEN
    done = np.zeros(n, dtype=np.uint8)
    won = np.zeros(n, dtype=np.uint8)
    phase = np.zeros(n, dtype=np.uint8)
    ante = np.zeros(n, dtype=np.int32)
    pos = np.zeros(n, dtype=np.int32)
    blinds = np.zeros(n, dtype=np.int32)
    refused = np.zeros(n, dtype=np.uint8)
    pool.status_into(done, won, phase, ante, pos, blinds, refused)
    refused_init = refused.astype(bool).copy()

    if eval_mode == "rollout":
        need_full = np.ones(n, dtype=bool)
    elif eval_mode == "critic":
        need_full = np.zeros(n, dtype=bool)
    else:  # hybrid
        need_full = slot_antes >= full_from_ante

    guard = tp.Guard(n, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)
    obs_buf = np.empty((n, obs_len), dtype=np.float32)
    leg_buf = np.empty((n, tp.N_KINDS), dtype=np.uint8)

    steps_limit = max_steps if need_full.any() else lookahead_steps
    for step in range(steps_limit):
        if step < lookahead_steps:
            want_step = (done == 0) & (need_full | (blinds < lookahead_blinds))
        else:
            want_step = (done == 0) & need_full
        active = np.flatnonzero(want_step)
        m = len(active)
        if m == 0:
            break
        idx_list = active.tolist()
        obs_view = obs_buf[:m]
        leg_view = leg_buf[:m]
        pool.obs_into_active(idx_list, obs_view)
        pool.legal_kinds_into_active(idx_list, leg_view)
        leg_bool = leg_view.astype(bool)
        shop_capped = (guard.shop_moves[active] >= tp.SHOP_CAP) & (
            leg_bool[:, tp.LEAVE_SHOP] | leg_bool[:, tp.PACK_SKIP]
        )
        if shop_capped.any():
            leave_mask = np.zeros(tp.N_KINDS, dtype=bool)
            leave_mask[[tp.LEAVE_SHOP, tp.PACK_SKIP]] = True
            leg_bool[shop_capped] &= leave_mask

        x_t = torch.from_numpy(obs_view).to(device, non_blocking=True)
        leg_t = torch.from_numpy(leg_bool).to(device, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            kind, slot, to, cards, _, _ = pp.act(x_t, leg_t, greedy=True, skip_value=True)
        k_np = kind.cpu().numpy().astype(np.int64)
        args_np = tp.to_moves(k_np, slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())
        pool.step_active(idx_list, k_np, args_np)
        in_shop = leg_bool[:, tp.LEAVE_SHOP] | leg_bool[:, tp.PACK_SKIP]
        pool.status_into(done, won, phase, ante, pos, blinds, refused)
        guard.shop_moves[active] = np.where(
            in_shop & (done[active] == 0), guard.shop_moves[active] + 1, 0
        )

    scores = np.where(won > 0, 1.0, 0.0).astype(np.float64)
    scores += np.where(need_full, 0.002 * blinds.astype(np.float64), 0.0)

    need_v = np.flatnonzero((done == 0) & (~need_full))
    if len(need_v) > 0:
        m = len(need_v)
        obs_view = obs_buf[:m]
        pool.obs_into_active(need_v.tolist(), obs_view)
        x_t = torch.from_numpy(obs_view).to(device, non_blocking=True)
        v_leaf = critic_win_prob(torch, critic, model, x_t)
        scores[need_v] = v_leaf.astype(np.float64) + 0.002 * blinds[need_v].astype(np.float64)

    return scores, won.astype(bool), refused_init


def run_greedy_baseline(torch, pp: tp.Parts, seeds: list[str], stake: int, threads: int, device) -> dict:
    """Fast zero-search greedy evaluation on the exact same `seeds`."""
    n_runs = len(seeds)
    B = min(256, n_runs)
    env = VecEnv(B, seed=1, stake=stake, threads=threads, auto=True, skips=True, full_actions=True)
    env.discard_candidates(True)
    guard = tp.Guard(B, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)

    next_i = 0
    slot_seed_idx = np.full(B, -1, dtype=np.int64)
    for b in range(B):
        env.set_seed(b, seeds[next_i])
        slot_seed_idx[b] = next_i
        next_i += 1

    won_arr = np.zeros(n_runs, dtype=bool)
    ante_arr = np.zeros(n_runs, dtype=np.int32)
    done_arr = np.zeros(n_runs, dtype=bool)
    finished = 0
    moves = np.zeros(B, dtype=np.int64)
    t0 = time.time()

    while finished < n_runs:
        x_np = env.observe()
        leg_np = guard.mask(env.legal_kinds())
        x_t = torch.from_numpy(x_np).to(device, non_blocking=True)
        leg_t = torch.from_numpy(leg_np).to(device, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            kind, slot, to, cards, _, _ = pp.act(x_t, leg_t, greedy=True, skip_value=True)
        k_np = kind.cpu().numpy().astype(np.int64)
        args_np = tp.to_moves(k_np, slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())
        _, done, _, refused, _ = env.step(k_np, args_np)
        moves += 1
        cut = (moves >= tp.MAX_MOVES) & (slot_seed_idx >= 0)
        ended = (done | cut) & (slot_seed_idx >= 0)

        end_map = dict(env.take_endings())
        for b in np.flatnonzero(cut & ~done):
            end_map[int(b)] = env.cut_run(int(b))

        for b in np.flatnonzero(ended):
            bi = int(b)
            si = int(slot_seed_idx[bi])
            if si < 0:
                continue
            info = end_map.get(bi, {})
            won_arr[si] = bool(info.get("won", False))
            ante_arr[si] = int(info.get("ante", 1))
            done_arr[si] = True
            finished += 1
            if next_i < n_runs:
                env.set_seed(bi, seeds[next_i])
                slot_seed_idx[bi] = next_i
                next_i += 1
            else:
                slot_seed_idx[bi] = -1

        moves[ended] = 0
        guard.after(k_np, refused, ended)
        guard.count_shop(leg_np, ended)

    dt = time.time() - t0
    return {
        "n": n_runs,
        "wins": int(won_arr.sum()),
        "win_rate": float(won_arr.mean()),
        "mean_ante": float(ante_arr.mean()),
        "won": won_arr,
        "ante": ante_arr,
        "seconds": dt,
    }


def run_search(
    torch,
    model,
    pp: tp.Parts,
    critic,
    seeds: list[str],
    stake: int,
    threads: int,
    device,
    envs_n: int,
    eval_mode: str,
    phases: str,
    top_k: int,
    m_copies: int,
    min_prob: float,
    min_margin: float,
    min_t: float,
    full_from_ante: int,
    lookahead_blinds: int,
    lookahead_steps: int,
    round_samples: int,
    seed_salt: int,
) -> dict:
    """Run Fair-Play Neural Search on `seeds` and return full metrics."""
    n_runs = len(seeds)
    B = min(envs_n, n_runs)
    env = VecEnv(B, seed=seed_salt, stake=stake, threads=threads, auto=True, skips=True, full_actions=True)
    env.discard_candidates(True)
    guard = tp.Guard(B, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)

    next_i = 0
    slot_seed_idx = np.full(B, -1, dtype=np.int64)
    for b in range(B):
        env.set_seed(b, seeds[next_i])
        slot_seed_idx[b] = next_i
        next_i += 1

    won_arr = np.zeros(n_runs, dtype=bool)
    ante_arr = np.zeros(n_runs, dtype=np.int32)
    done_arr = np.zeros(n_runs, dtype=bool)
    finished = 0
    moves = np.zeros(B, dtype=np.int64)
    phases_buf = np.zeros(B, dtype=np.uint8)
    antes_buf = np.zeros(B, dtype=np.int32)

    salt_counter = seed_salt * 1_000_000_007 + 91
    total_decisions = 0
    searched_decisions = 0
    overridden_decisions = 0
    macro_overrides = 0
    round_overrides = 0
    total_rollouts = 0
    t0 = time.time()
    last_log = t0

    while finished < n_runs:
        active = np.flatnonzero(slot_seed_idx >= 0)
        x_np = env.observe()
        leg_np = guard.mask(env.legal_kinds())
        env._env.phases_into(phases_buf)
        env._env.antes_into(antes_buf)

        x_t = torch.from_numpy(x_np).to(device, non_blocking=True)
        leg_t = torch.from_numpy(leg_np).to(device, non_blocking=True)

        k_np, args_np, search_jobs = propose_batch_candidates(
            torch,
            pp,
            x_t,
            leg_t,
            phases_buf,
            active,
            phases_mode=phases,
            top_k=top_k,
            min_prob=min_prob,
            round_samples=round_samples,
        )
        total_decisions += len(active)

        if search_jobs:
            f_envs: list[int] = []
            f_kinds: list[int] = []
            f_args: list[int] = []
            f_salts: list[int] = []
            f_antes: list[int] = []
            job_spans: list[tuple[int, bool, list[tuple[int, int, float]], int]] = []

            for b, is_round, clist in search_jobs:
                salts = [salt_counter + m for m in range(m_copies)]
                salt_counter += m_copies
                start = len(f_envs)
                ante_b = int(antes_buf[b])
                for ck, carg, _ in clist:
                    for s in salts:
                        f_envs.append(b)
                        f_kinds.append(ck)
                        f_args.append(carg)
                        f_salts.append(s)
                        f_antes.append(ante_b)
                job_spans.append((b, is_round, clist, start))

            searched_decisions += len(search_jobs)
            total_rollouts += len(f_envs)

            pool = env._env.fork_fair(f_envs, f_kinds, f_args, f_salts)
            scores, _, refused_init = evaluate_pool(
                torch,
                pp,
                model,
                critic,
                pool,
                device,
                eval_mode=eval_mode,
                slot_antes=np.array(f_antes, dtype=np.int32),
                full_from_ante=full_from_ante,
                lookahead_blinds=lookahead_blinds,
                lookahead_steps=lookahead_steps,
            )

            for b, is_round, clist, start in job_spans:
                def_scores = scores[start : start + m_copies]
                def_ref = refused_init[start : start + m_copies].any()
                best_j = 0
                best_mean = float(def_scores.mean()) if not def_ref else -1e9
                def_mean = best_mean
                best_t = 0.0

                for j in range(1, len(clist)):
                    s0 = start + j * m_copies
                    c_scores = scores[s0 : s0 + m_copies]
                    if refused_init[s0 : s0 + m_copies].any():
                        continue
                    c_mean = float(c_scores.mean())
                    if c_mean > best_mean:
                        diff = c_scores - def_scores
                        sd = float(diff.std(ddof=1)) if m_copies > 1 else 0.0
                        t_stat = (float(diff.mean()) / (sd / math.sqrt(m_copies))) if sd > 1e-9 else (1e9 if c_mean > def_mean else 0.0)
                        if t_stat >= min_t:
                            best_mean = c_mean
                            best_j = j
                            best_t = t_stat

                if best_j != 0 and (best_mean - def_mean) >= min_margin and best_t >= min_t:
                    k_np[b] = clist[best_j][0]
                    args_np[b] = clist[best_j][1]
                    overridden_decisions += 1
                    if is_round:
                        round_overrides += 1
                    else:
                        macro_overrides += 1

        _, done, _, refused, _ = env.step(k_np, args_np)
        moves += 1
        cut = (moves >= tp.MAX_MOVES) & (slot_seed_idx >= 0)
        ended = (done | cut) & (slot_seed_idx >= 0)

        end_map = dict(env.take_endings())
        for b in np.flatnonzero(cut & ~done):
            end_map[int(b)] = env.cut_run(int(b))

        for b in np.flatnonzero(ended):
            bi = int(b)
            si = int(slot_seed_idx[bi])
            if si < 0:
                continue
            info = end_map.get(bi, {})
            won_arr[si] = bool(info.get("won", False))
            ante_arr[si] = int(info.get("ante", 1))
            done_arr[si] = True
            finished += 1
            if next_i < n_runs:
                env.set_seed(bi, seeds[next_i])
                slot_seed_idx[bi] = next_i
                next_i += 1
            else:
                slot_seed_idx[bi] = -1

        moves[ended] = 0
        guard.after(k_np, refused, ended)
        guard.count_shop(leg_np, ended)

        now = time.time()
        if now - last_log >= 20.0 or finished >= n_runs:
            last_log = now
            wr = 100.0 * won_arr[done_arr].mean() if finished > 0 else 0.0
            ma = float(ante_arr[done_arr].mean()) if finished > 0 else 0.0
            el = now - t0
            rate = finished / max(el, 1e-6)
            print(
                f"  [{finished:4d}/{n_runs}] WR={wr:5.2f}% ante={ma:.2f} | "
                f"searched={100*searched_decisions/max(1,total_decisions):4.1f}% "
                f"overrides={overridden_decisions} (macro={macro_overrides}, round={round_overrides}) | "
                f"rollouts={total_rollouts:,} | {rate:.2f} runs/s ({el:.0f}s)",
                flush=True,
            )

    dt = time.time() - t0
    return {
        "n": n_runs,
        "wins": int(won_arr.sum()),
        "win_rate": float(won_arr.mean()),
        "mean_ante": float(ante_arr.mean()),
        "won": won_arr,
        "ante": ante_arr,
        "seconds": dt,
        "total_decisions": total_decisions,
        "searched_decisions": searched_decisions,
        "overridden_decisions": overridden_decisions,
        "macro_overrides": macro_overrides,
        "round_overrides": round_overrides,
        "total_rollouts": total_rollouts,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="AlphaBalatro Fair-Play Neural Search")
    p.add_argument("--model", required=True, help="Policy checkpoint (.pt)")
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--base", type=int, default=tp.EXAM_BASE, help="Seed base (5003=EXAM, 9001=EVAL, 912121=reserve)")
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--eval-mode", choices=["rollout", "critic", "hybrid"], default="hybrid")
    p.add_argument("--phases", choices=["macro", "round", "both"], default="both")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--m-copies", type=int, default=8, help="CRN fair copies per candidate")
    p.add_argument("--min-prob", type=float, default=0.08, help="Min runner-up prob to trigger search")
    p.add_argument("--min-margin", type=float, default=0.015, help="Min score gain over greedy default to override")
    p.add_argument("--min-t", type=float, default=0.0, help="Min paired CRN t-statistic over M copies to override")
    p.add_argument("--full-from-ante", type=int, default=5, help="In hybrid mode, full rollouts from this ante")
    p.add_argument("--lookahead-blinds", type=int, default=1, help="Blinds to roll forward before critic leaf eval")
    p.add_argument("--lookahead-steps", type=int, default=35, help="Max steps before critic leaf eval")
    p.add_argument("--round-samples", type=int, default=4, help="Extra stochastic samples to propose round alts")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compare-greedy", action="store_true", help="Run paired greedy zero-search baseline on same seeds")
    p.add_argument("--out", default="", help="Optional JSON report path")
    a = p.parse_args()

    torch = tp.need_torch()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed)
    device = tp.device_of(torch, False)
    e = tp.engine()
    seeds = tp.eval_seeds(e, a.base, a.runs)

    model, pp, critic = load_policy_and_critic(torch, Path(a.model), device)
    print(
        f"Loaded {a.model} (arch={'v2' if getattr(model, 'is_flat', False) else 'v1'}, "
        f"disjoint_critic={'yes' if critic is not None else 'no'})",
        flush=True,
    )
    print(
        f"Search config: mode={a.eval_mode} phases={a.phases} top_k={a.top_k} M={a.m_copies} "
        f"min_prob={a.min_prob} min_margin={a.min_margin} runs={a.runs} base={a.base} stake={a.stake}",
        flush=True,
    )

    greedy_res = None
    if a.compare_greedy:
        print(f"\nRunning paired zero-search greedy baseline ({a.runs} seeds, base={a.base})...", flush=True)
        greedy_res = run_greedy_baseline(torch, pp, seeds, a.stake, a.threads, device)
        lo, hi = wilson_ci95(greedy_res["wins"], greedy_res["n"])
        print(
            f"  GREEDY: {greedy_res['wins']}/{greedy_res['n']} = {100*greedy_res['win_rate']:.2f}% "
            f"(95% CI {100*lo:.2f}%-{100*hi:.2f}%), ante={greedy_res['mean_ante']:.2f} "
            f"in {greedy_res['seconds']:.1f}s",
            flush=True,
        )

    print(f"\nRunning Fair-Play Neural Search ({a.runs} seeds, base={a.base})...", flush=True)
    search_res = run_search(
        torch,
        model,
        pp,
        critic,
        seeds,
        a.stake,
        a.threads,
        device,
        envs_n=a.envs,
        eval_mode=a.eval_mode,
        phases=a.phases,
        top_k=a.top_k,
        m_copies=a.m_copies,
        min_prob=a.min_prob,
        min_margin=a.min_margin,
        min_t=a.min_t,
        full_from_ante=a.full_from_ante,
        lookahead_blinds=a.lookahead_blinds,
        lookahead_steps=a.lookahead_steps,
        round_samples=a.round_samples,
        seed_salt=a.seed,
    )
    lo, hi = wilson_ci95(search_res["wins"], search_res["n"])
    print(
        f"\n=== SEARCH RESULT ===\n"
        f"  SEARCH: {search_res['wins']}/{search_res['n']} = {100*search_res['win_rate']:.2f}% "
        f"(95% CI {100*lo:.2f}%-{100*hi:.2f}%), ante={search_res['mean_ante']:.2f} "
        f"in {search_res['seconds']:.1f}s ({search_res['seconds']/max(1,a.runs):.2f}s/run)",
        flush=True,
    )

    report = {
        "model": str(a.model),
        "stake": a.stake,
        "base": a.base,
        "runs": a.runs,
        "config": vars(a),
        "search": {k: v for k, v in search_res.items() if k not in ("won", "ante")},
    }
    if greedy_res is not None:
        gained = int((search_res["won"] & ~greedy_res["won"]).sum())
        lost = int((~search_res["won"] & greedy_res["won"]).sum())
        delta_pp = 100.0 * (search_res["win_rate"] - greedy_res["win_rate"])
        pval = two_sided_sign_p(gained, lost)
        print(
            f"  PAIRED vs GREEDY: {delta_pp:+.2f} pp "
            f"({100*greedy_res['win_rate']:.2f}% -> {100*search_res['win_rate']:.2f}%, "
            f"+{gained} / -{lost}, p={pval:.4g}), "
            f"Δante={search_res['mean_ante'] - greedy_res['mean_ante']:+.2f}",
            flush=True,
        )
        report["greedy"] = {k: v for k, v in greedy_res.items() if k not in ("won", "ante")}
        report["paired"] = {
            "delta_pp": delta_pp,
            "gained": gained,
            "lost": lost,
            "p_value": pval,
            "delta_ante": float(search_res["mean_ante"] - greedy_res["mean_ante"]),
        }

    if a.out:
        out_p = Path(a.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
