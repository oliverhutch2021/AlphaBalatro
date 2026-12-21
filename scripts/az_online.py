#!/usr/bin/env python3
"""Online Gumbel-AlphaZero Policy Iteration for AlphaBalatro (100% Fair Play).

Each iteration:
  1. Runs GPU-saturated fair-play 2-ply CRN search (`az_search.py`) with the CURRENT Actor `pi_t`
     and a frozen fair-play Disjoint Critic `V` on fresh Gold Stake seeds (strictly excluding
     EXAM=5003, EVAL=9001, RESERVE=912121).
  2. At every searched contested decision `s` with K valid evaluated candidates `c_0..c_{K-1}` and
     CRN leaf values `Q(s, c_j)`, builds the Gumbel-MuZero completed-Q mirror-descent target:
         pi_target(j | s) = softmax_j( log pi_old(c_j | s) + clip(Q_j - Q_0) / tau )
     (noise-filtered when |t_j| < t_floor so pure sampling noise produces zero gradient).
  3. Updates `pi_t` online via KL-regularized mirror descent over the K evaluated candidates'
     relative log-probabilities + full-head KL anchor on both searched and unsearched states.
  4. Periodically evaluates `pi_t` zero-search greedy on EXAM_BASE (5003) to track genuine
     policy improvement with paired statistics and saves `best.pt` / `iter-XXXX.pt`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from balatro_meta.env import VecEnv  # noqa: E402
import train_policy as tp  # noqa: E402
import az_search as az  # noqa: E402


def wilson_ci95(wins: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = wins / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return (max(0.0, ctr - half), min(1.0, ctr + half))


def binom_p_two_sided(g: int, l: int) -> float:
    n = g + l
    if n == 0:
        return 1.0
    if n > 500:
        z = max(0.0, abs(g - l) - 1.0) / math.sqrt(n)
        return math.erfc(z / math.sqrt(2.0))
    k = min(g, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return min(1.0, p)


def build_forbidden_seeds() -> set[str]:
    e = tp.engine()
    forb: set[str] = set()
    for base, n in ((5003, 10_000), (9001, 10_000), (912121, 50_000)):
        forb.update(tp.eval_seeds(e, base, n))
    return forb


def fresh_seeds(base: int, count: int, forbidden: set[str]) -> list[str]:
    e = tp.engine()
    out: list[str] = []
    i = 0
    while len(out) < count:
        s = e.run_seed(base, i)
        i += 1
        if s not in forbidden:
            out.append(s)
    return out


def move_to_parts_exact(kind: int, arg: int, exact_slot: int | None) -> tuple[int, int, int, np.ndarray]:
    k_arr = np.array([kind], dtype=np.int64)
    a_arr = np.array([arg], dtype=np.uint64)
    pts = tp.to_parts(k_arr, a_arr)
    slot = int(exact_slot) if exact_slot is not None else int(pts["slot"][0])
    to = int(pts["to"][0])
    cards = pts["cards"][0].astype(np.bool_)
    return int(kind), slot, to, cards


def collect_online_batch(
    torch,
    pp: tp.Parts,
    model,
    critic,
    sig_win: float,
    device,
    seeds: list[str],
    stake: int,
    envs_n: int,
    threads: int,
    top_k: int,
    m_copies: int,
    min_prob: float,
    min_margin: float,
    min_t: float,
    shop_depth: int,
    lookahead_blinds: int,
    lookahead_steps: int,
    round_samples: int,
    micro: int,
    max_pool: int,
    last_hand_from: int,
    value_source: str,
    anchor_frac: float,
    seed_salt: int,
) -> dict:
    """Run batch-synchronized fair-play search on `seeds` and harvest soft Q-targets for all searched states."""
    n_runs = len(seeds)
    B = min(envs_n, n_runs)
    env = VecEnv(B, seed=seed_salt, stake=stake, threads=threads, auto=True, skips=True, full_actions=True)
    env.discard_candidates(True)
    guard = tp.Guard(B, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)

    last_hand = None
    if last_hand_from > 0:
        from balatro_meta.last_hand import LastHand
        last_hand = LastHand(tp.layout(), last_hand_from)

    next_i = 0
    slot_seed_idx = np.full(B, -1, dtype=np.int64)
    for b in range(B):
        env.set_seed(b, seeds[next_i])
        slot_seed_idx[b] = next_i
        next_i += 1
    active = np.ones(B, dtype=bool)
    won_out = np.zeros(n_runs, dtype=bool)
    ante_out = np.zeros(n_runs, dtype=np.int32)
    finished = 0

    phases_buf = np.zeros(B, dtype=np.uint8)
    antes_buf = np.zeros(B, dtype=np.int32)
    d_buf = np.zeros(B, dtype=np.uint8)
    w_buf = np.zeros(B, dtype=np.uint8)
    r_buf = np.zeros(B, dtype=np.uint8)
    a_buf = np.zeros(B, dtype=np.int32)
    c_buf = np.zeros(B, dtype=np.uint8)
    rng = np.random.default_rng(seed_salt)

    # Harvested training records
    # Searched states: list of (obs_f16, legal_bool, cands_list[(k, sl, to, cards_bool, q, t_stat)])
    searched_records: list[tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, np.ndarray, float, float]]]] = []
    # Anchor unsearched states: list of (obs_f16, legal_bool, def_k, def_sl, def_to, def_cards)
    anchor_records: list[tuple[np.ndarray, np.ndarray, int, int, int, np.ndarray]] = []
    # Full-trajectory critic co-training records: (obs_f16, y_win_popart, ended_stage)
    critic_records: list[tuple[np.ndarray, float, int]] = []
    ep_obs: list[list[tuple[np.ndarray, int]]] = [[] for _ in range(B)]
    ep_blinds = np.zeros(B, dtype=np.int32)

    q_envs: list[int] = []
    q_jobs: list[tuple[bool, list[tuple[int, int, float]]]] = []
    q_obs_snap: list[np.ndarray] = []
    q_leg_snap: list[np.ndarray] = []
    q_parts_snap: list[dict[tuple[int, int], int]] = []
    queued_branches = 0
    is_queued = np.zeros(B, dtype=bool)

    total_decisions = 0
    searched_decisions = 0
    overridden_decisions = 0
    salt_counter = seed_salt * 100_000 + 1
    t0 = time.time()

    def _step_and_recycle(idxs: list[int], kinds_arr: np.ndarray, args_arr: np.ndarray, leg_sub_arr: np.ndarray):
        nonlocal finished, next_i
        if not idxs:
            return
        k_c = np.ascontiguousarray(kinds_arr, dtype=np.int64)
        a_c = np.ascontiguousarray(args_arr, dtype=np.uint64)
        m = len(idxs)
        env._env.step_subset(idxs, k_c, a_c, d_buf[:m], w_buf[:m], r_buf[:m], a_buf[:m], c_buf[:m])
        done_b = d_buf[:m].astype(bool)
        won_b = w_buf[:m].astype(bool)
        ref_b = r_buf[:m].astype(bool)
        az._guard_after_subset(guard, idxs, k_c, ref_b, done_b, leg_sub_arr)
        for j, b in enumerate(idxs):
            ep_blinds[b] += int(c_buf[j])
            if done_b[j]:
                si = int(slot_seed_idx[b])
                won_flag = bool(won_b[j])
                won_out[si] = won_flag
                ante_out[si] = 9 if won_flag else min(max(int(a_buf[j]), 1), 8)
                estage = 24 if won_flag else min(max(int(ep_blinds[b]), 0), 23)
                for o_f16, b_pos in ep_obs[b]:
                    y_win = ((0.98 ** max(0, 24 - b_pos)) / max(sig_win, 1e-4)) if won_flag else 0.0
                    critic_records.append((o_f16, float(y_win), int(estage)))
                ep_obs[b].clear()
                ep_blinds[b] = 0
                finished += 1
                if next_i < n_runs:
                    env.set_seed(b, seeds[next_i])
                    slot_seed_idx[b] = next_i
                    next_i += 1
                else:
                    active[b] = False

    model.eval()
    if critic is not None:
        critic.eval()

    while finished < n_runs:
        not_ready = np.flatnonzero(active & ~is_queued)
        if len(not_ready) > 0 and queued_branches < max_pool:
            obs_np = env.observe()
            leg_raw = env.legal_kinds()
            leg_np = az._guard_mask_subset(guard, not_ready, leg_raw[not_ready])
            env._env.phases_into(phases_buf)
            env._env.antes_into(antes_buf)

            x_sub = torch.from_numpy(obs_np[not_ready]).to(device, non_blocking=True)
            leg_sub = torch.from_numpy(leg_np).to(device, non_blocking=True)
            ph_sub = phases_buf[not_ready]

            parts_map: dict[tuple[int, int, int], int] = {}
            def_k, def_a, jobs = az.propose_batch_candidates(
                torch,
                pp,
                x_sub,
                leg_sub,
                ph_sub,
                np.arange(len(not_ready), dtype=np.int64),
                phases_mode="both",
                top_k=top_k,
                min_prob=min_prob,
                round_samples=round_samples,
                shop_depth=shop_depth,
                parts_out=parts_map,
            )
            job_by_loc = {loc: (is_r, clist) for loc, is_r, clist in jobs}

            fast_idxs: list[int] = []
            fast_locs: list[int] = []
            fast_k: list[int] = []
            fast_a: list[int] = []
            for loc, b in enumerate(not_ready):
                total_decisions += 1
                b_int = int(b)
                if rng.random() < 0.35:
                    ep_obs[b_int].append((obs_np[b_int].astype(np.float16).copy(), int(ep_blinds[b_int])))
                if loc in job_by_loc:
                    is_r, clist = job_by_loc[loc]
                    is_queued[b_int] = True
                    q_envs.append(b_int)
                    q_jobs.append((is_r, clist))
                    q_obs_snap.append(obs_np[b_int].astype(np.float16).copy())
                    q_leg_snap.append(leg_np[loc].copy())
                    # Map (kind, arg) -> exact slot for this loc
                    pm_local: dict[tuple[int, int], int] = {}
                    for (ploc, ck, ca), sl in parts_map.items():
                        if ploc == loc:
                            pm_local[(ck, ca)] = sl
                    q_parts_snap.append(pm_local)
                    queued_branches += len(clist) * m_copies
                else:
                    fast_idxs.append(int(b))
                    fast_locs.append(loc)
                    fast_k.append(int(def_k[loc]))
                    fast_a.append(int(def_a[loc]))
                    if anchor_frac > 0.0 and rng.random() < anchor_frac:
                        dk, da = int(def_k[loc]), int(def_a[loc])
                        sl_ex = parts_map.get((loc, dk, da))
                        kk, sl, to, cards = move_to_parts_exact(dk, da, sl_ex)
                        anchor_records.append((
                            obs_np[int(b)].astype(np.float16).copy(),
                            leg_np[loc].copy(),
                            kk, sl, to, cards,
                        ))

            if fast_idxs:
                fk_arr = np.asarray(fast_k, np.int64)
                fa_arr = np.asarray(fast_a, np.uint64)
                if last_hand is not None:
                    az._last_hand_check_subset(last_hand, env, fast_idxs, obs_np[fast_idxs], fk_arr, fa_arr, slot_seed_idx)
                _step_and_recycle(fast_idxs, fk_arr, fa_arr, leg_np[fast_locs])

            still_not_ready = int((active & ~is_queued).sum())
            if still_not_ready > 0 and queued_branches < max_pool:
                continue

        if not q_envs:
            continue

        # Flush queued search batch
        env._env.antes_into(antes_buf)
        f_envs: list[int] = []
        f_kinds: list[int] = []
        f_args: list[int] = []
        f_salts: list[int] = []
        f_antes: list[int] = []
        job_spans: list[tuple[int, bool, list[tuple[int, int, float]], int]] = []

        for qi, b in enumerate(q_envs):
            is_r, clist = q_jobs[qi]
            start = len(f_envs)
            salts = [salt_counter + m for m in range(m_copies)]
            salt_counter += m_copies
            ante_b = int(antes_buf[b])
            for ck, carg, _ in clist:
                for s in salts:
                    f_envs.append(b)
                    f_kinds.append(ck)
                    f_args.append(carg)
                    f_salts.append(s)
                    f_antes.append(ante_b)
            job_spans.append((qi, is_r, clist, start))
            searched_decisions += 1

        pool = env._env.fork_fair(f_envs, f_kinds, f_args, f_salts)

        # Optional Ply-2 shop expansion
        ply2_plan: list[tuple[int, int, int, int, list[int], int, int, int]] = []
        if shop_depth >= 2:
            pn = pool.n
            p_done = np.zeros(pn, dtype=np.uint8)
            p_won = np.zeros(pn, dtype=np.uint8)
            p_phase = np.zeros(pn, dtype=np.uint8)
            p_ante = np.zeros(pn, dtype=np.int32)
            p_pos = np.zeros(pn, dtype=np.int32)
            p_blinds = np.zeros(pn, dtype=np.int32)
            p_ref = np.zeros(pn, dtype=np.uint8)
            pool.status_into(p_done, p_won, p_phase, p_ante, p_pos, p_blinds, p_ref)

            det_shop_kinds = (
                tp.SELL_JOKER, tp.BUY, tp.BUY_AND_USE,
                tp.REDEEM_VOUCHER, tp.USE_CONSUMABLE, tp.SELL_CONSUMABLE,
            )
            rep_slots: list[int] = []
            rep_meta: list[tuple[int, int, int, int, int]] = []
            for qi, is_r, clist, start in job_spans:
                if is_r:
                    continue
                bi = q_envs[qi]
                ante_b = int(f_antes[start])
                for j, (ck, carg, _) in enumerate(clist):
                    if ck not in det_shop_kinds:
                        continue
                    s0 = start + j * m_copies
                    if p_done[s0] == 0 and p_ref[s0] == 0 and int(p_phase[s0]) == az.PHASE_SHOP:
                        rep_slots.append(s0)
                        rep_meta.append((bi, int(ck), int(carg), s0, ante_b))
            if rep_slots:
                m_rep = len(rep_slots)
                obs_rep = np.empty((m_rep, tp.engine().OBS_LEN), dtype=np.float32)
                leg_rep = np.empty((m_rep, tp.N_KINDS), dtype=np.uint8)
                pool.obs_into_active(rep_slots, obs_rep)
                pool.legal_kinds_into_active(rep_slots, leg_rep)
                leg_rep_b = leg_rep.astype(bool)
                leg_rep_b[:, tp.MOVE_CARD] = False
                ph_rep = np.full(m_rep, az.PHASE_SHOP, dtype=np.uint8)
                _, _, jobs2 = az.propose_batch_candidates(
                    torch, pp,
                    torch.from_numpy(obs_rep).to(device, non_blocking=True),
                    torch.from_numpy(leg_rep_b).to(device, non_blocking=True),
                    ph_rep, np.arange(m_rep, dtype=np.int64),
                    phases_mode="macro", top_k=2, min_prob=min_prob, round_samples=0, shop_depth=1,
                )
                for loc_r, _, clist2 in jobs2:
                    if len(clist2) >= 2:
                        bi, k1, a1, s0, ante_b = rep_meta[loc_r]
                        k2, a2, _ = clist2[1]
                        ply2_plan.append((bi, k1, a1, s0, f_salts[s0 : s0 + m_copies], int(k2), int(a2), ante_b))

        scores, _, refused_init = az.evaluate_pool(
            torch, pp, model, critic, pool, device,
            eval_mode="critic", slot_antes=np.array(f_antes, dtype=np.int32),
            full_from_ante=9, lookahead_blinds=lookahead_blinds, lookahead_steps=lookahead_steps,
            max_steps=800, micro=micro, blinds_tiebreak=0.002, rollout_sample=False,
            sig_win=sig_win, value_source=value_source,
        )

        if ply2_plan:
            f2_envs, f2_kinds, f2_args, f2_salts, f2_antes, k2_s, a2_s = [], [], [], [], [], [], []
            for bi, k1, a1, s0, salts_s0, k2, a2, ante_b in ply2_plan:
                for s in salts_s0:
                    f2_envs.append(bi); f2_kinds.append(k1); f2_args.append(a1)
                    f2_salts.append(s); f2_antes.append(ante_b)
                    k2_s.append(k2); a2_s.append(a2)
            pool2 = env._env.fork_fair(f2_envs, f2_kinds, f2_args, f2_salts)
            pool2.step_active(list(range(pool2.n)), np.asarray(k2_s, np.int64), np.asarray(a2_s, np.uint64))
            scores2, _, ref2 = az.evaluate_pool(
                torch, pp, model, critic, pool2, device,
                eval_mode="critic", slot_antes=np.array(f2_antes, dtype=np.int32),
                full_from_ante=9, lookahead_blinds=lookahead_blinds, lookahead_steps=lookahead_steps,
                max_steps=800, micro=micro, blinds_tiebreak=0.002, rollout_sample=False,
                sig_win=sig_win, value_source=value_source,
            )
            for p_i, (_, _, _, s0, _, _, _, _) in enumerate(ply2_plan):
                off = p_i * m_copies
                sc2 = scores2[off : off + m_copies]
                if not ref2[off : off + m_copies].any() and float(sc2.mean()) > float(scores[s0 : s0 + m_copies].mean()):
                    scores[s0 : s0 + m_copies] = sc2

        # Pick winning actions AND harvest soft Q-targets
        chosen_k = np.empty(len(q_envs), dtype=np.int64)
        chosen_a = np.empty(len(q_envs), dtype=np.uint64)
        for qi, is_r, clist, start in job_spans:
            def_scores = scores[start : start + m_copies]
            def_ref = refused_init[start : start + m_copies].any()
            def_mean = float(def_scores.mean()) if not def_ref else -1e9
            best_j = 0
            best_margin = 0.0

            pm_local = q_parts_snap[qi]
            cand_entries: list[tuple[int, int, int, np.ndarray, float, float]] = []

            for j, (ck, carg, _) in enumerate(clist):
                s0 = start + j * m_copies
                c_ref = refused_init[s0 : s0 + m_copies].any()
                if c_ref:
                    continue
                c_scores = scores[s0 : s0 + m_copies]
                c_mean = float(c_scores.mean())
                if j == 0:
                    t_stat = 0.0
                else:
                    diff = c_scores - def_scores
                    sd = float(diff.std(ddof=1)) if m_copies > 1 else 0.0
                    t_stat = (float(diff.mean()) / (sd / math.sqrt(m_copies))) if sd > 1e-9 else (10.0 if diff.mean() > 0 else -10.0)
                    margin = c_mean - def_mean
                    if margin >= min_margin and t_stat >= min_t and margin > best_margin:
                        best_margin = margin
                        best_j = j

                kk, sl, to, cards = move_to_parts_exact(int(ck), int(carg), pm_local.get((int(ck), int(carg))))
                cand_entries.append((kk, sl, to, cards, c_mean, t_stat))

            if len(cand_entries) >= 2 and not def_ref:
                searched_records.append((q_obs_snap[qi], q_leg_snap[qi], cand_entries))

            if best_j != 0:
                overridden_decisions += 1
            chosen_k[qi] = clist[best_j][0]
            chosen_a[qi] = clist[best_j][1]

        step_envs = list(q_envs)
        step_legs = np.stack(q_leg_snap, axis=0)
        for b in step_envs:
            is_queued[b] = False
        q_envs.clear()
        q_jobs.clear()
        q_obs_snap.clear()
        q_leg_snap.clear()
        q_parts_snap.clear()
        queued_branches = 0

        _step_and_recycle(step_envs, chosen_k, chosen_a, step_legs)

    sec = time.time() - t0
    return {
        "n": n_runs,
        "wins": int(won_out.sum()),
        "win_rate": float(won_out.mean()),
        "mean_ante": float(ante_out.mean()),
        "seconds": sec,
        "total_decisions": total_decisions,
        "searched_decisions": searched_decisions,
        "overridden_decisions": overridden_decisions,
        "searched_records": searched_records,
        "anchor_records": anchor_records,
        "critic_records": critic_records,
    }


def _eval_candidates_logp(torch, pp: tp.Parts, x_t, leg_t, cand_k, cand_sl, cand_to, cand_cards, valid_mask):
    """Compute exact log pi(c_j | s) for (B, K) candidate actions using one shared encode(x_t)."""
    B, K = cand_k.shape
    h, present, cls = pp.m.encode(x_t)
    kind_logits = pp.m.kind_logits(cls, pp.refine_legal(x_t, leg_t))  # (B, N_KINDS)

    # Expand encoded features across K candidates only for valid entries (fast, exact)
    flat_valid = valid_mask.reshape(-1)
    idx_b = torch.arange(B, device=x_t.device).unsqueeze(1).expand(B, K).reshape(-1)[flat_valid]
    fk = cand_k.reshape(-1)[flat_valid]
    fs = cand_sl.reshape(-1)[flat_valid]
    ft = cand_to.reshape(-1)[flat_valid]
    fc = cand_cards.reshape(-1, tp.MAX_HAND)[flat_valid]

    # Reuse Parts.evaluate components on indexed h/present/cls
    h_v = h[idx_b]
    p_v = present[idx_b]
    cls_v = cls[idx_b]
    x_v = x_t[idx_b]
    kl_v = kind_logits[idx_b]

    lp = tp.cat_logp(torch, kl_v, fk)

    # Slot head
    sl_logits, sok = pp.m.slot_logits(h_v, p_v, cls_v, fk)
    sl_logits, sok = pp.refine_slot_logits(x_v, fk, sl_logits, sok)
    need_slot = sok.any(1)
    if need_slot.any():
        slot_tok = pp.slot_token(fk, fs)
        lp = lp + torch.where(need_slot, tp.cat_logp(torch, sl_logits, slot_tok), torch.zeros_like(lp))
    else:
        slot_tok = pp.slot_token(fk, fs)

    # To head (MoveJoker)
    need_to = (fk == tp.MOVE_JOKER)
    if need_to.any():
        to_logits, tok = pp.m.to_logits(h_v, p_v, cls_v, fk, slot_tok)
        to_tok = pp.slot_token(fk, ft)
        lp = lp + torch.where(need_to & tok.any(1), tp.cat_logp(torch, to_logits, to_tok), torch.zeros_like(lp))

    # Cards head
    forced = pp.forced(x_v)
    cl_logits, here = pp.m.card_logits(h_v, p_v, cls_v, fk, slot_tok, forced)
    cl_logits, here = pp.refine_card_logits(x_v, fk, fs, cl_logits, here)
    lo, hi = pp.lo_hi(fk, x_v, fs)
    need_cards = (hi > 0) & here.any(1)
    if need_cards.any():
        clp = tp.cards_logp(torch, cl_logits, here, fc, lo, hi)
        lp = lp + torch.where(need_cards, clp, torch.zeros_like(lp))

    out_lp = torch.full((B * K,), -1e9, dtype=torch.float32, device=x_t.device)
    out_lp[flat_valid] = lp.float()
    return out_lp.reshape(B, K), kind_logits


def online_mirror_descent_step(
    torch,
    pp: tp.Parts,
    opt,
    device,
    searched_records: list,
    anchor_records: list,
    tau: float = 0.03,
    t_floor: float = 1.0,
    q_clip: float = 0.15,
    kl_coef: float = 0.5,
    target_kl: float = 0.015,
    epochs: int = 2,
    batch_size: int = 256,
    max_grad: float = 0.5,
) -> dict:
    """Update Actor via Gumbel-MuZero Q-weighted mirror descent + full-head KL anchor."""
    N = len(searched_records)
    if N == 0:
        return {"n_searched": 0, "md_loss": 0.0, "kl_loss": 0.0, "mean_kl": 0.0, "active_frac": 0.0}

    max_k = max(len(r[2]) for r in searched_records)
    obs_arr = np.stack([r[0] for r in searched_records], axis=0)
    leg_arr = np.stack([r[1] for r in searched_records], axis=0)
    ck_arr = np.zeros((N, max_k), dtype=np.int64)
    csl_arr = np.zeros((N, max_k), dtype=np.int64)
    cto_arr = np.zeros((N, max_k), dtype=np.int64)
    cc_arr = np.zeros((N, max_k, tp.MAX_HAND), dtype=np.bool_)
    cq_arr = np.zeros((N, max_k), dtype=np.float32)
    ct_arr = np.zeros((N, max_k), dtype=np.float32)
    valid_arr = np.zeros((N, max_k), dtype=np.bool_)

    for i, (_, _, cands) in enumerate(searched_records):
        for j, (kk, sl, to, cards, qv, tv) in enumerate(cands):
            ck_arr[i, j] = kk
            csl_arr[i, j] = sl
            cto_arr[i, j] = to
            cc_arr[i, j] = cards
            cq_arr[i, j] = qv
            ct_arr[i, j] = tv
            valid_arr[i, j] = True

    # Precompute reference (pi_old) log-probs and kind distributions before updating
    pp.m.eval()
    ref_lp = np.zeros((N, max_k), dtype=np.float32)
    ref_klogits = np.zeros((N, tp.N_KINDS), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            x_t = torch.from_numpy(obs_arr[s:e]).to(device).float()
            l_t = torch.from_numpy(leg_arr[s:e]).to(device)
            lp_b, kl_b = _eval_candidates_logp(
                torch, pp, x_t, l_t,
                torch.from_numpy(ck_arr[s:e]).to(device),
                torch.from_numpy(csl_arr[s:e]).to(device),
                torch.from_numpy(cto_arr[s:e]).to(device),
                torch.from_numpy(cc_arr[s:e]).to(device),
                torch.from_numpy(valid_arr[s:e]).to(device),
            )
            ref_lp[s:e] = lp_b.cpu().numpy()
            ref_klogits[s:e] = kl_b.cpu().numpy()

    # Drop any row with masked outlier logp (< -1e4) on a valid candidate
    bad_row = ((ref_lp < -1e4) & valid_arr).any(axis=1)
    keep = np.flatnonzero(~bad_row)
    dropped = int(bad_row.sum())
    if len(keep) == 0:
        return {"n_searched": 0, "dropped": dropped, "md_loss": 0.0, "kl_loss": 0.0, "mean_kl": 0.0, "active_frac": 0.0}

    obs_arr = obs_arr[keep]
    leg_arr = leg_arr[keep]
    ck_arr = ck_arr[keep]
    csl_arr = csl_arr[keep]
    cto_arr = cto_arr[keep]
    cc_arr = cc_arr[keep]
    cq_arr = cq_arr[keep]
    ct_arr = ct_arr[keep]
    valid_arr = valid_arr[keep]
    ref_lp = ref_lp[keep]
    ref_klogits = ref_klogits[keep]
    N = len(keep)

    # Compute Gumbel-MuZero soft Q-weighted target distribution pi_target(j | s)
    dq = np.clip(cq_arr - cq_arr[:, :1], -q_clip, q_clip)
    # Noise gate: zero out statistically insignificant delta-Q so noise doesn't move pi
    insig = (np.abs(ct_arr) < t_floor)
    insig[:, 0] = False
    dq = np.where(insig, 0.0, dq)
    active_rows = (np.abs(dq).max(axis=1) > 1e-6)
    active_frac = float(active_rows.mean())

    logits_tgt = np.where(valid_arr, ref_lp + dq / max(tau, 1e-4), -1e9)
    logits_tgt = logits_tgt - logits_tgt.max(axis=1, keepdims=True)
    exp_tgt = np.where(valid_arr, np.exp(logits_tgt), 0.0)
    pi_tgt = exp_tgt / np.maximum(exp_tgt.sum(axis=1, keepdims=True), 1e-12)

    # Also precompute anchor unsearched states reference if available
    M_anc = len(anchor_records)
    if M_anc > 0:
        anc_obs = np.stack([r[0] for r in anchor_records], axis=0)
        anc_leg = np.stack([r[1] for r in anchor_records], axis=0)
        anc_k = np.array([r[2] for r in anchor_records], dtype=np.int64)
        anc_sl = np.array([r[3] for r in anchor_records], dtype=np.int64)
        anc_to = np.array([r[4] for r in anchor_records], dtype=np.int64)
        anc_c = np.stack([r[5] for r in anchor_records], axis=0)
        anc_ref_lp = np.zeros(M_anc, dtype=np.float32)
        anc_ref_kl = np.zeros((M_anc, tp.N_KINDS), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, M_anc, batch_size):
                e = min(s + batch_size, M_anc)
                x_t = torch.from_numpy(anc_obs[s:e]).to(device).float()
                l_t = torch.from_numpy(anc_leg[s:e]).to(device)
                lp_b, _, _ = pp.evaluate(
                    x_t, l_t,
                    torch.from_numpy(anc_k[s:e]).to(device),
                    torch.from_numpy(anc_sl[s:e]).to(device),
                    torch.from_numpy(anc_to[s:e]).to(device),
                    torch.from_numpy(anc_c[s:e]).to(device),
                )
                _, _, cls_a = pp.m.encode(x_t)
                anc_ref_lp[s:e] = lp_b.float().cpu().numpy()
                anc_ref_kl[s:e] = pp.m.kind_logits(cls_a, pp.refine_legal(x_t, l_t)).float().cpu().numpy()

    pp.m.train()
    md_sum = 0.0
    kl_sum = 0.0
    steps = 0
    braked = False
    rng = np.random.default_rng()

    for _ in range(epochs):
        perm = rng.permutation(N)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            x_t = torch.from_numpy(obs_arr[idx]).to(device).float()
            l_t = torch.from_numpy(leg_arr[idx]).to(device)
            v_t = torch.from_numpy(valid_arr[idx]).to(device)
            tgt_t = torch.from_numpy(pi_tgt[idx]).to(device)
            ref_lp_t = torch.from_numpy(ref_lp[idx]).to(device)
            ref_kl_t = torch.from_numpy(ref_klogits[idx]).to(device)

            opt.zero_grad(set_to_none=True)
            lp_new, klogits_new = _eval_candidates_logp(
                torch, pp, x_t, l_t,
                torch.from_numpy(ck_arr[idx]).to(device),
                torch.from_numpy(csl_arr[idx]).to(device),
                torch.from_numpy(cto_arr[idx]).to(device),
                torch.from_numpy(cc_arr[idx]).to(device),
                v_t,
            )
            # Mirror-descent KL(pi_target || p_theta) over the K evaluated candidates
            lp_masked = lp_new.masked_fill(~v_t, -1e9)
            log_p_rel = torch.log_softmax(lp_masked, dim=-1)
            md_ce = -(tgt_t * log_p_rel.masked_fill(~v_t, 0.0)).sum(dim=-1)
            tgt_ent = -(tgt_t * torch.log(tgt_t.clamp_min(1e-12))).sum(dim=-1)
            md_loss = (md_ce - tgt_ent).mean()

            # Full-head anchor KL on searched states: kind KL + squared log-prob drift on default action
            p_old_k = torch.softmax(ref_kl_t, dim=-1)
            log_p_old_k = torch.log_softmax(ref_kl_t, dim=-1)
            log_p_new_k = torch.log_softmax(klogits_new, dim=-1)
            kind_kl = (p_old_k * (log_p_old_k - log_p_new_k)).sum(dim=-1).mean()
            def_drift = 0.5 * ((lp_new[:, 0] - ref_lp_t[:, 0]) ** 2).mean()
            kl_loss = kind_kl + def_drift

            # Optional unsearched state anchor KL
            if M_anc > 0:
                ai = rng.integers(0, M_anc, size=min(batch_size // 2, M_anc))
                ax_t = torch.from_numpy(anc_obs[ai]).to(device).float()
                al_t = torch.from_numpy(anc_leg[ai]).to(device)
                alp_new, _, _ = pp.evaluate(
                    ax_t, al_t,
                    torch.from_numpy(anc_k[ai]).to(device),
                    torch.from_numpy(anc_sl[ai]).to(device),
                    torch.from_numpy(anc_to[ai]).to(device),
                    torch.from_numpy(anc_c[ai]).to(device),
                )
                _, _, acls = pp.m.encode(ax_t)
                akl_new = pp.m.kind_logits(acls, pp.refine_legal(ax_t, al_t))
                akl_old = torch.from_numpy(anc_ref_kl[ai]).to(device)
                ap_old = torch.softmax(akl_old, dim=-1)
                anc_kind_kl = (ap_old * (torch.log_softmax(akl_old, dim=-1) - torch.log_softmax(akl_new, dim=-1))).sum(dim=-1).mean()
                anc_lp_old = torch.from_numpy(anc_ref_lp[ai]).to(device)
                anc_drift = 0.5 * ((alp_new.float() - anc_lp_old) ** 2).mean()
                kl_loss = 0.5 * kl_loss + 0.5 * (anc_kind_kl + anc_drift)

            loss = md_loss + kl_coef * kl_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pp.m.parameters(), max_grad)
            opt.step()

            kl_val = float(kl_loss.detach().cpu())
            md_sum += float(md_loss.detach().cpu())
            kl_sum += kl_val
            steps += 1
            if target_kl > 0 and kl_val > target_kl:
                braked = True
                break
        if braked:
            break

    return {
        "n_searched": N,
        "dropped": dropped,
        "n_anchor": M_anc,
        "active_frac": active_frac,
        "md_loss": md_sum / max(steps, 1),
        "kl_loss": kl_sum / max(steps, 1),
        "steps": steps,
        "braked": braked,
    }


def online_critic_step(
    torch,
    critic,
    critic_opt,
    init_params: list,
    device,
    replay_chunks: list[list[tuple[np.ndarray, float, int]]],
    stage_coef: float = 0.20,
    l2_anchor: float = 1e-4,
    max_samples: int = 65536,
    batch_size: int = 512,
    max_grad: float = 0.5,
) -> dict:
    """Gentle BF16 co-training update for the fair-play Disjoint Critic on a rolling search replay buffer."""
    flat = [rec for ch in replay_chunks for rec in ch]
    n_tot = len(flat)
    if n_tot == 0:
        return {"n_critic": 0, "v_mse": 0.0, "st_ce": 0.0}
    rng = np.random.default_rng()
    if n_tot > max_samples:
        pick = rng.choice(n_tot, size=max_samples, replace=False)
        flat = [flat[int(i)] for i in pick]
    else:
        rng.shuffle(flat)
    n = len(flat)
    obs_arr = np.stack([r[0] for r in flat], axis=0)
    yw_arr = np.array([r[1] for r in flat], dtype=np.float32)
    st_arr = np.array([r[2] for r in flat], dtype=np.int64)

    critic.train()
    mse_sum = 0.0
    ce_sum = 0.0
    steps = 0
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        x_t = torch.from_numpy(obs_arr[s:e]).to(device).float()
        yw_t = torch.from_numpy(yw_arr[s:e]).to(device)
        st_t = torch.from_numpy(st_arr[s:e]).to(device)

        critic_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, cls = critic.encode(x_t)
            v_win = critic.value(cls).float()[:, 0]
            mse = ((v_win - yw_t) ** 2).mean()
            loss = mse
            st_ce_val = 0.0
            if stage_coef > 0.0 and getattr(critic, "has_stage_head", False):
                st_logits = critic.stage_logits(cls).float()
                st_ce = torch.nn.functional.cross_entropy(st_logits, st_t)
                loss = loss + stage_coef * st_ce
                st_ce_val = float(st_ce.detach().cpu())
        if l2_anchor > 0.0 and init_params:
            l2 = sum(((p - p0) ** 2).sum() for p, p0 in zip(critic.parameters(), init_params, strict=True))
            loss = loss + l2_anchor * l2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad)
        critic_opt.step()

        mse_sum += float(mse.detach().cpu())
        ce_sum += st_ce_val
        steps += 1

    critic.eval()
    return {
        "n_critic": n,
        "v_mse": mse_sum / max(steps, 1),
        "st_ce": ce_sum / max(steps, 1),
    }


def main():
    p = argparse.ArgumentParser(description="Online Gumbel-AlphaZero Policy Iteration (Fair Play)")
    p.add_argument("--init", required=True, help="Starting Actor + fair-play Disjoint Critic checkpoint")
    p.add_argument("--dir", required=True, help="Output directory for checkpoints and logs")
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--runs-per-iter", type=int, default=512)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--shop-depth", type=int, default=2)
    p.add_argument("--m-copies", type=int, default=16)
    p.add_argument("--min-prob", type=float, default=0.08)
    p.add_argument("--min-margin", type=float, default=0.015)
    p.add_argument("--min-t", type=float, default=1.5)
    p.add_argument("--lookahead-blinds", type=int, default=1)
    p.add_argument("--lookahead-steps", type=int, default=35)
    p.add_argument("--round-samples", type=int, default=2)
    p.add_argument("--micro", type=int, default=2048)
    p.add_argument("--max-pool", type=int, default=12288)
    p.add_argument("--last-hand-from", type=int, default=1)
    p.add_argument("--value-source", default="blend", choices=("blend", "critic", "stage_win"))
    p.add_argument("--tau", type=float, default=0.03, help="Gumbel-MuZero Q temperature")
    p.add_argument("--t-floor", type=float, default=1.0, help="Noise filter: ignore |t| < t_floor in soft Q target")
    p.add_argument("--kl-coef", type=float, default=0.5, help="Full-head KL anchor coefficient")
    p.add_argument("--target-kl", type=float, default=0.015, help="KL brake per iteration")
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--anchor-frac", type=float, default=0.15)
    p.add_argument("--train-critic", action="store_true", help="Co-train the fair-play Disjoint Critic online on search rollouts")
    p.add_argument("--critic-lr", type=float, default=1.5e-5)
    p.add_argument("--critic-replay-iters", type=int, default=4, help="Rolling replay buffer window (iterations) for critic co-training")
    p.add_argument("--critic-l2", type=float, default=1e-4, help="L2 weight anchor toward init critic to prevent calibration drift")
    p.add_argument("--stage-coef", type=float, default=0.20)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-runs", type=int, default=2000)
    p.add_argument("--eval-base", type=int, default=5003, help="Dev eval seed base (EXAM=5003; never EVAL=9001)")
    p.add_argument("--seed", type=int, default=61001)
    a = p.parse_args()

    out_dir = Path(a.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "az_online_log.jsonl"

    torch = tp.need_torch()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed)
    device = tp.device_of(torch, False)

    # Load Actor (trainable) and fair-play Disjoint Critic (frozen unless --train-critic)
    model, pp, critic, sig_win = az.load_policy_and_critic(torch, Path(a.init), device)
    assert critic is not None, "init checkpoint must have a fair-play Disjoint Critic"
    critic_opt = None
    critic_init_params: list = []
    critic_replay: list[list[tuple[np.ndarray, float, int]]] = []
    if a.train_critic:
        for param in critic.parameters():
            param.requires_grad_(True)
        critic_init_params = [p.detach().clone() for p in critic.parameters()]
        critic_opt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr, eps=1e-5)
    else:
        for param in critic.parameters():
            param.requires_grad_(False)
    critic.eval()

    # Keep original init extra metadata for clean checkpoint saving
    init_ck = torch.load(Path(a.init), map_location="cpu", weights_only=False)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)

    forbidden = build_forbidden_seeds()
    e = tp.engine()
    eval_seeds_list = tp.eval_seeds(e, a.eval_base, a.eval_runs)

    print(
        f"Online Gumbel-AlphaZero: init={a.init} iters={a.iters} runs/iter={a.runs_per_iter} "
        f"search={a.shop_depth}ply M={a.m_copies} tau={a.tau} t_floor={a.t_floor} kl={a.kl_coef} lr={a.lr}",
        flush=True,
    )

    # Baseline greedy eval (iter 0)
    base_ev = az.run_greedy_baseline(torch, pp, eval_seeds_list, a.stake, a.threads, device)
    best_wr = base_ev["win_rate"]
    print(
        f"[iter 0 BASELINE] GREEDY EXAM({a.eval_runs}): {base_ev['wins']}/{a.eval_runs} = "
        f"{100*base_ev['win_rate']:.2f}%, ante={base_ev['mean_ante']:.2f} in {base_ev['seconds']:.1f}s",
        flush=True,
    )

    def save_ckpt(path: Path, meta: dict):
        extra = {
            "critic": critic.state_dict() if a.train_critic else init_ck["critic"],
            "critic_cfg": init_ck["critic_cfg"],
            "state": init_ck.get("state", {}),
            "az_online": meta,
        }
        tp.save(torch, path, model, extra)

    for it in range(1, a.iters + 1):
        t_it = time.time()
        it_seeds = fresh_seeds(a.seed + it * 100_003, a.runs_per_iter, forbidden)
        col = collect_online_batch(
            torch, pp, model, critic, sig_win, device,
            seeds=it_seeds, stake=a.stake, envs_n=a.envs, threads=a.threads,
            top_k=a.top_k, m_copies=a.m_copies, min_prob=a.min_prob,
            min_margin=a.min_margin, min_t=a.min_t, shop_depth=a.shop_depth,
            lookahead_blinds=a.lookahead_blinds, lookahead_steps=a.lookahead_steps,
            round_samples=a.round_samples, micro=a.micro, max_pool=a.max_pool,
            last_hand_from=a.last_hand_from, value_source=a.value_source,
            anchor_frac=a.anchor_frac, seed_salt=a.seed + it * 997,
        )
        upd = online_mirror_descent_step(
            torch, pp, opt, device,
            col["searched_records"], col["anchor_records"],
            tau=a.tau, t_floor=a.t_floor, kl_coef=a.kl_coef,
            target_kl=a.target_kl, epochs=a.epochs, batch_size=a.batch_size,
        )
        c_upd = None
        if a.train_critic and critic_opt is not None:
            critic_replay.append(col["critic_records"])
            if len(critic_replay) > max(1, a.critic_replay_iters):
                critic_replay.pop(0)
            c_upd = online_critic_step(
                torch, critic, critic_opt, critic_init_params, device,
                critic_replay, stage_coef=a.stage_coef, l2_anchor=a.critic_l2,
            )
        row = {
            "iter": it,
            "search_wr": round(col["win_rate"], 5),
            "search_ante": round(col["mean_ante"], 4),
            "collect_s": round(col["seconds"], 1),
            "searched": col["searched_decisions"],
            "overrides": col["overridden_decisions"],
            "n_train": upd["n_searched"],
            "dropped": upd.get("dropped", 0),
            "active_frac": round(upd["active_frac"], 4),
            "md_loss": round(upd["md_loss"], 6),
            "kl_loss": round(upd["kl_loss"], 6),
            "braked": upd.get("braked", False),
            "iter_s": round(time.time() - t_it, 1),
        }
        c_msg = ""
        if c_upd is not None:
            row["critic_n"] = c_upd["n_critic"]
            row["critic_mse"] = round(c_upd["v_mse"], 5)
            row["critic_st_ce"] = round(c_upd["st_ce"], 5)
            c_msg = f" | V(n={c_upd['n_critic']} mse={c_upd['v_mse']:.4f} st={c_upd['st_ce']:.3f})"
        print(
            f"[iter {it:2d}/{a.iters}] search={100*col['win_rate']:5.2f}% (ante {col['mean_ante']:.2f}, {col['seconds']:.0f}s) | "
            f"n={upd['n_searched']} (drop={upd.get('dropped',0)}, act={100*upd['active_frac']:.1f}%) | "
            f"md={upd['md_loss']:.5f} kl={upd['kl_loss']:.5f}{' BRAKE' if upd.get('braked') else ''}{c_msg}",
            flush=True,
        )

        if a.eval_every > 0 and it % a.eval_every == 0:
            ev = az.run_greedy_baseline(torch, pp, eval_seeds_list, a.stake, a.threads, device)
            gained = int((ev["won"] & ~base_ev["won"]).sum())
            lost = int((~ev["won"] & base_ev["won"]).sum())
            pval = binom_p_two_sided(gained, lost)
            delta_pp = 100.0 * (ev["win_rate"] - base_ev["win_rate"])
            row["eval_wr"] = round(ev["win_rate"], 5)
            row["eval_ante"] = round(ev["mean_ante"], 4)
            row["eval_delta_pp"] = round(delta_pp, 3)
            row["eval_gained"] = gained
            row["eval_lost"] = lost
            row["eval_p"] = pval
            print(
                f"  >>> EVAL iter {it}: GREEDY EXAM({a.eval_runs}) = {ev['wins']}/{a.eval_runs} = "
                f"{100*ev['win_rate']:.2f}% (ante {ev['mean_ante']:.2f}) | "
                f"{delta_pp:+.2f} pp (+{gained}/-{lost}, p={pval:.4f})",
                flush=True,
            )
            save_ckpt(out_dir / f"iter-{it:04d}.pt", row)
            if ev["win_rate"] > best_wr:
                best_wr = ev["win_rate"]
                save_ckpt(out_dir / "best.pt", row)
                print(f"  *** NEW BEST GREEDY EXAM WR: {100*best_wr:.2f}% -> saved best.pt", flush=True)

        save_ckpt(out_dir / "latest.pt", row)
        with open(log_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")

    print(f"Done {a.iters} Online Gumbel-AlphaZero iterations. Best EXAM greedy WR: {100*best_wr:.2f}%", flush=True)


if __name__ == "__main__":
    main()
