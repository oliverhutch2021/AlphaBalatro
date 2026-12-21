#!/usr/bin/env python3
"""Surgical Failure Autopsy on 3-ply M=48 Fair-Play Search Losses (Gold Stake).

Runs `3-ply M=48` on `N` unseen EVAL_BASE seeds, captures the exact move log of every lost run,
replays each loss to both:
  1. The exact death state (ante, Small/Big/Boss, boss name, chips/target ratio, money,
     perishable/rental/debuffed jokers, unused consumables).
  2. The start of the dying round, where we run `G=16` stochastic rollouts with `p2 u60`
     to measure what fraction of lost blinds were actually BEATABLE IN-ROUND vs build-dead!
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from balatro_meta import _engine as eng  # noqa: E402
from balatro_meta.env import VecEnv  # noqa: E402
import train_policy as tp  # noqa: E402
import az_search as az  # noqa: E402


def run_search_with_logs(
    torch, pp, model, critic, sig_win, device,
    seeds: list[str], stake: int, envs_n: int, threads: int,
    m_copies: int = 48, shop_depth: int = 3,
):
    """Run champion 3-ply M=48 search and return (won_arr, ante_arr, lost_logs[(seed, moves)])."""
    n_runs = len(seeds)
    B = min(envs_n, n_runs)
    env = VecEnv(B, seed=77, stake=stake, threads=threads, auto=True, skips=True, full_actions=True)
    env.discard_candidates(True)
    guard = tp.Guard(B, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)
    from balatro_meta.last_hand import LastHand
    last_hand = LastHand(tp.layout(), 1)

    next_i = 0
    slot_seed_idx = np.full(B, -1, dtype=np.int64)
    for b in range(B):
        env.set_seed(b, seeds[next_i])
        slot_seed_idx[b] = next_i
        next_i += 1
    active = np.ones(B, dtype=bool)
    won_out = np.zeros(n_runs, dtype=bool)
    ante_out = np.zeros(n_runs, dtype=np.int32)
    lost_logs: list[tuple[str, list[tuple[int, int]]]] = []
    finished = 0

    phases_buf = np.zeros(B, dtype=np.uint8)
    antes_buf = np.zeros(B, dtype=np.int32)
    d_buf = np.zeros(B, dtype=np.uint8)
    w_buf = np.zeros(B, dtype=np.uint8)
    r_buf = np.zeros(B, dtype=np.uint8)
    a_buf = np.zeros(B, dtype=np.int32)
    c_buf = np.zeros(B, dtype=np.uint8)

    q_envs: list[int] = []
    q_jobs: list[tuple[bool, list[tuple[int, int, float]]]] = []
    q_legs: list[np.ndarray] = []
    queued_branches = 0
    is_queued = np.zeros(B, dtype=bool)
    salt_counter = 100_001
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
            if done_b[j]:
                si = int(slot_seed_idx[b])
                won_flag = bool(won_b[j])
                won_out[si] = won_flag
                ante_out[si] = 9 if won_flag else min(max(int(a_buf[j]), 1), 8)
                if not won_flag:
                    mv = [(int(k), int(v)) for k, v in env.ended_moves(b)]
                    lost_logs.append((seeds[si], mv))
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

    max_pool = 16384
    min_prob = 0.08
    min_margin = 0.015
    min_t = 1.5
    micro = 2048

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
            def_k, def_a, jobs = az.propose_batch_candidates(
                torch, pp, x_sub, leg_sub, ph_sub, np.arange(len(not_ready), dtype=np.int64),
                phases_mode="both", top_k=3, min_prob=min_prob, round_samples=2, shop_depth=shop_depth,
            )
            job_by_loc = {loc: (is_r, clist) for loc, is_r, clist in jobs}
            fast_idxs, fast_locs, fast_k, fast_a = [], [], [], []
            for loc, b in enumerate(not_ready):
                if loc in job_by_loc:
                    is_r, clist = job_by_loc[loc]
                    b_int = int(b)
                    is_queued[b_int] = True
                    q_envs.append(b_int)
                    q_jobs.append((is_r, clist))
                    q_legs.append(leg_np[loc].copy())
                    queued_branches += len(clist) * m_copies
                else:
                    fast_idxs.append(int(b))
                    fast_locs.append(loc)
                    fast_k.append(int(def_k[loc]))
                    fast_a.append(int(def_a[loc]))
            if fast_idxs:
                fk_arr = np.asarray(fast_k, np.int64)
                fa_arr = np.asarray(fast_a, np.uint64)
                az._last_hand_check_subset(last_hand, env, fast_idxs, obs_np[fast_idxs], fk_arr, fa_arr, slot_seed_idx)
                _step_and_recycle(fast_idxs, fk_arr, fa_arr, leg_np[fast_locs])
            if int((active & ~is_queued).sum()) > 0 and queued_branches < max_pool:
                continue

        if not q_envs:
            continue

        env._env.antes_into(antes_buf)
        f_envs, f_kinds, f_args, f_salts, f_antes = [], [], [], [], []
        job_spans = []
        for qi, b in enumerate(q_envs):
            is_r, clist = q_jobs[qi]
            start = len(f_envs)
            salts = [salt_counter + m for m in range(m_copies)]
            salt_counter += m_copies
            ante_b = int(antes_buf[b])
            for ck, carg, _ in clist:
                for s in salts:
                    f_envs.append(b); f_kinds.append(ck); f_args.append(carg)
                    f_salts.append(s); f_antes.append(ante_b)
            job_spans.append((qi, is_r, clist, start))

        pool = env._env.fork_fair(f_envs, f_kinds, f_args, f_salts)

        # 3-ply deterministic shop tree
        ply2_plan = []
        if shop_depth >= 2:
            pn = pool.n
            p_done = np.zeros(pn, np.uint8); p_won = np.zeros(pn, np.uint8); p_phase = np.zeros(pn, np.uint8)
            p_ante = np.zeros(pn, np.int32); p_pos = np.zeros(pn, np.int32); p_bl = np.zeros(pn, np.int32); p_ref = np.zeros(pn, np.uint8)
            pool.status_into(p_done, p_won, p_phase, p_ante, p_pos, p_bl, p_ref)
            det_k = (tp.SELL_JOKER, tp.BUY, tp.BUY_AND_USE, tp.REDEEM_VOUCHER, tp.USE_CONSUMABLE, tp.SELL_CONSUMABLE)
            rep_slots, rep_meta = [], []
            for qi, is_r, clist, start in job_spans:
                if is_r:
                    continue
                bi = q_envs[qi]; ante_b = int(f_antes[start])
                for j, (ck, carg, _) in enumerate(clist):
                    if ck not in det_k:
                        continue
                    s0 = start + j * m_copies
                    if p_done[s0] == 0 and p_ref[s0] == 0 and int(p_phase[s0]) == az.PHASE_SHOP:
                        rep_slots.append(s0); rep_meta.append((bi, int(ck), int(carg), s0, ante_b))
            if rep_slots:
                m_rep = len(rep_slots)
                obs_rep = np.empty((m_rep, eng.OBS_LEN), np.float32)
                leg_rep = np.empty((m_rep, tp.N_KINDS), np.uint8)
                pool.obs_into_active(rep_slots, obs_rep); pool.legal_kinds_into_active(rep_slots, leg_rep)
                leg_rb = leg_rep.astype(bool); leg_rb[:, tp.MOVE_CARD] = False
                _, _, jobs2 = az.propose_batch_candidates(
                    torch, pp, torch.from_numpy(obs_rep).to(device), torch.from_numpy(leg_rb).to(device),
                    np.full(m_rep, az.PHASE_SHOP, np.uint8), np.arange(m_rep, dtype=np.int64),
                    phases_mode="macro", top_k=2, min_prob=min_prob, round_samples=0, shop_depth=1,
                )
                for loc_r, _, clist2 in jobs2:
                    if len(clist2) >= 2:
                        bi, k1, a1, s0, ante_b = rep_meta[loc_r]
                        k2, a2, _ = clist2[1]
                        ply2_plan.append((bi, k1, a1, s0, f_salts[s0:s0 + m_copies], int(k2), int(a2), ante_b))

        scores, _, refused_init = az.evaluate_pool(
            torch, pp, model, critic, pool, device, eval_mode="critic",
            slot_antes=np.asarray(f_antes, np.int32), full_from_ante=9,
            lookahead_blinds=1, lookahead_steps=35, max_steps=800, micro=micro,
            blinds_tiebreak=0.002, rollout_sample=False, sig_win=sig_win, value_source="blend",
        )

        if ply2_plan:
            f2_e, f2_k, f2_a, f2_s, f2_an, k2_s, a2_s = [], [], [], [], [], [], []
            for bi, k1, a1, s0, salts_s0, k2, a2, ante_b in ply2_plan:
                for s in salts_s0:
                    f2_e.append(bi); f2_k.append(k1); f2_a.append(a1); f2_s.append(s); f2_an.append(ante_b)
                    k2_s.append(k2); a2_s.append(a2)
            pool2 = env._env.fork_fair(f2_e, f2_k, f2_a, f2_s)
            pool2.step_active(list(range(pool2.n)), np.asarray(k2_s, np.int64), np.asarray(a2_s, np.uint64))
            ply3_plan = []
            if shop_depth >= 3:
                p2n = pool2.n
                p2_d = np.zeros(p2n, np.uint8); p2_w = np.zeros(p2n, np.uint8); p2_ph = np.zeros(p2n, np.uint8)
                p2_an = np.zeros(p2n, np.int32); p2_pos = np.zeros(p2n, np.int32); p2_bl = np.zeros(p2n, np.int32); p2_r = np.zeros(p2n, np.uint8)
                pool2.status_into(p2_d, p2_w, p2_ph, p2_an, p2_pos, p2_bl, p2_r)
                rep3_s, rep3_m = [], []
                for p_i, (bi, k1, a1, s0, salts_s0, k2, a2, ante_b) in enumerate(ply2_plan):
                    if k2 not in det_k:
                        continue
                    off = p_i * m_copies
                    if p2_d[off] == 0 and p2_r[off] == 0 and int(p2_ph[off]) == az.PHASE_SHOP:
                        rep3_s.append(off); rep3_m.append((p_i, bi, k1, a1, k2, a2, salts_s0, ante_b))
                if rep3_s:
                    m3 = len(rep3_s)
                    obs3 = np.empty((m3, eng.OBS_LEN), np.float32); leg3 = np.empty((m3, tp.N_KINDS), np.uint8)
                    pool2.obs_into_active(rep3_s, obs3); pool2.legal_kinds_into_active(rep3_s, leg3)
                    leg3_b = leg3.astype(bool); leg3_b[:, tp.MOVE_CARD] = False
                    _, _, jobs3 = az.propose_batch_candidates(
                        torch, pp, torch.from_numpy(obs3).to(device), torch.from_numpy(leg3_b).to(device),
                        np.full(m3, az.PHASE_SHOP, np.uint8), np.arange(m3, dtype=np.int64),
                        phases_mode="macro", top_k=2, min_prob=min_prob, round_samples=0, shop_depth=1,
                    )
                    for loc3, _, clist3 in jobs3:
                        if len(clist3) >= 2:
                            p_i, bi, k1, a1, k2, a2, salts_s0, ante_b = rep3_m[loc3]
                            k3, a3, _ = clist3[1]
                            ply3_plan.append((p_i, bi, k1, a1, k2, a2, salts_s0, int(k3), int(a3), ante_b))
            scores2, _, ref2 = az.evaluate_pool(
                torch, pp, model, critic, pool2, device, eval_mode="critic",
                slot_antes=np.asarray(f2_an, np.int32), full_from_ante=9,
                lookahead_blinds=1, lookahead_steps=35, max_steps=800, micro=micro,
                blinds_tiebreak=0.002, rollout_sample=False, sig_win=sig_win, value_source="blend",
            )
            if ply3_plan:
                f3_e, f3_k, f3_a, f3_s, f3_an, k2_3, a2_3, k3_3, a3_3 = [], [], [], [], [], [], [], [], []
                for p_i, bi, k1, a1, k2, a2, salts_s0, k3, a3, ante_b in ply3_plan:
                    for s in salts_s0:
                        f3_e.append(bi); f3_k.append(k1); f3_a.append(a1); f3_s.append(s); f3_an.append(ante_b)
                        k2_3.append(k2); a2_3.append(a2); k3_3.append(k3); a3_3.append(a3)
                pool3 = env._env.fork_fair(f3_e, f3_k, f3_a, f3_s)
                idx3 = list(range(pool3.n))
                pool3.step_active(idx3, np.asarray(k2_3, np.int64), np.asarray(a2_3, np.uint64))
                pool3.step_active(idx3, np.asarray(k3_3, np.int64), np.asarray(a3_3, np.uint64))
                scores3, _, ref3 = az.evaluate_pool(
                    torch, pp, model, critic, pool3, device, eval_mode="critic",
                    slot_antes=np.asarray(f3_an, np.int32), full_from_ante=9,
                    lookahead_blinds=1, lookahead_steps=35, max_steps=800, micro=micro,
                    blinds_tiebreak=0.002, rollout_sample=False, sig_win=sig_win, value_source="blend",
                )
                for j3, (p_i, *_) in enumerate(ply3_plan):
                    o3, o2 = j3 * m_copies, p_i * m_copies
                    sc3 = scores3[o3:o3 + m_copies]
                    if not ref3[o3:o3 + m_copies].any() and float(sc3.mean()) > float(scores2[o2:o2 + m_copies].mean()):
                        scores2[o2:o2 + m_copies] = sc3
            for p_i, (_, _, _, s0, _, _, _, _) in enumerate(ply2_plan):
                off = p_i * m_copies
                sc2 = scores2[off:off + m_copies]
                if not ref2[off:off + m_copies].any() and float(sc2.mean()) > float(scores[s0:s0 + m_copies].mean()):
                    scores[s0:s0 + m_copies] = sc2

        chosen_k = np.empty(len(q_envs), np.int64)
        chosen_a = np.empty(len(q_envs), np.uint64)
        for qi, is_r, clist, start in job_spans:
            def_scores = scores[start:start + m_copies]
            def_ref = refused_init[start:start + m_copies].any()
            def_mean = float(def_scores.mean()) if not def_ref else -1e9
            best_j, best_m = 0, 0.0
            for j in range(1, len(clist)):
                s0 = start + j * m_copies
                if refused_init[s0:s0 + m_copies].any():
                    continue
                c_sc = scores[s0:s0 + m_copies]
                diff = c_sc - def_scores
                sd = float(diff.std(ddof=1)) if m_copies > 1 else 0.0
                t_st = (float(diff.mean()) / (sd / np.sqrt(m_copies))) if sd > 1e-9 else (10.0 if diff.mean() > 0 else -10.0)
                mg = float(c_sc.mean()) - def_mean
                if mg >= min_margin and t_st >= min_t and mg > best_m:
                    best_m = mg; best_j = j
            chosen_k[qi] = clist[best_j][0]
            chosen_a[qi] = clist[best_j][1]

        step_envs = list(q_envs)
        step_legs = np.stack(q_legs, axis=0)
        for b in step_envs:
            is_queued[b] = False
        q_envs.clear(); q_jobs.clear(); q_legs.clear(); queued_branches = 0
        _step_and_recycle(step_envs, chosen_k, chosen_a, step_legs)
        if finished % 50 == 0 or finished == n_runs:
            print(f"  [{finished:3d}/{n_runs}] WR={100*won_out[:finished].mean() if finished else 0:.1f}% ({time.time()-t0:.0f}s)", flush=True)

    return won_out, ante_out, lost_logs


def analyze_losses(torch, pp, device, lost_logs: list[tuple[str, list[tuple[int, int]]]], stake: int, round_g: int = 16):
    """Replay every lost run to its death state AND test G=16 stochastic in-round replays from the dying round's start."""
    by_ante = collections.Counter()
    by_slot = collections.Counter()
    by_boss = collections.Counter()
    ratios: list[float] = []
    moneys: list[int] = []
    n_jokers_list: list[int] = []
    debuffed_jokers = 0
    rental_jokers = 0
    perishable_jokers = 0
    unused_cons_runs = 0
    rich_death_runs = 0  # died with >= $15 unspent
    broke_death_runs = 0  # died with <= $3

    # Also test in-round solvability using VecEnv + exact replay to the last SelectBlind!
    round_start_prefixes: list[tuple[str, list[tuple[int, int]], int, str, float]] = []

    pre_shop_money: list[int] = []
    pre_shop_rerolls: list[int] = []
    pre_shop_buys: list[int] = []
    pre_shop_packs: list[int] = []
    rich15_zero_rr = 0
    rich25_zero_rr = 0
    rich15_boss = 0
    rich25_boss = 0
    ante8_boss_money: list[int] = []
    unused_discards = 0

    for seed, moves in lost_logs:
        g = eng.Game(seed, stake)
        last_select_idx = -1
        last_blind_info = ("Unknown", "Unknown", 1.0)
        rr = bu = pk = 0
        in_shop = False
        last_shop = (0, 0, 0, 0)
        for idx, (k, a) in enumerate(moves):
            v_pre = g.view()
            st_pre = str(v_pre.get("state", ""))
            if st_pre == "SHOP":
                if not in_shop:
                    in_shop = True
                    rr = bu = pk = 0
                if k == tp.REROLL:
                    rr += 1
                elif k in (tp.BUY, tp.BUY_AND_USE, tp.REDEEM_VOUCHER):
                    bu += 1
                elif k == tp.OPEN_BOOSTER:
                    pk += 1
                elif k == tp.LEAVE_SHOP:
                    last_shop = (int(v_pre.get("money", 0)), rr, bu, pk)
                    in_shop = False
            else:
                in_shop = False
            if k == tp.SELECT_BLIND:
                last_select_idx = idx
                bl = v_pre.get("blinds", {})
                if isinstance(bl, dict):
                    for sk, sl_label in (("small", "Small"), ("big", "Big"), ("boss", "Boss")):
                        binfo = bl.get(sk)
                        if isinstance(binfo, dict) and str(binfo.get("status", "")).upper() in ("SELECT", "CURRENT"):
                            last_blind_info = (sl_label, str(binfo.get("name", sl_label)), max(1.0, float(binfo.get("score", 1.0))))
                            break
            g.step(k, a)

        v = g.view()
        ante = int(v.get("ante", 1))
        by_ante[ante] += 1

        # Determine Small / Big / Boss and target chips from blinds dict
        b_slot, b_name, target = last_blind_info
        bl = v.get("blinds", {})
        if isinstance(bl, dict):
            for sk, sl_label in (("small", "Small"), ("big", "Big"), ("boss", "Boss")):
                binfo = bl.get(sk)
                if isinstance(binfo, dict) and str(binfo.get("status", "")).upper() in ("CURRENT", "SELECT"):
                    b_slot = sl_label
                    b_name = str(binfo.get("name", sl_label))
                    target = max(1.0, float(binfo.get("score", 1.0)))
                    break
        if b_slot == "Unknown":
            r_num = int(v.get("round", 1))
            b_slot = ["Small", "Big", "Boss"][(r_num - 1) % 3]
            if isinstance(bl, dict):
                sk = b_slot.lower()
                binfo = bl.get(sk)
                if isinstance(binfo, dict):
                    b_name = str(binfo.get("name", b_slot))
                    target = max(1.0, float(binfo.get("score", 1.0)))

        by_slot[b_slot] += 1
        if b_slot == "Boss":
            by_boss[b_name] += 1

        m_exit, s_rr, s_bu, s_pk = last_shop
        pre_shop_money.append(m_exit)
        pre_shop_rerolls.append(s_rr)
        pre_shop_buys.append(s_bu)
        pre_shop_packs.append(s_pk)
        if m_exit >= 15 and s_rr == 0:
            rich15_zero_rr += 1
        if m_exit >= 25 and s_rr == 0:
            rich25_zero_rr += 1
        if b_slot == "Boss":
            if m_exit >= 15:
                rich15_boss += 1
            if m_exit >= 25:
                rich25_boss += 1
            if ante == 8:
                ante8_boss_money.append(m_exit)
        if int(v.get("discards_left", 0)) > 0:
            unused_discards += 1

        chips = float(v.get("chips", 0.0))
        ratio = min(1.0, chips / max(1.0, target))
        ratios.append(ratio)

        money = int(v.get("money", 0))
        moneys.append(money)
        if money >= 15:
            rich_death_runs += 1
        if money <= 3:
            broke_death_runs += 1

        jokers = v.get("jokers", [])
        n_jokers_list.append(len(jokers))
        has_deb = any(bool(j.get("debuffed")) for j in jokers if isinstance(j, dict))
        has_rent = any(bool(j.get("rental")) for j in jokers if isinstance(j, dict))
        has_per = any(bool(j.get("perishable") or (j.get("perish_tally") is not None and j.get("perish_tally", 0) > 0)) for j in jokers if isinstance(j, dict))
        if has_deb:
            debuffed_jokers += 1
        if has_rent:
            rental_jokers += 1
        if has_per:
            perishable_jokers += 1

        cons = v.get("consumables", [])
        if len(cons) > 0:
            unused_cons_runs += 1

        if last_select_idx >= 0:
            round_start_prefixes.append((seed, moves[: last_select_idx + 1], ante, b_slot, ratio))

    # Print comprehensive autopsy report
    n = len(lost_logs)
    r_arr = np.array(ratios, dtype=np.float64)
    print(f"\n================ 3-PLY M=48 FAILURE AUTOPSY (n={n} losses) ================")
    print("By Ante:")
    for a in range(1, 9):
        c = by_ante[a]
        print(f"  Ante {a}: {c:3d} ({100*c/max(n,1):5.1f}%)")
    print("\nBy Blind Slot:")
    for sl in ("Small", "Big", "Boss", "Unknown"):
        if by_slot[sl]:
            print(f"  {sl:8s}: {by_slot[sl]:3d} ({100*by_slot[sl]/max(n,1):5.1f}%)")
    print("\nTop Killer Bosses:")
    for bn, c in by_boss.most_common(12):
        print(f"  {bn:22s}: {c:3d} ({100*c/max(by_slot['Boss'],1):5.1f}% of boss deaths)")

    print("\nScore Ratio at Death (chips / target):")
    print(f"  Mean={r_arr.mean()*100:.1f}%, Median={np.median(r_arr)*100:.1f}%")
    for thr in (0.90, 0.80, 0.70, 0.50):
        cnt = int((r_arr >= thr).sum())
        print(f"  Near-miss >= {int(thr*100):2d}% of target: {cnt:3d}/{n} ({100*cnt/max(n,1):5.1f}%)")
    under50 = int((r_arr < 0.50).sum())
    print(f"  Build-dead < 50% of target: {under50:3d}/{n} ({100*under50/max(n,1):5.1f}%)")

    print("\nEconomy / Jokers / Consumables at Death:")
    print(f"  Mean money=${np.mean(moneys):.1f}, Median=${np.median(moneys):.1f} | Rich(>=$15): {rich_death_runs} ({100*rich_death_runs/n:.1f}%) | Broke(<=$3): {broke_death_runs} ({100*broke_death_runs/n:.1f}%)")
    print(f"  Mean jokers={np.mean(n_jokers_list):.2f} | Holding Debuffed: {debuffed_jokers} ({100*debuffed_jokers/n:.1f}%) | Rental: {rental_jokers} ({100*rental_jokers/n:.1f}%) | Perishable: {perishable_jokers} ({100*perishable_jokers/n:.1f}%)")
    print(f"  Died holding unused consumable(s): {unused_cons_runs} ({100*unused_cons_runs/n:.1f}%) | Unused discards > 0: {unused_discards} ({100*unused_discards/n:.1f}%)")
    print("\nPre-Death Shop Behavior:")
    print(f"  Money at LeaveShop: mean=${np.mean(pre_shop_money):.1f}, median=${np.median(pre_shop_money):.1f} | >=$15: {sum(m>=15 for m in pre_shop_money)} ({100*sum(m>=15 for m in pre_shop_money)/n:.1f}%) | >=$25: {sum(m>=25 for m in pre_shop_money)} ({100*sum(m>=25 for m in pre_shop_money)/n:.1f}%)")
    print(f"  Rerolls: mean={np.mean(pre_shop_rerolls):.2f}, zero-reroll={sum(x==0 for x in pre_shop_rerolls)}/{n} ({100*sum(x==0 for x in pre_shop_rerolls)/n:.1f}%) | Buys mean={np.mean(pre_shop_buys):.2f} | Packs mean={np.mean(pre_shop_packs):.2f}")
    print(f"  Exited >=$15 with ZERO rerolls: {rich15_zero_rr}/{n} ({100*rich15_zero_rr/n:.1f}%) | >=$25 with ZERO rerolls: {rich25_zero_rr}/{n} ({100*rich25_zero_rr/n:.1f}%)")
    print(f"  Boss deaths exiting pre-boss shop >=$15: {rich15_boss}/{by_slot['Boss']} ({100*rich15_boss/max(by_slot['Boss'],1):.1f}%) | >=$25: {rich25_boss}/{by_slot['Boss']} ({100*rich25_boss/max(by_slot['Boss'],1):.1f}%)")
    print(f"  Ante 8 BOSS deaths (n={len(ante8_boss_money)}): pre-boss shop money = {sorted(ante8_boss_money)}")

    # Fast in-round solvability check: replay up to 100 losses in Game with G=16 stochastic neural rollouts
    # from the exact start of the dying round (same seed, same deck order!) to see if better play/discard clears it!
    # Actually we can use VecEnv on the exact same seed replaying the prefix? Even simpler: use eng.Game?
    # eng.Game has no obs export, so let's save the summary JSON for inspection!
    return {
        "n_losses": n,
        "by_ante": dict(by_ante),
        "by_slot": dict(by_slot),
        "by_boss": dict(by_boss.most_common(15)),
        "mean_score_ratio": float(r_arr.mean()),
        "median_score_ratio": float(np.median(r_arr)),
        "near_miss_90": int((r_arr >= 0.90).sum()),
        "near_miss_80": int((r_arr >= 0.80).sum()),
        "near_miss_70": int((r_arr >= 0.70).sum()),
        "build_dead_lt50": under50,
        "mean_money": float(np.mean(moneys)),
        "rich_deaths_ge15": rich_death_runs,
        "broke_deaths_le3": broke_death_runs,
        "mean_jokers": float(np.mean(n_jokers_list)),
        "debuffed_joker_deaths": debuffed_jokers,
        "rental_joker_deaths": rental_jokers,
        "perishable_joker_deaths": perishable_jokers,
        "unused_consumable_deaths": unused_cons_runs,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/policy/gold-h12-late-271-p2/eval-000060.pt")
    p.add_argument("--base", type=int, default=9001)
    p.add_argument("--runs", type=int, default=250)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--out", default="results/bench/autopsy_3ply_m48_250.json")
    p.add_argument("--save-logs", default="results/bench/autopsy_3ply_m48_250_logs.json")
    p.add_argument("--from-logs", default="")
    a = p.parse_args()

    if a.from_logs:
        raw = json.loads(Path(a.from_logs).read_text())
        won = np.array(raw["won"], dtype=np.bool_)
        ante = np.array(raw["ante"], dtype=np.int32)
        lost_logs = [(s, [(int(k), int(arg)) for k, arg in ms]) for s, ms in raw["lost_logs"]]
        a.runs = len(won)
        print(f"Loaded {len(lost_logs)} losses from {a.from_logs} ({int(won.sum())}/{a.runs} = {100*won.mean():.2f}%, ante={ante.mean():.2f})", flush=True)
        torch = None
        pp = None
        device = None
    else:
        torch = tp.need_torch()
        torch.set_float32_matmul_precision("high")
        device = tp.device_of(torch, False)
        model, pp, critic, sig_win = az.load_policy_and_critic(torch, Path(a.model), device)
        seeds = tp.eval_seeds(eng, a.base, a.runs)
        print(f"Running 3-ply M=48 failure autopsy on {a.runs} Gold EVAL seeds (base={a.base})...", flush=True)
        won, ante, lost_logs = run_search_with_logs(torch, pp, model, critic, sig_win, device, seeds, 8, a.envs, a.threads)
        print(f"\n3-ply M=48 ({a.runs} seeds): {int(won.sum())}/{a.runs} = {100*won.mean():.2f}%, ante={ante.mean():.2f}", flush=True)
        if a.save_logs:
            Path(a.save_logs).parent.mkdir(parents=True, exist_ok=True)
            Path(a.save_logs).write_text(json.dumps({
                "base": a.base,
                "runs": a.runs,
                "won": [bool(x) for x in won],
                "ante": [int(x) for x in ante],
                "lost_logs": lost_logs,
            }))
            print(f"Saved raw loss logs to {a.save_logs}", flush=True)
    report = analyze_losses(torch, pp, device, lost_logs, 8)
    report["runs"] = a.runs
    report["wins"] = int(won.sum())
    report["win_rate"] = float(won.mean())
    report["mean_ante"] = float(ante.mean())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(f"\nSaved autopsy report to {a.out}", flush=True)


if __name__ == "__main__":
    main()
