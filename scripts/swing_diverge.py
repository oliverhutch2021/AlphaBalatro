"""Exact-Prefix Swing-Seed Divergence Harvesting & Causal Divergence DPO.

Core idea:
  GRPO proved ~36-40% of Gold Stake seeds are *swing seeds* under our current w256 policy
  (the same seed wins on some rollouts and loses on others). Standard PPO/GRPO smears the
  win/loss credit across ~250 moves per run, 98% of which are routine or identical.

  Instead, we run `G` (default 16) copies of each fresh Gold Stake seed (strictly rejecting
  EVAL_BASE, EXAM_BASE, and reserve 912121) and build the exact-prefix move tree:
    - Because Balatro is 100% deterministic given (seed, move_history), every copy sharing
      the same prefix `(kind_0, arg_0)..(kind_{t-1}, arg_{t-1})` is at the EXACT same screen
      state `s_t` with the EXACT same future deck/shop RNG stream.
    - Whenever a mixed prefix node (containing >=1 win and >=1 loss) splits into different
      actions at move `t`, we record the exact empirical conditional win rate `p_win(a | s_t)`
      of every branch at that split (and continue recursing into any child branch that is
      still mixed!).
    - Every extracted preference pair `(s_t, a_hi, a_lo)` has:
        * 100% identical past AND future seed RNG (zero seed-luck confounding)
        * Full multi-step trajectory co-adaptation after `s_t` (unlike 1-step forks)
        * Both `a_hi` and `a_lo` genuinely sampled by the policy (guaranteed legal, finite logp)
        * Exact statistical confidence weight `w = (p_hi - p_lo) * sqrt(n_hi * n_lo / (n_hi + n_lo))`

  `train` then fine-tunes the policy with confidence-weighted DPO + full-distribution KL
  anchoring exclusively on these exact causal pivot points, and gates on paired unseen Gold
  Stake seeds (`EXAM_BASE` or `EVAL_BASE`).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))

import diagnose_policy as dp  # noqa: E402
import train_policy as tp  # noqa: E402
from balatro_meta.env import VecEnv  # noqa: E402


def pack_cards_u32(cards_bool: np.ndarray) -> np.ndarray:
    bits = (1 << np.arange(cards_bool.shape[-1], dtype=np.uint32))[None, :]
    return (cards_bool.astype(np.uint32) * bits).sum(axis=-1, dtype=np.uint32)


def unpack_cards_bool(packed: np.ndarray, width: int = tp.MAX_HAND) -> np.ndarray:
    bits = (1 << np.arange(width, dtype=np.uint32))[None, :]
    return (packed[:, None].astype(np.uint32) & bits) != 0


def phase_name(leg_row: np.ndarray) -> str:
    if leg_row[tp.LEAVE_SHOP]:
        return "shop"
    if leg_row[tp.PACK_SKIP]:
        return "pack"
    if leg_row[tp.SELECT_BLIND]:
        return "blind"
    if leg_row[tp.PLAY] or leg_row[tp.DISCARD]:
        return "round"
    return "other"


def rollout_seed_batch(
    torch,
    pp: tp.Parts,
    env: VecEnv,
    seeds: list[str],
    group_size: int,
    device,
    max_steps: int = 550,
    shop_temp: float = 1.0,
    round_temp: float = 1.0,
):
    """Roll out `len(seeds)` seeds x `group_size` identical copies each to episode completion,
    keeping per-step `(x, legal, kind, slot, to, cards_u32, arg)` only for *mixed* active prefix
    groups (huge RAM savings — once a seed or branch is dead/monomorphic, we stop storing obs)."""
    t0 = time.time()
    n_seeds = len(seeds)
    N = n_seeds * group_size
    assert N == env.n

    for g, sd in enumerate(seeds):
        base = g * group_size
        for j in range(group_size):
            env.set_seed(base + j, sd)

    active = np.ones(N, dtype=bool)
    guard = tp.Guard(N, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)
    ep_moves = np.zeros(N, dtype=np.int32)
    ep_blinds = np.zeros(N, dtype=np.int32)
    ep_won = np.zeros(N, dtype=bool)
    ep_ante = np.ones(N, dtype=np.int32)

    # Track per-env prefix_id (initially all copies of seed g share prefix_id = g).
    # Only envs whose current prefix_id has count >= 2 can ever split at the current step!
    prefix_id = np.repeat(np.arange(n_seeds, dtype=np.int64), group_size)
    next_prefix_id = n_seeds

    # Store candidate split events: list of dicts with shared `(x, legal)` + per-branch member env_ids & action parts.
    split_events: list[dict] = []

    pp.m.eval()
    obs_len = tp.engine().OBS_LEN
    obs_buf = np.empty((N, obs_len), dtype=np.float32)
    leg_buf = np.empty((N, tp.N_KINDS), dtype=np.uint8)
    use_temp = (abs(shop_temp - 1.0) > 1e-6) or (abs(round_temp - 1.0) > 1e-6)

    for step_t in range(max_steps):
        act_idx = np.flatnonzero(active)
        m = len(act_idx)
        if m == 0:
            break
        idx_list = act_idx.tolist()
        x_view = obs_buf[:m]
        leg_view = leg_buf[:m]
        env._env.obs_into_subset(idx_list, x_view)
        env._env.legal_kinds_into_subset(idx_list, leg_view)
        leg_raw = leg_view.astype(bool)

        # Exact Guard subset masking
        leg_sub = leg_raw & ~guard.blocked[act_idx]
        too_free = guard.free[act_idx] >= tp.FREE_STREAK
        if too_free.any():
            leg_sub[too_free, tp.MOVE_CARD] = False
            leg_sub[too_free, tp.MOVE_JOKER] = False
        leg_sub[:, tp.MOVE_CARD] = False
        in_shop = leg_raw[:, tp.LEAVE_SHOP] | leg_raw[:, tp.PACK_SKIP]
        capped = (guard.shop_moves[act_idx] >= tp.SHOP_CAP) & in_shop
        if capped.any():
            leave = np.zeros(tp.N_KINDS, dtype=bool)
            leave[[tp.LEAVE_SHOP, tp.PACK_SKIP]] = True
            leg_sub[capped] &= leave
        none_left = ~(leg_sub & guard.allowed).any(1)
        if none_left.any():
            leg_sub[none_left] = leg_raw[none_left]

        x_t = torch.from_numpy(x_view).to(device, non_blocking=True)
        leg_t = torch.from_numpy(leg_sub).to(device, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if not use_temp:
                k_t, s_t, to_t, c_t, _, _ = pp.act(x_t, leg_t, greedy=False, skip_value=True)
            else:
                m_net = pp.m
                span_start, has_slot_t, has_to_t = pp._tables(device)
                leg_ref = pp.refine_legal(x_t, leg_t)
                h, pres, cls = m_net.encode(x_t)
                kl = m_net.kind_logits(cls, leg_ref)
                is_macro = leg_ref[:, tp.LEAVE_SHOP] | leg_ref[:, tp.PACK_SKIP] | leg_ref[:, tp.SELECT_BLIND]
                inv_t = torch.where(
                    is_macro,
                    torch.full((m,), 1.0 / max(shop_temp, 1e-3), device=device),
                    torch.full((m,), 1.0 / max(round_temp, 1e-3), device=device),
                )[:, None]
                kl_s = torch.where(kl > -1e8, kl * inv_t, kl)
                k_t = torch.distributions.Categorical(logits=kl_s).sample()
                sl, sok = m_net.slot_logits(h, pres, cls, k_t)
                sl, sok = pp.refine_slot_logits(x_t, k_t, sl, sok)
                has_slot = has_slot_t[k_t] & sok.any(1)
                sl_s = torch.where(sl > -1e8, sl * inv_t, sl)
                st = torch.distributions.Categorical(logits=sl_s).sample()
                st = torch.where(has_slot, st, 0)
                s_t = torch.where(has_slot, st - span_start[k_t], -1)
                slot_tok = pp.slot_token(k_t, s_t)
                tl, tok = m_net.to_logits(h, pres, cls, k_t, slot_tok)
                has_to = has_to_t[k_t] & tok.any(1)
                tt = torch.distributions.Categorical(logits=tl).sample()
                to_t = torch.where(has_to, tt - span_start[k_t], -1)
                lo, hi = pp.lo_hi(k_t, x_t, s_t)
                cand = pp.is_candidate(k_t, s_t) & has_slot
                has_cards = (hi > 0) & ~cand
                cl, here = m_net.card_logits(h, pres, cls, k_t, slot_tok, pp.forced(x_t) & has_cards[:, None])
                cl, here = pp.refine_card_logits(x_t, k_t, s_t, cl, here)
                has_cards = has_cards & here.any(1)
                c_t = tp.sample_cards(torch, cl, here & has_cards[:, None], lo, hi, False) & has_cards[:, None]
                c_t = torch.where(cand[:, None], pp.candidate_cards(x_t, k_t, s_t), c_t)

        k_np = k_t.cpu().numpy().astype(np.int64)
        s_np = s_t.cpu().numpy().astype(np.int64)
        to_np = to_t.cpu().numpy().astype(np.int64)
        c_np = c_t.cpu().numpy()
        c_u32 = pack_cards_u32(c_np)
        args_np = tp.to_moves(k_np, s_np, to_np, c_np)

        # Detect exact-prefix splits among active envs sharing a prefix_id with >= 2 members
        pids_act = prefix_id[act_idx]
        pid_groups: dict[int, list[int]] = collections.defaultdict(list)
        for loc_i, pid in enumerate(pids_act):
            pid_groups[int(pid)].append(loc_i)

        for pid, locs in pid_groups.items():
            if len(locs) < 2:
                continue
            # Group members of this exact-prefix node by chosen action `(kind, arg)`
            act_buckets: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
            for loc_i in locs:
                act_buckets[(int(k_np[loc_i]), int(args_np[loc_i]))].append(loc_i)
            if len(act_buckets) < 2:
                continue  # All copies chose the exact same move -> stay merged in same prefix_id!
            # Real split! Assign each child branch a fresh prefix_id and record the shared state ONCE.
            rep_loc = locs[0]
            branches = []
            for (ka, arg_a), b_locs in act_buckets.items():
                new_pid = next_prefix_id
                next_prefix_id += 1
                b_envs = [int(act_idx[li]) for li in b_locs]
                for ei in b_envs:
                    prefix_id[ei] = new_pid
                r0 = b_locs[0]
                branches.append(
                    {
                        "envs": b_envs,
                        "kind": int(k_np[r0]),
                        "slot": int(s_np[r0]),
                        "to": int(to_np[r0]),
                        "cards_u32": int(c_u32[r0]),
                        "arg": int(arg_a),
                    }
                )
            split_events.append(
                {
                    "step": step_t,
                    "seed_idx": int(act_idx[rep_loc] // group_size),
                    "phase": phase_name(leg_sub[rep_loc]),
                    "x": x_view[rep_loc].astype(np.float16).copy(),
                    "legal": leg_sub[rep_loc].copy(),
                    "branches": branches,
                }
            )

        done, won, refused, ante, cleared = env.step_subset(idx_list, k_np, args_np)
        ep_blinds[act_idx] += cleared.astype(np.int32)
        ep_moves[act_idx] += 1
        cut = ep_moves[act_idx] >= max_steps
        ended = done | cut
        if ended.any():
            end_envs = act_idx[ended]
            ep_won[end_envs] = won[ended]
            ep_ante[end_envs] = np.where(won[ended], 9, np.clip(ante[ended], 1, 8))
            active[end_envs] = False

        ref_envs = act_idx[refused]
        if len(ref_envs) > 0:
            guard.blocked[ref_envs, k_np[refused]] = True
        went = ~refused
        went_envs = act_idx[went]
        if len(went_envs) > 0:
            guard.blocked[went_envs] = False
            is_free = (k_np[went] == tp.MOVE_CARD) | (k_np[went] == tp.MOVE_JOKER)
            guard.free[went_envs] = np.where(is_free, guard.free[went_envs] + 1, 0)
        if ended.any():
            guard.free[act_idx[ended]] = 0
            guard.blocked[act_idx[ended]] = False
        guard.shop_moves[act_idx] = np.where(in_shop & ~ended, guard.shop_moves[act_idx] + 1, 0)

    # Filter split_events strictly to MIXED nodes (at least 1 win AND at least 1 loss) and extract pairs!
    pairs: list[dict] = []
    for ev in split_events:
        b_stats = []
        tot_w, tot_n = 0, 0
        for b in ev["branches"]:
            es = b["envs"]
            w_cnt = int(ep_won[es].sum())
            n_cnt = len(es)
            b_mean = float(ep_blinds[es].mean())
            tot_w += w_cnt
            tot_n += n_cnt
            b_stats.append((w_cnt / n_cnt, w_cnt, n_cnt, b_mean, b))
        if tot_w == 0 or tot_w == tot_n:
            continue  # Not a winning-vs-losing divergence!
        # Sort branches by empirical win rate (tie-break by blinds cleared)
        b_stats.sort(key=lambda t: (t[0], t[3]), reverse=True)
        # Extract the strongest contrasting pair (best branch vs worst branch) at this exact split node,
        # plus any additional pairs with clear separation (avoids combinatoric overweighting of 1 node).
        p_hi, w_hi, n_hi, bl_hi, b_hi = b_stats[0]
        p_lo, w_lo, n_lo, bl_lo, b_lo = b_stats[-1]
        gap = p_hi - p_lo
        if gap < 1e-6:
            continue
        # Statistical z-like weight: gap * sqrt(n_hi * n_lo / (n_hi + n_lo))
        eff_n = math.sqrt((n_hi * n_lo) / (n_hi + n_lo))
        pairs.append(
            {
                "x": ev["x"],
                "legal": ev["legal"],
                "phase": ev["phase"],
                "step": ev["step"],
                "kw": b_hi["kind"],
                "sw": b_hi["slot"],
                "tow": b_hi["to"],
                "cw_u32": b_hi["cards_u32"],
                "kl": b_lo["kind"],
                "sl": b_lo["slot"],
                "tol": b_lo["to"],
                "cl_u32": b_lo["cards_u32"],
                "p_hi": p_hi,
                "p_lo": p_lo,
                "n_hi": n_hi,
                "n_lo": n_lo,
                "w_hi": w_hi,
                "w_lo": w_lo,
                "bl_diff": bl_hi - bl_lo,
                "weight": gap * eff_n,
            }
        )

    wg = ep_won.reshape(n_seeds, group_size)
    wins_per_seed = wg.sum(axis=1)
    b_info = {
        "runs": N,
        "win_rate": float(wg.mean()),
        "brick_frac": float((wins_per_seed == 0).mean()),
        "swing_frac": float(((wins_per_seed > 0) & (wins_per_seed < group_size)).mean()),
        "easy_frac": float((wins_per_seed == group_size).mean()),
        "raw_splits": len(split_events),
        "mixed_pairs": len(pairs),
        "elapsed": time.time() - t0,
    }
    return pairs, b_info


def cmd_harvest(a) -> None:
    torch = tp.need_torch()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = tp.device_of(torch, False)
    e = tp.engine()

    model, _ = tp.load_model(torch, Path(a.model), device)
    model.eval()
    pp = tp.Parts(torch, model)

    N = a.seeds_per_batch * a.group_size
    env = VecEnv(N, seed=a.seed * 10007 + 11, stake=a.stake, threads=a.threads, auto=True, skips=True, full_actions=True)
    env.discard_candidates(True)
    # Strictly reject EVAL_BASE (10k), EXAM_BASE (10k), and holiday reserve (50k @ 912121)
    held_out = (
        tp.eval_seeds(e, tp.EVAL_BASE, tp.EVAL_RUNS)
        + tp.eval_seeds(e, tp.EXAM_BASE, tp.EVAL_RUNS)
        + tp.eval_seeds(e, 912121, 50000)
    )
    held_set = set(held_out)
    env.reject_seeds(held_out)

    seed_base = 7_700_000 + a.seed * 1_000_003
    cursor = 0

    def next_seeds(k: int) -> list[str]:
        nonlocal cursor
        out = []
        while len(out) < k:
            sd = e.run_seed(seed_base, cursor)
            cursor += 1
            if sd not in held_set:
                out.append(sd)
        return out

    all_pairs: list[dict] = []
    t_all = time.time()
    print(
        f"Harvesting Exact-Prefix Swing Divergences from {a.model} "
        f"(batches={a.batches}, seeds/batch={a.seeds_per_batch}, G={a.group_size}, "
        f"shop_temp={a.shop_temp}, round_temp={a.round_temp})",
        flush=True,
    )
    for b in range(1, a.batches + 1):
        sds = next_seeds(a.seeds_per_batch)
        pairs, info = rollout_seed_batch(
            torch, pp, env, sds, a.group_size, device,
            max_steps=550, shop_temp=a.shop_temp, round_temp=a.round_temp,
        )
        all_pairs.extend(pairs)
        by_ph = collections.Counter(p["phase"] for p in pairs)
        hi_conf = sum(1 for p in pairs if (p["p_hi"] - p["p_lo"]) >= 0.40 and (p["n_hi"] + p["n_lo"]) >= 3)
        print(
            f"batch {b:2d}/{a.batches}: {info['runs']:,} runs ({info['elapsed']:.1f}s) | "
            f"WR={100*info['win_rate']:.2f}% brick/swing/easy={100*info['brick_frac']:.0f}%/{100*info['swing_frac']:.0f}%/{100*info['easy_frac']:.0f}% | "
            f"+{info['mixed_pairs']:,} pairs (hi-conf={hi_conf}, total={len(all_pairs):,}) | "
            f"shop={by_ph['shop']} pack={by_ph['pack']} blind={by_ph['blind']} round={by_ph['round']}",
            flush=True,
        )

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        x=np.stack([p["x"] for p in all_pairs], axis=0),
        legal=np.stack([p["legal"] for p in all_pairs], axis=0),
        phase=np.array([p["phase"] for p in all_pairs], dtype=object),
        step=np.array([p["step"] for p in all_pairs], dtype=np.int32),
        kw=np.array([p["kw"] for p in all_pairs], dtype=np.int64),
        sw=np.array([p["sw"] for p in all_pairs], dtype=np.int64),
        tow=np.array([p["tow"] for p in all_pairs], dtype=np.int64),
        cw_u32=np.array([p["cw_u32"] for p in all_pairs], dtype=np.uint32),
        kl=np.array([p["kl"] for p in all_pairs], dtype=np.int64),
        sl=np.array([p["sl"] for p in all_pairs], dtype=np.int64),
        tol=np.array([p["tol"] for p in all_pairs], dtype=np.int64),
        cl_u32=np.array([p["cl_u32"] for p in all_pairs], dtype=np.uint32),
        p_hi=np.array([p["p_hi"] for p in all_pairs], dtype=np.float32),
        p_lo=np.array([p["p_lo"] for p in all_pairs], dtype=np.float32),
        n_hi=np.array([p["n_hi"] for p in all_pairs], dtype=np.int32),
        n_lo=np.array([p["n_lo"] for p in all_pairs], dtype=np.int32),
        bl_diff=np.array([p["bl_diff"] for p in all_pairs], dtype=np.float32),
        weight=np.array([p["weight"] for p in all_pairs], dtype=np.float32),
        group_size=np.array(a.group_size, dtype=np.int32),
    )
    by_ph_all = collections.Counter(p["phase"] for p in all_pairs)
    mean_gap = float(np.mean([p["p_hi"] - p["p_lo"] for p in all_pairs]))
    mean_tot_n = float(np.mean([p["n_hi"] + p["n_lo"] for p in all_pairs]))
    print(
        f"Saved {len(all_pairs):,} exact-prefix swing divergence pairs -> {out_path} in {(time.time()-t_all)/60:.1f} min "
        f"(mean Δp={100*mean_gap:.1f}pp, mean branch copies={mean_tot_n:.1f}, phases={dict(by_ph_all)}).",
        flush=True,
    )


def cmd_train(a) -> None:
    torch = tp.need_torch()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = tp.device_of(torch, False)

    d = np.load(Path(a.data), allow_pickle=True)
    x_all = d["x"]
    leg_all = d["legal"]
    phases = d["phase"]
    p_hi, p_lo = d["p_hi"], d["p_lo"]
    n_hi, n_lo = d["n_hi"], d["n_lo"]
    w_all = d["weight"].astype(np.float32)
    gap = p_hi - p_lo

    keep = (gap >= a.min_gap) & ((n_hi + n_lo) >= a.min_copies) & (np.minimum(n_hi, n_lo) >= a.min_side)
    if a.min_z > 0.0:
        w_hi = np.round(p_hi * n_hi)
        w_lo = np.round(p_lo * n_lo)
        p_pool = (w_hi + w_lo) / np.maximum(n_hi + n_lo, 1)
        se = np.sqrt(np.maximum(p_pool * (1.0 - p_pool) * (1.0 / np.maximum(n_hi, 1) + 1.0 / np.maximum(n_lo, 1)), 1e-9))
        z_score = (p_hi - p_lo) / se
        keep &= z_score >= a.min_z
    if a.phases != "all":
        allowed_ph = set(s.strip() for s in a.phases.split(",") if s.strip())
        keep &= np.array([ph in allowed_ph for ph in phases], dtype=bool)
    idx = np.flatnonzero(keep)
    print(
        f"Loaded {len(x_all):,} divergence pairs -> {len(idx):,} kept "
        f"(min_gap={a.min_gap}, min_copies={a.min_copies}, phases={a.phases}, "
        f"mean Δp={100*float(gap[idx].mean()):.1f}pp, mean copies={float((n_hi[idx]+n_lo[idx]).mean()):.1f})",
        flush=True,
    )
    if len(idx) < 50:
        raise SystemExit("Too few divergence pairs kept.")

    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(idx))
    n_val = max(64, int(0.10 * len(idx)))
    val_sel = idx[perm[:n_val]]
    tr_sel = idx[perm[n_val:]]

    def build_pack(sel):
        w = np.clip(w_all[sel], 0.2, 3.0).astype(np.float32)
        if a.shop_weight != 1.0:
            is_macro = np.array([phases[i] in ("shop", "pack", "blind") for i in sel], dtype=bool)
            w = np.where(is_macro, w * a.shop_weight, w)
        return (
            torch.from_numpy(x_all[sel]).to(device),
            torch.from_numpy(leg_all[sel]).to(device),
            torch.from_numpy(d["kw"][sel]).to(device),
            torch.from_numpy(d["sw"][sel]).to(device),
            torch.from_numpy(d["tow"][sel]).to(device),
            torch.from_numpy(unpack_cards_bool(d["cw_u32"][sel])).to(device),
            torch.from_numpy(d["kl"][sel]).to(device),
            torch.from_numpy(d["sl"][sel]).to(device),
            torch.from_numpy(d["tol"][sel]).to(device),
            torch.from_numpy(unpack_cards_bool(d["cl_u32"][sel])).to(device),
            torch.from_numpy(w).to(device),
        )

    tr_t = build_pack(tr_sel)
    va_t = build_pack(val_sel)

    model, init_ck = tp.load_model(torch, Path(a.init), device)
    ref, _ = tp.load_model(torch, Path(a.init), device)
    ref.eval()
    for q in ref.parameters():
        q.requires_grad_(False)
    pp = tp.Parts(torch, model)
    pp_ref = tp.Parts(torch, ref)

    def precompute_ref(pack):
        x, leg, kw, sw, tow, cw, kl, sl, tol, cl, _ = pack
        n = x.shape[0]
        rw = torch.empty(n, device=device)
        rl = torch.empty(n, device=device)
        rpk = torch.empty((n, tp.N_KINDS), device=device)
        with torch.no_grad():
            for c0 in range(0, n, 256):
                c1 = min(c0 + 256, n)
                xf = x[c0:c1].float()
                lg = leg[c0:c1]
                lpw, _, _ = pp_ref.evaluate(xf, lg, kw[c0:c1], sw[c0:c1], tow[c0:c1], cw[c0:c1])
                lpl, _, _ = pp_ref.evaluate(xf, lg, kl[c0:c1], sl[c0:c1], tol[c0:c1], cl[c0:c1])
                _, _, rcls = ref.encode(xf)
                rkl = ref.kind_logits(rcls, pp_ref.refine_legal(xf, lg))
                rw[c0:c1] = lpw
                rl[c0:c1] = lpl
                rpk[c0:c1] = torch.softmax(rkl, dim=-1)
        return rw, rl, rpk

    tr_rw, tr_rl, tr_rpk = precompute_ref(tr_t)
    va_rw, va_rl, va_rpk = precompute_ref(va_t)

    # Sanity-check zero masked/-1e9 pairs!
    bad_tr = int(((tr_rw < -50.0) | (tr_rl < -50.0)).sum().item())
    bad_va = int(((va_rw < -50.0) | (va_rl < -50.0)).sum().item())
    print(f"Reference logp sanity: bad_tr={bad_tr}/{len(tr_rw)}, bad_va={bad_va}/{len(va_rw)}", flush=True)

    def eval_split(pack, rw, rl, rpk):
        model.eval()
        x, leg, kw, sw, tow, cw, kl, sl, tol, cl, w = pack
        n = x.shape[0]
        dpo_sum = kl_sum = pref_acc = margin_sum = w_sum = 0.0
        with torch.no_grad():
            for c0 in range(0, n, 256):
                c1 = min(c0 + 256, n)
                xf = x[c0:c1].float()
                lg = leg[c0:c1]
                valid = (rw[c0:c1] > -50.0) & (rl[c0:c1] > -50.0)
                if not bool(valid.any().item()):
                    continue
                lpw, _, _ = pp.evaluate(xf, lg, kw[c0:c1], sw[c0:c1], tow[c0:c1], cw[c0:c1])
                lpl, _, _ = pp.evaluate(xf, lg, kl[c0:c1], sl[c0:c1], tol[c0:c1], cl[c0:c1])
                wv = w[c0:c1] * valid.float()
                logits_dpo = a.beta * ((lpw - rw[c0:c1]) - (lpl - rl[c0:c1]))
                l_dpo = (-torch.nn.functional.logsigmoid(logits_dpo) * wv).sum()
                kl_k = model.kind_logits(pp.last_cls, pp.refine_legal(xf, lg))
                lpk = torch.log_softmax(kl_k, dim=-1)
                pk_r = rpk[c0:c1]
                kl_anchor = (pk_r * (torch.log(pk_r.clamp_min(1e-12)) - lpk)).sum(-1)
                dpo_sum += float(l_dpo.item())
                w_sum += float(wv.sum().item())
                kl_sum += float((kl_anchor * valid.float()).sum().item())
                pref_acc += float(((lpw > lpl) & valid).float().sum().item())
                margin_sum += float(((lpw - lpl) * valid.float()).sum().item())
        return dpo_sum / max(w_sum, 1e-6), kl_sum / max(n, 1), pref_acc / max(n, 1), margin_sum / max(n, 1)

    b_dpo, b_kl, b_acc, b_m = eval_split(va_t, va_rw, va_rl, va_rpk)
    print(f"Base val: dpo={b_dpo:.4f} kl={b_kl:.5f} pref_acc={100*b_acc:.2f}% margin={b_m:+.4f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4, eps=1e-5)
    n_tr = tr_t[0].shape[0]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_dpo = b_dpo

    for ep in range(1, a.epochs + 1):
        model.train()
        order = torch.randperm(n_tr, device=device)
        for c0 in range(0, n_tr, a.batch):
            sub = order[c0 : c0 + a.batch]
            x, leg, kw, sw, tow, cw, kl, sl, tol, cl, w = (t[sub] for t in tr_t)
            rw, rl, rpk = tr_rw[sub], tr_rl[sub], tr_rpk[sub]
            valid = (rw > -50.0) & (rl > -50.0)
            if not bool(valid.any().item()):
                continue
            xf = x.float()
            opt.zero_grad(set_to_none=True)
            lpw, _, _ = pp.evaluate(xf, leg, kw, sw, tow, cw)
            lpl, _, _ = pp.evaluate(xf, leg, kl, sl, tol, cl)
            wv = w * valid.float()
            logits_dpo = a.beta * ((lpw - rw) - (lpl - rl))
            l_dpo = (-torch.nn.functional.logsigmoid(logits_dpo) * wv).sum() / wv.sum().clamp_min(1e-6)
            kl_k = model.kind_logits(pp.last_cls, pp.refine_legal(xf, leg))
            lpk = torch.log_softmax(kl_k, dim=-1)
            l_kl = (rpk * (torch.log(rpk.clamp_min(1e-12)) - lpk)).sum(-1).mean()
            loss = l_dpo + a.kl_coef * l_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v_dpo, v_kl, v_acc, v_m = eval_split(va_t, va_rw, va_rl, va_rpk)
        mark = ""
        if v_dpo < best_dpo:
            best_dpo = v_dpo
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " ★"
        print(f"ep {ep:2d}/{a.epochs}: val dpo={v_dpo:.4f} kl={v_kl:.5f} pref_acc={100*v_acc:.2f}% margin={v_m:+.4f}{mark}", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    extra = {k: v for k, v in init_ck.items() if k not in ("cfg", "model", "layout", "layout_version")}
    extra["kind"] = "swing_diverge_dpo"
    tp.save(torch, Path(a.out), model, extra)
    print(f"Saved best val-DPO model -> {a.out}", flush=True)

    if a.eval_runs > 0:
        e = tp.engine()
        seed_base = tp.EXAM_BASE if a.eval_set == "exam" else (912121 if a.eval_set == "reserve" else tp.EVAL_BASE)
        seeds = tp.eval_seeds(e, seed_base, a.eval_runs)
        print(f"Evaluating paired {a.eval_runs:,} Gold Stake seeds ({a.eval_set}, base={seed_base})...", flush=True)
        model.eval()
        ref.eval()
        t0 = time.time()
        st_ref, stages_ref, _ = tp.play_seeds(
            torch, pp_ref, device, e, seeds, n_envs=512, threads=a.threads, skips=True, shop_cap=tp.SHOP_CAP,
            greedy=True, measure_order=False, stake=a.stake, full_actions=True, no_move_card=True,
        )
        st_new, stages_new, _ = tp.play_seeds(
            torch, pp, device, e, seeds, n_envs=512, threads=a.threads, skips=True, shop_cap=tp.SHOP_CAP,
            greedy=True, measure_order=False, stake=a.stake, full_actions=True, no_move_card=True,
        )
        ab = dp.paired_stats(stages_ref, stages_new)
        ante_ref = sum((i + 1) * k for i, k in enumerate(st_ref["ante_hist"])) / st_ref["runs"]
        ante_new = sum((i + 1) * k for i, k in enumerate(st_new["ante_hist"])) / st_new["runs"]
        print(
            f"PAIRED A/B ({a.eval_runs:,} Gold {a.eval_set}, {time.time()-t0:.1f}s): "
            f"base={100*st_ref['wins']/st_ref['runs']:.2f}% (ante {ante_ref:.3f}) -> "
            f"DivDPO={100*st_new['wins']/st_new['runs']:.2f}% (ante {ante_new:.3f}) | "
            f"ΔWR={100*ab['win_rate_diff']:+.2f}pp (only_new={ab['only_b_won']}/only_base={ab['only_a_won']}, p={ab['p_value']:.4f}) | "
            f"Δblinds={ab['blinds_diff']:+.3f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("harvest")
    h.add_argument("--model", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--batches", type=int, default=32)
    h.add_argument("--seeds-per-batch", type=int, default=128)
    h.add_argument("--group-size", type=int, default=16)
    h.add_argument("--shop-temp", type=float, default=1.05)
    h.add_argument("--round-temp", type=float, default=1.0)
    h.add_argument("--stake", type=int, default=8)
    h.add_argument("--threads", type=int, default=14)
    h.add_argument("--seed", type=int, default=3001)

    t = sub.add_parser("train")
    t.add_argument("--init", required=True)
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--lr", type=float, default=1.0e-5)
    t.add_argument("--beta", type=float, default=0.5)
    t.add_argument("--kl-coef", type=float, default=0.5)
    t.add_argument("--min-gap", type=float, default=0.25)
    t.add_argument("--min-copies", type=int, default=3)
    t.add_argument("--min-side", type=int, default=2, help="minimum copies on EACH side min(n_hi, n_lo) to avoid n=1 winner's curse")
    t.add_argument("--min-z", type=float, default=1.5, help="minimum two-proportion z-score between branches")
    t.add_argument("--phases", type=str, default="all", help="'all' or comma-separated subset of shop,pack,blind,round")
    t.add_argument("--shop-weight", type=float, default=1.5)
    t.add_argument("--eval-runs", type=int, default=2000)
    t.add_argument("--eval-set", choices=("exam", "eval", "reserve"), default="reserve")
    t.add_argument("--stake", type=int, default=8)
    t.add_argument("--threads", type=int, default=14)
    t.add_argument("--seed", type=int, default=3001)

    a = ap.parse_args()
    if a.cmd == "harvest":
        cmd_harvest(a)
    else:
        cmd_train(a)


if __name__ == "__main__":
    main()
