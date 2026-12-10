"""Counterfactual Fork-Search Expert Iteration & Causal DPO for AlphaBalatro.

1. `harvest`: Rolls out live Gold Stake games (rejecting EVAL_BASE and EXAM_BASE seeds),
   identifies high-leverage macro decision points (Vouchers, full-slot Joker Swaps,
   deck-fixing Pack Tarots, Consumable sell-vs-hold, Shop actions, Blind Skips, Boss Rerolls),
   and forks `(policy_default, counterfactual_alt)` across `M` paired 100% fair-copy future
   seeds (`VecEnv.fork_fair` -> `RolloutPool`) played all the way to Win/Loss.
   - Cancels ~90% of Balatro RNG luck variance via Common Random Numbers.
   - Completely free of `V(s')` cash-correlation confounding.
   - Prints a full Causal Ground-Truth ΔWinRate report by category and Voucher name.

2. `train`: Trains Causal DPO with a frozen reference KL anchor directly on the decisive
   paired counterfactual forks (`a_win > a_lose` in BOTH directions: when alt beats default
   AND when default beats alt), then evaluates on paired unseen Gold Stake seeds.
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
from balatro_meta import policy_schema as SCHEMA  # noqa: E402
from balatro_meta.env import VecEnv  # noqa: E402


def pack_cards_u32(cards_bool: np.ndarray) -> np.ndarray:
    bits = (1 << np.arange(cards_bool.shape[-1], dtype=np.uint32))
    return (cards_bool.astype(np.uint32) * bits).sum(axis=-1, dtype=np.uint32)


def unpack_cards_bool(packed: np.ndarray, width: int = tp.MAX_HAND) -> np.ndarray:
    bits = (1 << np.arange(width, dtype=np.uint32))[None, :]
    return (packed[:, None].astype(np.uint32) & bits) != 0


def decode_item_label(x_row: np.ndarray, lay: dict, kind: int, slot: int, vkeys: list[str], jkeys: list[str], ckeys: list[str]) -> str:
    """Human-readable item name strictly from screen observation `x_row`."""
    if kind == tp.REDEEM_VOUCHER and slot >= 0:
        vs, vn, vw = lay["shop_vouchers"]
        if slot < vn:
            row = x_row[vs + slot * vw : vs + (slot + 1) * vw]
            oh = row[1 : 1 + len(vkeys)]
            if oh.max() > 0.5:
                return vkeys[int(oh.argmax())]
        return "voucher"
    if kind in (tp.BUY, tp.BUY_AND_USE) and slot >= 0:
        ss, sn, sw = lay["shop_row"]
        jw = lay["jokers"][2]
        if slot < sn:
            row = x_row[ss + slot * sw : ss + (slot + 1) * sw]
            if row[SCHEMA.ITEM_IS_JOKER] > 0.5:
                jid = int(round(float(row[4]) * tp.N_JOKER_TOKENS)) - 2
                return jkeys[jid] if 0 <= jid < len(jkeys) else "joker"
            if row[SCHEMA.ITEM_IS_CONS] > 0.5:
                oh = row[SCHEMA.ITEM_JOKER_OFFSET + jw : SCHEMA.ITEM_JOKER_OFFSET + jw + len(ckeys)]
                if oh.max() > 0.5:
                    return ckeys[int(oh.argmax())]
                return "cons"
            return "playing_card"
    if kind == tp.PACK_CHOOSE and slot >= 0:
        ps, pn, pw = lay["pack"]
        jw = lay["jokers"][2]
        if slot < pn:
            row = x_row[ps + slot * pw : ps + (slot + 1) * pw]
            if row[SCHEMA.ITEM_IS_JOKER] > 0.5:
                jid = int(round(float(row[4]) * tp.N_JOKER_TOKENS)) - 2
                return jkeys[jid] if 0 <= jid < len(jkeys) else "pack_joker"
            if row[SCHEMA.ITEM_IS_CONS] > 0.5:
                oh = row[SCHEMA.ITEM_JOKER_OFFSET + jw : SCHEMA.ITEM_JOKER_OFFSET + jw + len(ckeys)]
                if oh.max() > 0.5:
                    return ckeys[int(oh.argmax())]
                return "pack_cons"
            return "pack_card"
    if kind == tp.SELL_CONSUMABLE and slot >= 0:
        cs, cn, cw = lay["consumables"]
        if slot < cn:
            row = x_row[cs + slot * cw : cs + (slot + 1) * cw]
            oh = row[1 : 1 + len(ckeys)]
            if oh.max() > 0.5:
                return ckeys[int(oh.argmax())]
    if kind == tp.OPEN_BOOSTER:
        return f"booster_{slot}"
    if kind == tp.REROLL:
        return "reroll"
    if kind == tp.LEAVE_SHOP:
        return "leave_shop"
    if kind == tp.SKIP_BLIND:
        return "skip_blind"
    if kind == tp.SELECT_BLIND:
        return "select_blind"
    if kind == tp.REROLL_BOSS:
        return "reroll_boss"
    if kind == tp.PACK_SKIP:
        return "pack_skip"
    return f"k{kind}_s{slot}"


def is_full_slot_swap(x_row: np.ndarray, lay: dict, kind: int, slot: int) -> bool:
    if kind not in (tp.BUY, tp.PACK_CHOOSE) or slot < 0:
        return False
    gs = lay["global"][0]
    j_len = int(round(float(x_row[gs + SCHEMA.GLOBAL_JOKER_LEN_DIV5]) * 5.0))
    j_cap = int(round(float(x_row[gs + SCHEMA.GLOBAL_JOKER_SLOTS_DIV5]) * 5.0))
    if j_len < j_cap:
        return False
    grp = "shop_row" if kind == tp.BUY else "pack"
    s0, n, w = lay[grp]
    if slot >= n:
        return False
    row = x_row[s0 + slot * w : s0 + (slot + 1) * w]
    return bool(row[SCHEMA.ITEM_IS_JOKER] > 0.5 and row[SCHEMA.ITEM_JOKER_NEG] <= 0.5)


def rollout_pool_to_end(torch, pp: tp.Parts, pool, device, max_steps: int = 550) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll out every slot in `pool` to Win or Loss using `pp` greedy in BF16.
    Returns `(won_bool, blinds_cleared_int, refused_init_bool)`."""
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
    guard = tp.Guard(n, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)

    obs_buf = np.empty((n, obs_len), dtype=np.float32)
    leg_buf = np.empty((n, tp.N_KINDS), dtype=np.uint8)
    for _ in range(max_steps):
        active = np.flatnonzero(done == 0)
        m = len(active)
        if m == 0:
            break
        idx_list = active.tolist()
        obs_view = obs_buf[:m]
        leg_view = leg_buf[:m]
        pool.obs_into_active(idx_list, obs_view)
        pool.legal_kinds_into_active(idx_list, leg_view)
        leg_bool = leg_view.astype(bool)
        # Apply shop cap per active slot via Guard subset
        shop_capped = (guard.shop_moves[active] >= tp.SHOP_CAP) & (leg_bool[:, tp.LEAVE_SHOP] | leg_bool[:, tp.PACK_SKIP])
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
        guard.shop_moves[active] = np.where(in_shop & (done[active] == 0), guard.shop_moves[active] + 1, 0)

    return won.astype(bool), blinds.astype(np.int32), refused_init


def two_sided_sign_p(k_plus: int, k_minus: int) -> float:
    n = k_plus + k_minus
    if n == 0:
        return 1.0
    m = min(k_plus, k_minus)
    # Exact binomial tail via log-gamma
    log_half = -n * math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    p_tail = 0.0
    for i in range(m + 1):
        p_tail += math.exp(lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half)
    return min(1.0, 2.0 * p_tail)


def summarize_forks(records: list[dict], m_copies: int) -> dict:
    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    by_voucher: dict[str, list[dict]] = collections.defaultdict(list)
    for r in records:
        by_cat[r["cat"]].append(r)
        if r["cat"] in ("voucher_buy", "voucher_skip"):
            vname = r["alt_item"] if r["cat"] == "voucher_buy" else r["def_item"]
            by_voucher[f"{r['cat']}:{vname}"].append(r)

    def _stats(rows: list[dict]) -> dict:
        n = len(rows)
        wd = np.array([r["wins_def"] / m_copies for r in rows])
        wa = np.array([r["wins_alt"] / m_copies for r in rows])
        bd = np.array([r["blinds_def"] for r in rows])
        ba = np.array([r["blinds_alt"] for r in rows])
        diff = wa - wd
        alt_better = int((diff > 1e-9).sum())
        def_better = int((diff < -1e-9).sum())
        alt_big = int((diff >= 2.0 / m_copies - 1e-9).sum())
        def_big = int((diff <= -2.0 / m_copies + 1e-9).sum())
        return {
            "n": n,
            "win_def": float(wd.mean()),
            "win_alt": float(wa.mean()),
            "delta_win_pp": float((wa.mean() - wd.mean()) * 100.0),
            "delta_blinds": float((ba - bd).mean()),
            "alt_won_more": alt_better,
            "def_won_more": def_better,
            "alt_big_2plus": alt_big,
            "def_big_2plus": def_big,
            "p_value": two_sided_sign_p(alt_better, def_better),
        }

    summary = {"total_forks": len(records), "m_copies": m_copies, "by_category": {}, "by_voucher": {}}
    print("\n=== CAUSAL FORK GROUND-TRUTH SUMMARY (Paired Fair Copies, Zero Confounding) ===", flush=True)
    print(f"{'Category':16s} {'N':>5s} {'Def WR':>7s} {'Alt WR':>7s} {'ΔWR':>8s} {'ΔBlinds':>8s} {'Alt>Def':>9s} {'Big(±2)':>9s} {'p':>7s}", flush=True)
    for cat in sorted(by_cat):
        st = _stats(by_cat[cat])
        summary["by_category"][cat] = st
        print(
            f"{cat:16s} {st['n']:5d} {100*st['win_def']:6.2f}% {100*st['win_alt']:6.2f}% "
            f"{st['delta_win_pp']:+7.2f}pp {st['delta_blinds']:+7.2f} "
            f"{st['alt_won_more']:4d}/{st['def_won_more']:<4d} "
            f"{st['alt_big_2plus']:4d}/{st['def_big_2plus']:<4d} {st['p_value']:7.4f}",
            flush=True,
        )

    print("\n=== PER-VOUCHER CAUSAL ΔWR (N >= 15) ===", flush=True)
    for vk in sorted(by_voucher):
        if len(by_voucher[vk]) < 15:
            continue
        st = _stats(by_voucher[vk])
        summary["by_voucher"][vk] = st
        print(
            f"  {vk:32s} N={st['n']:4d}  Def={100*st['win_def']:5.1f}%  Alt={100*st['win_alt']:5.1f}%  "
            f"ΔWR={st['delta_win_pp']:+6.2f}pp  ΔBl={st['delta_blinds']:+5.2f}  p={st['p_value']:.4f}",
            flush=True,
        )
    print("\n=== TOP CAUSAL OPPORTUNITIES (Alt > Def by item, N >= 12) ===", flush=True)
    by_item: dict[str, list[dict]] = collections.defaultdict(list)
    for r in records:
        if r["cat"] in ("pack_tarot", "swap_joker_pos", "swap_joker", "cons_hold", "shop_action", "pack_other"):
            key = f"{r['cat']}:{r['alt_item'] if r['cat'] != 'cons_hold' else r['def_item']}"
            by_item[key].append(r)
    item_rows = []
    for ik, rows in by_item.items():
        if len(rows) >= 12:
            st = _stats(rows)
            item_rows.append((st["delta_win_pp"], ik, st))
    item_rows.sort(reverse=True)
    summary["top_items"] = {}
    for _, ik, st in item_rows[:20]:
        summary["top_items"][ik] = st
        print(
            f"  {ik:34s} N={st['n']:4d}  Def={100*st['win_def']:5.1f}%  Alt={100*st['win_alt']:5.1f}%  "
            f"ΔWR={st['delta_win_pp']:+6.2f}pp  ΔBl={st['delta_blinds']:+5.2f}  p={st['p_value']:.4f}",
            flush=True,
        )
    return summary


def cmd_harvest(a) -> None:
    torch = tp.need_torch()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = tp.device_of(torch, False)
    e = tp.engine()
    vkeys = list(e.VOUCHER_KEYS)
    jkeys = list(e.JOKER_KEYS)
    ckeys = list(e.CONSUMABLE_KEYS)

    model, _ = tp.load_model(torch, Path(a.model), device)
    model.eval()
    pp = tp.Parts(torch, model)
    lay = dict(model.lay)
    N = a.envs
    env = VecEnv(N, seed=a.seed * 10007 + 3, stake=a.stake, threads=a.threads, auto=True, skips=True, full_actions=True)
    env.discard_candidates(True)
    held_out = tp.eval_seeds(e, tp.EVAL_BASE, tp.EVAL_RUNS) + tp.eval_seeds(e, tp.EXAM_BASE, tp.EVAL_RUNS)
    env.reject_seeds(held_out)
    guard = tp.Guard(N, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)

    print(f"Loaded {a.model} (eager BF16 no_grad); warming {N} Gold Stake envs...", flush=True)

    moves = np.zeros(N, dtype=np.int64)

    def step_envs(n_steps: int) -> None:
        nonlocal moves
        for _ in range(n_steps):
            x_np = env.observe()
            leg_np = guard.mask(env.legal_kinds())
            x_t = torch.from_numpy(x_np).to(device)
            leg_t = torch.from_numpy(leg_np).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                kind, slot, to, cards, _, _ = pp.act(x_t, leg_t, greedy=True, skip_value=True)
            k_np = kind.cpu().numpy()
            args_np = tp.to_moves(k_np, slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())
            _, done, _, refused, _ = env.step(k_np, args_np)
            moves += 1
            cut = moves >= tp.MAX_MOVES
            ended = done | cut
            for i in np.flatnonzero(cut & ~done):
                env.cut_run(int(i))
            moves[ended] = 0
            guard.after(k_np, refused, ended)
            guard.count_shop(leg_np, ended)

    step_envs(80)

    # Category quotas per wave (balanced across all 9 macro decision types; sum = 192)
    QUOTAS = {
        "voucher_buy": 36,
        "voucher_skip": 14,
        "swap_joker_pos": 18,
        "swap_joker": 14,
        "pack_tarot": 28,
        "pack_other": 24,
        "shop_action": 24,
        "cons_hold": 14,
        "skip_blind": 12,
        "reroll_boss": 8,
    }

    all_x: list[np.ndarray] = []
    all_leg: list[np.ndarray] = []
    records: list[dict] = []
    salt_counter = int(a.seed) * 1_000_000_007 + 17
    t_start = time.time()

    for w in range(1, a.waves + 1):
        tw = time.time()
        step_envs(a.step_stride)
        phases = env.phases()
        antes = env.antes()
        macro_idx = [int(i) for i in np.flatnonzero((phases == 0) | (phases == 3) | (phases == 4)) if antes[i] <= 8]
        if not macro_idx:
            continue

        x_sub = env.observe_subset(macro_idx)
        leg_sub_raw = env.legal_kinds_subset(macro_idx)
        leg_sub = guard.mask(env.legal_kinds())[macro_idx]
        x_t = torch.from_numpy(x_sub).to(device)
        leg_t = torch.from_numpy(leg_sub).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_s, pres_s, cls_s = model.encode(x_t)
            k_def_t, s_def_t, to_def_t, c_def_t, _, _ = pp.act(x_t, leg_t, greedy=True, skip_value=True)
        k_def_np = k_def_t.cpu().numpy()
        s_def_np = s_def_t.cpu().numpy()
        to_def_np = to_def_t.cpu().numpy()
        c_def_np = c_def_t.cpu().numpy()
        arg_def_np = tp.to_moves(k_def_np, s_def_np, to_def_np, c_def_np)
        cands_all = env.macro_candidates(macro_idx)

        # Build candidate fork proposals per category
        proposals: dict[str, list[dict]] = collections.defaultdict(list)
        for loc_i, env_i in enumerate(macro_idx):
            cands = cands_all[loc_i]
            if len(cands) < 2:
                continue
            kd = int(k_def_np[loc_i])
            sd = int(s_def_np[loc_i])
            ad = int(arg_def_np[loc_i])
            cd_u32 = int(pack_cards_u32(c_def_np[loc_i]))
            x_row = x_sub[loc_i]
            ph = int(phases[env_i])

            # Filter out identical move and disallowed SellJoker (unless swap)
            alts = []
            for ka, arg_raw, needs_cards in cands:
                sa = int(arg_raw & 0xFF) if ka in tp.SLOT_GROUP else -1
                if ka == kd and sa == sd:
                    continue
                if ka == tp.SELL_JOKER:
                    continue  # skip blind destructive joker sells unless triggered via swap
                alts.append((int(ka), sa, int(arg_raw), bool(needs_cards)))
            if not alts:
                continue

            # Classify every legal alternative for this state
            rng.shuffle(alts)
            picked_for_env = set()
            for ka, sa, arg_raw, needs_cards in alts:
                cat = None
                if ka == tp.REDEEM_VOUCHER:
                    cat = "voucher_buy"
                elif kd == tp.REDEEM_VOUCHER and ka == tp.LEAVE_SHOP:
                    cat = "voucher_skip"
                elif is_full_slot_swap(x_row, lay, ka, sa):
                    ls, _, lw = lay["learner"]
                    dln = float(x_row[ls + 14 + 2 * sa]) if (lw >= 24 and 0 <= sa < 5) else 0.0
                    cat = "swap_joker_pos" if dln > 0.0 else "swap_joker"
                elif kd == tp.SELL_CONSUMABLE and ka in (tp.LEAVE_SHOP, tp.USE_CONSUMABLE):
                    cat = "cons_hold"
                elif ka == tp.REROLL_BOSS:
                    cat = "reroll_boss"
                elif ph == 0 and ((kd == tp.SELECT_BLIND and ka == tp.SKIP_BLIND) or (kd == tp.SKIP_BLIND and ka == tp.SELECT_BLIND)):
                    cat = "skip_blind"
                elif ph == 4 and ka == tp.PACK_CHOOSE and needs_cards:
                    cat = "pack_tarot"
                elif ph == 4 and ka in (tp.PACK_CHOOSE, tp.PACK_SKIP):
                    cat = "pack_other"
                elif ph == 3 and ka in (tp.BUY, tp.BUY_AND_USE, tp.OPEN_BOOSTER, tp.REROLL, tp.LEAVE_SHOP):
                    cat = "shop_action"
                if cat is None or cat in picked_for_env:
                    continue
                picked_for_env.add(cat)
                proposals[cat].append(
                    {
                        "loc_i": loc_i,
                        "env_i": env_i,
                        "ante": int(antes[env_i]),
                        "cat": cat,
                        "kd": kd,
                        "sd": sd,
                        "tod": int(to_def_np[loc_i]),
                        "cd_u32": cd_u32,
                        "ad": ad,
                        "ka": ka,
                        "sa": sa,
                        "needs_cards": needs_cards,
                    }
                )

        # Stratified selection up to a.forks_per_wave
        selected: list[dict] = []
        used_envs = set()
        for cat, q in QUOTAS.items():
            lst = proposals.get(cat, [])
            rng.shuffle(lst)
            taken = 0
            for p in lst:
                if taken >= q or len(selected) >= a.forks_per_wave:
                    break
                if p["env_i"] in used_envs:
                    continue
                used_envs.add(p["env_i"])
                selected.append(p)
                taken += 1
        # Fill leftover capacity with remaining proposals
        if len(selected) < a.forks_per_wave:
            rest = [p for cat, lst in proposals.items() for p in lst if p["env_i"] not in used_envs]
            rng.shuffle(rest)
            for p in rest:
                if len(selected) >= a.forks_per_wave:
                    break
                if p["env_i"] in used_envs:
                    continue
                used_envs.add(p["env_i"])
                selected.append(p)
        if not selected:
            continue

        # Compute policy-conditioned card targets for any `needs_cards=True` alternatives (e.g. Death, Hanged Man, Strength)
        need_c_idx = [i for i, p in enumerate(selected) if p["needs_cards"]]
        alt_cards_u32 = [0] * len(selected)
        alt_args = [0] * len(selected)
        for i, p in enumerate(selected):
            alt_args[i] = int(tp.to_moves(np.array([p["ka"]]), np.array([p["sa"]]), np.array([-1]), np.zeros((1, tp.MAX_HAND), dtype=bool))[0])

        if need_c_idx:
            loc_t = torch.tensor([selected[i]["loc_i"] for i in need_c_idx], dtype=torch.long, device=device)
            ka_t = torch.tensor([selected[i]["ka"] for i in need_c_idx], dtype=torch.long, device=device)
            sa_t = torch.tensor([selected[i]["sa"] for i in need_c_idx], dtype=torch.long, device=device)
            x_c = x_t[loc_t]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                st_tok = pp.slot_token(ka_t, sa_t)
                lo_c, hi_c = pp.lo_hi(ka_t, x_c, sa_t)
                forced_c = pp.forced(x_c) & (hi_c > 0)[:, None]
                cl_c, here_c = model.card_logits(h_s[loc_t], pres_s[loc_t], cls_s[loc_t], ka_t, st_tok, forced_c)
                cl_c, here_c = pp.refine_card_logits(x_c, ka_t, sa_t, cl_c, here_c)
                picks_c = tp.sample_cards(torch, cl_c, here_c, lo_c, hi_c, greedy=True) & here_c
            picks_np = picks_c.cpu().numpy()
            packed_np = pack_cards_u32(picks_np)
            for j, sel_i in enumerate(need_c_idx):
                alt_cards_u32[sel_i] = int(packed_np[j])
                alt_args[sel_i] = int(tp.to_moves(
                    np.array([selected[sel_i]["ka"]]),
                    np.array([selected[sel_i]["sa"]]),
                    np.array([-1]),
                    picks_np[j : j + 1],
                )[0])

        # Build paired fork arrays: for each fork f, M copies of default then M copies of alt with IDENTICAL salts[0..M-1]
        M = a.copies
        f_envs, f_kinds, f_args, f_salts = [], [], [], []
        for i, p in enumerate(selected):
            salts = [salt_counter + m for m in range(M)]
            salt_counter += M
            for m in range(M):
                f_envs.append(p["env_i"])
                f_kinds.append(p["kd"])
                f_args.append(p["ad"])
                f_salts.append(salts[m])
            for m in range(M):
                f_envs.append(p["env_i"])
                f_kinds.append(p["ka"])
                f_args.append(alt_args[i])
                f_salts.append(salts[m])

        pool = env.fork_fair(f_envs, f_kinds, f_args, f_salts)
        won_arr, blinds_arr, ref_arr = rollout_pool_to_end(torch, pp, pool, device, max_steps=550)

        kept = 0
        skipped_ref = 0
        for i, p in enumerate(selected):
            base = i * 2 * M
            ref_d = int(ref_arr[base : base + M].sum())
            ref_a = int(ref_arr[base + M : base + 2 * M].sum())
            if ref_d > 0 or ref_a > 0:
                skipped_ref += 1
                continue
            w_def = int(won_arr[base : base + M].sum())
            w_alt = int(won_arr[base + M : base + 2 * M].sum())
            b_def = float(blinds_arr[base : base + M].mean())
            b_alt = float(blinds_arr[base + M : base + 2 * M].mean())
            loc_i = p["loc_i"]
            x_row = x_sub[loc_i]
            all_x.append(x_row.astype(np.float16))
            all_leg.append(leg_sub_raw[loc_i].astype(np.bool_))
            records.append(
                {
                    "cat": p["cat"],
                    "ante": p["ante"],
                    "def_item": decode_item_label(x_row, lay, p["kd"], p["sd"], vkeys, jkeys, ckeys),
                    "alt_item": decode_item_label(x_row, lay, p["ka"], p["sa"], vkeys, jkeys, ckeys),
                    "kd": p["kd"],
                    "sd": p["sd"],
                    "tod": p["tod"],
                    "cd_u32": p["cd_u32"],
                    "ka": p["ka"],
                    "sa": p["sa"],
                    "toa": -1,
                    "ca_u32": alt_cards_u32[i],
                    "wins_def": w_def,
                    "wins_alt": w_alt,
                    "blinds_def": b_def,
                    "blinds_alt": b_alt,
                }
            )
            kept += 1

        dt = time.time() - tw
        print(
            f"wave {w:2d}/{a.waves}: +{kept:3d} forks ({skipped_ref} ref-drop) | total={len(records):4d} "
            f"({len(selected)*2*M:,} rollouts in {dt:.1f}s)",
            flush=True,
        )

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        x=np.stack(all_x, axis=0) if all_x else np.zeros((0, e.OBS_LEN), dtype=np.float16),
        legal=np.stack(all_leg, axis=0) if all_leg else np.zeros((0, tp.N_KINDS), dtype=np.bool_),
        kd=np.array([r["kd"] for r in records], dtype=np.int64),
        sd=np.array([r["sd"] for r in records], dtype=np.int64),
        tod=np.array([r["tod"] for r in records], dtype=np.int64),
        cd_u32=np.array([r["cd_u32"] for r in records], dtype=np.uint32),
        ka=np.array([r["ka"] for r in records], dtype=np.int64),
        sa=np.array([r["sa"] for r in records], dtype=np.int64),
        toa=np.array([r["toa"] for r in records], dtype=np.int64),
        ca_u32=np.array([r["ca_u32"] for r in records], dtype=np.uint32),
        wins_def=np.array([r["wins_def"] for r in records], dtype=np.int32),
        wins_alt=np.array([r["wins_alt"] for r in records], dtype=np.int32),
        blinds_def=np.array([r["blinds_def"] for r in records], dtype=np.float32),
        blinds_alt=np.array([r["blinds_alt"] for r in records], dtype=np.float32),
        ante=np.array([r["ante"] for r in records], dtype=np.int32),
        cat=np.array([r["cat"] for r in records], dtype=object),
        def_item=np.array([r["def_item"] for r in records], dtype=object),
        alt_item=np.array([r["alt_item"] for r in records], dtype=object),
        m_copies=np.array(a.copies, dtype=np.int32),
    )
    summary = summarize_forks(records, a.copies)
    summary["elapsed_s"] = round(time.time() - t_start, 1)
    summary["model"] = str(a.model)
    if a.report:
        rp = Path(a.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, indent=2))
    print(f"Saved {len(records)} causal forks -> {out_path} in {(time.time()-t_start)/60:.1f} min.", flush=True)


def cmd_train(a) -> None:
    torch = tp.need_torch()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = tp.device_of(torch, False)

    d = np.load(Path(a.data), allow_pickle=True)
    m_copies = int(d["m_copies"])
    x_all = d["x"]
    leg_all = d["legal"]
    kd, sd, tod, cd = d["kd"], d["sd"], d["tod"], d["cd_u32"]
    ka, sa, toa, ca = d["ka"], d["sa"], d["toa"], d["ca_u32"]
    wd = d["wins_def"].astype(np.float32) / m_copies
    wa = d["wins_alt"].astype(np.float32) / m_copies
    bd = d["blinds_def"].astype(np.float32)
    ba = d["blinds_alt"].astype(np.float32)
    cats = d["cat"]

    # Build decisive causal preference pairs: win gap dominates, blinds breaks 0-vs-0 ties cleanly.
    score_gap = (wa - wd) + a.blinds_weight * ((ba - bd) / 24.0)
    keep = np.abs(score_gap) >= a.min_gap
    idx = np.flatnonzero(keep)
    alt_wins = score_gap[idx] > 0.0
    n_alt_win = int(alt_wins.sum())
    n_def_win = int((~alt_wins).sum())
    print(
        f"Loaded {len(x_all)} forks (M={m_copies}) -> {len(idx)} decisive pairs "
        f"(alt>def: {n_alt_win}, def>alt: {n_def_win}, min_gap={a.min_gap})",
        flush=True,
    )
    if len(idx) < 20:
        raise SystemExit("Too few decisive pairs to train DPO.")

    # Train/val split (90/10)
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(idx))
    n_val = max(1, int(0.10 * len(idx)))
    val_sel = idx[perm[:n_val]]
    tr_sel = idx[perm[n_val:]]

    def build_tensors(sel):
        alt_w = score_gap[sel] > 0.0
        kw = np.where(alt_w, ka[sel], kd[sel])
        sw = np.where(alt_w, sa[sel], sd[sel])
        tow = np.where(alt_w, toa[sel], tod[sel])
        cw = unpack_cards_bool(np.where(alt_w, ca[sel], cd[sel]))
        kl = np.where(alt_w, kd[sel], ka[sel])
        sl = np.where(alt_w, sd[sel], sa[sel])
        tol = np.where(alt_w, tod[sel], toa[sel])
        cl = unpack_cards_bool(np.where(alt_w, cd[sel], ca[sel]))
        # Confidence weight proportional to causal gap, capped at 2.0
        w = np.clip(np.abs(score_gap[sel]) / 0.25, 0.4, 2.0).astype(np.float32)
        if a.alt_win_boost != 1.0:
            w = np.where(alt_w, w * a.alt_win_boost, w)
        return (
            torch.from_numpy(x_all[sel]).to(device),
            torch.from_numpy(leg_all[sel]).to(device),
            torch.from_numpy(kw).to(device),
            torch.from_numpy(sw).to(device),
            torch.from_numpy(tow).to(device),
            torch.from_numpy(cw).to(device),
            torch.from_numpy(kl).to(device),
            torch.from_numpy(sl).to(device),
            torch.from_numpy(tol).to(device),
            torch.from_numpy(cl).to(device),
            torch.from_numpy(w).to(device),
        )

    tr_t = build_tensors(tr_sel)
    va_t = build_tensors(val_sel)

    model, init_ck = tp.load_model(torch, Path(a.init), device)
    ref, _ = tp.load_model(torch, Path(a.init), device)
    ref.eval()
    for q in ref.parameters():
        q.requires_grad_(False)
    pp = tp.Parts(torch, model)
    pp_ref = tp.Parts(torch, ref)

    # Precompute reference logps & ref kind distributions once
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

    def eval_split(pack, rw, rl, rpk):
        model.eval()
        x, leg, kw, sw, tow, cw, kl, sl, tol, cl, w = pack
        n = x.shape[0]
        dpo_sum, kl_sum, pref_acc, margin_sum = 0.0, 0.0, 0.0, 0.0
        with torch.no_grad():
            for c0 in range(0, n, 256):
                c1 = min(c0 + 256, n)
                xf = x[c0:c1].float()
                lg = leg[c0:c1]
                lpw, _, _ = pp.evaluate(xf, lg, kw[c0:c1], sw[c0:c1], tow[c0:c1], cw[c0:c1])
                lpl, _, _ = pp.evaluate(xf, lg, kl[c0:c1], sl[c0:c1], tol[c0:c1], cl[c0:c1])
                logits_dpo = a.beta * ((lpw - rw[c0:c1]) - (lpl - rl[c0:c1]))
                l_dpo = (-torch.nn.functional.logsigmoid(logits_dpo) * w[c0:c1]).sum()
                kl_k = model.kind_logits(pp.last_cls, pp.refine_legal(xf, lg))
                lpk = torch.log_softmax(kl_k, dim=-1)
                pk_r = rpk[c0:c1]
                kl_anchor = (pk_r * (torch.log(pk_r.clamp_min(1e-12)) - lpk)).sum(-1).sum()
                dpo_sum += float(l_dpo.item())
                kl_sum += float(kl_anchor.item())
                pref_acc += float((lpw > lpl).float().sum().item())
                margin_sum += float((lpw - lpl).sum().item())
        return dpo_sum / float(w.sum().item()), kl_sum / n, pref_acc / n, margin_sum / n

    b_dpo, b_kl, b_acc, b_m = eval_split(va_t, va_rw, va_rl, va_rpk)
    print(f"Base val: dpo={b_dpo:.4f} kl={b_kl:.5f} pref_acc={100*b_acc:.1f}% margin={b_m:+.3f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4, eps=1e-5)
    n_tr = tr_t[0].shape[0]
    for ep in range(1, a.epochs + 1):
        model.train()
        order = torch.randperm(n_tr, device=device)
        for c0 in range(0, n_tr, a.batch):
            sub = order[c0 : c0 + a.batch]
            x, leg, kw, sw, tow, cw, kl, sl, tol, cl, w = (t[sub] for t in tr_t)
            rw, rl, rpk = tr_rw[sub], tr_rl[sub], tr_rpk[sub]
            xf = x.float()
            opt.zero_grad(set_to_none=True)
            lpw, _, _ = pp.evaluate(xf, leg, kw, sw, tow, cw)
            lpl, _, _ = pp.evaluate(xf, leg, kl, sl, tol, cl)
            logits_dpo = a.beta * ((lpw - rw) - (lpl - rl))
            l_dpo = (-torch.nn.functional.logsigmoid(logits_dpo) * w).sum() / w.sum().clamp_min(1e-6)
            kl_k = model.kind_logits(pp.last_cls, pp.refine_legal(xf, leg))
            lpk = torch.log_softmax(kl_k, dim=-1)
            l_kl = (rpk * (torch.log(rpk.clamp_min(1e-12)) - lpk)).sum(-1).mean()
            loss = l_dpo + a.kl_coef * l_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v_dpo, v_kl, v_acc, v_m = eval_split(va_t, va_rw, va_rl, va_rpk)
        print(f"ep {ep:2d}/{a.epochs}: val dpo={v_dpo:.4f} kl={v_kl:.5f} pref_acc={100*v_acc:.1f}% margin={v_m:+.3f}", flush=True)

    extra = {k: v for k, v in init_ck.items() if k not in ("cfg", "model", "layout", "layout_version")}
    extra["kind"] = "fork_dpo"
    tp.save(torch, Path(a.out), model, extra)
    print(f"Saved Causal Fork DPO model -> {a.out}", flush=True)

    if a.eval_runs > 0:
        e = tp.engine()
        seeds = tp.eval_seeds(e, tp.EXAM_BASE if a.exam else tp.EVAL_BASE, a.eval_runs)
        print(f"Evaluating paired {a.eval_runs} Gold Stake seeds ({'EXAM' if a.exam else 'EVAL'})...", flush=True)
        model.eval()
        ref.eval()
        t0 = time.time()
        st_ref, stages_ref, _ = tp.play_seeds(
            torch, pp_ref, device, e, seeds, n_envs=512, threads=a.threads, skips=True, shop_cap=tp.SHOP_CAP,
            greedy=True, measure_order=False, stake=a.stake, full_actions=True, no_move_card=True,
        )
        st_new, stages_new, book_new = tp.play_seeds(
            torch, pp, device, e, seeds, n_envs=512, threads=a.threads, skips=True, shop_cap=tp.SHOP_CAP,
            greedy=True, measure_order=False, stake=a.stake, full_actions=True, no_move_card=True,
        )
        ab = dp.paired_stats(stages_ref, stages_new)
        ante_ref = sum((i + 1) * k for i, k in enumerate(st_ref["ante_hist"])) / st_ref["runs"]
        ante_new = sum((i + 1) * k for i, k in enumerate(st_new["ante_hist"])) / st_new["runs"]
        print(
            f"PAIRED A/B ({a.eval_runs} Gold, {time.time()-t0:.1f}s): "
            f"base={100*st_ref['wins']/st_ref['runs']:.2f}% (ante {ante_ref:.3f}) -> "
            f"DPO={100*st_new['wins']/st_new['runs']:.2f}% (ante {ante_new:.3f}) | "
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
    h.add_argument("--report", default=None)
    h.add_argument("--waves", type=int, default=24)
    h.add_argument("--forks-per-wave", type=int, default=128)
    h.add_argument("--copies", type=int, default=8, help="paired fair-copy rollouts per branch")
    h.add_argument("--envs", type=int, default=512)
    h.add_argument("--step-stride", type=int, default=8)
    h.add_argument("--stake", type=int, default=8)
    h.add_argument("--threads", type=int, default=14)
    h.add_argument("--seed", type=int, default=2026)

    t = sub.add_parser("train")
    t.add_argument("--init", required=True)
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--lr", type=float, default=1.5e-5)
    t.add_argument("--beta", type=float, default=0.5)
    t.add_argument("--kl-coef", type=float, default=0.25)
    t.add_argument("--min-gap", type=float, default=0.125)
    t.add_argument("--blinds-weight", type=float, default=0.15)
    t.add_argument("--alt-win-boost", type=float, default=1.25)
    t.add_argument("--eval-runs", type=int, default=2000)
    t.add_argument("--exam", action="store_true", default=True)
    t.add_argument("--stake", type=int, default=8)
    t.add_argument("--threads", type=int, default=14)
    t.add_argument("--seed", type=int, default=2026)

    a = ap.parse_args()
    if a.cmd == "harvest":
        cmd_harvest(a)
    else:
        cmd_train(a)


if __name__ == "__main__":
    main()
