"""Fair-copy neural lookahead search for Balatro policy + value networks.

Every lookahead branch is forked via `bm_core::observe::fair_copy` (hidden deck order,
future shops, packs, tags, boss rerolls, and RNG streams resampled) BEFORE applying the
candidate action, using paired common random numbers across sibling actions.

Uses `VecEnv.step_subset` to advance non-search (Round) envs first until ALL active envs
are paused at a macro decision point (BlindSelect/Shop/Pack), saturating the GPU with
large synchronized rollout batches.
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import train_policy as tp
from balatro_meta.env import MOVE_KINDS, VecEnv

PHASE_MAP = {"blind": 0, "round": 1, "eval": 2, "shop": 3, "pack": 4, "over": 5}
PHASE_NAMES = {0: "BlindSelect", 1: "Round", 2: "RoundEval", 3: "Shop", 4: "Pack", 5: "GameOver"}


def _mix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _guard_mask_subset(guard: tp.Guard, idx: list[int], legal_sub: np.ndarray) -> np.ndarray:
    ii = np.asarray(idx, dtype=np.int64)
    out = legal_sub & ~guard.blocked[ii]
    out[guard.free[ii] >= tp.FREE_STREAK] &= ~np.isin(np.arange(tp.N_KINDS), tp.FREE)
    if guard.no_move_card:
        out[:, tp.MOVE_CARD] = False
    if not guard.skips:
        out[:, tp.SKIP_BLIND] &= ~legal_sub[:, tp.SELECT_BLIND]
    if guard.shop_cap:
        capped = (guard.shop_moves[ii] >= guard.shop_cap) & tp.Guard.in_shop(legal_sub)
        if capped.any():
            leave = np.zeros(tp.N_KINDS, bool)
            leave[[tp.LEAVE_SHOP, tp.PACK_SKIP]] = True
            out[capped] &= leave
    none_left = ~(out & guard.allowed).any(1)
    out[none_left] = legal_sub[none_left]
    return out


def _guard_after_subset(
    guard: tp.Guard,
    idx: list[int],
    kinds: np.ndarray,
    refused: np.ndarray,
    ended: np.ndarray,
    legal_sub: np.ndarray,
) -> None:
    ii = np.asarray(idx, dtype=np.int64)
    in_shop = tp.Guard.in_shop(legal_sub)
    for j, slot in enumerate(ii):
        if ended[j]:
            guard.free[slot] = 0
            guard.blocked[slot] = False
            guard.shop_moves[slot] = 0
        else:
            if refused[j]:
                guard.blocked[slot, kinds[j]] = True
            else:
                guard.blocked[slot] = False
                guard.free[slot] = guard.free[slot] + 1 if int(kinds[j]) in tp.FREE else 0
            guard.shop_moves[slot] = guard.shop_moves[slot] + 1 if in_shop[j] else 0


def _pack_card_mask(torch, pp, model, x_row, h_row, pres_row, cls_row, slot_idx: int) -> int:
    """Choose greedy legal hand cards for a targeted PackChoose consumable using the policy's card head."""
    dev = x_row.device
    kind_t = torch.tensor([tp.PACK_CHOOSE], dtype=torch.long, device=dev)
    slot_t = torch.tensor([slot_idx], dtype=torch.long, device=dev)
    slot_tok = pp.slot_token(kind_t, slot_t)
    lo, hi = pp.lo_hi(kind_t, x_row, slot_t)
    if int(hi.item()) <= 0:
        return 0
    forced = pp.forced(x_row)
    cl, here = model.card_logits(h_row, pres_row, cls_row, kind_t, slot_tok, forced)
    cl, here = pp.refine_card_logits(x_row, kind_t, slot_t, cl, here)
    if not bool(here.any().item()):
        return 0
    cards = tp.sample_cards(torch, cl, here, lo, hi, greedy=True)[0].cpu().numpy()
    mask = 0
    for idx in np.flatnonzero(cards):
        mask |= 1 << int(idx)
    return mask


def _greedy_from_encoded(torch, pp, model, x_t, leg_t, h_all, pres_all, cls_all):
    device = x_t.device
    leg_t = pp.refine_legal(x_t, leg_t)
    kl = model.kind_logits(cls_all, leg_t)
    kind = kl.argmax(1)
    sl, sok = model.slot_logits(h_all, pres_all, cls_all, kind)
    sl, sok = pp.refine_slot_logits(x_t, kind, sl, sok)
    has_slot = torch.isin(kind, torch.tensor(list(tp.SLOT_GROUP), device=device)) & sok.any(1)
    st = torch.where(has_slot, sl.argmax(1), torch.zeros_like(kind))
    slot = torch.zeros_like(kind)
    for k_id, g_name in tp.SLOT_GROUP.items():
        slot = torch.where(kind == k_id, st - model.spans[g_name][0], slot)
    slot = torch.where(has_slot, slot, torch.full_like(kind, -1))
    slot_tok = pp.slot_token(kind, slot)
    tl, tok = model.to_logits(h_all, pres_all, cls_all, kind, slot_tok)
    has_to = torch.isin(kind, torch.tensor(tp.HAS_TO, device=device)) & tok.any(1)
    tt = tl.argmax(1)
    to = torch.zeros_like(kind)
    for k_id in tp.HAS_TO:
        to = torch.where(kind == k_id, tt - model.spans[tp.SLOT_GROUP[k_id]][0], to)
    to = torch.where(has_to, to, torch.full_like(kind, -1))
    lo, hi = pp.lo_hi(kind, x_t, slot)
    cand = pp.is_candidate(kind, slot) & has_slot
    has_cards = (hi > 0) & ~cand
    cl, here = model.card_logits(h_all, pres_all, cls_all, kind, slot_tok, pp.forced(x_t) & has_cards[:, None])
    cl, here = pp.refine_card_logits(x_t, kind, slot, cl, here)
    has_cards = has_cards & here.any(1)
    cards = tp.sample_cards(torch, cl, here, lo, hi, greedy=True) & has_cards[:, None]
    cards = torch.where(cand[:, None], pp.candidate_cards(x_t, kind, slot), cards)
    k_np = kind.cpu().numpy()
    a_np = tp.to_moves(k_np, slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())
    return k_np, a_np


def _batched_act(torch, pp, device, x_np: np.ndarray, legal_np: np.ndarray, greedy: bool, micro: int):
    n = x_np.shape[0]
    kinds = np.empty(n, dtype=np.int64)
    args = np.empty(n, dtype=np.uint64)
    for start in range(0, n, micro):
        end = min(start + micro, n)
        x = torch.from_numpy(x_np[start:end]).to(device)
        leg = torch.from_numpy(legal_np[start:end]).to(device)
        with torch.no_grad(), tp.autocast(torch, device):
            kind, slot, to, cards, _, _ = pp.act(x, leg, greedy=greedy)
        k_np = kind.cpu().numpy()
        a_np = tp.to_moves(k_np, slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())
        kinds[start:end] = k_np
        args[start:end] = a_np
    return kinds, args


def _batched_value(
    torch,
    value_model,
    device,
    x_np: np.ndarray,
    sig_np: np.ndarray,
    micro: int,
    value_source: str = "critic",
) -> np.ndarray:
    n = x_np.shape[0]
    out = np.empty((n, tp.N_VALUES), dtype=np.float32)
    has_stage = bool(getattr(value_model, "has_stage_head", False))
    stage_idx = None
    if has_stage and value_source in ("stage_win", "blend"):
        stage_idx = torch.arange(25, dtype=torch.float32, device=device) / 24.0
    for start in range(0, n, micro):
        end = min(start + micro, n)
        x = torch.from_numpy(x_np[start:end]).to(device)
        with torch.no_grad(), tp.autocast(torch, device):
            _, _, cls = value_model.encode(x)
            v = value_model.value(cls).float().cpu().numpy() * sig_np[None, :]
            if has_stage and value_source in ("stage_win", "blend"):
                p = torch.softmax(value_model.stage_logits(cls).float(), dim=-1)
                p_win = p[:, 24].cpu().numpy()
                e_stage = (p * stage_idx[None, :]).sum(dim=-1).cpu().numpy()
                if value_source == "stage_win":
                    v[:, tp.WIN] = p_win
                    v[:, tp.DEPTH] = e_stage
                else:  # blend
                    v[:, tp.WIN] = 0.5 * v[:, tp.WIN] + 0.5 * p_win
                    v[:, tp.DEPTH] = 0.5 * v[:, tp.DEPTH] + 0.5 * e_stage
        out[start:end] = v
    return out


def _eval_candidates_fair(
    torch,
    pp,
    model,
    value_model,
    value_source: str,
    device,
    env: VecEnv,
    search_envs: list[int],
    cands_per_env: list[list[tuple[int, int]]],
    env_phases: np.ndarray,
    env_antes: np.ndarray,
    env_pos: np.ndarray,
    slot_run: list[int],
    step_id: int,
    sig_np: np.ndarray,
    k_copies: int,
    shop_horizon: str,
    blind_horizon: str,
    pack_horizon: str,
    gamma_win: float,
    gamma_depth: float,
    depth_weight: float,
    depth_power: float,
    pos_tiebreak: float,
    rollout_greedy: bool,
    max_rollout_steps: int,
    micro: int,
) -> list[np.ndarray]:
    """Evaluate every candidate action for each env in `search_envs` using `k_copies` paired fair copies."""
    branch_envs: list[int] = []
    branch_kinds: list[int] = []
    branch_args: list[int] = []
    branch_salts: list[int] = []
    branch_src_phase: list[int] = []
    branch_start_ante: list[int] = []
    branch_start_pos: list[int] = []
    slices: list[tuple[int, int]] = []

    for e_idx, cands in zip(search_envs, cands_per_env):
        start_b = len(branch_envs)
        slices.append((start_b, len(cands)))
        ph = int(env_phases[e_idx])
        an = int(env_antes[e_idx])
        po = int(env_pos[e_idx])
        run_id = slot_run[e_idx]
        # Paired common random numbers: all sibling candidate actions share the exact same K salts.
        salts = [_mix64((run_id << 24) ^ (step_id << 8) ^ c_copy ^ 0x51A7BEEF) for c_copy in range(k_copies)]
        for kind, arg in cands:
            for s in salts:
                branch_envs.append(e_idx)
                branch_kinds.append(kind)
                branch_args.append(arg)
                branch_salts.append(s)
                branch_src_phase.append(ph)
                branch_start_ante.append(an)
                branch_start_pos.append(po)

    total = len(branch_envs)
    if total == 0:
        return []

    pool = env.fork_fair(branch_envs, branch_kinds, branch_args, branch_salts)
    src_phase = np.asarray(branch_src_phase, dtype=np.uint8)
    start_ante = np.asarray(branch_start_ante, dtype=np.int32)
    start_pos = np.asarray(branch_start_pos, dtype=np.int32)

    done = np.zeros(total, dtype=np.uint8)
    won = np.zeros(total, dtype=np.uint8)
    phase = np.zeros(total, dtype=np.uint8)
    ante = np.zeros(total, dtype=np.int32)
    pos = np.zeros(total, dtype=np.int32)
    blinds = np.zeros(total, dtype=np.int32)
    refused = np.zeros(total, dtype=np.uint8)
    pool.status_into(done, won, phase, ante, pos, blinds, refused)

    def stop_mask() -> np.ndarray:
        stopped = done.astype(bool).copy()
        for ph_code, hz in ((0, blind_horizon), (3, shop_horizon), (4, pack_horizon)):
            m = src_phase == ph_code
            if not m.any():
                continue
            if hz == "0":
                stopped[m] = True
            elif hz == "shop":
                stopped[m] |= (phase[m] == 0) | (phase[m] == 1)
            elif hz == "blind":
                stopped[m] |= blinds[m] >= 1
            elif hz == "ante":
                stopped[m] |= ante[m] > start_ante[m]
            elif hz == "full":
                pass  # run all the way to win/loss (pure unbiased MC, zero critic!)
            else:
                raise ValueError(f"unknown horizon {hz!r}")
        return stopped

    obs_buf = np.empty((total, tp.engine().OBS_LEN), dtype=np.float32)
    leg_buf = np.empty((total, tp.N_KINDS), dtype=np.uint8)
    shop_steps = np.zeros(total, dtype=np.int32)
    no_move_card = bool(getattr(model, "no_move_card", False))

    for _ in range(max_rollout_steps):
        stopped = stop_mask()
        active = np.flatnonzero(~stopped)
        if active.size == 0:
            break
        m = active.size
        act_list = active.tolist()
        obs_view = obs_buf[:m]
        leg_view = leg_buf[:m]
        pool.obs_into_active(act_list, obs_view)
        pool.legal_kinds_into_active(act_list, leg_view)
        leg_bool = leg_view.astype(bool)
        if no_move_card:
            leg_bool[:, tp.MOVE_CARD] = False
        in_shop = (phase[active] == 3) | (phase[active] == 4)
        shop_steps[active] = np.where(in_shop, shop_steps[active] + 1, 0)
        capped = shop_steps[active] >= 24
        if capped.any():
            leave = np.zeros(tp.N_KINDS, dtype=bool)
            leave[[tp.LEAVE_SHOP, tp.PACK_SKIP]] = True
            leg_bool[capped] &= leave
            none_ok = ~leg_bool[capped].any(1)
            if none_ok.any():
                leg_bool[capped][none_ok] = leg_view[capped][none_ok].astype(bool)
        k_act, a_act = _batched_act(torch, pp, device, obs_view, leg_bool, greedy=rollout_greedy, micro=micro)
        pool.step_active(act_list, k_act, a_act)
        pool.status_into(done, won, phase, ante, pos, blinds, refused)

    # Evaluate V_win & V_depth on every surviving branch at its stopped state.
    alive = np.flatnonzero(~done.astype(bool))
    v_win = np.zeros(total, dtype=np.float32)
    v_depth = np.zeros(total, dtype=np.float32)
    if alive.size > 0:
        obs_alive = obs_buf[: alive.size]
        pool.obs_into_active(alive.tolist(), obs_alive)
        vals = _batched_value(
            torch, value_model, device, obs_alive, sig_np, micro=micro, value_source=value_source
        )
        v_win[alive] = vals[:, tp.WIN]
        v_depth[alive] = vals[:, tp.DEPTH]

    # Note: gamma_win=1.0 by default so SkipBlind never gets an artificial discount bonus over SelectBlind!
    disc_w = (gamma_win ** blinds.astype(np.float64)).astype(np.float32)
    done_b = done.astype(bool)
    won_b = won.astype(bool)
    q_win = np.where(won_b, disc_w * 1.0, np.where(done_b, 0.0, disc_w * v_win))
    if pos_tiebreak != 0.0:
        # Smooth unbiased survival tie-breaker (blinds reached / 24.0) for full-MC when all copies lose.
        q_win = q_win + pos_tiebreak * (pos.astype(np.float32) / 24.0)
    if depth_weight != 0.0:
        disc_d = (gamma_depth ** blinds.astype(np.float64)).astype(np.float32)
        d_gain = tp.depth_potential(np.maximum(start_pos, pos), depth_power) - tp.depth_potential(
            start_pos, depth_power
        )
        q_depth = np.where(done_b, d_gain, d_gain + disc_d * v_depth)
        q_tot = q_win + depth_weight * q_depth
    else:
        q_tot = q_win

    q_tot = np.where(refused.astype(bool), -1e6, q_tot)

    out: list[np.ndarray] = []
    for start_b, n_cands in slices:
        chunk = q_tot[start_b : start_b + n_cands * k_copies].reshape(n_cands, k_copies)
        out.append(chunk.mean(axis=1))
    return out


def _paired_vs(stages_a: str, stages_b: str) -> dict:
    n = min(len(stages_a), len(stages_b))
    gained = sum(1 for i in range(n) if stages_a[i] == "Y" and stages_b[i] != "Y")
    lost = sum(1 for i in range(n) if stages_b[i] == "Y" and stages_a[i] != "Y")
    both = sum(1 for i in range(n) if stages_a[i] == "Y" and stages_b[i] == "Y")
    d = (gained - lost) / max(n, 1)
    se = math.sqrt(max((gained + lost) / max(n, 1) - d * d, 0.0) / max(n, 1))
    z = d / se if se > 0 else 0.0
    return {"n": n, "both": both, "gained": gained, "lost": lost, "delta": d, "se": se, "z": z}


def run_benchmark(a) -> dict:
    torch = tp.need_torch()
    tp.fast_float32(torch, a)
    e = tp.engine()
    device = tp.device_of(torch, a.cpu)
    model, ck = tp.load_model(torch, Path(a.model), device)
    model.eval()
    if a.full_actions and not getattr(model, "full_actions", False):
        model.set_full_actions(True)
    if a.allow_move_card and getattr(model, "no_move_card", False):
        model.set_no_move_card(False)
    pp = tp.Parts(torch, model)
    critic_ck = ck
    if a.critic_model:
        critic_ck = torch.load(Path(a.critic_model), map_location=device, weights_only=False)
    value_source = a.value_source
    if value_source == "actor" or "critic" not in critic_ck:
        value_model = model
        if value_source == "auto":
            value_source = "actor"
        print(f"Value model: Actor value_head (source={value_source}).", flush=True)
    else:
        ccfg = dict(critic_ck["critic_cfg"])
        value_model = tp.build_model(torch, **ccfg).to(device)
        tp.load_widened(torch, value_model, critic_ck["critic"])
        value_model.eval()
        if value_source == "auto":
            value_source = "critic"
        print(
            f"Value model: Separate Disjoint Critic w={ccfg['d']}, L={ccfg['layers']}, "
            f"H={ccfg['heads']}, stage_head={ccfg.get('stage_head', False)} (source={value_source}).",
            flush=True,
        )
    spread = tp.Spread(state=(critic_ck.get("state") or {}).get("spread"))
    sig_np = np.asarray(spread.sigma(), dtype=np.float32)

    fa = bool(getattr(model, "full_actions", False))
    nmc = bool(getattr(model, "no_move_card", False))
    search_phases = {PHASE_MAP[p.strip().lower()] for p in a.search_phases.split(",") if p.strip()}
    seeds = tp.eval_seeds(e, a.seed_base, a.runs)
    n = min(a.envs, len(seeds))

    env = VecEnv(n, seed=0, stake=a.stake, threads=a.threads, auto=True, skips=True, full_actions=fa)
    env.discard_candidates(getattr(model, "discards", True))
    queue = list(range(len(seeds)))
    slot_run = [-1] * n
    for i in range(n):
        r = queue.pop(0)
        env.set_seed(i, seeds[r])
        slot_run[i] = r

    stages = ["?"] * len(seeds)
    moves = [0] * n
    blinds = [0] * n
    stats = tp.new_stats()
    book = tp.RunBook(e.HAND_NAMES, block_runs=max(len(seeds), 1))
    guard = tp.Guard(n, skips=True, shop_cap=a.shop_cap, full_actions=fa, no_move_card=nmc)

    s_decisions = collections.Counter()
    s_overrides = collections.Counter()
    s_override_kinds = collections.Counter()
    s_override_from_to = collections.Counter()
    s_delta_q: list[float] = []
    s_branch_total = 0
    s_batches = 0

    t0 = time.time()
    step_id = 0
    finished = 0
    last_print = t0

    def handle_step_results(sub_idx, kinds_sub, args_sub, legal_sub):
        nonlocal finished
        done, won, refused, ante, cleared = env.step_subset(sub_idx, kinds_sub, args_sub)
        endings = dict(env.take_endings()) if done.any() else {}
        ended = done.copy()
        for j, i in enumerate(sub_idx):
            moves[i] += 1
            blinds[i] += int(cleared[j])
            cut = moves[i] >= tp.MAX_MOVES
            if done[j] or cut:
                book.add(endings[i] if done[j] else env.cut_run(i), time.time() - t0)
                r = slot_run[i]
                stage = 24 if won[j] else tp.ended_stage(blinds[i], int(ante[j]))
                stages[r] = chr(65 + stage)
                stats["runs"] += 1
                stats["wins"] += int(won[j])
                stats["moves"] += moves[i]
                stats["ante_hist"][8 if won[j] else min(max(int(ante[j]), 1), 8) - 1] += 1
                finished += 1
                moves[i], blinds[i] = 0, 0
                ended[j] = True
                if queue:
                    r2 = queue.pop(0)
                    env.set_seed(i, seeds[r2])
                    slot_run[i] = r2
                else:
                    slot_run[i] = -1
        _guard_after_subset(guard, sub_idx, kinds_sub, refused, ended, legal_sub)

    while finished < len(seeds):
        step_id += 1
        phases = env.phases()
        antes_now = env.antes()
        fast_idx = [
            i for i in range(n)
            if slot_run[i] >= 0
            and (int(phases[i]) not in search_phases or int(antes_now[i]) < a.min_ante)
        ]
        if fast_idx:
            # Advance ALL non-search (Round, etc.) envs first so search envs synchronize into one giant batch!
            x_sub = env.observe_subset(fast_idx)
            leg_sub = _guard_mask_subset(guard, fast_idx, env.legal_kinds_subset(fast_idx))
            k_sub, a_sub = _batched_act(torch, pp, device, x_sub, leg_sub, greedy=True, micro=a.micro)
            handle_step_results(fast_idx, k_sub, a_sub, leg_sub)
        else:
            search_idx = [i for i in range(n) if slot_run[i] >= 0]
            if not search_idx:
                break
            x_sub = env.observe_subset(search_idx)
            leg_sub = _guard_mask_subset(guard, search_idx, env.legal_kinds_subset(search_idx))
            x_t = torch.from_numpy(x_sub).to(device)
            leg_t = torch.from_numpy(leg_sub).to(device)
            with torch.no_grad(), tp.autocast(torch, device):
                h_all, pres_all, cls_all = model.encode(x_t)
                k_sub, a_sub = _greedy_from_encoded(torch, pp, model, x_t, leg_t, h_all, pres_all, cls_all)
                kind_probs = torch.softmax(model.kind_logits(cls_all, leg_t), dim=-1).cpu().numpy()

            antes = env.antes()
            positions = env.positions_now()
            raw_cands = env.macro_candidates(search_idx)
            active_search_envs: list[int] = []
            active_sub_pos: list[int] = []
            cands_per_env: list[list[tuple[int, int]]] = []

            for j, (idx, rc) in enumerate(zip(search_idx, raw_cands)):
                resolved: list[tuple[int, int]] = []
                seen: set[tuple[int, int]] = set()
                for k_c, a_c, needs_cards in rc:
                    if not leg_sub[j, k_c]:
                        continue
                    if a.actor_min_prob > 0.0 and float(kind_probs[j, k_c]) < a.actor_min_prob:
                        continue
                    if a.no_sell_joker and k_c == tp.SELL_JOKER:
                        continue
                    if needs_cards and k_c == tp.PACK_CHOOSE:
                        with torch.no_grad(), tp.autocast(torch, device):
                            cmask = _pack_card_mask(
                                torch, pp, model,
                                x_t[j : j + 1], h_all[j : j + 1],
                                pres_all[j : j + 1], cls_all[j : j + 1],
                                int(a_c),
                            )
                        a_c = int(a_c) | (cmask << 8)
                    pair = (int(k_c), int(a_c))
                    if pair not in seen:
                        seen.add(pair)
                        resolved.append(pair)
                pol_pair = (int(k_sub[j]), int(a_sub[j]))
                if pol_pair not in seen and leg_sub[j, pol_pair[0]]:
                    resolved.append(pol_pair)
                if len(resolved) >= 2:
                    active_search_envs.append(idx)
                    active_sub_pos.append(j)
                    cands_per_env.append(resolved)

            if active_search_envs:
                s_batches += 1
                s_branch_total += sum(len(c) for c in cands_per_env) * a.k
                q_lists = _eval_candidates_fair(
                    torch, pp, model, value_model, value_source, device, env,
                    active_search_envs, cands_per_env,
                    phases, antes, positions, slot_run, step_id, sig_np,
                    k_copies=a.k,
                    shop_horizon=a.shop_horizon,
                    blind_horizon=a.blind_horizon,
                    pack_horizon=a.pack_horizon,
                    gamma_win=a.gamma_win,
                    gamma_depth=a.gamma_depth,
                    depth_weight=a.depth_weight,
                    depth_power=a.depth_power,
                    pos_tiebreak=a.pos_tiebreak,
                    rollout_greedy=not a.rollout_sample,
                    max_rollout_steps=a.max_rollout_steps,
                    micro=a.micro,
                )
                for j, idx, cands, qs in zip(active_sub_pos, active_search_envs, cands_per_env, q_lists):
                    ph_name = PHASE_NAMES[int(phases[idx])]
                    s_decisions[ph_name] += 1
                    pol_pair = (int(k_sub[j]), int(a_sub[j]))
                    pol_i = cands.index(pol_pair) if pol_pair in cands else -1
                    best_i = int(np.argmax(qs))
                    best_q = float(qs[best_i])
                    pol_q = float(qs[pol_i]) if pol_i >= 0 else best_q
                    if best_i != pol_i and (best_q - pol_q) > a.min_gain:
                        bk, ba = cands[best_i]
                        s_overrides[ph_name] += 1
                        s_override_kinds[MOVE_KINDS[bk]] += 1
                        s_override_from_to[f"{MOVE_KINDS[pol_pair[0]]}->{MOVE_KINDS[bk]}"] += 1
                        s_delta_q.append(best_q - pol_q)
                        k_sub[j] = bk
                        a_sub[j] = np.uint64(ba)

            handle_step_results(search_idx, k_sub, a_sub, leg_sub)

        now = time.time()
        if now - last_print >= 15.0 or finished == len(seeds):
            wr = stats["wins"] / max(stats["runs"], 1)
            ma = sum((k + 1) * c for k, c in enumerate(stats["ante_hist"])) / max(stats["runs"], 1)
            print(
                f"  [{finished:4d}/{len(seeds)}] win={wr*100:5.2f}% ante={ma:4.2f} "
                f"batches={s_batches} overrides={dict(s_overrides)} ({now - t0:.1f}s)",
                flush=True,
            )
            last_print = now

    elapsed = time.time() - t0
    bd = tp.breakdown(book.total, e.HAND_NAMES)
    lo, hi = tp.wilson(stats["wins"], stats["runs"])
    mean_ante = sum((k + 1) * c for k, c in enumerate(stats["ante_hist"])) / max(stats["runs"], 1)
    pr = bd.get("per_run") or {}
    paired = None
    if a.compare_to and Path(a.compare_to).exists():
        ref = json.loads(Path(a.compare_to).read_text())
        if ref.get("run_stages"):
            paired = _paired_vs("".join(stages), ref["run_stages"])

    report = {
        "model": str(a.model),
        "stake": a.stake,
        "seed_base": a.seed_base,
        "runs": stats["runs"],
        "wins": stats["wins"],
        "win_rate": stats["wins"] / max(stats["runs"], 1),
        "win_ci": [lo, hi],
        "mean_ante": mean_ante,
        "survival": tp.survival(stats["ante_hist"]),
        "run_stages": "".join(stages),
        "seconds": round(elapsed, 2),
        "paired_vs_ref": paired,
        "search": {
            "phases": sorted(PHASE_NAMES[p] for p in search_phases),
            "k": a.k,
            "blind_horizon": a.blind_horizon,
            "shop_horizon": a.shop_horizon,
            "pack_horizon": a.pack_horizon,
            "gamma_win": a.gamma_win,
            "depth_weight": a.depth_weight,
            "min_gain": a.min_gain,
            "rollout_greedy": not a.rollout_sample,
            "decisions": dict(s_decisions),
            "overrides": dict(s_overrides),
            "override_kinds": dict(s_override_kinds.most_common(15)),
            "override_transitions": dict(s_override_from_to.most_common(15)),
            "mean_delta_q": round(float(np.mean(s_delta_q)), 5) if s_delta_q else 0.0,
            "total_branches": s_branch_total,
            "search_batches": s_batches,
        },
        "per_run": pr,
        "cohorts": bd.get("cohorts"),
    }

    print(
        f"\n=== RESULT ({a.search_phases or 'baseline'}, k={a.k}, blind={a.blind_horizon}, "
        f"shop={a.shop_horizon}, pack={a.pack_horizon}, dw={a.depth_weight}, mg={a.min_gain}) ===",
        flush=True,
    )
    print(
        f"  Win%: {report['win_rate']*100:.2f}% [{lo*100:.2f}..{hi*100:.2f}%] "
        f"({stats['wins']}/{stats['runs']}) | Mean Ante: {mean_ante:.2f} | Time: {elapsed:.1f}s",
        flush=True,
    )
    if paired:
        print(
            f"  Paired vs ref ({paired['n']} seeds): {paired['delta']*100:+.2f} pp "
            f"(+{paired['gained']} gained / -{paired['lost']} lost / {paired['both']} both; "
            f"SE={paired['se']*100:.2f} pp, z={paired['z']:+.2f})",
            flush=True,
        )
    print(f"  Survival A1..A8: {report['survival']}", flush=True)
    print(
        f"  Skips/run: {pr.get('skips', 0):.2f} | Vouchers: {pr.get('vouchers', 0):.2f} | "
        f"Packs: {pr.get('packs', 0):.2f} | Rerolls: {pr.get('rerolls', 0):.2f} | "
        f"Spend%: {(pr.get('spend_ratio') or 0)*100:.1f}% | Enh: {pr.get('enhanced_cards', 0):.2f} | "
        f"Seals: {pr.get('seal_cards', 0):.2f} | MaxLvl: {pr.get('max_hand_level', 0):.2f}",
        flush=True,
    )
    if search_phases:
        print(
            f"  Decisions: {dict(s_decisions)} | Overrides: {dict(s_overrides)} "
            f"| mean_dQ={report['search']['mean_delta_q']:+.4f} | batches={s_batches} | branches={s_branch_total:,}",
            flush=True,
        )
        print(f"  Top override kinds: {report['search']['override_kinds']}", flush=True)
        print(f"  Top transitions:    {report['search']['override_transitions']}", flush=True)

    if a.out:
        tp.write_json(Path(a.out), report)
        print(f"  Saved report -> {a.out}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Fair-copy neural lookahead search benchmark")
    p.add_argument("--model", required=True, help="Policy+value checkpoint (.pt)")
    p.add_argument("--critic-model", default="", help="Optional separate checkpoint to load Disjoint Critic from")
    p.add_argument(
        "--value-source",
        default="auto",
        choices=("auto", "critic", "stage_win", "blend", "actor"),
        help="Value head to score leaves: auto (separate critic TD head if present), stage_win (25-stage P(win)), blend (50/50), or actor",
    )
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--runs", type=int, default=500)
    p.add_argument("--seed-base", type=int, default=tp.EVAL_BASE)
    p.add_argument("--envs", type=int, default=128)
    p.add_argument("--threads", type=int, default=14)
    p.add_argument("--micro", type=int, default=1024, help="Max GPU batch size for rollout forward passes")
    p.add_argument("--search-phases", default="blind,shop,pack", help="Comma-separated: blind,shop,pack (or '' for baseline)")
    p.add_argument("--min-ante", type=int, default=1, help="Only invoke search at ante >= min_ante")
    p.add_argument("--k", type=int, default=8, help="Paired fair copies per candidate move")
    p.add_argument("--blind-horizon", default="ante", choices=("0", "blind", "ante", "full"))
    p.add_argument("--shop-horizon", default="shop", choices=("0", "shop", "blind", "ante", "full"))
    p.add_argument("--pack-horizon", default="shop", choices=("0", "shop", "blind", "ante", "full"))
    p.add_argument("--gamma-win", type=float, default=1.0, help="Win discount per blind (1.0 = no skip bias!)")
    p.add_argument("--gamma-depth", type=float, default=0.995)
    p.add_argument("--depth-weight", type=float, default=0.0, help="Optional weight on V_depth tie-breaker")
    p.add_argument("--depth-power", type=float, default=2.0)
    p.add_argument("--pos-tiebreak", type=float, default=0.0, help="Unbiased final_pos/24 tie-breaker for full MC")
    p.add_argument("--min-gain", type=float, default=0.0, help="Require Q_best - Q_policy > min_gain to override")
    p.add_argument("--actor-min-prob", type=float, default=0.0, help="Only search candidate kinds with Actor prob >= this")
    p.add_argument("--no-sell-joker", action="store_true", help="Exclude SellJoker from search overrides unless Actor picks it")
    p.add_argument("--max-rollout-steps", type=int, default=350)
    p.add_argument("--shop-cap", type=int, default=32)
    p.add_argument("--rollout-sample", action="store_true", help="Sample rollout policy instead of greedy")
    p.add_argument("--full-actions", action="store_true", default=True)
    p.add_argument("--allow-move-card", action="store_true", default=False)
    p.add_argument("--compare-to", default="", help="Reference JSON report for exact paired seed-by-seed comparison")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--out", default="", help="Optional JSON report path")
    run_benchmark(p.parse_args())


if __name__ == "__main__":
    main()
