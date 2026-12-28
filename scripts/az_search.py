#!/usr/bin/env python3
"""AlphaBalatro Fair-Play Neural Search (Lockstep EOS + Sequential Halving + Rust Round Solver).

100% fair play: every candidate branch is forked via `VecEnv.fork_fair`
(`bm_core::observe::fair_copy`), resampling unseen deck order, future shops, packs,
boss blinds, and RNG streams BEFORE applying the candidate move. All candidates for
a decision share Common Random Number (CRN) salts derived deterministically from
`(seed_salt, run_index, move_number)`.

Immediate architectural upgrades implemented:
1. Lockstep 256-env Same-Phase End-of-Shop (`--eval-mode eos`, >=5x faster):
   - Zero straggler serialization across GPU and 12 Rayon threads.
   - Shop and Pack branches roll forward with greedy actor ONLY until `PHASE_BLIND_SELECT`
     (~2-5 steps, zero blind playout) so `MC Critic` scores every branch in the exact
     same canonical pre-blind phase.
   - `BlindSelect` branches (`SKIP_BLIND` vs `SELECT_BLIND`/`REROLL_BOSS`) both evaluate
     at the next blind's `PHASE_BLIND_SELECT`.
   - Optional `--full-from-ante` (default 8) runs exact endgame rollouts in Ante 8.
2. Full-Legal Gumbel/PUCT 2-Stage Sequential Halving (`--wide-macro`, default on):
   - Queries Rust `env._env.macro_candidates` to enumerate ALL legal shop/pack/skip moves
     (breaking the 20% actor's `top_k=3` blinders).
   - Stage 1 screens up to `--max-wide-cands` (10) legal candidates on `--screen-m` (2)
     disjoint fair copies to `PHASE_BLIND_SELECT` and ranks challengers by prior-regularized
     utility `U(a) = Q(s,a) + prior_coef * log pi(a|s)`.
   - Stage 2 confirms the top `--halve-k` (4) finalists on fresh independent CRN salts
     (`--m-copies 16` / `--m-det 6`) + 2-ply shop combos, eliminating winner's curse.
3. Exact Deterministic Top-K Card-Subset Search (`--target-k 4`):
   - Deterministically enumerates the exact top-K distinct 1..3-card legal bitmasks by
     joint card log-odds for Tarots and Spectrals (`Death`, `Hanged Man`, Blue/Purple/Red/Gold
     Seals, `Cryptid`, `Strength`, `Chariot`, `Justice`, suit-changers), weighted by exact
     normalized subset probabilities (zero duplicate random samples).
4. Pure-Rust Fair-Play Round Solver (`--round-solver 4`, `--solver-mode {fast,hybrid,full}`).
5. Built-in `--record-dir` shard writer for AlphaZero Iteration-1 trajectory distillation.
"""
from __future__ import annotations

import argparse
import itertools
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
from balatro_meta import policy_schema as schema  # noqa: E402
from balatro_meta.env import VecEnv  # noqa: E402

PHASE_BLIND_SELECT = 0
PHASE_ROUND = 1
PHASE_ROUND_EVAL = 2
PHASE_SHOP = 3
PHASE_PACK = 4
PHASE_GAME_OVER = 5


def _autocast(torch, device):
    is_cuda = getattr(device, "type", str(device)) == "cuda"
    return torch.amp.autocast("cuda" if is_cuda else "cpu", dtype=torch.bfloat16, enabled=is_cuda)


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
            leave = np.zeros(tp.N_KINDS, dtype=bool)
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
    """Load actor `Parts`, optional disjoint critic, and PopArt `Spread` sigma from a checkpoint."""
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

    spread = tp.Spread(state=(ck.get("state") or {}).get("spread") if isinstance(ck, dict) else None)
    sig_win = float(spread.sigma()[0])
    return model, pp, critic, sig_win


def load_extra_critic(torch, ckpt_path: Path, device):
    """Load only the Disjoint Critic (and its PopArt `sig_win`) from any V1 or V2 checkpoint."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or ck.get("critic") is None:
        raise ValueError(f"Checkpoint {ckpt_path} has no disjoint critic.")
    cfg = dict(ck.get("critic_cfg") or ck["cfg"])
    cfg.setdefault("effects", False)
    cfg.setdefault("full_actions", False)
    cfg.setdefault("no_move_card", False)
    cfg.setdefault("stage_head", True)
    cfg.setdefault("arch", "v1")
    net = tp.build_model(torch, **cfg).to(device)
    tp.load_widened(torch, net, ck["critic"])
    net.eval()
    spread = tp.Spread(state=(ck.get("state") or {}).get("spread"))
    return net, float(spread.sigma()[0])


def critic_win_prob(
    torch,
    critic,
    model,
    x_t,
    sig_win: float = 1.0,
    value_source: str = "blend",
) -> np.ndarray:
    """Return calibrated win probability in [0, 1] for batch `x_t` (supports single critic or ensemble list)."""
    if isinstance(critic, (list, tuple)):
        acc = None
        for c_net, c_sig in critic:
            v_i = critic_win_prob(torch, c_net, model, x_t, sig_win=float(c_sig), value_source=value_source)
            acc = v_i if acc is None else (acc + v_i)
        return (acc / max(1, len(critic))).astype(np.float32)
    net = critic if critic is not None else model
    has_stage = bool(getattr(net, "has_stage_head", False))
    with torch.no_grad(), _autocast(torch, x_t.device):
        _, _, cls = net.encode(x_t)
        v_raw = net.value(cls)
        v_td = ((v_raw[:, 0] if v_raw.dim() == 2 else v_raw).float() * sig_win).clamp(0.0, 1.0)
        if has_stage and value_source in ("stage_win", "blend"):
            p_win = torch.softmax(net.stage_logits(cls).float(), dim=-1)[:, 24]
            v = p_win if value_source == "stage_win" else (0.5 * v_td + 0.5 * p_win)
        else:
            v = v_td
    return v.cpu().numpy()


def _exact_top_k_card_masks(
    cl_row: np.ndarray,
    ok_row: np.ndarray,
    forced_row: np.ndarray,
    lo_i: int,
    hi_i: int,
    k_max: int,
) -> list[tuple[int, float]]:
    """Deterministically enumerate the exact top-`k_max` distinct legal card-target bitmasks
    `(mask_int, rel_prob)` ranked by joint Bernoulli log-odds `sum_{c in S} cl_row[c]`.
    """
    if k_max <= 0 or hi_i <= 0:
        return []
    f_mask = 0
    f_cnt = 0
    f_score = 0.0
    free_c: list[int] = []
    for c in range(len(ok_row)):
        if not bool(ok_row[c]):
            continue
        if bool(forced_row[c]):
            f_mask |= 1 << c
            f_cnt += 1
            f_score += float(cl_row[c])
        else:
            free_c.append(c)

    r_lo = max(0, int(lo_i) - f_cnt)
    r_hi = min(len(free_c), int(hi_i) - f_cnt)
    if r_lo > r_hi:
        return [(f_mask, 1.0)] if f_mask > 0 else []

    if len(free_c) > 12 and r_hi >= 2:
        free_c.sort(key=lambda c: float(cl_row[c]), reverse=True)
        free_c = free_c[:12]

    scored: list[tuple[float, int]] = []
    if r_hi <= 3:
        for r in range(r_lo, r_hi + 1):
            for comb in itertools.combinations(free_c, r):
                mk = f_mask
                sc = f_score
                for c in comb:
                    mk |= 1 << c
                    sc += float(cl_row[c])
                if mk > 0:
                    scored.append((sc, mk))
    else:
        free_sorted = sorted(free_c, key=lambda c: float(cl_row[c]), reverse=True)
        for r in range(max(1, r_lo), r_hi + 1):
            comb = free_sorted[:r]
            mk = f_mask | sum(1 << c for c in comb)
            sc = f_score + sum(float(cl_row[c]) for c in comb)
            if mk > 0:
                scored.append((sc, mk))

    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    max_sc = scored[0][0]
    denom = sum(math.exp(max(-30.0, sc - max_sc)) for sc, _ in scored)
    out: list[tuple[int, float]] = []
    seen_m: set[int] = set()
    for sc, mk in scored:
        if mk in seen_m:
            continue
        seen_m.add(mk)
        rel_p = math.exp(max(-30.0, sc - max_sc)) / max(denom, 1e-12)
        out.append((mk, rel_p))
        if len(out) >= k_max:
            break
    return out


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
    target_k: int = 1,
) -> tuple[np.ndarray, np.ndarray, list[list[tuple[int, float]]]]:
    """Decode greedy `(to, cards)` for `(kind_t, slot_t)` plus exact top-`target_k` card-target alts."""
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
    forced_mask = pp.forced(x_t) & has_cards[:, None]
    cl, here = m.card_logits(h, present, cls, kind_t, slot_tok, forced_mask)
    cl, here = pp.refine_card_logits(x_t, kind_t, slot_t, cl, here)
    has_cards = has_cards & here.any(1)
    mask_ok = here & has_cards[:, None]
    cards = tp.sample_cards(torch, cl, mask_ok, lo, hi, greedy=True) & has_cards[:, None]
    cards = torch.where(cand[:, None], pp.candidate_cards(x_t, kind_t, slot_t), cards)

    k_np = kind_t.cpu().numpy().astype(np.int64)
    sl_np = slot_t.cpu().numpy()
    to_np = to.cpu().numpy()
    args_np = tp.to_moves(k_np, sl_np, to_np, cards.cpu().numpy())

    extra_args: list[list[tuple[int, float]]] = [[] for _ in range(len(k_np))]
    if target_k > 1:
        target_rows = torch.nonzero(
            has_cards & ((kind_t == tp.USE_CONSUMABLE) | (kind_t == tp.PACK_CHOOSE)),
            as_tuple=False,
        ).squeeze(-1)
        if target_rows.numel() > 0:
            tr_np = target_rows.cpu().numpy()
            cl_sub = cl[target_rows].float().cpu().numpy()
            ok_sub = mask_ok[target_rows].cpu().numpy()
            fo_sub = forced_mask[target_rows].cpu().numpy()
            lo_sub = lo[target_rows].cpu().numpy()
            hi_sub = hi[target_rows].cpu().numpy()
            for loc_j, row_i in enumerate(tr_np):
                top_masks = _exact_top_k_card_masks(
                    cl_sub[loc_j],
                    ok_sub[loc_j],
                    fo_sub[loc_j],
                    int(lo_sub[loc_j]),
                    int(hi_sub[loc_j]),
                    int(target_k),
                )
                if not top_masks:
                    continue
                top_rel = max(top_masks[0][1], 1e-6)
                s_u64 = max(0, int(sl_np[row_i]))
                def_ai = int(args_np[row_i])
                for mk_int, rel_p in top_masks:
                    ai = int(s_u64 | (int(mk_int) << 8))
                    if ai != def_ai:
                        extra_args[int(row_i)].append((ai, min(1.0, rel_p / top_rel)))

    return k_np, args_np, extra_args


def propose_batch_candidates(
    torch,
    pp: tp.Parts,
    x_t,
    leg_t,
    phases_buf: np.ndarray,
    phases_mode: str,
    top_k: int,
    min_prob: float,
    round_samples: int = 0,
    shop_depth: int = 2,
    shop_unlock: bool = True,
    target_k: int = 4,
    wide_macro_raw: list[tuple[int, list[tuple[int, int, bool]]]] | None = None,
    max_wide_cands: int = 10,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, list[tuple[int, int, float]]]]]:
    """Single-encode greedy action + contested candidates `(local_idx, phase, [(kind, arg, prob), ...])`.

    When `wide_macro_raw` is provided (`[(local_idx, [(kind, slot, needs_cards), ...])]`),
    enumerates ALL legal macro actions from the engine with exact actor priors (plus exact
    top-`target_k` card targets for Tarots/Spectrals) up to `max_wide_cands` for Sequential Halving.
    """
    m = pp.m
    B = x_t.shape[0]
    span_start, has_slot_table, _ = pp._tables(x_t.device)

    with torch.no_grad(), _autocast(torch, x_t.device):
        leg_ref = pp.refine_legal(x_t, leg_t)
        h, present, cls = m.encode(x_t)

        is_flat = bool(getattr(m, "is_flat", False))
        if is_flat:
            flat_ok = pp.flat_legal_mask(x_t, leg_ref, present)
            fl = m.flat_logits(h, cls, flat_ok).float()
            f_probs = torch.softmax(fl, dim=-1)
            f_probs_np = f_probs.cpu().numpy()
            k_top = min(max(top_k + 3, max_wide_cands), fl.shape[1])
            top_p, top_fidx = torch.topk(f_probs, k=k_top, dim=-1)
            def_fidx = top_fidx[:, 0]
            def_k_t = m.flat_kind[def_fidx]
            def_s_t = m.flat_slot[def_fidx]
            def_hs_t = m.flat_is_slot[def_fidx]
            def_k_np, def_args_np, def_extra = _decode_candidate_move(
                torch, pp, h, present, cls, x_t, def_k_t, def_s_t, def_hs_t, target_k=target_k
            )
            top_p_np = top_p.cpu().numpy()
            def_prob_np = top_p_np[:, 0].astype(np.float64)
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
            def_k_np, def_args_np, def_extra = _decode_candidate_move(
                torch, pp, h, present, cls, x_t, def_k_t, def_s_t, def_hs_t, target_k=target_k
            )
            k_probs_np = k_probs.cpu().numpy()
            sl_probs = torch.softmax(sl.float(), dim=-1)
            sl_max_p = sl_probs.max(dim=-1).values.cpu().numpy()
            def_hs_np = def_hs_t.cpu().numpy()
            span_start_np = span_start.cpu().numpy()
            has_slot_np = has_slot_table.cpu().numpy()
            def_prob_np = np.array(
                [
                    float(k_probs_np[i, def_k_np[i]]) * (float(sl_max_p[i]) if def_hs_np[i] else 1.0)
                    for i in range(B)
                ],
                dtype=np.float64,
            )

        want_macro = phases_mode in ("macro", "both")
        want_round = phases_mode in ("round", "both")

        alt_env: list[int] = []
        alt_k: list[int] = []
        alt_s: list[int] = []
        alt_hs: list[bool] = []
        alt_p: list[float] = []
        per_env: dict[int, list[tuple[float, int, int]]] = {}
        wide_env_set: set[int] = set()

        # Seed per_env with exact alternative card-target masks on the default consumable/pack choice
        for bi in range(B):
            ph = int(phases_buf[bi])
            if ph not in (PHASE_SHOP, PHASE_PACK) or not want_macro:
                continue
            if def_extra[bi]:
                per_env.setdefault(bi, [])
                for ea, rel_ratio in def_extra[bi]:
                    per_env[bi].append((float(def_prob_np[bi]) * rel_ratio, int(def_k_np[bi]), ea))

        # ---- Mode A: Full-Legal Macro Enumeration (`wide_macro_raw`) ----
        if want_macro and wide_macro_raw is not None:
            leg_ref_np = leg_ref.cpu().numpy()
            x_np_w = x_t.cpu().numpy()
            gs_w = int(tp.layout()["global"][0])

            if is_flat:
                flat_map: dict[tuple[int, int], int] = {}
                for fi in range(len(flat_kind_np)):
                    kk_f = int(flat_kind_np[fi])
                    ss_f = int(flat_slot_np[fi]) if bool(flat_hs_np[fi]) else -1
                    flat_map[(kk_f, ss_f)] = fi
                for bi, raw_cands in wide_macro_raw:
                    wide_env_set.add(bi)
                    j_slots = float(x_np_w[bi, gs_w + 13]) * 5.0
                    j_len = float(x_np_w[bi, gs_w + 17]) * 5.0
                    j_full = j_slots >= 1.0 and j_len >= j_slots - 0.1
                    sells_bi: list[tuple[float, int]] = []
                    for ck_r, slot_r, _ in raw_cands:
                        ck_i = int(ck_r)
                        if not bool(leg_ref_np[bi, ck_i]):
                            continue
                        has_sl = ck_i in (
                            tp.BUY, tp.BUY_AND_USE, tp.OPEN_BOOSTER, tp.REDEEM_VOUCHER,
                            tp.USE_CONSUMABLE, tp.SELL_CONSUMABLE, tp.SELL_JOKER, tp.PACK_CHOOSE,
                        )
                        s_i = int(slot_r) if has_sl else -1
                        fi = flat_map.get((ck_i, s_i), -1)
                        pr = float(f_probs_np[bi, fi]) if fi >= 0 else 1e-4
                        ph_bi = int(phases_buf[bi])
                        if ph_bi == PHASE_BLIND_SELECT and ck_i != int(def_k_np[bi]) and pr < 0.04:
                            continue
                        if ck_i == tp.SELL_CONSUMABLE and pr < 0.015:
                            continue
                        if ck_i == tp.SELL_JOKER:
                            sells_bi.append((pr, s_i))
                            continue
                        if ck_i != int(def_k_np[bi]) and pr < 0.01:
                            continue
                        alt_env.append(bi); alt_k.append(ck_i); alt_s.append(s_i); alt_hs.append(has_sl); alt_p.append(pr)
                    if sells_bi:
                        sells_bi.sort(reverse=True)
                        keep_s = 2 if j_full else 1
                        for pr_s, s_i in sells_bi[:keep_s]:
                            if j_full or pr_s >= 0.015:
                                alt_env.append(bi); alt_k.append(tp.SELL_JOKER); alt_s.append(s_i); alt_hs.append(True); alt_p.append(pr_s)
            else:
                # Batch-compute `slot_logits` once per distinct `(bi, kind)` needed by `wide_macro_raw`
                pair_keys: list[tuple[int, int]] = []
                pair_index: dict[tuple[int, int], int] = {}
                for bi, raw_cands in wide_macro_raw:
                    wide_env_set.add(bi)
                    for ck_r, _, _ in raw_cands:
                        ck_i = int(ck_r)
                        if not bool(leg_ref_np[bi, ck_i]):
                            continue
                        if bool(has_slot_np[ck_i]) and (bi, ck_i) not in pair_index:
                            pair_index[(bi, ck_i)] = len(pair_keys)
                            pair_keys.append((bi, ck_i))

                sp_wide_np = None
                if pair_keys:
                    p_bi_t = torch.tensor([p[0] for p in pair_keys], dtype=torch.long, device=x_t.device)
                    p_kk_t = torch.tensor([p[1] for p in pair_keys], dtype=torch.long, device=x_t.device)
                    sl_w, _ = m.slot_logits(h[p_bi_t], present[p_bi_t], cls[p_bi_t], p_kk_t)
                    sl_w, _ = pp.refine_slot_logits(x_t[p_bi_t], p_kk_t, sl_w, torch.ones_like(sl_w, dtype=torch.bool))
                    sp_wide_np = torch.softmax(sl_w.float(), dim=-1).cpu().numpy()

                for bi, raw_cands in wide_macro_raw:
                    j_slots = float(x_np_w[bi, gs_w + 13]) * 5.0
                    j_len = float(x_np_w[bi, gs_w + 17]) * 5.0
                    j_full = j_slots >= 1.0 and j_len >= j_slots - 0.1
                    sells_bi = []
                    seen_ks: set[tuple[int, int]] = set()
                    for ck_r, slot_r, _ in raw_cands:
                        ck_i = int(ck_r)
                        if not bool(leg_ref_np[bi, ck_i]):
                            continue
                        has_sl = bool(has_slot_np[ck_i])
                        s_i = int(slot_r) if has_sl else -1
                        if (ck_i, s_i) in seen_ks:
                            continue
                        seen_ks.add((ck_i, s_i))
                        pk = float(k_probs_np[bi, ck_i])
                        if has_sl and sp_wide_np is not None:
                            row_p = pair_index[(bi, ck_i)]
                            tok_idx = int(span_start_np[ck_i]) + s_i
                            ps = float(sp_wide_np[row_p, tok_idx]) if 0 <= tok_idx < sp_wide_np.shape[1] else 0.0
                            pr = pk * ps
                        else:
                            pr = pk
                        ph_bi = int(phases_buf[bi])
                        if ph_bi == PHASE_BLIND_SELECT and ck_i != int(def_k_np[bi]) and pr < 0.04:
                            continue
                        if ck_i == tp.SELL_CONSUMABLE and pr < 0.015:
                            continue
                        if ck_i == tp.SELL_JOKER:
                            sells_bi.append((pr, s_i))
                            continue
                        if ck_i != int(def_k_np[bi]) and pr < 0.01:
                            if not (
                                shop_unlock
                                and ph_bi == PHASE_SHOP
                                and int(def_k_np[bi]) == tp.LEAVE_SHOP
                                and ck_i in (tp.REROLL, tp.OPEN_BOOSTER, tp.BUY, tp.BUY_AND_USE)
                                and float(x_np_w[bi, gs_w + 6]) * 8.0 >= 7.5
                                and float(x_np_w[bi, gs_w + 9]) * 25.0 >= 5.0
                            ):
                                continue
                            pr = max(pr, 0.02)
                        alt_env.append(bi); alt_k.append(ck_i); alt_s.append(s_i); alt_hs.append(has_sl); alt_p.append(pr)
                    if sells_bi:
                        sells_bi.sort(reverse=True)
                        keep_s = 2 if j_full else 1
                        for pr_s, s_i in sells_bi[:keep_s]:
                            if j_full or pr_s >= 0.015:
                                alt_env.append(bi); alt_k.append(tp.SELL_JOKER); alt_s.append(s_i); alt_hs.append(True); alt_p.append(pr_s)

        # ---- Mode B: Policy Top-K Proposal (for rounds, or macro when `wide_macro_raw` is None) ----
        if is_flat:
            for bi in range(B):
                if bi in wide_env_set:
                    continue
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
                    added += 1
        else:
            need_topk_envs = [
                bi for bi in range(B)
                if bi not in wide_env_set and (
                    (int(phases_buf[bi]) == PHASE_ROUND and want_round)
                    or (int(phases_buf[bi]) in (PHASE_BLIND_SELECT, PHASE_SHOP, PHASE_PACK) and want_macro)
                )
            ]
            if need_topk_envs:
                sl_top_p, sl_top_tok = torch.topk(sl_probs, k=min(top_k + 1, sl_probs.shape[1]), dim=-1)
                sl_top_p_np = sl_top_p.cpu().numpy()
                sl_top_tok_np = sl_top_tok.cpu().numpy()
                def_s_np = def_s_t.cpu().numpy()

                rk_envs: list[int] = []
                rk_kinds: list[int] = []
                rk_probs: list[float] = []
                rk_unlocked: list[bool] = []
                x_np_u = x_t.cpu().numpy() if shop_unlock else None
                leg_np_u = leg_ref.cpu().numpy() if shop_unlock else None
                gs_u = int(tp.layout()["global"][0]) if shop_unlock else 0

                for bi in need_topk_envs:
                    ph = int(phases_buf[bi])
                    dk = int(def_k_np[bi])
                    pk_def = float(k_probs_np[bi, dk])

                    if def_hs_np[bi]:
                        for r in range(sl_top_tok_np.shape[1]):
                            tok_i = int(sl_top_tok_np[bi, r])
                            s_i = tok_i - int(span_start_np[dk])
                            if s_i == int(def_s_np[bi]) or s_i < 0:
                                continue
                            pr = pk_def * float(sl_top_p_np[bi, r])
                            if pr >= min_prob:
                                alt_env.append(bi); alt_k.append(dk); alt_s.append(s_i); alt_hs.append(True); alt_p.append(pr)

                    order_k = np.argsort(-k_probs_np[bi])
                    added_kinds: set[int] = {dk}
                    for kk in order_k:
                        kk_i = int(kk)
                        if kk_i == dk:
                            continue
                        pr_k = float(k_probs_np[bi, kk_i])
                        if pr_k < min_prob:
                            break
                        rk_envs.append(bi); rk_kinds.append(kk_i); rk_probs.append(pr_k); rk_unlocked.append(False)
                        added_kinds.add(kk_i)

                    if shop_depth >= 2 and ph == PHASE_SHOP:
                        if tp.SELL_JOKER not in added_kinds and float(k_probs_np[bi, tp.SELL_JOKER]) >= 0.015:
                            rk_envs.append(bi); rk_kinds.append(tp.SELL_JOKER)
                            rk_probs.append(float(k_probs_np[bi, tp.SELL_JOKER])); rk_unlocked.append(True)
                            added_kinds.add(tp.SELL_JOKER)
                        if tp.USE_CONSUMABLE not in added_kinds and float(k_probs_np[bi, tp.USE_CONSUMABLE]) >= 0.02:
                            rk_envs.append(bi); rk_kinds.append(tp.USE_CONSUMABLE)
                            rk_probs.append(float(k_probs_np[bi, tp.USE_CONSUMABLE])); rk_unlocked.append(True)
                            added_kinds.add(tp.USE_CONSUMABLE)
                        if shop_unlock and dk == tp.LEAVE_SHOP and x_np_u is not None and leg_np_u is not None:
                            money_b = float(x_np_u[bi, gs_u + 9]) * 25.0
                            ante_b = float(x_np_u[bi, gs_u + 6]) * 8.0
                            if ante_b >= 7.5 and money_b >= 5.0:
                                for k_un in (tp.REROLL, tp.OPEN_BOOSTER, tp.BUY, tp.BUY_AND_USE):
                                    if k_un not in added_kinds and bool(leg_np_u[bi, k_un]):
                                        rk_envs.append(bi); rk_kinds.append(k_un)
                                        rk_probs.append(max(float(k_probs_np[bi, k_un]), 0.02)); rk_unlocked.append(True)
                                        added_kinds.add(k_un)

                if rk_envs:
                    idx_t = torch.tensor(rk_envs, dtype=torch.long, device=x_t.device)
                    kk_t = torch.tensor(rk_kinds, dtype=torch.long, device=x_t.device)
                    sl2, sok2 = m.slot_logits(h[idx_t], present[idx_t], cls[idx_t], kk_t)
                    sl2, sok2 = pp.refine_slot_logits(x_t[idx_t], kk_t, sl2, sok2)
                    hs2 = has_slot_table[kk_t] & sok2.any(1)
                    sp2 = torch.softmax(sl2.float(), dim=-1)
                    k_sl = min(2, sp2.shape[1])
                    top_p2, top_tok2 = torch.topk(sp2, k=k_sl, dim=-1)
                    hs2_np = hs2.cpu().numpy()
                    top_p2_np = top_p2.cpu().numpy()
                    top_tok2_np = top_tok2.cpu().numpy()
                    for j, bi in enumerate(rk_envs):
                        kk_i = rk_kinds[j]
                        if hs2_np[j]:
                            for r_s in range(k_sl):
                                p_slot = float(top_p2_np[j, r_s])
                                if p_slot <= 1e-5:
                                    continue
                                s_i = int(top_tok2_np[j, r_s]) - int(span_start_np[kk_i])
                                pr = rk_probs[j] * p_slot
                                if s_i >= 0 and ((rk_unlocked[j] and r_s == 0) or pr >= min_prob):
                                    alt_env.append(bi); alt_k.append(kk_i); alt_s.append(s_i); alt_hs.append(True); alt_p.append(pr)
                        else:
                            alt_env.append(bi); alt_k.append(kk_i); alt_s.append(-1); alt_hs.append(False); alt_p.append(rk_probs[j])

        if alt_env:
            idx_t = torch.tensor(alt_env, dtype=torch.long, device=x_t.device)
            ak_t = torch.tensor(alt_k, dtype=torch.long, device=x_t.device)
            as_t = torch.tensor(alt_s, dtype=torch.long, device=x_t.device)
            ahs_t = torch.tensor(alt_hs, dtype=torch.bool, device=x_t.device)
            ak_np, aargs_np, aextra = _decode_candidate_move(
                torch, pp, h[idx_t], present[idx_t], cls[idx_t], x_t[idx_t], ak_t, as_t, ahs_t,
                target_k=target_k,
            )
            for j, bi in enumerate(alt_env):
                ck = int(ak_np[j])
                ca = int(aargs_np[j])
                pr = float(alt_p[j])
                if not (ck == int(def_k_np[bi]) and ca == int(def_args_np[bi])):
                    per_env.setdefault(bi, []).append((pr, ck, ca))
                for ea, rel_ratio in aextra[j]:
                    if not (ck == int(def_k_np[bi]) and ea == int(def_args_np[bi])):
                        per_env.setdefault(bi, []).append((pr * rel_ratio, ck, ea))

        if want_round and round_samples > 0:
            r_active = [bi for bi in range(B) if int(phases_buf[bi]) == PHASE_ROUND]
            if r_active:
                r_idx_t = torch.tensor(r_active, dtype=torch.long, device=x_t.device)
                for _ in range(round_samples):
                    sk, ss, sto, sc, _, _ = pp.act(x_t[r_idx_t], leg_t[r_idx_t], greedy=False, skip_value=True)
                    sk_np = sk.cpu().numpy().astype(np.int64)
                    sa_np = tp.to_moves(sk_np, ss.cpu().numpy(), sto.cpu().numpy(), sc.cpu().numpy())
                    for j, bi in enumerate(r_active):
                        ck, ca = int(sk_np[j]), int(sa_np[j])
                        if not (ck == int(def_k_np[bi]) and ca == int(def_args_np[bi])):
                            per_env.setdefault(bi, []).append((min_prob, ck, ca))

        search_jobs: list[tuple[int, int, list[tuple[int, int, float]]]] = []
        for bi, raw_alts in per_env.items():
            best_by_move: dict[tuple[int, int], float] = {}
            for pr, ck, ca in raw_alts:
                key = (ck, ca)
                if pr > best_by_move.get(key, -1.0):
                    best_by_move[key] = pr
            ranked = sorted(best_by_move.items(), key=lambda kv: kv[1], reverse=True)
            cap_k = max_wide_cands if bi in wide_env_set else top_k
            chosen: list[tuple[int, int, float]] = [
                (int(def_k_np[bi]), int(def_args_np[bi]), float(def_prob_np[bi]))
            ]
            for (ck, ca), pr in ranked[: max(0, cap_k - 1)]:
                chosen.append((ck, ca, pr))
            if len(chosen) >= 2:
                search_jobs.append((bi, int(phases_buf[bi]), chosen))

    return def_k_np, def_args_np, search_jobs


def _batched_greedy_act(
    torch,
    pp: tp.Parts,
    device,
    x_np: np.ndarray,
    leg_np: np.ndarray,
    micro: int = 2048,
    greedy: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    n = x_np.shape[0]
    k_out = np.empty(n, dtype=np.int64)
    a_out = np.empty(n, dtype=np.uint64)
    for start in range(0, n, micro):
        end = min(start + micro, n)
        x_t = torch.from_numpy(x_np[start:end]).to(device, non_blocking=True)
        leg_t = torch.from_numpy(leg_np[start:end]).to(device, non_blocking=True)
        with torch.no_grad(), _autocast(torch, device):
            kind, slot, to, cards, _, _ = pp.act(x_t, leg_t, greedy=greedy, skip_value=True)
        k_np = kind.cpu().numpy().astype(np.int64)
        a_np = tp.to_moves(k_np, slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())
        k_out[start:end] = k_np
        a_out[start:end] = a_np
    return k_out, a_out


def evaluate_pool(
    torch,
    pp: tp.Parts,
    model,
    critic,
    pool,
    device,
    eval_mode: str,
    slot_antes: np.ndarray,
    slot_is_bs: np.ndarray,
    slot_is_skip: np.ndarray,
    full_from_ante: int = 8,
    lookahead_blinds: int = 1,
    lookahead_steps: int = 50,
    max_shop_steps: int = 16,
    max_rollout_steps: int = 320,
    micro: int = 2048,
    blinds_tiebreak: float = 0.002,
    sig_win: float = 1.0,
    value_source: str = "blend",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Unified fair-copy pool evaluator supporting `eos`, `hybrid`, `critic`, and `rollout`."""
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
    else:  # "hybrid" or "eos"
        need_full = (slot_antes >= full_from_ante) if full_from_ante > 0 else np.zeros(n, dtype=bool)

    use_eos = eval_mode == "eos"
    if use_eos:
        is_bs_play = slot_is_bs & (~slot_is_skip) & (~need_full)
        is_eos_shop = ((~slot_is_bs) | slot_is_skip) & (~need_full)
        is_blind_look = np.zeros(n, dtype=bool)
    else:
        is_bs_play = np.zeros(n, dtype=bool)
        is_eos_shop = np.zeros(n, dtype=bool)
        is_blind_look = ~need_full

    # Symmetric BlindSelect horizon: SELECT_BLIND must clear 1 more blind than SKIP_BLIND
    # AND both must land in PHASE_BLIND_SELECT so both are evaluated at the EXACT same `pos`.
    bs_sym = np.zeros(n, dtype=bool) if use_eos else (slot_is_bs & (~need_full))
    target_blinds = np.where(bs_sym & (~slot_is_skip), lookahead_blinds + 1, lookahead_blinds)
    bs_steps_limit = max(lookahead_steps, 70) if bs_sym.any() else lookahead_steps

    shop_moves = np.zeros(n, dtype=np.int32)
    obs_buf = np.empty((n, obs_len), dtype=np.float32)
    leg_buf = np.empty((n, tp.N_KINDS), dtype=np.uint8)

    if need_full.any():
        steps_limit = max_rollout_steps
    elif is_blind_look.any() or is_bs_play.any():
        steps_limit = bs_steps_limit
    else:
        steps_limit = max_shop_steps

    for step in range(steps_limit):
        alive = (done == 0) & (~refused_init)
        want = np.zeros(n, dtype=bool)
        if need_full.any():
            want |= alive & need_full
        if step < bs_steps_limit and bs_sym.any():
            want |= alive & bs_sym & ((blinds < target_blinds) | (phase != PHASE_BLIND_SELECT))
        if step < lookahead_steps:
            if is_blind_look.any():
                want |= alive & is_blind_look & (~bs_sym) & (blinds < lookahead_blinds)
            if is_bs_play.any():
                want |= alive & is_bs_play & ((blinds < 1) | (phase != PHASE_BLIND_SELECT))
        if step < max_shop_steps and is_eos_shop.any():
            want |= alive & is_eos_shop & ((phase == PHASE_SHOP) | (phase == PHASE_PACK))

        active = np.flatnonzero(want)
        m = len(active)
        if m == 0:
            break

        idx_list = active.tolist()
        obs_view = obs_buf[:m]
        leg_view = leg_buf[:m]
        pool.obs_into_active(idx_list, obs_view)
        pool.legal_kinds_into_active(idx_list, leg_view)
        leg_bool = leg_view.astype(bool)
        leg_bool[:, tp.MOVE_CARD] = False

        in_shop_now = leg_bool[:, tp.LEAVE_SHOP] | leg_bool[:, tp.PACK_SKIP]
        cap_lim = (max_shop_steps - 2) if use_eos else tp.SHOP_CAP
        capped = (shop_moves[active] >= cap_lim) & in_shop_now
        if capped.any():
            leave_mask = np.zeros(tp.N_KINDS, dtype=bool)
            leave_mask[[tp.LEAVE_SHOP, tp.PACK_SKIP]] = True
            leg_bool[capped] &= leave_mask
        none_ok = ~leg_bool.any(1)
        if none_ok.any():
            leg_bool[none_ok] = leg_view[none_ok].astype(bool)

        k_np, args_np = _batched_greedy_act(torch, pp, device, obs_view, leg_bool, micro=micro, greedy=True)
        pool.step_active(idx_list, k_np, args_np)
        pool.status_into(done, won, phase, ante, pos, blinds, refused)
        shop_moves[active] = np.where(in_shop_now & (done[active] == 0), shop_moves[active] + 1, 0)

    scores = np.where(won > 0, 1.0, 0.0).astype(np.float64)
    if blinds_tiebreak != 0.0:
        scores += np.where(need_full, blinds_tiebreak * blinds.astype(np.float64), 0.0)

    need_v = np.flatnonzero((done == 0) & (~refused_init) & (~need_full))
    n_eval = len(need_v)
    if n_eval > 0:
        obs_view = obs_buf[:n_eval]
        pool.obs_into_active(need_v.tolist(), obs_view)
        v_leaf = np.empty(n_eval, dtype=np.float32)
        for start in range(0, n_eval, micro):
            end = min(start + micro, n_eval)
            x_t = torch.from_numpy(obs_view[start:end]).to(device, non_blocking=True)
            v_leaf[start:end] = critic_win_prob(
                torch, critic, model, x_t, sig_win=sig_win, value_source=value_source
            )
        tb = 0.0 if use_eos else blinds_tiebreak
        tb_vec = np.where(slot_is_bs[need_v], 0.0, tb)
        scores[need_v] = v_leaf.astype(np.float64) + tb_vec * blinds[need_v].astype(np.float64)

    return scores, won.astype(bool), refused_init, n_eval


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
    finished = 0
    moves = np.zeros(B, dtype=np.int64)
    t0 = time.time()

    while finished < n_runs:
        x_np = env.observe()
        leg_np = guard.mask(env.legal_kinds())
        x_t = torch.from_numpy(x_np).to(device, non_blocking=True)
        leg_t = torch.from_numpy(leg_np).to(device, non_blocking=True)
        with torch.no_grad(), _autocast(torch, device):
            kind, slot, to, cards, _, _ = pp.act(x_t, leg_t, greedy=True, skip_value=True)
        k_np = kind.cpu().numpy().astype(np.int64)
        args_np = tp.to_moves(k_np, slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())
        _, done, _, refused, _ = env.step(k_np, args_np)
        moves += 1
        cut = (moves >= tp.MAX_MOVES) & (slot_seed_idx >= 0)
        ended = (done | cut) & (slot_seed_idx >= 0)

        end_map = dict(env.take_endings()) if done.any() else {}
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
    survival = [round(float(((ante_arr > a) | won_arr).mean()), 4) for a in range(1, 9)]
    return {
        "n": n_runs,
        "wins": int(won_arr.sum()),
        "win_rate": float(won_arr.mean()),
        "mean_ante": float(ante_arr.mean()),
        "survival": survival,
        "won": won_arr,
        "ante": ante_arr,
        "seconds": dt,
    }


def run_shop_beam_batch(
    torch,
    env: VecEnv,
    model,
    pp: tp.Parts,
    extra_pp: tp.Parts | None,
    critic,
    device,
    active_slots: np.ndarray,
    beam_locs: list[int],
    an_act: np.ndarray,
    k_act: np.ndarray,
    a_act: np.ndarray,
    ex_moves: dict[int, tuple[int, int]],
    slot_seed_idx: np.ndarray,
    moves: np.ndarray,
    plan_queue: list[list[tuple[int, int]]],
    *,
    shop_beam: int,
    beam_depth: int,
    max_wide_cands: int,
    halve_k: int,
    m_copies: int,
    eval_mode: str,
    full_from_ante: int,
    lookahead_blinds: int,
    lookahead_steps: int,
    max_rollout_steps: int,
    micro: int,
    blinds_tiebreak: float,
    sig_win: float,
    value_source: str,
    min_prob: float,
    min_margin: float,
    min_t: float,
    seed_salt: int,
) -> tuple[int, int, int, int, int]:
    """Whole-Shop Multi-Step Beam Search (100% fair-play, zero phase bias).

    Expands deterministic shop action prefixes up to `beam_depth` on 1 fair copy per node
    using fast EOS + MC Critic pruning, then verifies the top `halve_k` complete multi-step
    plans on `m_copies` fresh CRN fair copies with full 1-blind + MC Critic evaluation.
    Returns (n_overrides, n_multi_plans, n_rollouts, n_critic_evals, n_pool_batches).
    """
    if not beam_locs:
        return 0, 0, 0, 0, 0

    PURE_DET = (tp.SELL_JOKER, tp.BUY, tp.REDEEM_VOUCHER, tp.SELL_CONSUMABLE)
    n_rollouts = 0
    n_evals = 0
    n_batches = 0
    n_overrides = 0
    n_multi = 0

    # Depth 0: query ALL legal shop moves from Rust macro_candidates
    bi_list = [int(active_slots[loc_i]) for loc_i in beam_locs]
    mc_lists = env._env.macro_candidates(bi_list)

    # frontier[loc_i] = list of sequences `tuple[(k, a), ...]` to evaluate at current depth
    frontier: dict[int, list[tuple[tuple[int, int], ...]]] = {}
    seen_canon: dict[int, set[tuple]] = {}
    all_plans: dict[int, dict[tuple[tuple[int, int], ...], float]] = {}

    for loc_i, raw_cands in zip(beam_locs, mc_lists, strict=True):
        if len(raw_cands) <= 1:
            continue
        def_mv = (int(k_act[loc_i]), int(a_act[loc_i]))
        ordered: list[tuple[int, int]] = [def_mv]
        if loc_i in ex_moves and ex_moves[loc_i] != def_mv:
            ordered.append(ex_moves[loc_i])
        # Prioritize LEAVE_SHOP, REROLL, BUY, REDEEM_VOUCHER, OPEN_BOOSTER, BUY_AND_USE, SELL_JOKER
        prio = {
            tp.LEAVE_SHOP: 0,
            tp.BUY: 1,
            tp.REDEEM_VOUCHER: 2,
            tp.BUY_AND_USE: 3,
            tp.OPEN_BOOSTER: 4,
            tp.REROLL: 5,
            tp.USE_CONSUMABLE: 6,
            tp.SELL_JOKER: 7,
            tp.SELL_CONSUMABLE: 8,
        }
        sorted_raw = sorted(raw_cands, key=lambda t: (prio.get(int(t[0]), 99), int(t[1])))
        for ck, carg, _ in sorted_raw:
            mv = (int(ck), int(carg))
            if mv not in ordered:
                ordered.append(mv)
            if len(ordered) >= max_wide_cands:
                break
        frontier[loc_i] = [(mv,) for mv in ordered]
        seen_canon[loc_i] = {(mv,) for mv in ordered}
        all_plans[loc_i] = {}

    def _replay_pool(items: list[tuple[int, tuple[tuple[int, int], ...], int]]):
        """Fork 1 fair copy per (bi, seq, salt) and apply seq[1:] in lockstep."""
        f_envs = [bi for bi, _, _ in items]
        f_k0 = [seq[0][0] for _, seq, _ in items]
        f_a0 = [seq[0][1] for _, seq, _ in items]
        f_salts = [salt for _, _, salt in items]
        pool = env._env.fork_fair(f_envs, f_k0, f_a0, f_salts)
        max_len = max(len(seq) for _, seq, _ in items)
        for step_idx in range(1, max_len):
            act_slots = [i for i, (_, seq, _) in enumerate(items) if len(seq) > step_idx]
            if not act_slots:
                break
            ks = np.asarray([items[i][1][step_idx][0] for i in act_slots], dtype=np.int64)
            ars = np.asarray([items[i][1][step_idx][1] for i in act_slots], dtype=np.uint64)
            pool.step_active(act_slots, ks, ars)
        return pool

    # Iterative Beam Expansion (d = 0 .. beam_depth - 1)
    # Depth 0 screens stochastic moves (REROLL, OPEN_BOOSTER, USE_CONSUMABLE, BUY_AND_USE) on 3 fair copies.
    STOCH_SHOP = (tp.REROLL, tp.OPEN_BOOSTER, tp.USE_CONSUMABLE, tp.BUY_AND_USE)
    for d in range(max(1, int(beam_depth))):
        eval_items: list[tuple[int, tuple[tuple[int, int], ...], int]] = []
        eval_meta: list[tuple[int, tuple[tuple[int, int], ...], int]] = []
        for loc_i in beam_locs:
            seqs = frontier.get(loc_i)
            if not seqs:
                continue
            bi = int(active_slots[loc_i])
            si = int(slot_seed_idx[bi])
            ante_b = int(an_act[loc_i])
            salt_d = (((seed_salt * 1_000_003 + si) * 10_007 + int(moves[bi]) * 97 + d * 31) ^ 0x3A9F1D) & ((1 << 62) - 1)
            for seq in seqs:
                n_rep = 3 if (d == 0 and seq[0][0] in STOCH_SHOP) else 1
                for r_k in range(n_rep):
                    eval_items.append((bi, seq, salt_d + r_k * 4099))
                    eval_meta.append((loc_i, seq, ante_b))

        if not eval_items:
            break

        pool_d = _replay_pool(eval_items)
        n_rollouts += len(eval_items)
        n_batches += 1
        sc_d, _, ref_d, nev_d = evaluate_pool(
            torch,
            pp,
            model,
            critic,
            pool_d,
            device,
            eval_mode="eos",
            slot_antes=np.asarray([m[2] for m in eval_meta], dtype=np.int32),
            slot_is_bs=np.zeros(len(eval_items), dtype=bool),
            slot_is_skip=np.zeros(len(eval_items), dtype=bool),
            full_from_ante=0,
            lookahead_blinds=lookahead_blinds,
            lookahead_steps=lookahead_steps,
            max_rollout_steps=max_rollout_steps,
            micro=micro,
            blinds_tiebreak=0.0,
            sig_win=sig_win,
            value_source=value_source,
        )
        n_evals += nev_d

        # Average multi-copy scores per (loc_i, seq) and select top `shop_beam` deterministic continuations
        acc_sc: dict[tuple[int, tuple[tuple[int, int], ...]], list[float]] = {}
        for i, (loc_i, seq, _) in enumerate(eval_meta):
            if ref_d[i]:
                continue
            acc_sc.setdefault((loc_i, seq), []).append(float(sc_d[i]))

        cand_expand: dict[int, list[tuple[float, tuple[tuple[int, int], ...]]]] = {loc_i: [] for loc_i in beam_locs}
        for (loc_i, seq), vals in acc_sc.items():
            v = float(sum(vals) / len(vals))
            prev = all_plans[loc_i].get(seq, -1e9)
            if v > prev:
                all_plans[loc_i][seq] = v
            if seq[-1][0] in PURE_DET:
                cand_expand[loc_i].append((v, seq))

        if d + 1 >= beam_depth:
            break

        # Re-fork only top-`shop_beam` deterministic sequences per loc_i to propose next moves
        exp_items: list[tuple[int, tuple[tuple[int, int], ...], int]] = []
        exp_owners: list[tuple[int, tuple[tuple[int, int], ...]]] = []
        for loc_i in beam_locs:
            cands = cand_expand[loc_i]
            if not cands:
                continue
            cands.sort(key=lambda t: t[0], reverse=True)
            bi = int(active_slots[loc_i])
            si = int(slot_seed_idx[bi])
            salt_e = (((seed_salt * 1_000_003 + si) * 10_007 + int(moves[bi]) * 97 + d * 53) ^ 0x71E2B5) & ((1 << 62) - 1)
            for _, seq in cands[:shop_beam]:
                exp_items.append((bi, seq, salt_e))
                exp_owners.append((loc_i, seq))

        frontier = {}
        if not exp_items:
            break

        pool_e = _replay_pool(exp_items)
        ne = pool_e.n
        e_done = np.zeros(ne, dtype=np.uint8)
        e_won = np.zeros(ne, dtype=np.uint8)
        e_phase = np.zeros(ne, dtype=np.uint8)
        e_ante = np.zeros(ne, dtype=np.int32)
        e_pos = np.zeros(ne, dtype=np.int32)
        e_blinds = np.zeros(ne, dtype=np.int32)
        e_ref = np.zeros(ne, dtype=np.uint8)
        pool_e.status_into(e_done, e_won, e_phase, e_ante, e_pos, e_blinds, e_ref)

        alive_e = [i for i in range(ne) if e_done[i] == 0 and e_ref[i] == 0 and int(e_phase[i]) == PHASE_SHOP]
        if not alive_e:
            break

        obs_e = np.empty((len(alive_e), tp.engine().OBS_LEN), dtype=np.float32)
        leg_e = np.empty((len(alive_e), tp.N_KINDS), dtype=np.uint8)
        pool_e.obs_into_active(alive_e, obs_e)
        pool_e.legal_kinds_into_active(alive_e, leg_e)
        leg_eb = leg_e.astype(bool)
        leg_eb[:, tp.MOVE_CARD] = False
        xe_t = torch.from_numpy(obs_e).to(device, non_blocking=True)
        le_t = torch.from_numpy(leg_eb).to(device, non_blocking=True)
        ph_e = np.full(len(alive_e), PHASE_SHOP, dtype=np.uint8)

        k_e, a_e, jobs_e = propose_batch_candidates(
            torch,
            pp,
            xe_t,
            le_t,
            ph_e,
            phases_mode="macro",
            top_k=3,
            min_prob=max(0.05, min_prob * 0.75),
            round_samples=0,
            shop_depth=1,
            shop_unlock=True,
            target_k=1,
            wide_macro_raw=None,
        )
        jobs_e_map = {loc_r: clist_r for loc_r, _, clist_r in jobs_e}

        ex_ke, ex_ae = None, None
        if extra_pp is not None:
            with torch.no_grad(), _autocast(torch, device):
                ek_t, es_t, eto_t, ec_t, _, _ = extra_pp.act(xe_t, le_t, greedy=True, skip_value=True)
            ex_ke = ek_t.cpu().numpy().astype(np.int64)
            ex_ae = tp.to_moves(ex_ke, es_t.cpu().numpy(), eto_t.cpu().numpy(), ec_t.cpu().numpy())

        for r_i, slot_i in enumerate(alive_e):
            loc_i, seq = exp_owners[slot_i]
            next_mvs: list[tuple[int, int]] = [(int(k_e[r_i]), int(a_e[r_i]))]
            if r_i in jobs_e_map:
                for ck, ca, _ in jobs_e_map[r_i]:
                    mv = (int(ck), int(ca))
                    if mv not in next_mvs:
                        next_mvs.append(mv)
            if ex_ke is not None:
                emv = (int(ex_ke[r_i]), int(ex_ae[r_i]))
                if emv not in next_mvs:
                    next_mvs.append(emv)
            if leg_eb[r_i, tp.LEAVE_SHOP] and (int(tp.LEAVE_SHOP), 0) not in next_mvs:
                next_mvs.append((int(tp.LEAVE_SHOP), 0))

            for mv in next_mvs[:4]:
                # Allow repeated BUY/SELL slot indices (slots shift left after buy/sell!),
                # only block MOVE_JOKER cycles or repeated LEAVE_SHOP.
                if mv[0] == tp.MOVE_JOKER and mv in seq:
                    continue
                if mv[0] == tp.LEAVE_SHOP and seq[-1][0] == tp.LEAVE_SHOP:
                    continue
                new_seq = seq + (mv,)
                if new_seq in seen_canon[loc_i]:
                    continue
                seen_canon[loc_i].add(new_seq)
                frontier.setdefault(loc_i, []).append(new_seq)

    # Stage 2: Fresh independent CRN verification (`m_copies`) on top `halve_k` diverse first-move plans per loc_i
    ver_items: list[tuple[int, tuple[tuple[int, int], ...], int]] = []
    ver_antes: list[int] = []
    ver_spans: list[tuple[int, list[tuple[tuple[int, int], ...]], int, int]] = []

    for loc_i in beam_locs:
        if loc_i not in all_plans:
            continue
        def_mv = (int(k_act[loc_i]), int(a_act[loc_i]))
        def_seq = (def_mv,)
        # Keep the highest-scoring continuation per distinct first move `seq[0]` so Stage-2 CRN compares diverse strategies
        best_by_first: dict[tuple[int, int], tuple[float, tuple[tuple[int, int], ...]]] = {}
        for seq, sc in all_plans[loc_i].items():
            if seq == def_seq:
                continue
            f_mv = seq[0]
            if f_mv not in best_by_first or sc > best_by_first[f_mv][0]:
                best_by_first[f_mv] = (sc, seq)
        scored = sorted(best_by_first.values(), key=lambda t: t[0], reverse=True)
        finalists: list[tuple[tuple[int, int], ...]] = [def_seq]
        for _, seq in scored:
            if len(finalists) >= max(2, halve_k):
                break
            finalists.append(seq)
        if len(finalists) < 2:
            continue

        bi = int(active_slots[loc_i])
        si = int(slot_seed_idx[bi])
        ante_b = int(an_act[loc_i])
        base_salt = ((seed_salt * 1_000_003 + si) * 10_007 + int(moves[bi]) * 97) & ((1 << 62) - 1)
        salts = [base_salt + m * 7919 for m in range(m_copies)]
        start = len(ver_items)
        for seq in finalists:
            for s in salts:
                ver_items.append((bi, seq, s))
                ver_antes.append(ante_b)
        ver_spans.append((loc_i, finalists, start, m_copies))

    if not ver_items:
        return 0, 0, n_rollouts, n_evals, n_batches

    pool_v = _replay_pool(ver_items)
    n_rollouts += len(ver_items)
    n_batches += 1
    sc_v, _, ref_v, nev_v = evaluate_pool(
        torch,
        pp,
        model,
        critic,
        pool_v,
        device,
        eval_mode=eval_mode,
        slot_antes=np.asarray(ver_antes, dtype=np.int32),
        slot_is_bs=np.zeros(len(ver_items), dtype=bool),
        slot_is_skip=np.zeros(len(ver_items), dtype=bool),
        full_from_ante=full_from_ante,
        lookahead_blinds=lookahead_blinds,
        lookahead_steps=lookahead_steps,
        max_rollout_steps=max_rollout_steps,
        micro=micro,
        blinds_tiebreak=blinds_tiebreak,
        sig_win=sig_win,
        value_source=value_source,
    )
    n_evals += nev_v

    for loc_i, finalists, start, m_job in ver_spans:
        def_scores = sc_v[start : start + m_job]
        if ref_v[start : start + m_job].any():
            continue
        def_mean = float(def_scores.mean())
        best_j = 0
        best_mean = def_mean
        for j in range(1, len(finalists)):
            s0 = start + j * m_job
            if ref_v[s0 : s0 + m_job].any():
                continue
            c_scores = sc_v[s0 : s0 + m_job]
            c_mean = float(c_scores.mean())
            if c_mean - def_mean < min_margin or c_mean <= best_mean:
                continue
            diff = c_scores - def_scores
            sd = float(diff.std(ddof=1)) if m_job > 1 else 0.0
            t_stat = (float(diff.mean()) / (sd / math.sqrt(m_job))) if sd > 1e-6 else 1e9
            if t_stat >= min_t:
                best_mean = c_mean
                best_j = j

        if best_j != 0:
            win_seq = finalists[best_j]
            k_act[loc_i] = win_seq[0][0]
            a_act[loc_i] = np.uint64(win_seq[0][1])
            n_overrides += 1
            # Queue pure-deterministic suffix (up to LEAVE_SHOP, never past stochastic moves)
            if len(win_seq) >= 2 and win_seq[0][0] in PURE_DET:
                bi = int(active_slots[loc_i])
                q: list[tuple[int, int]] = []
                for mk, ma in win_seq[1:]:
                    if mk in PURE_DET:
                        q.append((mk, ma))
                    elif mk == tp.LEAVE_SHOP:
                        q.append((mk, ma))
                        break
                    else:
                        break
                if q:
                    plan_queue[bi] = q
                    n_multi += 1

    return n_overrides, n_multi, n_rollouts, n_evals, n_batches


def run_search(
    torch,
    model,
    pp: tp.Parts,
    critic,
    seeds: list[str],
    stake: int,
    threads: int,
    device,
    envs_n: int = 256,
    eval_mode: str = "eos",
    phases: str = "macro",
    wide_macro: bool = True,
    max_wide_cands: int = 10,
    screen_m: int = 2,
    halve_k: int = 4,
    top_k: int = 4,
    target_k: int = 4,
    m_copies: int = 16,
    m_det: int = 6,
    min_prob: float = 0.04,
    min_margin: float = 0.015,
    prior_coef: float = 0.006,
    min_t: float = 1.5,
    full_from_ante: int = 8,
    lookahead_blinds: int = 1,
    lookahead_steps: int = 35,
    max_rollout_steps: int = 320,
    round_samples: int = 0,
    shop_depth: int = 2,
    ply2_k: int = 2,
    shop_beam: int = 0,
    beam_depth: int = 4,
    shop_unlock: bool = True,
    round_solver_hands: int = 4,
    solver_mode: str = "fast",
    full_solver_from_ante: int = 7,
    blinds_tiebreak: float = 0.002,
    sig_win: float = 1.0,
    value_source: str = "blend",
    micro: int = 2048,
    seed_salt: int = 42,
    watch_dir: str = "",
    record_dir: str = "",
    extra_pp: tp.Parts | None = None,
    telemetry_log: str = "",
    telemetry_tag: str = "",
) -> dict:
    """Lockstep parallel Fair-Play Neural Search + Sequential Halving + Rust Round Solver."""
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
    blinds_cleared = np.zeros(B, dtype=np.int32)
    phases_buf = np.zeros(B, dtype=np.uint8)
    antes_buf = np.zeros(B, dtype=np.int32)

    watch = None
    w_stats = tp.new_stats()
    last_sample_t = 0.0
    if watch_dir:
        watch = tp.Watch(Path(watch_dir), f"az-{eval_mode}-search", target=n_runs, threads=threads, stakes=(stake,))

    rec_path = Path(record_dir).expanduser() if record_dir else None
    if rec_path is not None:
        rec_path.mkdir(parents=True, exist_ok=True)
    telem_fh = None
    if telemetry_log:
        tp_path = Path(telemetry_log).expanduser()
        tp_path.parent.mkdir(parents=True, exist_ok=True)
        telem_fh = tp_path.open("a", encoding="utf-8")
    ep_rec: list[list[tuple[np.ndarray, np.ndarray, int, int, int, int]]] = [[] for _ in range(B)]
    sh_obs, sh_leg, sh_kind, sh_arg, sh_ante, sh_round, sh_won, sh_stage = [], [], [], [], [], [], [], []
    shard_idx = len(sorted(rec_path.glob("shard_*.npz"))) if rec_path is not None else 0

    def flush_record_shard(force: bool = False) -> None:
        nonlocal shard_idx
        if rec_path is None or not sh_obs or (not force and len(sh_obs) < 100_000):
            return
        sp = rec_path / f"shard_{shard_idx:04d}.npz"
        np.savez_compressed(
            sp,
            obs=np.stack(sh_obs, axis=0),
            legal=np.stack(sh_leg, axis=0),
            kind=np.asarray(sh_kind, dtype=np.uint8),
            arg=np.asarray(sh_arg, dtype=np.uint64),
            ante=np.asarray(sh_ante, dtype=np.uint8),
            is_round=np.asarray(sh_round, dtype=np.uint8),
            won=np.asarray(sh_won, dtype=np.uint8),
            stage=np.asarray(sh_stage, dtype=np.uint8),
        )
        print(f"  [record] saved {len(sh_obs):,} states -> {sp}", flush=True)
        shard_idx += 1
        sh_obs.clear(); sh_leg.clear(); sh_kind.clear(); sh_arg.clear()
        sh_ante.clear(); sh_round.clear(); sh_won.clear(); sh_stage.clear()

    total_decisions = 0
    searched_decisions = 0
    halved_jobs = 0
    macro_overrides = 0
    round_overrides = 0
    ply2_expanded = 0
    ply2_improved = 0
    beam_multi_plans = 0
    plan_queue: list[list[tuple[int, int]]] = [[] for _ in range(B)]
    ep_skip_antes: list[list[int]] = [[] for _ in range(B)]
    rsolve_counts: dict[str, int] = {"sure": 0, "kept": 0, "changed": 0, "outside": 0}
    rsolve_gain = 0.0
    total_rollouts = 0
    total_critic_evals = 0
    pool_batches = 0
    t_search = 0.0
    t_rsolve = 0.0
    t0 = time.time()
    last_log = t0

    det_shop_kinds = (
        tp.SELL_JOKER,
        tp.BUY,
        tp.BUY_AND_USE,
        tp.REDEEM_VOUCHER,
        tp.USE_CONSUMABLE,
        tp.SELL_CONSUMABLE,
    )
    want_macro = phases in ("macro", "both")

    def m_for_job(ph: int, clist: list[tuple[int, int, float]], ante_b: int) -> int:
        if eval_mode != "eos":
            return m_copies
        if full_from_ante > 0 and ante_b >= full_from_ante:
            return m_copies
        if ph == PHASE_BLIND_SELECT:
            return m_copies
        if any(ck in (tp.REROLL, tp.OPEN_BOOSTER) for ck, _, _ in clist):
            return m_copies
        return m_det

    while finished < n_runs:
        active_slots = np.flatnonzero(slot_seed_idx >= 0)
        m_act = len(active_slots)
        if m_act == 0:
            break
        active_list = active_slots.tolist()

        env._env.phases_into(phases_buf)
        env._env.antes_into(antes_buf)

        if m_act == B:
            x_act = env.observe()
            leg_act = guard.mask(env.legal_kinds())
        else:
            x_act = env.observe_subset(active_list)
            leg_act = _guard_mask_subset(guard, active_list, env.legal_kinds_subset(active_list))

        ph_act = phases_buf[active_slots]
        an_act = antes_buf[active_slots]
        x_t = torch.from_numpy(x_act).to(device, non_blocking=True)
        leg_t = torch.from_numpy(leg_act).to(device, non_blocking=True)

        wide_raw = None
        if wide_macro and want_macro:
            macro_locs = [
                loc_i for loc_i in range(m_act)
                if int(ph_act[loc_i]) in (PHASE_BLIND_SELECT, PHASE_SHOP, PHASE_PACK)
            ]
            if macro_locs:
                mc_lists = env._env.macro_candidates([int(active_slots[i]) for i in macro_locs])
                wide_raw = list(zip(macro_locs, mc_lists, strict=True))

        k_act, a_act, search_jobs = propose_batch_candidates(
            torch,
            pp,
            x_t,
            leg_t,
            ph_act,
            phases_mode=phases,
            top_k=top_k,
            min_prob=min_prob,
            round_samples=round_samples,
            shop_depth=shop_depth,
            shop_unlock=shop_unlock,
            target_k=target_k,
            wide_macro_raw=wide_raw,
            max_wide_cands=max_wide_cands,
        )
        total_decisions += m_act

        # Multi-Actor Disagreement Showdown: whenever `extra_pp` prefers a different legal macro move,
        # inject it into the search pool (even if primary actor was >92% confident and skipped search).
        ex_moves_map: dict[int, tuple[int, int]] = {}
        if extra_pp is not None and want_macro:
            ex_locs = [
                i for i in range(m_act)
                if int(ph_act[i]) in (PHASE_SHOP, PHASE_PACK, PHASE_BLIND_SELECT)
            ]
            if ex_locs:
                ex_idx = np.asarray(ex_locs, dtype=np.int64)
                with torch.no_grad(), _autocast(torch, device):
                    ek_t, es_t, eto_t, ec_t, _, _ = extra_pp.act(
                        x_t[ex_idx], leg_t[ex_idx], greedy=True, skip_value=True
                    )
                ek_np = ek_t.cpu().numpy().astype(np.int64)
                ea_np = tp.to_moves(ek_np, es_t.cpu().numpy(), eto_t.cpu().numpy(), ec_t.cpu().numpy())
                job_by_loc = {loc_i: ji for ji, (loc_i, _, _) in enumerate(search_jobs)}
                for m_i, loc_i in enumerate(ex_locs):
                    ek_i, ea_i = int(ek_np[m_i]), int(ea_np[m_i])
                    ex_moves_map[loc_i] = (ek_i, ea_i)
                    pk_i, pa_i = int(k_act[loc_i]), int(a_act[loc_i])
                    if ek_i == pk_i and ea_i == pa_i:
                        continue
                    if loc_i in job_by_loc:
                        ji = job_by_loc[loc_i]
                        _, _, clist_j = search_jobs[ji]
                        if not any(int(ck) == ek_i and int(ca) == ea_i for ck, ca, _ in clist_j):
                            clist_j.append((ek_i, ea_i, 0.25))
                    else:
                        search_jobs.append(
                            (loc_i, int(ph_act[loc_i]), [(pk_i, pa_i, 0.75), (ek_i, ea_i, 0.25)])
                        )
                        job_by_loc[loc_i] = len(search_jobs) - 1

        # Always verify greedy SKIP_BLIND against SELECT_BLIND under our symmetric 2-blind horizon:
        # treat SELECT_BLIND as the safe default so SKIP_BLIND must prove +min_margin (t >= min_t) to skip.
        if want_macro:
            job_by_loc_bs = {loc_i: ji for ji, (loc_i, _, _) in enumerate(search_jobs)}
            for loc_i in range(m_act):
                if int(ph_act[loc_i]) != PHASE_BLIND_SELECT:
                    continue
                if int(k_act[loc_i]) == tp.SKIP_BLIND and bool(leg_act[loc_i, tp.SELECT_BLIND]):
                    sel_mv = (int(tp.SELECT_BLIND), 0, 0.5)
                    skp_mv = (int(tp.SKIP_BLIND), 0, 0.5)
                    k_act[loc_i] = int(tp.SELECT_BLIND)
                    a_act[loc_i] = np.uint64(0)
                    if loc_i in job_by_loc_bs:
                        ji = job_by_loc_bs[loc_i]
                        _, _, clist_j = search_jobs[ji]
                        rest = [c for c in clist_j if int(c[0]) not in (tp.SELECT_BLIND, tp.SKIP_BLIND)]
                        search_jobs[ji] = (loc_i, PHASE_BLIND_SELECT, [sel_mv, skp_mv] + rest)
                    else:
                        search_jobs.append((loc_i, PHASE_BLIND_SELECT, [sel_mv, skp_mv]))
                        job_by_loc_bs[loc_i] = len(search_jobs) - 1

        # Whole-Shop Multi-Step Beam Search (Stage A2): handle PHASE_SHOP via beam + deterministic plan_queue
        if shop_beam >= 2 and want_macro:
            beam_locs: list[int] = []
            handled_shop_locs: set[int] = set()
            for loc_i in range(m_act):
                bi = int(active_slots[loc_i])
                if int(ph_act[loc_i]) != PHASE_SHOP:
                    if plan_queue[bi]:
                        plan_queue[bi].clear()
                    continue
                if plan_queue[bi]:
                    qk, qa = plan_queue[bi].pop(0)
                    if leg_act[loc_i, qk]:
                        k_act[loc_i] = qk
                        a_act[loc_i] = np.uint64(qa)
                        handled_shop_locs.add(loc_i)
                        continue
                    plan_queue[bi].clear()
                beam_locs.append(loc_i)
                handled_shop_locs.add(loc_i)
            if handled_shop_locs:
                search_jobs = [j for j in search_jobs if j[0] not in handled_shop_locs]
            if beam_locs:
                ts_b = time.time()
                b_ovr, b_mul, b_rol, b_ev, b_bat = run_shop_beam_batch(
                    torch,
                    env,
                    model,
                    pp,
                    extra_pp,
                    critic,
                    device,
                    active_slots,
                    beam_locs,
                    an_act,
                    k_act,
                    a_act,
                    ex_moves_map,
                    slot_seed_idx,
                    moves,
                    plan_queue,
                    shop_beam=shop_beam,
                    beam_depth=beam_depth,
                    max_wide_cands=max_wide_cands,
                    halve_k=halve_k,
                    m_copies=m_copies,
                    eval_mode=eval_mode,
                    full_from_ante=full_from_ante,
                    lookahead_blinds=lookahead_blinds,
                    lookahead_steps=lookahead_steps,
                    max_rollout_steps=max_rollout_steps,
                    micro=micro,
                    blinds_tiebreak=blinds_tiebreak,
                    sig_win=sig_win,
                    value_source=value_source,
                    min_prob=min_prob,
                    min_margin=min_margin,
                    min_t=min_t,
                    seed_salt=seed_salt,
                )
                t_search += time.time() - ts_b
                searched_decisions += len(beam_locs)
                macro_overrides += b_ovr
                beam_multi_plans += b_mul
                total_rollouts += b_rol
                total_critic_evals += b_ev
                pool_batches += b_bat

        # ---- 1. Batched Fair-Play Neural Search (Stage-1 Sequential Halving -> Stage-2 CRN) ----
        if search_jobs:
            ts0 = time.time()

            # Stage 1: Fast Sequential Halving screen (`screen_m` copies) on wide jobs (`len(clist) > halve_k`)
            if screen_m > 0 and halve_k >= 2:
                wide_job_indices = [
                    ji for ji, (_, ph_i, clist) in enumerate(search_jobs)
                    if len(clist) > halve_k and ph_i in (PHASE_SHOP, PHASE_PACK, PHASE_BLIND_SELECT)
                ]
                if wide_job_indices:
                    s1_envs, s1_kinds, s1_args, s1_salts, s1_antes = [], [], [], [], []
                    s1_bs, s1_sk = [], []
                    s1_spans: list[tuple[int, int, int]] = []
                    for ji in wide_job_indices:
                        loc_i, ph_i, clist = search_jobs[ji]
                        bi = int(active_slots[loc_i])
                        si = int(slot_seed_idx[bi])
                        ante_b = int(an_act[loc_i])
                        scr_salt = (((seed_salt * 1_000_003 + si) * 10_007 + int(moves[bi]) * 97) ^ 0x5C2EE4) & ((1 << 62) - 1)
                        salts_1 = [scr_salt + m * 6151 for m in range(screen_m)]
                        st_1 = len(s1_envs)
                        is_bs = ph_i == PHASE_BLIND_SELECT
                        for ck, carg, _ in clist:
                            is_sk = is_bs and (ck == tp.SKIP_BLIND)
                            for s in salts_1:
                                s1_envs.append(bi)
                                s1_kinds.append(ck)
                                s1_args.append(carg)
                                s1_salts.append(s)
                                s1_antes.append(ante_b)
                                s1_bs.append(is_bs)
                                s1_sk.append(is_sk)
                        s1_spans.append((ji, st_1, len(clist)))

                    halved_jobs += len(wide_job_indices)
                    total_rollouts += len(s1_envs)
                    pool_batches += 1
                    pool1 = env._env.fork_fair(s1_envs, s1_kinds, s1_args, s1_salts)
                    # In Stage-1 screening, always use fast EOS (full_from_ante=0) to prune cheaply
                    sc1, _, ref1, n_ev1 = evaluate_pool(
                        torch,
                        pp,
                        model,
                        critic,
                        pool1,
                        device,
                        eval_mode="eos" if eval_mode == "eos" else "critic",
                        slot_antes=np.asarray(s1_antes, dtype=np.int32),
                        slot_is_bs=np.asarray(s1_bs, dtype=bool),
                        slot_is_skip=np.asarray(s1_sk, dtype=bool),
                        full_from_ante=0,
                        lookahead_blinds=lookahead_blinds,
                        lookahead_steps=lookahead_steps,
                        max_rollout_steps=max_rollout_steps,
                        micro=micro,
                        blinds_tiebreak=blinds_tiebreak,
                        sig_win=sig_win,
                        value_source=value_source,
                    )
                    total_critic_evals += n_ev1

                    for ji, st_1, n_c in s1_spans:
                        loc_i, ph_i, clist = search_jobs[ji]
                        scored_alts: list[tuple[float, tuple[int, int, float]]] = []
                        for j in range(1, n_c):
                            s0 = st_1 + j * screen_m
                            if ref1[s0 : s0 + screen_m].any():
                                continue
                            q_j = float(sc1[s0 : s0 + screen_m].mean())
                            p_j = max(float(clist[j][2]), 1e-3)
                            u_j = q_j + prior_coef * math.log(p_j)
                            scored_alts.append((u_j, clist[j]))
                        scored_alts.sort(key=lambda t: t[0], reverse=True)
                        pruned = [clist[0]] + [c for _, c in scored_alts[: max(1, halve_k - 1)]]
                        search_jobs[ji] = (loc_i, ph_i, pruned)

            # Stage 2: Fresh independent CRN salts + 2-ply shop combos on finalists
            f_envs: list[int] = []
            f_kinds: list[int] = []
            f_args: list[int] = []
            f_salts: list[int] = []
            f_antes: list[int] = []
            f_is_bs: list[bool] = []
            f_is_skip: list[bool] = []
            job_spans: list[tuple[int, int, list[tuple[int, int, float]], int, int]] = []

            for loc_i, ph_i, clist in search_jobs:
                if len(clist) < 2:
                    continue
                bi = int(active_slots[loc_i])
                si = int(slot_seed_idx[bi])
                ante_b = int(an_act[loc_i])
                m_job = m_for_job(ph_i, clist, ante_b)
                base_salt = ((seed_salt * 1_000_003 + si) * 10_007 + int(moves[bi]) * 97) & ((1 << 62) - 1)
                salts = [base_salt + m * 7919 for m in range(m_job)]
                start = len(f_envs)
                is_bs = ph_i == PHASE_BLIND_SELECT
                for ck, carg, _ in clist:
                    is_sk = is_bs and (ck == tp.SKIP_BLIND)
                    for s in salts:
                        f_envs.append(bi)
                        f_kinds.append(ck)
                        f_args.append(carg)
                        f_salts.append(s)
                        f_antes.append(ante_b)
                        f_is_bs.append(is_bs)
                        f_is_skip.append(is_sk)
                job_spans.append((loc_i, ph_i, clist, start, m_job))

            if f_envs:
                searched_decisions += len(job_spans)
                total_rollouts += len(f_envs)
                pool_batches += 1

                pool = env._env.fork_fair(f_envs, f_kinds, f_args, f_salts)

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

                    rep_slots: list[int] = []
                    rep_meta: list[tuple[int, int, int, int, int, int]] = []
                    for loc_i, ph_i, clist, start, m_job in job_spans:
                        if ph_i != PHASE_SHOP:
                            continue
                        bi = int(active_slots[loc_i])
                        ante_b = int(f_antes[start])
                        for j, (ck, carg, _) in enumerate(clist):
                            if ck not in det_shop_kinds:
                                continue
                            s0 = start + j * m_job
                            if p_done[s0] == 0 and p_ref[s0] == 0 and int(p_phase[s0]) == PHASE_SHOP:
                                rep_slots.append(s0)
                                rep_meta.append((bi, int(ck), int(carg), s0, ante_b, m_job))

                    if rep_slots:
                        m_rep = len(rep_slots)
                        obs_rep = np.empty((m_rep, tp.engine().OBS_LEN), dtype=np.float32)
                        leg_rep = np.empty((m_rep, tp.N_KINDS), dtype=np.uint8)
                        pool.obs_into_active(rep_slots, obs_rep)
                        pool.legal_kinds_into_active(rep_slots, leg_rep)
                        leg_rep_b = leg_rep.astype(bool)
                        leg_rep_b[:, tp.MOVE_CARD] = False
                        ph_rep = np.full(m_rep, PHASE_SHOP, dtype=np.uint8)
                        _, _, jobs2 = propose_batch_candidates(
                            torch,
                            pp,
                            torch.from_numpy(obs_rep).to(device, non_blocking=True),
                            torch.from_numpy(leg_rep_b).to(device, non_blocking=True),
                            ph_rep,
                            phases_mode="macro",
                            top_k=max(2, int(ply2_k)),
                            min_prob=min_prob,
                            round_samples=0,
                            shop_depth=2 if shop_depth >= 3 else 1,
                            shop_unlock=False,
                            target_k=1,
                            wide_macro_raw=None,
                        )
                        for loc_r, _, clist2 in jobs2:
                            if len(clist2) >= 2:
                                bi, k1, a1, s0, ante_b, m_job = rep_meta[loc_r]
                                salts_s0 = f_salts[s0 : s0 + m_job]
                                for k2, a2, _ in clist2[1:]:
                                    ply2_plan.append((bi, k1, a1, s0, salts_s0, int(k2), int(a2), ante_b))

                scores, _, refused_init, n_ev = evaluate_pool(
                    torch,
                    pp,
                    model,
                    critic,
                    pool,
                    device,
                    eval_mode=eval_mode,
                    slot_antes=np.asarray(f_antes, dtype=np.int32),
                    slot_is_bs=np.asarray(f_is_bs, dtype=bool),
                    slot_is_skip=np.asarray(f_is_skip, dtype=bool),
                    full_from_ante=full_from_ante,
                    lookahead_blinds=lookahead_blinds,
                    lookahead_steps=lookahead_steps,
                    max_rollout_steps=max_rollout_steps,
                    micro=micro,
                    blinds_tiebreak=blinds_tiebreak,
                    sig_win=sig_win,
                    value_source=value_source,
                )
                total_critic_evals += n_ev

                if ply2_plan:
                    f2_envs, f2_kinds, f2_args, f2_salts, f2_antes = [], [], [], [], []
                    k2_step, a2_step = [], []
                    ply2_offsets: list[int] = []
                    for bi, k1, a1, s0, salts_s0, k2, a2, ante_b in ply2_plan:
                        ply2_offsets.append(len(f2_envs))
                        for s in salts_s0:
                            f2_envs.append(bi)
                            f2_kinds.append(k1)
                            f2_args.append(a1)
                            f2_salts.append(s)
                            f2_antes.append(ante_b)
                            k2_step.append(k2)
                            a2_step.append(a2)

                    ply2_expanded += len(ply2_plan)
                    total_rollouts += len(f2_envs)
                    pool_batches += 1
                    pool2 = env._env.fork_fair(f2_envs, f2_kinds, f2_args, f2_salts)
                    pool2.step_active(
                        list(range(pool2.n)),
                        np.asarray(k2_step, dtype=np.int64),
                        np.asarray(a2_step, dtype=np.uint64),
                    )
                    scores2, _, ref2, n_ev2 = evaluate_pool(
                        torch,
                        pp,
                        model,
                        critic,
                        pool2,
                        device,
                        eval_mode=eval_mode,
                        slot_antes=np.asarray(f2_antes, dtype=np.int32),
                        slot_is_bs=np.zeros(pool2.n, dtype=bool),
                        slot_is_skip=np.zeros(pool2.n, dtype=bool),
                        full_from_ante=full_from_ante,
                        lookahead_blinds=lookahead_blinds,
                        lookahead_steps=lookahead_steps,
                        max_rollout_steps=max_rollout_steps,
                        micro=micro,
                        blinds_tiebreak=blinds_tiebreak,
                        sig_win=sig_win,
                        value_source=value_source,
                    )
                    total_critic_evals += n_ev2
                    for p_i, (_, _, _, s0, salts_s0, _, _, _) in enumerate(ply2_plan):
                        m_p = len(salts_s0)
                        off = ply2_offsets[p_i]
                        sc2 = scores2[off : off + m_p]
                        if not ref2[off : off + m_p].any() and float(sc2.mean()) > float(scores[s0 : s0 + m_p].mean()):
                            scores[s0 : s0 + m_p] = sc2
                            ply2_improved += 1

                # Prior-regularized CRN selection
                for loc_i, ph_i, clist, start, m_job in job_spans:
                    def_scores = scores[start : start + m_job]
                    if refused_init[start : start + m_job].any():
                        continue
                    def_mean = float(def_scores.mean())
                    def_p = max(float(clist[0][2]), 1e-3)
                    def_u = def_mean + prior_coef * math.log(def_p)

                    best_j = 0
                    best_u = def_u
                    for j in range(1, len(clist)):
                        s0 = start + j * m_job
                        if refused_init[s0 : s0 + m_job].any():
                            continue
                        c_scores = scores[s0 : s0 + m_job]
                        c_mean = float(c_scores.mean())
                        if c_mean - def_mean < min_margin:
                            continue
                        c_p = max(float(clist[j][2]), 1e-3)
                        c_u = c_mean + prior_coef * math.log(c_p)
                        if c_u - def_u < min_margin or c_u <= best_u:
                            continue
                        diff = c_scores - def_scores
                        sd = float(diff.std(ddof=1)) if m_job > 1 else 0.0
                        t_stat = (float(diff.mean()) / (sd / math.sqrt(m_job))) if sd > 1e-6 else 1e9
                        if t_stat >= min_t:
                            best_u = c_u
                            best_j = j

                    if best_j != 0:
                        k_act[loc_i] = clist[best_j][0]
                        a_act[loc_i] = np.uint64(clist[best_j][1])
                        if ph_i == PHASE_ROUND:
                            round_overrides += 1
                        else:
                            macro_overrides += 1

            t_search += time.time() - ts0

        # ---- 2. Batched Pure-Rust Fair-Play Round Solver across ALL round envs ----
        if round_solver_hands > 0:
            fast_locs: list[int] = []
            full_locs: list[int] = []
            for loc_i in range(m_act):
                if int(k_act[loc_i]) in (schema.PLAY, schema.DISCARD):
                    use_full = (solver_mode == "full") or (
                        solver_mode == "hybrid" and int(an_act[loc_i]) >= full_solver_from_ante
                    )
                    if use_full:
                        full_locs.append(loc_i)
                    else:
                        fast_locs.append(loc_i)

            if fast_locs or full_locs:
                tr0 = time.time()
                v_names = ("outside", "sure", "kept", "changed")
                for locs, fn in ((fast_locs, env._env.solve_rounds_fast), (full_locs, env._env.solve_rounds)):
                    if not locs:
                        continue
                    solved = fn(
                        [int(active_slots[i]) for i in locs],
                        [int(k_act[i]) for i in locs],
                        [int(a_act[i]) for i in locs],
                        int(round_solver_hands),
                    )
                    for loc_i, (verdict, sk, sa, before, after) in zip(locs, solved, strict=True):
                        rsolve_counts[v_names[verdict]] += 1
                        if verdict == 3:
                            k_act[loc_i] = sk
                            a_act[loc_i] = np.uint64(sa)
                            rsolve_gain += after - before
                t_rsolve += time.time() - tr0

        # Optional trajectory buffering BEFORE stepping
        if rec_path is not None:
            for loc_i, bi in enumerate(active_list):
                is_r = int(ph_act[loc_i] == PHASE_ROUND)
                ep_rec[bi].append(
                    (
                        x_act[loc_i].astype(np.float16),
                        leg_act[loc_i].astype(np.uint8),
                        int(k_act[loc_i]),
                        int(a_act[loc_i]),
                        int(an_act[loc_i]),
                        is_r,
                    )
                )

        # ---- 3. Step all active envs together ----
        done, won, refused, ante, cleared = env.step_subset(active_list, k_act, a_act)
        end_map = dict(env.take_endings()) if done.any() else {}
        ended = done.copy()

        for j, bi in enumerate(active_list):
            if refused[j] and plan_queue[bi]:
                plan_queue[bi].clear()
            if (not refused[j]) and int(k_act[j]) == tp.SKIP_BLIND:
                ep_skip_antes[bi].append(int(an_act[j]))
            moves[bi] += 1
            blinds_cleared[bi] += int(cleared[j])
            cut = moves[bi] >= tp.MAX_MOVES
            if done[j] or cut:
                ended[j] = True
                si = int(slot_seed_idx[bi])
                if si >= 0:
                    info = (end_map.get(bi) if done[j] else env.cut_run(bi)) or {}
                    w = bool(info.get("won", False))
                    an = int(info.get("ante", int(ante[j])))
                    st = 24 if w else tp.ended_stage(int(blinds_cleared[bi]), an)
                    won_arr[si] = w
                    ante_arr[si] = an
                    done_arr[si] = True
                    finished += 1
                    if telem_fh is not None:
                        try:
                            rec_t = {
                                "ts": int(time.time()),
                                "tag": telemetry_tag,
                                "stake": int(stake),
                                "seed": seeds[si],
                                "won": w,
                                "ante": an,
                                "stage": int(st),
                                "blinds": int(blinds_cleared[bi]),
                                "skip_antes": list(ep_skip_antes[bi]),
                                "info": info,
                            }
                            telem_fh.write(json.dumps(rec_t, default=str) + "\n")
                        except Exception:
                            pass
                    w_stats["runs"] += 1
                    w_stats["wins"] += int(w)
                    w_stats["moves"] += int(moves[bi])
                    w_stats["ante_hist"][8 if w else min(max(an, 1), 8) - 1] += 1
                    if watch is not None:
                        now_s = time.time()
                        if (w and now_s - last_sample_t >= 3.0) or (now_s - last_sample_t >= 25.0):
                            try:
                                mv = env.ended_moves(bi) if done[j] else env.run_moves(bi)
                                watch.sample(seeds[si], mv, w, an, st)
                                last_sample_t = now_s
                            except Exception:
                                pass
                    if rec_path is not None and ep_rec[bi]:
                        for ob_f16, lg_u8, ki_r, ar_r, an_r, ir_r in ep_rec[bi]:
                            sh_obs.append(ob_f16)
                            sh_leg.append(lg_u8)
                            sh_kind.append(ki_r)
                            sh_arg.append(ar_r)
                            sh_ante.append(min(max(an_r, 1), 9))
                            sh_round.append(ir_r)
                            sh_won.append(int(w))
                            sh_stage.append(st)
                        ep_rec[bi].clear()
                        flush_record_shard(force=False)
                moves[bi] = 0
                blinds_cleared[bi] = 0
                plan_queue[bi].clear()
                ep_skip_antes[bi].clear()
                if next_i < n_runs:
                    env.set_seed(bi, seeds[next_i])
                    slot_seed_idx[bi] = next_i
                    next_i += 1
                else:
                    slot_seed_idx[bi] = -1
        _guard_after_subset(guard, active_list, k_act, refused, ended, leg_act)

        now = time.time()
        if now - last_log >= 20.0 or finished >= n_runs:
            last_log = now
            wr = 100.0 * won_arr[done_arr].mean() if finished > 0 else 0.0
            ma = float(ante_arr[done_arr].mean()) if finished > 0 else 0.0
            el = now - t0
            rate = finished / max(el, 1e-6)
            print(
                f"  [{finished:4d}/{n_runs}] WR={wr:5.2f}% ante={ma:.2f} | "
                f"ovr={macro_overrides + round_overrides} (macro={macro_overrides}, halved={halved_jobs}, ply2={ply2_improved}) "
                f"rsolve={rsolve_counts['changed']} | rollouts={total_rollouts:,} | "
                f"t_search={t_search:.0f}s t_rsolve={t_rsolve:.0f}s | {rate:.2f} runs/s ({el:.0f}s)",
                flush=True,
            )
            if watch is not None:
                w_stats["elapsed"] = el
                w_stats["rate"] = rate
                watch.report(w_stats, done=(finished >= n_runs))

    flush_record_shard(force=True)
    if telem_fh is not None:
        telem_fh.flush()
        telem_fh.close()
    dt = time.time() - t0
    survival = [round(float(((ante_arr > a) | won_arr).mean()), 4) for a in range(1, 9)]
    return {
        "n": n_runs,
        "wins": int(won_arr.sum()),
        "win_rate": float(won_arr.mean()),
        "mean_ante": float(ante_arr.mean()),
        "survival": survival,
        "won": won_arr,
        "ante": ante_arr,
        "seconds": dt,
        "sec_per_run": dt / max(1, n_runs),
        "search_seconds": t_search,
        "rsolve_seconds": t_rsolve,
        "total_decisions": total_decisions,
        "searched_decisions": searched_decisions,
        "halved_jobs": halved_jobs,
        "overridden_decisions": macro_overrides + round_overrides,
        "macro_overrides": macro_overrides,
        "round_overrides": round_overrides,
        "ply2_expanded": ply2_expanded,
        "ply2_improved": ply2_improved,
        "total_rollouts": total_rollouts,
        "total_critic_evals": total_critic_evals,
        "pool_batches": pool_batches,
        "round_solver": {
            "max_hands": round_solver_hands,
            "mode": solver_mode,
            "counts": rsolve_counts,
            "blinds_gained": round(rsolve_gain, 2),
        },
        "won_by_seed": "".join("Y" if w else "N" for w in won_arr),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="AlphaBalatro Unified Fair-Play Neural Search")
    p.add_argument("--model", required=True, help="Actor checkpoint (.pt)")
    p.add_argument("--extra-model", default="", help="Optional second actor checkpoint (.pt) for macro disagreement showdown")
    p.add_argument("--critic-model", default="", help="Dedicated MC Critic checkpoint(s) (.pt), comma-separated for ensemble")
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--base", type=int, default=tp.EXAM_BASE, help="Seed base (5003=EXAM, 9001=EVAL, 912121=RESERVE)")
    p.add_argument("--runs", type=int, default=500)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--micro", type=int, default=2048)
    p.add_argument("--eval-mode", choices=["eos", "hybrid", "critic", "rollout"], default="eos")
    p.add_argument("--value-source", choices=["blend", "critic", "stage_win"], default="blend")
    p.add_argument("--phases", choices=["macro", "round", "both"], default="macro")
    p.add_argument("--no-wide-macro", action="store_true", help="Disable full-legal macro enumeration + sequential halving")
    p.add_argument("--max-wide-cands", type=int, default=10, help="Max legal macro candidates in Stage-1 screen")
    p.add_argument("--screen-m", type=int, default=2, help="CRN copies per candidate in Stage-1 Sequential Halving")
    p.add_argument("--halve-k", type=int, default=4, help="Finalists (1 default + K-1 challengers) entering Stage-2 CRN")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--target-k", type=int, default=4, help="Exact top-K distinct card-target masks for Tarots/Spectrals")
    p.add_argument("--shop-depth", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--ply2-k", type=int, default=2)
    p.add_argument("--shop-beam", type=int, default=0, help="Whole-shop multi-step beam width (0=disabled, e.g. 4)")
    p.add_argument("--beam-depth", type=int, default=4, help="Max deterministic shop moves in whole-shop beam")
    p.add_argument("--m-copies", type=int, default=16, help="CRN copies for stochastic / BlindSelect / blind rollouts")
    p.add_argument("--m-det", type=int, default=6, help="CRN copies for deterministic EOS Shop/Pack branches")
    p.add_argument("--min-prob", type=float, default=0.04)
    p.add_argument("--min-margin", type=float, default=0.015)
    p.add_argument("--prior-coef", type=float, default=0.006, help="Log-prior shrinkage weight against epistemic critic noise")
    p.add_argument("--min-t", type=float, default=1.5)
    p.add_argument("--full-from-ante", type=int, default=8, help="Full-run rollout from this ante (0=pure EOS/critic)")
    p.add_argument("--lookahead-blinds", type=int, default=1)
    p.add_argument("--lookahead-steps", type=int, default=50)
    p.add_argument("--max-rollout-steps", type=int, default=320)
    p.add_argument("--round-samples", type=int, default=0)
    p.add_argument("--round-solver", type=int, default=4)
    p.add_argument("--solver-mode", choices=["fast", "hybrid", "full"], default="fast")
    p.add_argument("--full-solver-from-ante", type=int, default=7)
    p.add_argument("--blinds-tiebreak", type=float, default=0.002)
    p.add_argument("--no-shop-unlock", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compare-greedy", action="store_true")
    p.add_argument("--watch-dir", default="")
    p.add_argument("--record-dir", default="", help="Optional output directory for AlphaZero trajectory shards")
    p.add_argument(
        "--telemetry-log",
        default=".sync/telemetry/az_search_runs.jsonl",
        help="Append per-run RunEnd telemetry JSONL for accumulating Search Tier Lists (empty to disable)",
    )
    p.add_argument("--out", default="")
    a = p.parse_args()

    if a.record_dir and a.base in (tp.EXAM_BASE, tp.EVAL_BASE, 912121):
        raise ValueError(f"Refusing to record training trajectories on held-out seed base {a.base}!")

    torch = tp.need_torch()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed)
    device = tp.device_of(torch, False)
    e = tp.engine()
    seeds = tp.eval_seeds(e, a.base, a.runs)

    model, pp, critic, sig_win = load_policy_and_critic(torch, Path(a.model), device)
    extra_pp = None
    if a.extra_model.strip():
        _, extra_pp, _, _ = load_policy_and_critic(torch, Path(a.extra_model.strip()), device)
    if a.critic_model.strip():
        c_paths = [Path(s.strip()) for s in a.critic_model.split(",") if s.strip()]
        if len(c_paths) == 1:
            critic, sig_win = load_extra_critic(torch, c_paths[0], device)
        else:
            critic = [load_extra_critic(torch, cp, device) for cp in c_paths]
            sig_win = float(np.mean([s for _, s in critic]))
    print(
        f"AlphaBalatro Search: actor={a.model}, extra={a.extra_model or 'none'}, critic={a.critic_model or 'actor-ckpt'} "
        f"(sig_win={sig_win:.4f}, mode={a.eval_mode}, phases={a.phases}, wide={not a.no_wide_macro}, "
        f"halve={a.max_wide_cands}->{a.halve_k}@{a.screen_m}, target_k={a.target_k}, "
        f"M={a.m_copies}/{a.m_det}, prior={a.prior_coef}, full_from={a.full_from_ante}, "
        f"rsolve={a.round_solver}[{a.solver_mode}], runs={a.runs}, base={a.base})",
        flush=True,
    )

    greedy_res = None
    if a.compare_greedy:
        greedy_res = run_greedy_baseline(torch, pp, seeds, a.stake, a.threads, device)
        lo, hi = wilson_ci95(greedy_res["wins"], greedy_res["n"])
        print(
            f"  GREEDY: {greedy_res['wins']}/{greedy_res['n']} = {100*greedy_res['win_rate']:.2f}% "
            f"(95% CI {100*lo:.2f}%-{100*hi:.2f}%), ante={greedy_res['mean_ante']:.2f} "
            f"in {greedy_res['seconds']:.1f}s",
            flush=True,
        )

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
        wide_macro=not a.no_wide_macro,
        max_wide_cands=a.max_wide_cands,
        screen_m=a.screen_m,
        halve_k=a.halve_k,
        top_k=a.top_k,
        target_k=a.target_k,
        m_copies=a.m_copies,
        m_det=a.m_det,
        min_prob=a.min_prob,
        min_margin=a.min_margin,
        prior_coef=a.prior_coef,
        min_t=a.min_t,
        full_from_ante=a.full_from_ante,
        lookahead_blinds=a.lookahead_blinds,
        lookahead_steps=a.lookahead_steps,
        max_rollout_steps=a.max_rollout_steps,
        round_samples=a.round_samples,
        shop_depth=a.shop_depth,
        ply2_k=a.ply2_k,
        shop_beam=a.shop_beam,
        beam_depth=a.beam_depth,
        shop_unlock=not a.no_shop_unlock,
        round_solver_hands=a.round_solver,
        solver_mode=a.solver_mode,
        full_solver_from_ante=a.full_solver_from_ante,
        blinds_tiebreak=a.blinds_tiebreak,
        sig_win=sig_win,
        value_source=a.value_source,
        micro=a.micro,
        seed_salt=a.seed,
        watch_dir=a.watch_dir,
        record_dir=a.record_dir,
        extra_pp=extra_pp,
        telemetry_log=a.telemetry_log,
        telemetry_tag=f"beam{a.shop_beam}x{a.beam_depth}_m{a.m_copies}_{a.eval_mode}_{a.solver_mode}",
    )
    lo, hi = wilson_ci95(search_res["wins"], search_res["n"])
    print(
        f"\n=== SEARCH RESULT ===\n"
        f"  SEARCH: {search_res['wins']}/{search_res['n']} = {100*search_res['win_rate']:.2f}% "
        f"(95% CI {100*lo:.2f}%-{100*hi:.2f}%), ante={search_res['mean_ante']:.2f} "
        f"in {search_res['seconds']:.1f}s ({search_res['sec_per_run']:.2f}s/run | "
        f"search={search_res['search_seconds']:.1f}s rsolve={search_res['rsolve_seconds']:.1f}s)\n"
        f"  SURVIVAL A1..A8: {[round(100*x, 1) for x in search_res['survival']]}",
        flush=True,
    )

    report = {
        "model": str(a.model),
        "critic_model": str(a.critic_model),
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
