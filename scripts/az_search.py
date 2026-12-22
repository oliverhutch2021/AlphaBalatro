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


def _last_hand_check_subset(
    last_hand,
    env: VecEnv,
    sub_idx: list[int],
    obs_sub: np.ndarray,
    kinds_sub: np.ndarray,
    args_sub: np.ndarray,
    slot_seed_idx: np.ndarray,
) -> None:
    """Subset-aware exact LastHand check (passes true env index to env._env.fork_fair)."""
    if last_hand is None or len(sub_idx) == 0:
        return
    import hashlib
    from balatro_meta import policy_schema as schema
    from balatro_meta.last_hand import better, play_masks, score_plays

    gs = last_hand.gs
    eligible = (
        (kinds_sub == schema.PLAY)
        & (obs_sub[:, gs + 1] > 0.5)
        & (obs_sub[:, gs + schema.GLOBAL_HANDS_LEFT_DIV4] == 0.25)
        & (obs_sub[:, gs + 6] * 8 >= last_hand.min_ante)
    )
    for j in np.flatnonzero(eligible):
        env_i = int(sub_idx[int(j)])
        si = int(slot_seed_idx[env_i])
        if si < 0:
            continue
        row = obs_sub[j]
        n = round(float(row[gs + schema.GLOBAL_HAND_LEN_DIV8]) * 8)
        last_hand.counts["eligible"] += 1
        if not 1 <= n <= min(10, last_hand.slots):
            last_hand.counts["outside_hand_limit"] += 1
            continue
        forced = sum(
            1 << c
            for c in range(n)
            if row[last_hand.hs + c * last_hand.width + schema.CARD_FORCED] > 0.5
        )
        masks = play_masks(n, forced)
        original = int(args_sub[j])
        if original not in masks:
            last_hand.counts["invalid_original"] += 1
            continue
        salt = int.from_bytes(hashlib.blake2b(row, digest_size=8, person=b"last-hand").digest(), "little")
        salt &= (1 << 63) - 1
        screen = range(salt, salt + 4)
        base, legal = score_plays(env, env_i, [original], screen)
        if not legal[0]:
            last_hand.counts["refused_original"] += 1
            continue
        if base.all() or len(masks) == 1:
            continue
        last_hand.counts["searched"] += 1
        alts = [m for m in masks if m != original]
        scores, valid = score_plays(env, env_i, alts, screen)
        last_hand.counts["refused_alternatives"] += int((~valid).sum())
        counts = np.where(valid, scores.sum(axis=1), -1)
        best = int(counts.argmax())
        if counts[best] <= base.sum():
            continue
        last_hand.counts["retested"] += 1
        pair, legal = score_plays(env, env_i, [original, alts[best]], range(salt + 4, salt + 36))
        if legal.all() and better(pair[0], pair[1]):
            args_sub[j] = np.uint64(alts[best])
            last_hand.counts["overrides"] += 1
            last_hand.changed.add(si)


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
    """Return calibrated win probability in [0, 1] for batch `x_t` (single critic or ensemble list)."""
    if isinstance(critic, (list, tuple)):
        critics = critic
    else:
        critics = [(critic if critic is not None else model, sig_win)]

    v_sum = None
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for net, sw in critics:
            has_stage = bool(getattr(net, "has_stage_head", False))
            _, _, cls = net.encode(x_t)
            v_raw = net.value(cls)
            v_td = ((v_raw[:, 0] if v_raw.dim() == 2 else v_raw).float() * sw).clamp(0.0, 1.0)
            if has_stage and value_source in ("stage_win", "blend"):
                p_win = torch.softmax(net.stage_logits(cls).float(), dim=-1)[:, 24]
                if value_source == "stage_win":
                    v = p_win
                else:
                    v = 0.5 * v_td + 0.5 * p_win
            else:
                v = v_td
            v_sum = v if v_sum is None else (v_sum + v)
        v_mean = v_sum / float(len(critics))
    return v_mean.cpu().numpy()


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
    shop_depth: int = 1,
    parts_out: dict[tuple[int, int, int], int] | None = None,
    shop_unlock: bool = False,
    late_top_k: int = 0,
    late_from_ante: int = 7,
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

        def_s_cpu = def_s_t.cpu().numpy()
        if parts_out is not None:
            for b in active_idx:
                bi = int(b)
                parts_out[(bi, int(def_k_np[bi]), int(def_args_np[bi]))] = int(def_s_cpu[bi])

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
            rk_unlocked: list[bool] = []
            x_np_unlock = None
            leg_ref_np_unlock = None
            gs_unlock = 0
            if shop_unlock or late_top_k > top_k:
                x_np_unlock = x_t.cpu().numpy()
                leg_ref_np_unlock = leg_ref.cpu().numpy()
                gs_unlock = int(tp.layout()["global"][0])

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
                added_kinds_bi: set[int] = {dk}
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
                    rk_unlocked.append(False)
                    added_kinds_bi.add(kk_i)
                # In 2-ply+ shop search, unlock SELL_JOKER (0.015) and USE_CONSUMABLE (0.02) so combos are searched
                if shop_depth >= 2 and ph == PHASE_SHOP:
                    if tp.SELL_JOKER not in added_kinds_bi:
                        pr_sell = float(k_probs_np[bi, tp.SELL_JOKER])
                        if pr_sell >= 0.015:
                            rk_envs.append(bi)
                            rk_kinds.append(tp.SELL_JOKER)
                            rk_probs.append(max(pr_sell, min_prob))
                            rk_rounds.append(False)
                            rk_unlocked.append(False)
                            added_kinds_bi.add(tp.SELL_JOKER)
                    if tp.USE_CONSUMABLE not in added_kinds_bi:
                        pr_use = float(k_probs_np[bi, tp.USE_CONSUMABLE])
                        if pr_use >= 0.02:
                            rk_envs.append(bi)
                            rk_kinds.append(tp.USE_CONSUMABLE)
                            rk_probs.append(max(pr_use, min_prob))
                            rk_rounds.append(False)
                            rk_unlocked.append(False)
                            added_kinds_bi.add(tp.USE_CONSUMABLE)
                    # Autopsy-driven fix: in Ante 8 (where leftover money after Finisher Boss is worth $0),
                    # unlock legal REROLL / PACK / BUY when leaving shop with >=$5 so exact rollouts test spending!
                    if shop_unlock and dk == tp.LEAVE_SHOP and x_np_unlock is not None:
                        money_b = float(x_np_unlock[bi, gs_unlock + 9]) * 25.0
                        ante_b = float(x_np_unlock[bi, gs_unlock + 6]) * 8.0
                        if ante_b >= 7.5 and money_b >= 5.0:
                            if tp.REROLL not in added_kinds_bi and bool(leg_ref_np_unlock[bi, tp.REROLL]):
                                pr_rr = float(k_probs_np[bi, tp.REROLL])
                                rk_envs.append(bi)
                                rk_kinds.append(tp.REROLL)
                                rk_probs.append(max(pr_rr, min_prob + 1e-4))
                                rk_rounds.append(False)
                                rk_unlocked.append(True)
                                added_kinds_bi.add(tp.REROLL)
                            if tp.OPEN_BOOSTER not in added_kinds_bi and bool(leg_ref_np_unlock[bi, tp.OPEN_BOOSTER]):
                                pr_pk = float(k_probs_np[bi, tp.OPEN_BOOSTER])
                                rk_envs.append(bi)
                                rk_kinds.append(tp.OPEN_BOOSTER)
                                rk_probs.append(max(pr_pk, min_prob))
                                rk_rounds.append(False)
                                rk_unlocked.append(True)
                                added_kinds_bi.add(tp.OPEN_BOOSTER)
                            for k_buy in (tp.BUY, tp.BUY_AND_USE):
                                if k_buy not in added_kinds_bi and bool(leg_ref_np_unlock[bi, k_buy]):
                                    pr_b = float(k_probs_np[bi, k_buy])
                                    rk_envs.append(bi)
                                    rk_kinds.append(k_buy)
                                    rk_probs.append(max(pr_b, min_prob))
                                    rk_rounds.append(False)
                                    rk_unlocked.append(True)
                                    added_kinds_bi.add(k_buy)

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
                        pr = rk_probs[j] if rk_unlocked[j] else (rk_probs[j] * float(best_p2_np[j]))
                        if s_i >= 0 and (rk_unlocked[j] or pr >= min_prob):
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
                if parts_out is not None:
                    parts_out[(bi, ck, ca)] = int(alt_s[j])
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
                    ss_np = ss.cpu().numpy()
                    sa_np = tp.to_moves(sk_np, ss_np, sto.cpu().numpy(), sc.cpu().numpy())
                    for j, bi in enumerate(r_active):
                        ck = int(sk_np[j])
                        ca = int(sa_np[j])
                        if parts_out is not None:
                            parts_out.setdefault((bi, ck, ca), int(ss_np[j]))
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
            eff_k = top_k
            if late_top_k > top_k and x_np_unlock is not None:
                if float(x_np_unlock[bi, gs_unlock + 6]) * 8.0 >= float(late_from_ante) - 0.5:
                    eff_k = late_top_k
            chosen: list[tuple[int, int, float]] = [(int(def_k_np[bi]), int(def_args_np[bi]), 1.0)]
            for (ck, ca), pr in ranked[: max(0, eff_k - 1)]:
                chosen.append((ck, ca, pr))
            if len(chosen) >= 2:
                search_jobs.append((bi, is_round, chosen))

    return def_k_np, def_args_np, search_jobs


def _batched_greedy_act(
    torch,
    pp: tp.Parts,
    device,
    x_np: np.ndarray,
    leg_np: np.ndarray,
    micro: int = 1024,
    greedy: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    n = x_np.shape[0]
    k_out = np.empty(n, dtype=np.int64)
    a_out = np.empty(n, dtype=np.uint64)
    for start in range(0, n, micro):
        end = min(start + micro, n)
        x_t = torch.from_numpy(x_np[start:end]).to(device, non_blocking=True)
        leg_t = torch.from_numpy(leg_np[start:end]).to(device, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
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
    full_from_ante: int = 5,
    lookahead_blinds: int = 1,
    lookahead_steps: int = 40,
    max_steps: int = 550,
    micro: int = 1024,
    blinds_tiebreak: float = 0.002,
    rollout_sample: bool = False,
    sig_win: float = 1.0,
    value_source: str = "blend",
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
        leg_bool[:, tp.MOVE_CARD] = False
        shop_capped = (guard.shop_moves[active] >= tp.SHOP_CAP) & (
            leg_bool[:, tp.LEAVE_SHOP] | leg_bool[:, tp.PACK_SKIP]
        )
        if shop_capped.any():
            leave_mask = np.zeros(tp.N_KINDS, dtype=bool)
            leave_mask[[tp.LEAVE_SHOP, tp.PACK_SKIP]] = True
            leg_bool[shop_capped] &= leave_mask
        none_ok = ~leg_bool.any(1)
        if none_ok.any():
            leg_bool[none_ok] = leg_view[none_ok].astype(bool)

        k_np, args_np = _batched_greedy_act(
            torch, pp, device, obs_view, leg_bool, micro=micro, greedy=not rollout_sample
        )
        pool.step_active(idx_list, k_np, args_np)
        in_shop = leg_bool[:, tp.LEAVE_SHOP] | leg_bool[:, tp.PACK_SKIP]
        pool.status_into(done, won, phase, ante, pos, blinds, refused)
        guard.shop_moves[active] = np.where(
            in_shop & (done[active] == 0), guard.shop_moves[active] + 1, 0
        )

    scores = np.where(won > 0, 1.0, 0.0).astype(np.float64)
    if blinds_tiebreak != 0.0:
        scores += np.where(need_full, blinds_tiebreak * blinds.astype(np.float64), 0.0)

    need_v = np.flatnonzero((done == 0) & (~need_full))
    if len(need_v) > 0:
        m = len(need_v)
        obs_view = obs_buf[:m]
        pool.obs_into_active(need_v.tolist(), obs_view)
        v_leaf = np.empty(m, dtype=np.float32)
        for start in range(0, m, micro):
            end = min(start + micro, m)
            x_t = torch.from_numpy(obs_view[start:end]).to(device, non_blocking=True)
            v_leaf[start:end] = critic_win_prob(
                torch, critic, model, x_t, sig_win=sig_win, value_source=value_source
            )
        scores[need_v] = v_leaf.astype(np.float64) + blinds_tiebreak * blinds[need_v].astype(np.float64)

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
    confirm_m: int,
    confirm_t: float,
    min_ante: int,
    full_from_ante: int,
    lookahead_blinds: int,
    lookahead_steps: int,
    max_rollout_steps: int,
    round_samples: int,
    seed_salt: int,
    micro: int = 1024,
    max_pool: int = 6144,
    blinds_tiebreak: float = 0.002,
    last_hand_from: int = 0,
    round_solver_hands: int = 0,
    rollout_sample: bool = False,
    sig_win: float = 1.0,
    value_source: str = "blend",
    shop_depth: int = 1,
    ply2_k: int = 2,
    stoch_expectimax: str = "none",
    shop_unlock: bool = False,
    late_m: int = 0,
    late_top_k: int = 0,
    watch_dir: str = "",
) -> dict:
    """Run GPU-saturated batch-synchronized Fair-Play Neural Search on `seeds`."""
    n_runs = len(seeds)
    B = min(envs_n, n_runs)
    env = VecEnv(B, seed=seed_salt, stake=stake, threads=threads, auto=True, skips=True, full_actions=True)
    env.discard_candidates(True)
    guard = tp.Guard(B, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)

    last_hand = None
    if last_hand_from > 0:
        from balatro_meta.last_hand import LastHand

        last_hand = LastHand(tp.layout(), last_hand_from)
    round_solver = None
    if round_solver_hands > 0:
        from balatro_meta.round_solver import RoundSolver

        round_solver = RoundSolver(round_solver_hands)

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
        wpath = Path(watch_dir)
        watch = tp.Watch(wpath, f"az-{shop_depth}ply-search", target=n_runs, threads=threads, stakes=(stake,))
        try:
            tp.write_json(
                wpath.parent / "current.json",
                {
                    "job": wpath.name,
                    "step": "eval-10k",
                    "state": "running",
                    "host": "PC",
                    "time": int(time.time()),
                    "started": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
                    "steps": [{"name": "eval-10k", "done": False}],
                },
            )
        except Exception:
            pass

    want_phases: set[int] = set()
    if phases in ("round", "both"):
        want_phases.add(PHASE_ROUND)
    if phases in ("macro", "both"):
        want_phases.update((PHASE_BLIND_SELECT, PHASE_SHOP, PHASE_PACK))

    # Queued contested decisions waiting for one synchronized RolloutPool batch:
    # env_idx -> (def_k, def_arg, is_round, clist, leg_row, ante_b)
    queued_search: dict[int, tuple[int, int, bool, list[tuple[int, int, float]], np.ndarray, int]] = {}
    queued_branches = 0

    salt_counter = seed_salt * 1_000_000_007 + 91
    total_decisions = 0
    searched_decisions = 0
    stage1_passed = 0
    ply2_expanded = 0
    ply2_improved = 0
    overridden_decisions = 0
    macro_overrides = 0
    round_overrides = 0
    total_rollouts = 0
    pool_batches = 0
    t0 = time.time()
    last_log = t0

    def handle_step_subset(sub_idx: list[int], k_sub: np.ndarray, a_sub: np.ndarray, leg_sub: np.ndarray) -> None:
        nonlocal finished, next_i, last_sample_t
        done, won, refused, ante, cleared = env.step_subset(sub_idx, k_sub, a_sub)
        end_map = dict(env.take_endings()) if done.any() else {}
        ended = done.copy()
        for j, bi in enumerate(sub_idx):
            moves[bi] += 1
            blinds_cleared[bi] += int(cleared[j])
            cut = moves[bi] >= tp.MAX_MOVES
            if done[j] or cut:
                ended[j] = True
                si = int(slot_seed_idx[bi])
                if si >= 0:
                    info = end_map.get(bi) if done[j] else env.cut_run(bi)
                    info = info or {}
                    w = bool(info.get("won", False))
                    an = int(info.get("ante", int(ante[j])))
                    won_arr[si] = w
                    ante_arr[si] = an
                    done_arr[si] = True
                    finished += 1
                    w_stats["runs"] += 1
                    w_stats["wins"] += int(w)
                    w_stats["moves"] += int(moves[bi])
                    w_stats["ante_hist"][8 if w else min(max(an, 1), 8) - 1] += 1
                    if watch is not None:
                        now_s = time.time()
                        if (w and now_s - last_sample_t >= 3.0) or (now_s - last_sample_t >= 25.0):
                            try:
                                mv = env.ended_moves(bi) if done[j] else env.run_moves(bi)
                                st = 24 if w else tp.ended_stage(int(blinds_cleared[bi]), an)
                                watch.sample(seeds[si], mv, w, an, st)
                                last_sample_t = now_s
                            except Exception:
                                pass
                moves[bi] = 0
                blinds_cleared[bi] = 0
                if next_i < n_runs:
                    env.set_seed(bi, seeds[next_i])
                    slot_seed_idx[bi] = next_i
                    next_i += 1
                else:
                    slot_seed_idx[bi] = -1
        _guard_after_subset(guard, sub_idx, k_sub, refused, ended, leg_sub)

    while finished < n_runs:
        not_ready = [i for i in range(B) if slot_seed_idx[i] >= 0 and i not in queued_search]

        if not_ready and queued_branches < max_pool:
            env._env.phases_into(phases_buf)
            env._env.antes_into(antes_buf)
            fast_idx = [
                i for i in not_ready
                if int(antes_buf[i]) < min_ante or int(phases_buf[i]) not in want_phases
            ]
            if fast_idx:
                x_sub = env.observe_subset(fast_idx)
                leg_sub = _guard_mask_subset(guard, fast_idx, env.legal_kinds_subset(fast_idx))
                k_sub, a_sub = _batched_greedy_act(torch, pp, device, x_sub, leg_sub, micro=micro, greedy=True)
                _last_hand_check_subset(last_hand, env, fast_idx, x_sub, k_sub, a_sub, slot_seed_idx)
                if round_solver is not None:
                    round_solver.check_subset(env, fast_idx, k_sub, a_sub, slot_seed_idx)
                handle_step_subset(fast_idx, k_sub, a_sub, leg_sub)
                total_decisions += len(fast_idx)
                continue

            # All `not_ready` envs are at eligible ante & phase: propose candidates
            cand_idx = not_ready
            x_sub = env.observe_subset(cand_idx)
            leg_sub = _guard_mask_subset(guard, cand_idx, env.legal_kinds_subset(cand_idx))
            phases_sub = phases_buf[cand_idx]
            x_t = torch.from_numpy(x_sub).to(device, non_blocking=True)
            leg_t = torch.from_numpy(leg_sub).to(device, non_blocking=True)
            local_active = np.arange(len(cand_idx), dtype=np.int64)

            k_sub, a_sub, local_jobs = propose_batch_candidates(
                torch,
                pp,
                x_t,
                leg_t,
                phases_sub,
                local_active,
                phases_mode=phases,
                top_k=top_k,
                min_prob=min_prob,
                round_samples=round_samples,
                shop_depth=shop_depth,
                shop_unlock=shop_unlock,
                late_top_k=late_top_k,
                late_from_ante=full_from_ante,
            )

            contested_local: set[int] = set()
            for loc_b, is_round, clist in local_jobs:
                contested_local.add(loc_b)
                bi = cand_idx[loc_b]
                ante_bi = int(antes_buf[bi])
                m_job = late_m if (late_m > 0 and ante_bi >= full_from_ante) else m_copies
                queued_search[bi] = (
                    int(k_sub[loc_b]),
                    int(a_sub[loc_b]),
                    is_round,
                    clist,
                    leg_sub[loc_b].copy(),
                    ante_bi,
                )
                queued_branches += len(clist) * m_job

            step_pos = [j for j in range(len(cand_idx)) if j not in contested_local]
            if step_pos:
                step_idx = [cand_idx[j] for j in step_pos]
                x_step = x_sub[step_pos]
                leg_step = leg_sub[step_pos]
                k_step = k_sub[step_pos]
                a_step = a_sub[step_pos]
                _last_hand_check_subset(last_hand, env, step_idx, x_step, k_step, a_step, slot_seed_idx)
                if round_solver is not None:
                    round_solver.check_subset(env, step_idx, k_step, a_step, slot_seed_idx)
                handle_step_subset(step_idx, k_step, a_step, leg_step)
                total_decisions += len(step_idx)
                if queued_branches < max_pool:
                    continue

        # Flush the synchronized RolloutPool for all queued contested decisions
        if queued_search:
            q_envs = list(queued_search.keys())
            q_kinds = np.empty(len(q_envs), dtype=np.int64)
            q_args = np.empty(len(q_envs), dtype=np.uint64)
            q_leg = np.empty((len(q_envs), tp.N_KINDS), dtype=bool)

            f_envs: list[int] = []
            f_kinds: list[int] = []
            f_args: list[int] = []
            f_salts: list[int] = []
            f_antes: list[int] = []
            job_spans: list[tuple[int, bool, list[tuple[int, int, float]], int, int]] = []

            for qi, bi in enumerate(q_envs):
                def_k, def_arg, is_round, clist, leg_row, ante_b = queued_search[bi]
                q_kinds[qi] = def_k
                q_args[qi] = np.uint64(def_arg)
                q_leg[qi] = leg_row
                m_job = late_m if (late_m > 0 and ante_b >= full_from_ante) else m_copies
                salts = [salt_counter + m for m in range(m_job)]
                salt_counter += m_job
                start = len(f_envs)
                for ck, carg, _ in clist:
                    for s in salts:
                        f_envs.append(bi)
                        f_kinds.append(ck)
                        f_args.append(carg)
                        f_salts.append(s)
                        f_antes.append(ante_b)
                job_spans.append((qi, is_round, clist, start, m_job))

            queued_search.clear()
            queued_branches = 0

            searched_decisions += len(q_envs)
            total_rollouts += len(f_envs)
            pool_batches += 1

            pool = env._env.fork_fair(f_envs, f_kinds, f_args, f_salts)

            # Optional 2-Ply Deterministic-Macro Expectimax Tree inside Shop:
            # Inspect post-Ply-1 shop states BEFORE evaluate_pool advances `pool`.
            # Optional Ply-2 / Stochastic Expectimax planning BEFORE evaluate_pool mutates `pool`
            ply2_plan: list[tuple[int, int, int, int, list[int], int, int, int]] = []
            pool_stoch2 = None
            stoch_cloned_slots: list[int] = []
            stoch_cloned_antes: list[int] = []
            if shop_depth >= 2 or stoch_expectimax != "none":
                pn = pool.n
                p_done = np.zeros(pn, dtype=np.uint8)
                p_won = np.zeros(pn, dtype=np.uint8)
                p_phase = np.zeros(pn, dtype=np.uint8)
                p_ante = np.zeros(pn, dtype=np.int32)
                p_pos = np.zeros(pn, dtype=np.int32)
                p_blinds = np.zeros(pn, dtype=np.int32)
                p_ref = np.zeros(pn, dtype=np.uint8)
                pool.status_into(p_done, p_won, p_phase, p_ante, p_pos, p_blinds, p_ref)

                if shop_depth >= 2:
                    det_shop_kinds = (
                        tp.SELL_JOKER,
                        tp.BUY,
                        tp.BUY_AND_USE,
                        tp.REDEEM_VOUCHER,
                        tp.USE_CONSUMABLE,
                        tp.SELL_CONSUMABLE,
                    )
                    rep_slots: list[int] = []
                    rep_meta: list[tuple[int, int, int, int, int, int]] = []  # (bi, k1, a1, s0, ante_b, m_job)
                    for qi, is_round, clist, start, m_job in job_spans:
                        if is_round:
                            continue
                        bi = q_envs[qi]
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
                        x_rep_t = torch.from_numpy(obs_rep).to(device, non_blocking=True)
                        leg_rep_t = torch.from_numpy(leg_rep_b).to(device, non_blocking=True)
                        _, _, jobs2 = propose_batch_candidates(
                            torch,
                            pp,
                            x_rep_t,
                            leg_rep_t,
                            ph_rep,
                            np.arange(m_rep, dtype=np.int64),
                            phases_mode="macro",
                            top_k=max(2, int(ply2_k)),
                            min_prob=min_prob,
                            round_samples=0,
                            shop_depth=2 if int(ply2_k) > 2 else 1,
                        )
                        for loc_r, _, clist2 in jobs2:
                            if len(clist2) >= 2:
                                bi, k1, a1, s0, ante_b, m_job = rep_meta[loc_r]
                                salts_s0 = f_salts[s0 : s0 + m_job]
                                for k2, a2, _ in clist2[1:]:
                                    ply2_plan.append((bi, k1, a1, s0, salts_s0, int(k2), int(a2), ante_b))

                # True Stochastic Expectimax via Rust RolloutPool.clone_and_step:
                # Expands OpenBooster->PackChoose, Reroll->Buy, and (if 'both') Round->NextHand per fair copy!
                if stoch_expectimax != "none":
                    cand_s_slots: list[int] = []
                    cand_s_phases: list[int] = []
                    cand_s_antes: list[int] = []
                    for qi, is_round, clist, start, m_job in job_spans:
                        ante_b = int(f_antes[start])
                        for j, (ck, carg, _) in enumerate(clist):
                            want_this = (
                                (ck == tp.OPEN_BOOSTER)
                                or (ck == tp.REROLL)
                                or (stoch_expectimax == "both" and is_round)
                            )
                            if not want_this:
                                continue
                            s0 = start + j * m_job
                            for m_i in range(m_job):
                                s_idx = s0 + m_i
                                if p_done[s_idx] != 0 or p_ref[s_idx] != 0:
                                    continue
                                ph_s = int(p_phase[s_idx])
                                if (ck == tp.OPEN_BOOSTER and ph_s == PHASE_PACK) or (
                                    ck == tp.REROLL and ph_s == PHASE_SHOP
                                ) or (stoch_expectimax == "both" and is_round and ph_s == PHASE_ROUND):
                                    cand_s_slots.append(s_idx)
                                    cand_s_phases.append(ph_s)
                                    cand_s_antes.append(ante_b)

                    if cand_s_slots:
                        ns = len(cand_s_slots)
                        obs_s = np.empty((ns, tp.engine().OBS_LEN), dtype=np.float32)
                        leg_s = np.empty((ns, tp.N_KINDS), dtype=np.uint8)
                        pool.obs_into_active(cand_s_slots, obs_s)
                        pool.legal_kinds_into_active(cand_s_slots, leg_s)
                        leg_sb = leg_s.astype(bool)
                        leg_sb[:, tp.MOVE_CARD] = False
                        ph_s_arr = np.asarray(cand_s_phases, dtype=np.uint8)
                        stoch_k2: list[int] = []
                        stoch_a2: list[int] = []
                        p_thr = max(min_prob, 0.12)
                        for st in range(0, ns, micro):
                            ed = min(st + micro, ns)
                            _, _, jobs_s = propose_batch_candidates(
                                torch,
                                pp,
                                torch.from_numpy(obs_s[st:ed]).to(device, non_blocking=True),
                                torch.from_numpy(leg_sb[st:ed]).to(device, non_blocking=True),
                                ph_s_arr[st:ed],
                                np.arange(ed - st, dtype=np.int64),
                                phases_mode="both" if stoch_expectimax == "both" else "macro",
                                top_k=2,
                                min_prob=p_thr,
                                round_samples=1 if stoch_expectimax == "both" else 0,
                                shop_depth=1,
                            )
                            for loc_s, _, clist_s in jobs_s:
                                if len(clist_s) >= 2:
                                    g_i = st + loc_s
                                    k2_s, a2_s, _ = clist_s[1]
                                    stoch_cloned_slots.append(cand_s_slots[g_i])
                                    stoch_cloned_antes.append(cand_s_antes[g_i])
                                    stoch_k2.append(int(k2_s))
                                    stoch_a2.append(int(a2_s))
                        if stoch_cloned_slots:
                            pool_stoch2 = pool.clone_and_step(
                                stoch_cloned_slots,
                                np.asarray(stoch_k2, dtype=np.int64),
                                np.asarray(stoch_a2, dtype=np.uint64),
                            )
                            total_rollouts += len(stoch_cloned_slots)
                            pool_batches += 1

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
                max_steps=max_rollout_steps,
                micro=micro,
                blinds_tiebreak=blinds_tiebreak,
                rollout_sample=rollout_sample,
                sig_win=sig_win,
                value_source=value_source,
            )

            # Evaluate Ply-2 runner-up shop continuations on bit-for-bit identical CRN salts
            if ply2_plan:
                f2_envs: list[int] = []
                f2_kinds: list[int] = []
                f2_args: list[int] = []
                f2_salts: list[int] = []
                f2_antes: list[int] = []
                k2_step: list[int] = []
                a2_step: list[int] = []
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
                all_idx2 = list(range(pool2.n))
                pool2.step_active(
                    all_idx2,
                    np.asarray(k2_step, dtype=np.int64),
                    np.asarray(a2_step, dtype=np.uint64),
                )

                # Optional Ply-3 shop expectimax on deterministic Ply-2 branches still in PHASE_SHOP
                ply3_plan: list[tuple[int, int, int, int, int, int, list[int], int, int, int]] = []
                if shop_depth >= 3:
                    p2n = pool2.n
                    p2_done = np.zeros(p2n, dtype=np.uint8)
                    p2_won = np.zeros(p2n, dtype=np.uint8)
                    p2_phase = np.zeros(p2n, dtype=np.uint8)
                    p2_ante = np.zeros(p2n, dtype=np.int32)
                    p2_pos = np.zeros(p2n, dtype=np.int32)
                    p2_blinds = np.zeros(p2n, dtype=np.int32)
                    p2_ref = np.zeros(p2n, dtype=np.uint8)
                    pool2.status_into(p2_done, p2_won, p2_phase, p2_ante, p2_pos, p2_blinds, p2_ref)
                    rep3_slots: list[int] = []
                    rep3_meta: list[tuple[int, int, int, int, int, int, list[int], int]] = []
                    for p_i, (bi, k1, a1, s0, salts_s0, k2, a2, ante_b) in enumerate(ply2_plan):
                        if k2 not in det_shop_kinds:
                            continue
                        off = ply2_offsets[p_i]
                        if p2_done[off] == 0 and p2_ref[off] == 0 and int(p2_phase[off]) == PHASE_SHOP:
                            rep3_slots.append(off)
                            rep3_meta.append((p_i, bi, k1, a1, k2, a2, salts_s0, ante_b))
                    if rep3_slots:
                        m3 = len(rep3_slots)
                        obs3 = np.empty((m3, tp.engine().OBS_LEN), dtype=np.float32)
                        leg3 = np.empty((m3, tp.N_KINDS), dtype=np.uint8)
                        pool2.obs_into_active(rep3_slots, obs3)
                        pool2.legal_kinds_into_active(rep3_slots, leg3)
                        leg3_b = leg3.astype(bool)
                        leg3_b[:, tp.MOVE_CARD] = False
                        ph3 = np.full(m3, PHASE_SHOP, dtype=np.uint8)
                        _, _, jobs3 = propose_batch_candidates(
                            torch,
                            pp,
                            torch.from_numpy(obs3).to(device, non_blocking=True),
                            torch.from_numpy(leg3_b).to(device, non_blocking=True),
                            ph3,
                            np.arange(m3, dtype=np.int64),
                            phases_mode="macro",
                            top_k=2,
                            min_prob=min_prob,
                            round_samples=0,
                            shop_depth=1,
                        )
                        for loc_3, _, clist3 in jobs3:
                            if len(clist3) >= 2:
                                p_i, bi, k1, a1, k2, a2, salts_s0, ante_b = rep3_meta[loc_3]
                                k3, a3, _ = clist3[1]
                                ply3_plan.append((p_i, bi, k1, a1, k2, a2, salts_s0, int(k3), int(a3), ante_b))

                scores2, _, ref2 = evaluate_pool(
                    torch,
                    pp,
                    model,
                    critic,
                    pool2,
                    device,
                    eval_mode=eval_mode,
                    slot_antes=np.array(f2_antes, dtype=np.int32),
                    full_from_ante=full_from_ante,
                    lookahead_blinds=lookahead_blinds,
                    lookahead_steps=lookahead_steps,
                    max_steps=max_rollout_steps,
                    micro=micro,
                    blinds_tiebreak=blinds_tiebreak,
                    rollout_sample=rollout_sample,
                    sig_win=sig_win,
                    value_source=value_source,
                )

                if ply3_plan:
                    f3_envs, f3_kinds, f3_args, f3_salts, f3_antes = [], [], [], [], []
                    k3_2, a3_2, k3_3, a3_3 = [], [], [], []
                    ply3_offsets: list[int] = []
                    for _, bi, k1, a1, k2, a2, salts_s0, k3, a3, ante_b in ply3_plan:
                        ply3_offsets.append(len(f3_envs))
                        for s in salts_s0:
                            f3_envs.append(bi)
                            f3_kinds.append(k1)
                            f3_args.append(a1)
                            f3_salts.append(s)
                            f3_antes.append(ante_b)
                            k3_2.append(k2)
                            a3_2.append(a2)
                            k3_3.append(k3)
                            a3_3.append(a3)
                    total_rollouts += len(f3_envs)
                    pool_batches += 1
                    pool3 = env._env.fork_fair(f3_envs, f3_kinds, f3_args, f3_salts)
                    all3 = list(range(pool3.n))
                    pool3.step_active(all3, np.asarray(k3_2, dtype=np.int64), np.asarray(a3_2, dtype=np.uint64))
                    pool3.step_active(all3, np.asarray(k3_3, dtype=np.int64), np.asarray(a3_3, dtype=np.uint64))
                    scores3, _, ref3 = evaluate_pool(
                        torch,
                        pp,
                        model,
                        critic,
                        pool3,
                        device,
                        eval_mode=eval_mode,
                        slot_antes=np.array(f3_antes, dtype=np.int32),
                        full_from_ante=full_from_ante,
                        lookahead_blinds=lookahead_blinds,
                        lookahead_steps=lookahead_steps,
                        max_steps=max_rollout_steps,
                        micro=micro,
                        blinds_tiebreak=blinds_tiebreak,
                        rollout_sample=rollout_sample,
                        sig_win=sig_win,
                        value_source=value_source,
                    )
                    for j3, (p_i, _, _, _, _, _, salts_s0, _, _, _) in enumerate(ply3_plan):
                        m_p = len(salts_s0)
                        o3 = ply3_offsets[j3]
                        o2 = ply2_offsets[p_i]
                        sc3 = scores3[o3 : o3 + m_p]
                        if not ref3[o3 : o3 + m_p].any() and float(sc3.mean()) > float(scores2[o2 : o2 + m_p].mean()):
                            scores2[o2 : o2 + m_p] = sc3
                            ply2_improved += 1
                boosted_s0: set[int] = set()
                for p_i, (_, _, _, s0, salts_s0, _, _, _) in enumerate(ply2_plan):
                    m_p = len(salts_s0)
                    off = ply2_offsets[p_i]
                    sc2 = scores2[off : off + m_p]
                    if ref2[off : off + m_p].any():
                        continue
                    if float(sc2.mean()) > float(scores[s0 : s0 + m_p].mean()):
                        scores[s0 : s0 + m_p] = sc2
                        ply2_improved += 1
                        boosted_s0.add(s0)
            else:
                boosted_s0 = set()

            # Back up per-copy Stochastic Expectimax values: scores[s] = max(V_greedy(s), V_alt2(s))
            if pool_stoch2 is not None:
                sc_s2, _, ref_s2 = evaluate_pool(
                    torch,
                    pp,
                    model,
                    critic,
                    pool_stoch2,
                    device,
                    eval_mode=eval_mode,
                    slot_antes=np.asarray(stoch_cloned_antes, dtype=np.int32),
                    full_from_ante=full_from_ante,
                    lookahead_blinds=lookahead_blinds,
                    lookahead_steps=lookahead_steps,
                    max_steps=max_rollout_steps,
                    micro=micro,
                    blinds_tiebreak=blinds_tiebreak,
                    rollout_sample=rollout_sample,
                    sig_win=sig_win,
                    value_source=value_source,
                )
                for i_s, s_idx in enumerate(stoch_cloned_slots):
                    if not ref_s2[i_s] and sc_s2[i_s] > scores[s_idx]:
                        scores[s_idx] = sc_s2[i_s]
                        ply2_improved += 1

            confirm_jobs: list[tuple[int, int, bool, int, int, int, int, int]] = []
            for qi, is_round, clist, start, m_job in job_spans:
                def_scores = scores[start : start + m_job]
                def_ref = refused_init[start : start + m_job].any()
                best_j = 0
                best_mean = float(def_scores.mean()) if not def_ref else -1e9
                def_mean = best_mean
                best_t = 0.0

                for j in range(1, len(clist)):
                    s0 = start + j * m_job
                    c_scores = scores[s0 : s0 + m_job]
                    if refused_init[s0 : s0 + m_job].any():
                        continue
                    c_mean = float(c_scores.mean())
                    if c_mean > best_mean:
                        diff = c_scores - def_scores
                        sd = float(diff.std(ddof=1)) if m_job > 1 else 0.0
                        t_stat = (
                            (float(diff.mean()) / (sd / math.sqrt(m_job)))
                            if sd > 1e-9
                            else (1e9 if c_mean > def_mean else 0.0)
                        )
                        if t_stat >= min_t:
                            best_mean = c_mean
                            best_j = j
                            best_t = t_stat

                if best_j != 0 and (best_mean - def_mean) >= min_margin and best_t >= min_t:
                    stage1_passed += 1
                    best_s0 = start + best_j * m_job
                    if confirm_m > 0 and best_s0 not in boosted_s0:
                        bi = q_envs[qi]
                        ante_b = int(f_antes[start])
                        confirm_jobs.append(
                            (qi, bi, is_round, int(clist[0][0]), int(clist[0][1]), int(clist[best_j][0]), int(clist[best_j][1]), ante_b)
                        )
                    else:
                        q_kinds[qi] = clist[best_j][0]
                        q_args[qi] = np.uint64(clist[best_j][1])
                        overridden_decisions += 1
                        if is_round:
                            round_overrides += 1
                        else:
                            macro_overrides += 1

            # Stage 2: Fresh independent CRN confirmation to eliminate winner's curse
            if confirm_jobs:
                c_envs: list[int] = []
                c_kinds: list[int] = []
                c_args: list[int] = []
                c_salts: list[int] = []
                c_antes: list[int] = []
                c_spans: list[tuple[int, bool, int, int, int]] = []
                for qi, bi, is_round, dk, da, ck, ca, ante_b in confirm_jobs:
                    salts = [salt_counter + m for m in range(confirm_m)]
                    salt_counter += confirm_m
                    c_start = len(c_envs)
                    for mk, ma in ((dk, da), (ck, ca)):
                        for s in salts:
                            c_envs.append(bi)
                            c_kinds.append(mk)
                            c_args.append(ma)
                            c_salts.append(s)
                            c_antes.append(ante_b)
                    c_spans.append((qi, is_round, ck, ca, c_start))

                total_rollouts += len(c_envs)
                pool_batches += 1
                cpool = env._env.fork_fair(c_envs, c_kinds, c_args, c_salts)
                cscores, _, cref = evaluate_pool(
                    torch,
                    pp,
                    model,
                    critic,
                    cpool,
                    device,
                    eval_mode=eval_mode,
                    slot_antes=np.array(c_antes, dtype=np.int32),
                    full_from_ante=full_from_ante,
                    lookahead_blinds=lookahead_blinds,
                    lookahead_steps=lookahead_steps,
                    max_steps=max_rollout_steps,
                    micro=micro,
                    blinds_tiebreak=blinds_tiebreak,
                    rollout_sample=rollout_sample,
                    sig_win=sig_win,
                    value_source=value_source,
                )
                for qi, is_round, ck, ca, c_start in c_spans:
                    d_sc = cscores[c_start : c_start + confirm_m]
                    a_sc = cscores[c_start + confirm_m : c_start + 2 * confirm_m]
                    if cref[c_start : c_start + 2 * confirm_m].any():
                        continue
                    diff = a_sc - d_sc
                    d_mean = float(diff.mean())
                    sd = float(diff.std(ddof=1)) if confirm_m > 1 else 0.0
                    t_stat = (d_mean / (sd / math.sqrt(confirm_m))) if sd > 1e-9 else (1e9 if d_mean > 0 else 0.0)
                    if d_mean >= 0.5 * min_margin and t_stat >= confirm_t:
                        q_kinds[qi] = ck
                        q_args[qi] = np.uint64(ca)
                        overridden_decisions += 1
                        if is_round:
                            round_overrides += 1
                        else:
                            macro_overrides += 1

            if last_hand is not None:
                x_q = env.observe_subset(q_envs)
                _last_hand_check_subset(last_hand, env, q_envs, x_q, q_kinds, q_args, slot_seed_idx)
            if round_solver is not None:
                round_solver.check_subset(env, q_envs, q_kinds, q_args, slot_seed_idx)

            handle_step_subset(q_envs, q_kinds, q_args, q_leg)
            total_decisions += len(q_envs)

        now = time.time()
        if now - last_log >= 20.0 or finished >= n_runs:
            last_log = now
            wr = 100.0 * won_arr[done_arr].mean() if finished > 0 else 0.0
            ma = float(ante_arr[done_arr].mean()) if finished > 0 else 0.0
            el = now - t0
            rate = finished / max(el, 1e-6)
            avg_pool = total_rollouts / max(1, pool_batches)
            print(
                f"  [{finished:4d}/{n_runs}] WR={wr:5.2f}% ante={ma:.2f} | "
                f"searched={100*searched_decisions/max(1,total_decisions):4.1f}% "
                f"overrides={overridden_decisions} (macro={macro_overrides}, round={round_overrides}) | "
                f"rollouts={total_rollouts:,} (batches={pool_batches}, avg_pool={avg_pool:.0f}) | "
                f"{rate:.2f} runs/s ({el:.0f}s)",
                flush=True,
            )
            if watch is not None:
                w_stats["elapsed"] = el
                w_stats["rate"] = rate
                watch.report(
                    w_stats,
                    done=(finished >= n_runs),
                    extra={
                        "searched_pct": round(100.0 * searched_decisions / max(1, total_decisions), 2),
                        "overrides": overridden_decisions,
                        "rollouts": total_rollouts,
                    },
                )

    dt = time.time() - t0
    survival = [round(float(((ante_arr > a) | won_arr).mean()), 4) for a in range(1, 9)]
    res = {
        "n": n_runs,
        "wins": int(won_arr.sum()),
        "win_rate": float(won_arr.mean()),
        "mean_ante": float(ante_arr.mean()),
        "survival": survival,
        "won": won_arr,
        "ante": ante_arr,
        "seconds": dt,
        "total_decisions": total_decisions,
        "searched_decisions": searched_decisions,
        "stage1_passed": stage1_passed,
        "ply2_expanded": ply2_expanded,
        "ply2_improved": ply2_improved,
        "overridden_decisions": overridden_decisions,
        "macro_overrides": macro_overrides,
        "round_overrides": round_overrides,
        "total_rollouts": total_rollouts,
        "pool_batches": pool_batches,
        "avg_pool_size": total_rollouts / max(1, pool_batches),
    }
    if last_hand is not None:
        res["last_hand"] = {
            "min_ante": last_hand.min_ante,
            "counts": dict(last_hand.counts),
            "games_changed": len(last_hand.changed),
        }
    if round_solver is not None:
        res["round_solver"] = round_solver.summary()
    # Each seed's ending in seed order, so two reports on the same seeds can be set against each other run by run.
    res["won_by_seed"] = "".join("Y" if w else "N" for w in won_arr)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="AlphaBalatro Fair-Play Neural Search")
    p.add_argument("--model", required=True, help="Policy checkpoint (.pt)")
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--base", type=int, default=tp.EXAM_BASE, help="Seed base (5003=EXAM, 9001=EVAL, 912121=reserve)")
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--envs", type=int, default=128)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--micro", type=int, default=1024, help="Max GPU micro-batch size for rollout forward passes")
    p.add_argument("--max-pool", type=int, default=6144, help="Max queued rollout branches before flushing pool")
    p.add_argument("--eval-mode", choices=["rollout", "critic", "hybrid"], default="rollout")
    p.add_argument("--value-source", choices=["blend", "critic", "stage_win"], default="blend")
    p.add_argument("--phases", choices=["macro", "round", "both"], default="both")
    p.add_argument("--min-ante", type=int, default=1, help="Only invoke search at ante >= min_ante")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--shop-depth", type=int, default=1, choices=[1, 2, 3], help="1=1-ply, 2=2-ply, 3=3-ply shop expectimax tree")
    p.add_argument("--m-copies", type=int, default=12, help="CRN fair copies per candidate")
    p.add_argument("--min-prob", type=float, default=0.08, help="Min runner-up prob to trigger search")
    p.add_argument("--min-margin", type=float, default=0.015, help="Min score gain over greedy default to override")
    p.add_argument("--min-t", type=float, default=0.0, help="Min paired CRN t-statistic over M copies to override")
    p.add_argument("--confirm-m", type=int, default=0, help="Optional Stage-2 fresh CRN confirmation copies (0=off)")
    p.add_argument("--confirm-t", type=float, default=1.65, help="Min paired t-stat on Stage-2 fresh copies")
    p.add_argument("--blinds-tiebreak", type=float, default=0.002, help="Per-blind survival tiebreak in rollout mode")
    p.add_argument("--full-from-ante", type=int, default=5, help="In hybrid mode, full rollouts from this ante")
    p.add_argument("--lookahead-blinds", type=int, default=1, help="Blinds to roll forward before critic leaf eval")
    p.add_argument("--lookahead-steps", type=int, default=35, help="Max steps before critic leaf eval")
    p.add_argument("--max-rollout-steps", type=int, default=350, help="Max steps for full-run rollouts")
    p.add_argument("--round-samples", type=int, default=2, help="Extra stochastic samples to propose round alts")
    p.add_argument("--last-hand-from", type=int, default=0, help="Enable exact LastHand solver from this ante (0=off)")
    p.add_argument("--round-solver", type=int, default=0,
                   help="Search every play and discard on fair copies with at most this many hands left (0=off)")
    p.add_argument("--rollout-sample", action="store_true", help="Sample rollout policy instead of greedy")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compare-greedy", action="store_true", help="Run paired greedy zero-search baseline on same seeds")
    p.add_argument("--watch-dir", default="", help="Optional .sync/watch/<job> folder for live localhost:8790 viewer")
    p.add_argument("--extra-critics", default="", help="Comma-separated extra checkpoints whose Disjoint Critics are ensembled")
    p.add_argument("--critic-model", default="", help="Optional separate checkpoint to supply the primary fair-play Disjoint Critic")
    p.add_argument("--ply2-k", type=int, default=2, help="Max Ply-2 shop candidates per deterministic Ply-1 branch (default 2)")
    p.add_argument("--stoch-expectimax", default="none", choices=("none", "macro", "both"),
                   help="True per-copy Stochastic Expectimax via Rust clone_and_step (macro=OpenBooster/Reroll, both=+Round)")
    p.add_argument("--shop-unlock", action="store_true",
                   help="Unlock REROLL/OPEN_BOOSTER/BUY candidates when leaving shop in Ante 8 (>=$5)")
    p.add_argument("--late-m", type=int, default=0,
                   help="Optional higher M copies for exact full-run rollouts at ante >= full_from_ante (e.g. 128)")
    p.add_argument("--late-top-k", type=int, default=0,
                   help="Optional wider top_k at ante >= full_from_ante (e.g. 4)")
    p.add_argument("--out", default="", help="Optional JSON report path")
    a = p.parse_args()

    torch = tp.need_torch()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed)
    device = tp.device_of(torch, False)
    e = tp.engine()
    seeds = tp.eval_seeds(e, a.base, a.runs)

    model, pp, critic, sig_win = load_policy_and_critic(torch, Path(a.model), device)
    if a.critic_model.strip():
        critic, sig_win = load_extra_critic(torch, Path(a.critic_model.strip()), device)
        print(f"  * Primary fair-play critic overridden from: {a.critic_model.strip()} (sig_win={sig_win:.4f})", flush=True)
    critic_bundle = critic
    if a.extra_critics.strip():
        pairs = [(critic if critic is not None else model, sig_win)]
        for ep in [s.strip() for s in a.extra_critics.split(",") if s.strip()]:
            ec, esw = load_extra_critic(torch, Path(ep), device)
            pairs.append((ec, esw))
            print(f"  + Ensemble critic: {ep} (sig_win={esw:.4f})", flush=True)
        critic_bundle = pairs
    print(
        f"Loaded {a.model} (arch={'v2' if getattr(model, 'is_flat', False) else 'v1'}, "
        f"disjoint_critic={'yes' if critic is not None else 'no'}, "
        f"n_critics={len(critic_bundle) if isinstance(critic_bundle, list) else 1}, "
        f"sig_win={sig_win:.4f}, value_source={a.value_source})",
        flush=True,
    )
    print(
        f"Search config: mode={a.eval_mode} phases={a.phases} min_ante={a.min_ante} top_k={a.top_k} "
        f"M={a.m_copies} min_prob={a.min_prob} min_margin={a.min_margin} min_t={a.min_t} "
        f"envs={a.envs} micro={a.micro} max_pool={a.max_pool} last_hand={a.last_hand_from} "
        f"runs={a.runs} base={a.base} stake={a.stake}",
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
        critic_bundle,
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
        confirm_m=a.confirm_m,
        confirm_t=a.confirm_t,
        min_ante=a.min_ante,
        full_from_ante=a.full_from_ante,
        lookahead_blinds=a.lookahead_blinds,
        lookahead_steps=a.lookahead_steps,
        max_rollout_steps=a.max_rollout_steps,
        round_samples=a.round_samples,
        seed_salt=a.seed,
        micro=a.micro,
        max_pool=a.max_pool,
        blinds_tiebreak=a.blinds_tiebreak,
        last_hand_from=a.last_hand_from,
        round_solver_hands=a.round_solver,
        rollout_sample=a.rollout_sample,
        sig_win=sig_win,
        value_source=a.value_source,
        shop_depth=a.shop_depth,
        ply2_k=a.ply2_k,
        stoch_expectimax=a.stoch_expectimax,
        shop_unlock=a.shop_unlock,
        late_m=a.late_m,
        late_top_k=a.late_top_k,
        watch_dir=a.watch_dir,
    )
    lo, hi = wilson_ci95(search_res["wins"], search_res["n"])
    print(
        f"\n=== SEARCH RESULT ===\n"
        f"  SEARCH: {search_res['wins']}/{search_res['n']} = {100*search_res['win_rate']:.2f}% "
        f"(95% CI {100*lo:.2f}%-{100*hi:.2f}%), ante={search_res['mean_ante']:.2f} "
        f"in {search_res['seconds']:.1f}s ({search_res['seconds']/max(1,a.runs):.2f}s/run)\n"
        f"  SURVIVAL A1..A8: {[round(100*x, 1) for x in search_res['survival']]}",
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
