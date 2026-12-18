"""Principled Full-Head KL-Locked Exploration-Floor Awakening for Gold Stake policy.

Zero hardcoded joker, voucher, tarot, tag, or cash-burn heuristics.
Preserves exact Disjoint Critic weights and tight full-head (kind + slot + card) Anchor KL while:
  1. Curing any unconditional RerollBoss logit bias via balanced lethal (<0.45) vs. safe (>=0.70) pairs.
  2. Applying a gentle generic exploration floor ONLY to collapsed legal actions (so PPO + per-token
     `shop_prev_proj` + `--shop-ent-mult` discover true Gold Stake EV organically without human lists):
     - Any affordable Voucher when P(RedeemVoucher) collapsed below floor
     - Any legal BuyAndUse in Shop when collapsed below floor
     - Any legal UseConsumable inside a Pack when collapsed below floor
     - Any full-slot Shop/Pack Joker swap with positive fair-copy score gain (dln > +0.12)
     - Any affordable non-rental Shop Joker (when open slot) whose P(Buy * slot) collapsed near zero
  3. Optionally stamping `--no-move-card` onto the checkpoint config.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))

import train_policy as tp
from balatro_meta import policy_schema as SCHEMA
from balatro_meta.env import VecEnv


def _pack(torch: Any, device: Any, items: list[tuple[Any, ...]], has_slot: bool = False) -> tuple[Any, ...] | None:
    if not items:
        return None
    x = torch.from_numpy(np.stack([it[0] for it in items])).to(device)
    leg = torch.from_numpy(np.stack([it[1] for it in items])).to(device)
    if has_slot:
        sl = torch.tensor([it[2] for it in items], dtype=torch.long, device=device)
        return x, leg, sl
    return x, leg


def _harvest_states(
    torch: Any,
    pp_ref: Any,
    device: Any,
    lay: dict[str, tuple[int, int, int]],
    vkeys: list[str],
    seed: int,
    threads: int,
    no_move_card: bool = False,
) -> dict[str, list[tuple[Any, ...]]]:
    e = tp.engine()
    gs = lay["global"][0]
    ss, sn, sw = lay["shop_row"]
    ps_off, pn_slots, pw_feat = lay["pack"]
    vs_off, vn_slots, vw_feat = lay["shop_vouchers"]
    ls = lay["learner"][0]
    dc_vouch_id = vkeys.index("v_directors_cut") if "v_directors_cut" in vkeys else -1
    v_own_off = lay["vouchers"][0]

    n_envs = 128
    env = VecEnv(n_envs, seed=seed, stake=8, threads=threads, auto=True, skips=True, full_actions=True)
    env.discard_candidates(True)
    env.reject_seeds(tp.eval_seeds(e, tp.EVAL_BASE, 10000) + tp.eval_seeds(e, tp.EXAM_BASE, 2000))
    guard = tp.Guard(n_envs, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=no_move_card)

    buckets: dict[str, list[tuple[Any, ...]]] = {
        "anchors": [],
        "reroll_boss": [],
        "no_reroll_boss": [],
        "any_vouch": [],
        "any_joker": [],
        "swap_shop": [],
        "swap_pack": [],
        "buy_and_use": [],
        "use_in_pack": [],
    }
    rng = np.random.default_rng(seed)

    for _ in range(420):
        obs = env.observe()
        legal = guard.mask(env.legal_kinds())
        phases = env.phases()
        antes = env.antes()
        shop_info = env.shop()
        j_len = np.round(obs[:, gs + SCHEMA.GLOBAL_JOKER_LEN_DIV5] * 5.0).astype(int)
        j_cap = np.round(obs[:, gs + SCHEMA.GLOBAL_JOKER_SLOTS_DIV5] * 5.0).astype(int)

        if len(buckets["anchors"]) < 4000:
            for i in rng.choice(n_envs, size=min(12, n_envs), replace=False):
                buckets["anchors"].append((obs[i].copy(), legal[i].copy()))

        for i in range(n_envs):
            ph, an = int(phases[i]), int(antes[i])
            boss_clear = float(obs[i, ls + SCHEMA.LEARNER_BOSS_CLEAR])
            if ph == 0:
                if legal[i, tp.REROLL_BOSS]:
                    if boss_clear < 0.45 and len(buckets["reroll_boss"]) < 300:
                        buckets["reroll_boss"].append((obs[i].copy(), legal[i].copy()))
                    elif boss_clear >= 0.70 and legal[i, tp.SELECT_BLIND] and len(buckets["no_reroll_boss"]) < 300:
                        buckets["no_reroll_boss"].append((obs[i].copy(), legal[i].copy()))
                elif (
                    dc_vouch_id >= 0
                    and an >= 2
                    and legal[i, tp.SELECT_BLIND]
                    and float(obs[i, gs + SCHEMA.GLOBAL_MONEY_DIV25]) * 25.0 >= 10.0
                ):
                    if boss_clear < 0.40 and len(buckets["reroll_boss"]) < 300:
                        so, sl = obs[i].copy(), legal[i].copy()
                        so[v_own_off + dc_vouch_id] = 1.0
                        so[ls + 24] = 1.0
                        sl[tp.REROLL_BOSS] = True
                        buckets["reroll_boss"].append((so, sl))
                    elif boss_clear >= 0.70 and len(buckets["no_reroll_boss"]) < 300:
                        so, sl = obs[i].copy(), legal[i].copy()
                        so[v_own_off + dc_vouch_id] = 1.0
                        so[ls + 24] = 1.0
                        sl[tp.REROLL_BOSS] = True
                        buckets["no_reroll_boss"].append((so, sl))
            elif ph == 3:
                money = float(shop_info[i, 1])
                # Any affordable voucher (no hardcoded voucher whitelist)
                if legal[i, tp.REDEEM_VOUCHER] and money >= 10.0 and len(buckets["any_vouch"]) < 500:
                    for vs in range(vn_slots):
                        vf = obs[i, vs_off + vs * vw_feat : vs_off + (vs + 1) * vw_feat]
                        if vf[0] > 0.5 and round(float(vf[vw_feat - 1]) * 10.0) <= money:
                            buckets["any_vouch"].append((obs[i].copy(), legal[i].copy(), vs))
                            break
                # Any affordable non-rental joker with open slot (no hardcoded joker whitelist)
                if j_len[i] < j_cap[i] and legal[i, tp.BUY] and len(buckets["any_joker"]) < 500:
                    cand_slots = [
                        sl
                        for sl in range(sn)
                        if obs[i, ss + sl * sw + SCHEMA.ITEM_IS_JOKER] > 0.5
                        and obs[i, ss + sl * sw + 3 + SCHEMA.JOKER_RENTAL] <= 0.5
                        and round(float(obs[i, ss + sl * sw + sw - 1]) * 5.0) <= money
                    ]
                    if cand_slots:
                        sl = int(rng.choice(cand_slots))
                        buckets["any_joker"].append((obs[i].copy(), legal[i].copy(), sl))
                # Full-slot swap purely by fair-copy score gain (dln > +0.12)
                if j_len[i] == j_cap[i] and legal[i, tp.BUY] and len(buckets["swap_shop"]) < 450:
                    best_s, best_dln = -1, 0.12
                    for sl in range(sn):
                        srf = obs[i, ss + sl * sw : ss + (sl + 1) * sw]
                        if srf[SCHEMA.ITEM_IS_JOKER] > 0.5 and srf[SCHEMA.ITEM_JOKER_NEG] <= 0.5:
                            dln = float(obs[i, ls + 14 + 2 * sl])
                            if dln > best_dln:
                                best_dln, best_s = dln, sl
                    if best_s >= 0:
                        buckets["swap_shop"].append((obs[i].copy(), legal[i].copy(), best_s))
                if legal[i, tp.BUY_AND_USE] and len(buckets["buy_and_use"]) < 450:
                    buckets["buy_and_use"].append((obs[i].copy(), legal[i].copy()))
            elif ph == 4:
                if legal[i, tp.USE_CONSUMABLE] and len(buckets["use_in_pack"]) < 300:
                    buckets["use_in_pack"].append((obs[i].copy(), legal[i].copy()))
                if legal[i, tp.PACK_CHOOSE] and j_len[i] == j_cap[i] and len(buckets["swap_pack"]) < 300:
                    best_s, best_dln = -1, 0.15
                    for sl in range(pn_slots):
                        pkf = obs[i, ps_off + sl * pw_feat : ps_off + (sl + 1) * pw_feat]
                        if pkf[SCHEMA.ITEM_IS_JOKER] > 0.5 and pkf[SCHEMA.ITEM_JOKER_NEG] <= 0.5:
                            dln = float(obs[i, ls + 14 + 2 * sl])
                            if dln > best_dln:
                                best_dln, best_s = dln, sl
                    if best_s >= 0:
                        buckets["swap_pack"].append((obs[i].copy(), legal[i].copy(), best_s))

        with torch.no_grad():
            kind, slot, to, cards, _, _ = pp_ref.act(
                torch.from_numpy(obs).to(device), torch.from_numpy(legal).to(device), greedy=False, skip_value=True
            )
        k_np = kind.cpu().numpy()
        a_np = tp.to_moves(k_np, slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())
        _, done, _, refused, _ = env.step(k_np, a_np)
        guard.after(k_np, refused, done)

        if all(
            len(buckets[k]) >= req
            for k, req in (
                ("anchors", 3500),
                ("any_vouch", 350),
                ("any_joker", 350),
                ("swap_shop", 250),
                ("reroll_boss", 250),
                ("no_reroll_boss", 250),
            )
        ):
            break
    return buckets


def _floor_kind_target(torch: Any, ref_model: Any, batch: tuple[Any, ...] | None, k_id: int, floor_p: float) -> Any:
    """Lift P(k_id) up to `floor_p` ONLY on states where the reference policy collapsed below `floor_p`.
    States already above `floor_p` stay bit-identical to `ref_model`."""
    if batch is None:
        return None
    f = torch.nn.functional
    with torch.no_grad():
        _, _, cls = ref_model.encode(batch[0])
        pr = f.softmax(ref_model.kind_logits(cls, batch[1]), dim=-1)
    cur = pr[:, k_id : k_id + 1]
    need = (floor_p - cur).clamp_min(0.0)
    # Rescale the other actions down proportionally so row sums stay exactly 1.0
    other_sum = (1.0 - cur).clamp_min(1e-6)
    scale = (1.0 - (cur + need)) / other_sum
    tgt = pr * scale
    tgt[:, k_id : k_id + 1] = cur + need
    return tgt


def _mix_kind_target(torch: Any, ref_model: Any, batch: tuple[Any, ...] | None, k_id: int, mix: float) -> Any:
    if batch is None:
        return None
    f = torch.nn.functional
    with torch.no_grad():
        _, _, cls = ref_model.encode(batch[0])
        pr = f.softmax(ref_model.kind_logits(cls, batch[1]), dim=-1)
    tgt = (1.0 - mix) * pr
    tgt[:, k_id] += mix
    return tgt


def run_awaken(a: argparse.Namespace) -> None:
    t0 = time.time()
    torch = tp.need_torch()
    f = torch.nn.functional
    device = tp.device_of(torch, cpu=bool(a.cpu))
    e = tp.engine()

    model, ck = tp.load_model(torch, Path(a.src), device)
    if bool(getattr(a, "no_move_card", False)):
        model.set_no_move_card(True)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    pp_ref = tp.Parts(torch, ref_model, value_detached=True)
    pp = tp.Parts(torch, model, value_detached=True)

    lay = tp.layout()
    vkeys = list(getattr(e, "VOUCHER_KEYS", ()))
    print("Harvesting fresh Stake-8 states for clean Exploration-Floor Awakening...", flush=True)
    buckets = _harvest_states(
        torch, pp_ref, device, lay, vkeys, int(a.seed), int(a.threads), no_move_card=bool(getattr(a, "no_move_card", False))
    )
    print(
        f"Harvested ({time.time() - t0:.1f}s): " + ", ".join(f"{k}={len(v)}" for k, v in buckets.items()),
        flush=True,
    )

    b_anch = _pack(torch, device, buckets["anchors"])
    b_rboss = _pack(torch, device, buckets["reroll_boss"])
    b_norboss = _pack(torch, device, buckets["no_reroll_boss"])
    b_vouch = _pack(torch, device, buckets["any_vouch"], has_slot=True)
    b_jok = _pack(torch, device, buckets["any_joker"], has_slot=True)
    b_sw_s = _pack(torch, device, buckets["swap_shop"], has_slot=True)
    b_sw_p = _pack(torch, device, buckets["swap_pack"], has_slot=True)
    b_bau = _pack(torch, device, buckets["buy_and_use"])
    b_upk = _pack(torch, device, buckets["use_in_pack"])
    assert b_anch is not None

    # Precompute full-head reference distributions on anchors (kind + slot + card)
    with torch.no_grad():
        ha_ref, presa_ref, clsa_ref = ref_model.encode(b_anch[0])
        p_anch_ref = f.softmax(ref_model.kind_logits(clsa_ref, b_anch[1]), dim=-1)
        ka_ref = p_anch_ref.argmax(1)
        sla_ref, soka_ref = ref_model.slot_logits(ha_ref, presa_ref, clsa_ref, ka_ref)
        sla_ref, soka_ref = pp_ref.refine_slot_logits(b_anch[0], ka_ref, sla_ref, soka_ref)
        ps_anch_ref = f.softmax(sla_ref, dim=-1)
        span_start, has_slot_t, _ = pp_ref._tables(device)
        has_slot_a = has_slot_t[ka_ref] & soka_ref.any(1)
        st_a = torch.where(has_slot_a, sla_ref.argmax(1), 0)
        slot_a = torch.where(has_slot_a, st_a - span_start[ka_ref], -1)
        slot_tok_a = pp_ref.slot_token(ka_ref, slot_a)
        _, hi_a = pp_ref.lo_hi(ka_ref, b_anch[0], slot_a)
        cand_a = pp_ref.is_candidate(ka_ref, slot_a) & has_slot_a
        has_cards_a = (hi_a > 0) & ~cand_a
        cla_ref, herea_ref = ref_model.card_logits(
            ha_ref, presa_ref, clsa_ref, ka_ref, slot_tok_a, pp_ref.forced(b_anch[0]) & has_cards_a[:, None]
        )
        cla_ref, herea_ref = pp_ref.refine_card_logits(b_anch[0], ka_ref, slot_a, cla_ref, herea_ref)
        has_cards_a = has_cards_a & herea_ref.any(1)
        pc_anch_ref = torch.sigmoid(cla_ref)

    # Targets: balanced RerollBoss cure + generic exploration floors (zero hardcoded item lists!)
    tgt_rboss = _floor_kind_target(torch, ref_model, b_rboss, tp.REROLL_BOSS, 0.30)
    tgt_norboss = _mix_kind_target(torch, ref_model, b_norboss, tp.SELECT_BLIND, 0.95)
    tgt_vouch = _floor_kind_target(torch, ref_model, b_vouch, tp.REDEEM_VOUCHER, 0.14)
    tgt_jok = _floor_kind_target(torch, ref_model, b_jok, tp.BUY, 0.14)
    tgt_sw_s = _floor_kind_target(torch, ref_model, b_sw_s, tp.BUY, 0.16)
    tgt_sw_p = _floor_kind_target(torch, ref_model, b_sw_p, tp.PACK_CHOOSE, 0.16)
    tgt_bau = _floor_kind_target(torch, ref_model, b_bau, tp.BUY_AND_USE, 0.14)
    tgt_upk = _floor_kind_target(torch, ref_model, b_upk, tp.USE_CONSUMABLE, 0.14)

    def report(tag: str) -> None:
        model.eval()
        with torch.no_grad():
            _, _, cls_a = model.encode(b_anch[0])
            logp_a = f.log_softmax(model.kind_logits(cls_a, b_anch[1]), dim=-1)
            kl_a = float((p_anch_ref * (p_anch_ref.clamp_min(1e-9).log() - logp_a)).sum(-1).mean().item())

            def kp(batch: tuple[Any, ...] | None, k_id: int) -> float:
                if batch is None:
                    return float("nan")
                _, _, cls = model.encode(batch[0])
                return float(f.softmax(model.kind_logits(cls, batch[1]), dim=-1)[:, k_id].mean().item())

            def ksp(batch: tuple[Any, ...] | None, k_id: int, g_name: str) -> float:
                if batch is None:
                    return float("nan")
                h, pres, cls = model.encode(batch[0])
                pk = f.softmax(model.kind_logits(cls, batch[1]), dim=-1)[:, k_id]
                kt = torch.full((batch[0].shape[0],), k_id, dtype=torch.long, device=device)
                sl_l, sok = model.slot_logits(h, pres, cls, kt)
                sl_l, _ = pp.refine_slot_logits(batch[0], kt, sl_l, sok)
                ps = f.softmax(sl_l, dim=-1)
                tok = model.spans[g_name][0] + batch[2]
                return float((pk * ps.gather(1, tok[:, None]).squeeze(1)).mean().item())

            print(
                f"  [{tag:6s}] anchor_KL={kl_a:.5f} | "
                f"P(Reroll@Lethal)={kp(b_rboss, tp.REROLL_BOSS):.3f} | "
                f"P(Reroll@Safe)={kp(b_norboss, tp.REROLL_BOSS):.3f} | "
                f"P(AnyVouch)={ksp(b_vouch, tp.REDEEM_VOUCHER, 'shop_vouchers'):.3f} | "
                f"P(AnyJoker)={ksp(b_jok, tp.BUY, 'shop_row'):.3f} | "
                f"P(SwapShop)={ksp(b_sw_s, tp.BUY, 'shop_row'):.3f} | "
                f"P(SwapPack)={ksp(b_sw_p, tp.PACK_CHOOSE, 'pack'):.3f} | "
                f"P(BuyAndUse)={kp(b_bau, tp.BUY_AND_USE):.3f} | "
                f"P(UseInPack)={kp(b_upk, tp.USE_CONSUMABLE):.3f}",
                flush=True,
            )

    report("BEFORE")
    opt = torch.optim.Adam(model.parameters(), lr=float(a.lr), eps=1e-5)
    model.train()
    n_anch = int(b_anch[0].shape[0])

    def step_term(
        batch: tuple[Any, ...] | None,
        tgt: Any,
        k_id: int | None = None,
        g_name: str | None = None,
        kw: float = 0.8,
        sw: float = 0.0,
        slot_floor: float = 0.10,
    ) -> None:
        if batch is None or tgt is None:
            return
        m = int(batch[0].shape[0])
        sel = torch.randint(0, m, (min(m, 96),), device=device) if m > 96 else None
        bx = batch[0][sel] if sel is not None else batch[0]
        bleg = batch[1][sel] if sel is not None else batch[1]
        btgt = tgt[sel] if sel is not None else tgt
        bsl = (batch[2][sel] if sel is not None else batch[2]) if len(batch) > 2 else None
        h, pres, cls = model.encode(bx)
        lp = f.log_softmax(model.kind_logits(cls, bleg), dim=-1)
        loss = kw * (-(btgt * lp).sum(-1).mean())
        if g_name is not None and bsl is not None and k_id is not None and sw > 0.0:
            kt = torch.full((bx.shape[0],), k_id, dtype=torch.long, device=device)
            sl_l, sok = model.slot_logits(h, pres, cls, kt)
            sl_l, sok = pp.refine_slot_logits(bx, kt, sl_l, sok)
            tok = model.spans[g_name][0] + bsl
            valid = sok.gather(1, tok[:, None]).squeeze(1)
            if valid.any():
                # Gentle exploration floor on collapsed slot probs only (never distorts already-active slots!)
                ps_cur = f.softmax(sl_l[valid].detach(), dim=-1)
                p_tok = ps_cur.gather(1, tok[valid, None]).squeeze(1)
                cold = p_tok < slot_floor
                if cold.any():
                    lps = f.log_softmax(sl_l[valid][cold], dim=-1)
                    loss = loss + sw * (-lps.gather(1, tok[valid][cold, None]).squeeze(1).mean())
        loss.backward()

    for _ in range(int(a.steps)):
        opt.zero_grad(set_to_none=True)
        idx_a = torch.randint(0, n_anch, (128,), device=device)
        xa, lega = b_anch[0][idx_a], b_anch[1][idx_a]
        ha, presa, clsa = model.encode(xa)
        logp_a = f.log_softmax(model.kind_logits(clsa, lega), dim=-1)
        pa_ref = p_anch_ref[idx_a]
        loss_kl = (pa_ref * (pa_ref.clamp_min(1e-9).log() - logp_a)).sum(-1).mean()
        hs_m = has_slot_a[idx_a]
        if hs_m.any():
            sl_a, _ = model.slot_logits(ha[hs_m], presa[hs_m], clsa[hs_m], ka_ref[idx_a][hs_m])
            sl_a, _ = pp.refine_slot_logits(xa[hs_m], ka_ref[idx_a][hs_m], sl_a, soka_ref[idx_a][hs_m])
            lps_a = f.log_softmax(sl_a, dim=-1)
            ps_r = ps_anch_ref[idx_a][hs_m]
            loss_kl = loss_kl + (ps_r * (ps_r.clamp_min(1e-9).log() - lps_a)).sum(-1).mean()
        hc_m = has_cards_a[idx_a]
        if hc_m.any():
            cl_a, _ = model.card_logits(
                ha[hc_m], presa[hc_m], clsa[hc_m], ka_ref[idx_a][hc_m], slot_tok_a[idx_a][hc_m], pp.forced(xa[hc_m])
            )
            cl_a, h_a = pp.refine_card_logits(
                xa[hc_m], ka_ref[idx_a][hc_m], slot_a[idx_a][hc_m], cl_a, herea_ref[idx_a][hc_m]
            )
            p_c = torch.sigmoid(cl_a).clamp(1e-6, 1.0 - 1e-6)
            pr_c = pc_anch_ref[idx_a][hc_m].clamp(1e-6, 1.0 - 1e-6)
            kl_c = pr_c * (pr_c.log() - p_c.log()) + (1.0 - pr_c) * ((1.0 - pr_c).log() - (1.0 - p_c).log())
            loss_kl = loss_kl + (kl_c * h_a.float()).sum(-1).mean() / 4.0
        (float(a.kl_weight) * loss_kl).backward()

        step_term(b_rboss, tgt_rboss, tp.REROLL_BOSS, None, kw=0.9, sw=0.0)
        step_term(b_norboss, tgt_norboss, tp.SELECT_BLIND, None, kw=2.0, sw=0.0)
        step_term(b_vouch, tgt_vouch, tp.REDEEM_VOUCHER, "shop_vouchers", kw=0.9, sw=0.20, slot_floor=0.15)
        step_term(b_jok, tgt_jok, tp.BUY, "shop_row", kw=0.6, sw=0.15, slot_floor=0.08)
        step_term(b_sw_s, tgt_sw_s, tp.BUY, "shop_row", kw=0.8, sw=0.25, slot_floor=0.15)
        step_term(b_sw_p, tgt_sw_p, tp.PACK_CHOOSE, "pack", kw=0.8, sw=0.25, slot_floor=0.15)
        step_term(b_bau, tgt_bau, tp.BUY_AND_USE, None, kw=0.6, sw=0.0)
        step_term(b_upk, tgt_upk, tp.USE_CONSUMABLE, None, kw=0.6, sw=0.0)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    report("AFTER")
    out_ck = dict(ck)
    out_ck["cfg"] = dict(model.cfg)
    out_ck["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    dst = Path(a.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, dst)
    print(f"Saved awakened checkpoint -> {dst} ({time.time() - t0:.1f}s total)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean Exploration-Floor Awakening for Balatro Gold Stake policy.")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--steps", type=int, default=90)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl-weight", type=float, default=140.0)
    ap.add_argument("--seed", type=int, default=777456)
    ap.add_argument("--no-move-card", action="store_true", help="Disable MoveCard on the awakened checkpoint.")
    run_awaken(ap.parse_args())


if __name__ == "__main__":
    main()
