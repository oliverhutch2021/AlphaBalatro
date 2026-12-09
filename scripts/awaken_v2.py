"""Full-head KL-locked Awakening v4 targeting Macro Gold Stake leaks.

Preserves low full-head (kind + slot + card) Anchor KL and exact Disjoint Critic weights while
awakening exploration probability on:
  1. Severely underbought Macro Vouchers (Director's Cut, Retcon, Telescope, Observatory, Reroll Glut,
     Tarot Merchant/Tycoon, Crystal Ball, Seed Money, Wasteful, Reroll Surplus, Hone) via dedicated bucket
  2. Emergency Cash Burn / Panic Spend (Ante 4-8 with >=$18 & boss_clear < 0.75, Ante 8 before Boss
     with >=$10, Ante 1-3 with <=2 jokers or next_clear < 0.85 & >=$12)
  3. Full-slot Atomic SwapJoker upgrades (Shop/Pack joker with fair-copy delta_ln >= +0.12)
  4. Ante 1 $0-payout Small Blind EV-verified Tag Skips (Holographic 36%, Economy 38%, Investment 31%,
     Charm 29%) AND actively de-awakening Ante 1 trap skips (Coupon 13%, Polychrome 15%, Foil 16%)
  5. Lethal-boss RerollBoss (when Director's Cut/Retcon owned & boss_clear < 0.50)
  6. Permanent `--no-move-card` flag to eliminate 16-step MoveCard infinite loops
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

# TagKind::ALL indices:
# Proven 10k-seed A1 winners: 4=Holographic (21-22%), 6=Investment (29.8%), 10=Charm (19-20%)
A1_GOOD_TAG_IDS: frozenset[int] = frozenset({4, 6, 10})
# Proven 10k-seed A1 traps: 3=Foil (16.0%), 23=Economy (14.9% — $4->$8 skips a whole shop!)
A1_TRAP_TAG_IDS: frozenset[int] = frozenset({3, 23})
# Severely underbought high-WR macro vouchers get their own dedicated awakening bucket
COLD_MACRO_VOUCHERS: frozenset[str] = frozenset({
    "v_directors_cut",
    "v_retcon",
    "v_telescope",
    "v_observatory",
    "v_reroll_glut",
    "v_tarot_merchant",
    "v_tarot_tycoon",
    "v_crystal_ball",
    "v_hone",
    "v_seed_money",
    "v_wasteful",
    "v_reroll_surplus",
})
S_TIER_VOUCHERS: frozenset[str] = frozenset({
    "v_wasteful",
    "v_grabber",
    "v_telescope",
    "v_overstock",
    "v_reroll_surplus",
    "v_crystal_ball",
    "v_directors_cut",
    "v_retcon",
    "v_hone",
    "v_reroll_glut",
    "v_observatory",
    "v_money_tree",
    "v_seed_money",
    "v_paint_brush",
    "v_nacho_tong",
    "v_recyclomancy",
    "v_liquidation",
    "v_overstock_plus",
    "v_tarot_merchant",
    "v_tarot_tycoon",
})
SEAL_SPECTRALS: frozenset[str] = frozenset({"c_trance", "c_medium", "c_deja_vu", "c_talisman"})
STIER_KEEP_TAROTS: frozenset[str] = frozenset({
    "c_death",
    "c_hanged_man",
    "c_chariot",
    "c_justice",
    "c_strength",
    "c_empress",
    "c_heirophant",
    "c_magician",
    "c_devil",
    "c_lovers",
    "c_sun",
    "c_moon",
    "c_star",
    "c_world",
    "c_tower",
    "c_cryptid",
    "c_deja_vu",
    "c_trance",
    "c_medium",
    "c_talisman",
    "c_aura",
})
UNDERBOUGHT_S_JOKERS: frozenset[str] = frozenset({
    "j_blueprint",
    "j_brainstorm",
    "j_photograph",
    "j_hanging_chad",
    "j_ride_the_bus",
    "j_burnt",
    "j_dna",
    "j_square",
    "j_campfire",
    "j_wee",
    "j_drivers_license",
    "j_vampire",
    "j_madness",
    "j_satellite",
    "j_dusk",
    "j_mime",
    "j_invisible",
    "j_marble",
    "j_diet_cola",
    "j_hiker",
    "j_astronomer",
    "j_four_fingers",
    "j_luchador",
    "j_trading",
    "j_glass",
    "j_lucky_cat",
    "j_obelisk",
    "j_ancient",
    "j_arrowhead",
    "j_onyx_agate",
    "j_hit_the_road",
    "j_scary_face",
    "j_bloodstone",
    "j_rough_gem",
    "j_steel_joker",
    "j_trio",
    "j_family",
    "j_order",
    "j_acrobat",
    "j_card_sharp",
    "j_blackboard",
    "j_constellation",
    "j_hologram",
    "j_reserved_parking",
    "j_sock_and_buskin",
    "j_sixth_sense",
})
SPEND_KINDS: tuple[int, ...] = (tp.BUY, tp.OPEN_BOOSTER, tp.REDEEM_VOUCHER, tp.REROLL)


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
    jw = lay["jokers"][2]
    ss, sn, sw = lay["shop_row"]
    ps_off, pn_slots, pw_feat = lay["pack"]
    vs_off, vn_slots, vw_feat = lay["shop_vouchers"]
    ls = lay["learner"][0]
    tag0_off = gs + 98
    ckeys = list(getattr(e, "CONSUMABLE_KEYS", ()))
    jkeys = list(getattr(e, "JOKER_KEYS", ()))
    n_cons = len(ckeys)
    card_off_in_item = 4 + jw + n_cons
    seal_spec_ids = {i for i, k in enumerate(ckeys) if k in SEAL_SPECTRALS}
    stier_tarot_ids = {i for i, k in enumerate(ckeys) if k in STIER_KEEP_TAROTS}
    s_joker_toks = {2 + i for i, k in enumerate(jkeys) if k in UNDERBOUGHT_S_JOKERS}
    bull_bs_toks = {2 + i for i, k in enumerate(jkeys) if k in ("j_bull", "j_bootstraps")}
    campfire_tok = next((2 + i for i, k in enumerate(jkeys) if k == "j_campfire"), -1)
    vagabond_tok = next((2 + i for i, k in enumerate(jkeys) if k == "j_vagabond"), -1)
    j_off, j_slots, _ = lay["jokers"]
    c_off, c_slots, c_w = lay["consumables"]
    s_vouch_ids = {i for i, k in enumerate(vkeys) if k in S_TIER_VOUCHERS}
    cold_vouch_ids = {i for i, k in enumerate(vkeys) if k in COLD_MACRO_VOUCHERS}

    n_envs = 128
    env = VecEnv(n_envs, seed=seed, stake=8, threads=threads, auto=True, skips=True, full_actions=True)
    env.discard_candidates(True)
    env.reject_seeds(tp.eval_seeds(e, tp.EVAL_BASE, 10000) + tp.eval_seeds(e, tp.EXAM_BASE, 2000))
    guard = tp.Guard(n_envs, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=no_move_card)

    buckets: dict[str, list[tuple[Any, ...]]] = {
        "anchors": [],
        "skip": [],
        "no_skip": [],
        "swap_shop": [],
        "swap_pack": [],
        "vouch": [],
        "vouch_cold": [],
        "cash_burn": [],
        "reroll_boss": [],
        "no_reroll_boss": [],
        "pack_seal": [],
        "s_joker": [],
        "buy_and_use": [],
        "use_in_pack": [],
        "keep_tarot": [],
    }
    dc_vouch_id = vkeys.index("v_directors_cut") if "v_directors_cut" in vkeys else -1
    v_own_off = lay["vouchers"][0]
    blinds = np.zeros(n_envs, dtype=np.int32)
    rng = np.random.default_rng(seed)

    for _ in range(480):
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
            next_clear = float(obs[i, ls + 2])
            boss_clear = float(obs[i, ls + 4])
            if ph == 0:
                if an == 1 and blinds[i] == 0 and legal[i, tp.SKIP_BLIND]:
                    tvec = obs[i, tag0_off : tag0_off + 24]
                    if tvec.max() > 0.5:
                        tid = int(np.argmax(tvec))
                        if tid in A1_GOOD_TAG_IDS and len(buckets["skip"]) < 400:
                            buckets["skip"].append((obs[i].copy(), legal[i].copy()))
                        elif tid in A1_TRAP_TAG_IDS and legal[i, tp.SELECT_BLIND] and len(buckets["no_skip"]) < 400:
                            buckets["no_skip"].append((obs[i].copy(), legal[i].copy()))
                if legal[i, tp.REROLL_BOSS]:
                    if boss_clear < 0.45 and len(buckets["reroll_boss"]) < 250:
                        buckets["reroll_boss"].append((obs[i].copy(), legal[i].copy()))
                    elif boss_clear >= 0.65 and legal[i, tp.SELECT_BLIND] and len(buckets["no_reroll_boss"]) < 250:
                        buckets["no_reroll_boss"].append((obs[i].copy(), legal[i].copy()))
                elif dc_vouch_id >= 0 and an >= 2 and legal[i, tp.SELECT_BLIND] and float(obs[i, gs + SCHEMA.GLOBAL_MONEY_DIV25]) * 25.0 >= 10.0:
                    # Synthesize balanced positive/negative RerollBoss pairs from real BlindSelect states so
                    # RerollBoss learns to fire ONLY on dangerous bosses (<0.45) and NEVER on safe bosses (>=0.65).
                    if boss_clear < 0.40 and len(buckets["reroll_boss"]) < 250:
                        so, sl = obs[i].copy(), legal[i].copy()
                        so[v_own_off + dc_vouch_id] = 1.0
                        so[ls + 24] = 1.0
                        sl[tp.REROLL_BOSS] = True
                        buckets["reroll_boss"].append((so, sl))
                    elif boss_clear >= 0.70 and len(buckets["no_reroll_boss"]) < 250:
                        so, sl = obs[i].copy(), legal[i].copy()
                        so[v_own_off + dc_vouch_id] = 1.0
                        so[ls + 24] = 1.0
                        sl[tp.REROLL_BOSS] = True
                        buckets["no_reroll_boss"].append((so, sl))
            elif ph == 3:
                money = float(shop_info[i, 1])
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
                has_afford_svouch = False
                if legal[i, tp.REDEEM_VOUCHER] and money >= 10.0:
                    for vs in range(vn_slots):
                        vf = obs[i, vs_off + vs * vw_feat : vs_off + (vs + 1) * vw_feat]
                        if vf[0] > 0.5:
                            voh = vf[1 : 1 + len(vkeys)]
                            vid = int(np.argmax(voh)) if voh.max() > 0.5 else -1
                            if vid in s_vouch_ids:
                                has_afford_svouch = True
                            if vid in cold_vouch_ids and an >= 2 and money >= 16.0 and len(buckets["vouch_cold"]) < 500:
                                buckets["vouch_cold"].append((obs[i].copy(), legal[i].copy(), vs))
                                break
                            if vid in s_vouch_ids and money >= 14.0 and len(buckets["vouch"]) < 400:
                                buckets["vouch"].append((obs[i].copy(), legal[i].copy(), vs))
                                break
                if j_len[i] < j_cap[i] and legal[i, tp.BUY] and len(buckets["s_joker"]) < 300:
                    for sl in range(sn):
                        srf = obs[i, ss + sl * sw : ss + (sl + 1) * sw]
                        if srf[SCHEMA.ITEM_IS_JOKER] > 0.5 and round(float(srf[sw - 1]) * 5.0) <= money:
                            jtok = round(float(srf[3 + SCHEMA.JOKER_ID_SCALAR]) * (len(jkeys) + 2))
                            if jtok in s_joker_toks and srf[3 + SCHEMA.JOKER_RENTAL] <= 0.5:
                                buckets["s_joker"].append((obs[i].copy(), legal[i].copy(), sl))
                                break
                c_held = sum(1 for cs_i in range(c_slots) if obs[i, c_off + cs_i * c_w] > 0.5)
                c_cap = int(round(float(obs[i, gs + SCHEMA.GLOBAL_CONS_SLOTS_DIV2]) * 2.0))
                if legal[i, tp.BUY_AND_USE] and (money >= 12.0 or (c_held >= max(c_cap, 1) and money >= 3.0)) and len(buckets["buy_and_use"]) < 500:
                    buckets["buy_and_use"].append((obs[i].copy(), legal[i].copy()))
                if legal[i, tp.SELL_CONSUMABLE] and money >= 3.0 and len(buckets["keep_tarot"]) < 400:
                    has_camp = False
                    if campfire_tok >= 0:
                        for js in range(j_slots):
                            jf = obs[i, j_off + js * jw : j_off + (js + 1) * jw]
                            if jf[0] > 0.5 and round(float(jf[SCHEMA.JOKER_ID_SCALAR]) * (len(jkeys) + 2)) == campfire_tok:
                                has_camp = True
                                break
                    if not has_camp:
                        has_stier = False
                        for cs_i in range(c_slots):
                            cf = obs[i, c_off + cs_i * c_w : c_off + (cs_i + 1) * c_w]
                            if cf[0] > 0.5 and n_cons > 0:
                                coh = cf[1 : 1 + n_cons]
                                if coh.max() > 0.5 and int(np.argmax(coh)) in stier_tarot_ids:
                                    has_stier = True
                                    break
                        if has_stier:
                            buckets["keep_tarot"].append((obs[i].copy(), legal[i].copy()))
                can_spend = any(bool(legal[i, k]) for k in SPEND_KINDS)
                has_bull_bs = False
                has_vagabond = False
                for js in range(j_slots):
                    jf = obs[i, j_off + js * jw : j_off + (js + 1) * jw]
                    if jf[0] > 0.5:
                        jtok_h = round(float(jf[SCHEMA.JOKER_ID_SCALAR]) * (len(jkeys) + 2))
                        if jtok_h in bull_bs_toks:
                            has_bull_bs = True
                        if jtok_h == vagabond_tok:
                            has_vagabond = True
                late_burn = an >= 4 and not has_bull_bs and money >= 22.0 and boss_clear < 0.65
                # Above interest cap ($38+ without Bull/Bootstraps) on Antes 4-7 with <85% boss clear:
                # excess dollars earn $0 extra interest and should buy upgrades/rerolls!
                excess_burn = an >= 4 and an <= 7 and not has_bull_bs and money >= 38.0 and boss_clear < 0.85
                early_burn = an <= 3 and money >= 16.0 and j_len[i] < j_cap[i] and next_clear < 0.65
                ante8_burn = an == 8 and not has_bull_bs and money >= 12.0 and boss_clear < 0.99
                vagabond_burn = has_vagabond and 5.0 <= money <= 14.0
                if (
                    legal[i, tp.LEAVE_SHOP]
                    and can_spend
                    and not has_afford_svouch
                    and (late_burn or excess_burn or early_burn or ante8_burn or vagabond_burn)
                    and len(buckets["cash_burn"]) < 600
                ):
                    buckets["cash_burn"].append((obs[i].copy(), legal[i].copy()))
            elif ph == 4:
                if legal[i, tp.USE_CONSUMABLE] and len(buckets["use_in_pack"]) < 300:
                    buckets["use_in_pack"].append((obs[i].copy(), legal[i].copy()))
                if legal[i, tp.PACK_CHOOSE]:
                    if j_len[i] == j_cap[i] and len(buckets["swap_pack"]) < 300:
                        best_s, best_dln = -1, 0.15
                        for sl in range(pn_slots):
                            pkf = obs[i, ps_off + sl * pw_feat : ps_off + (sl + 1) * pw_feat]
                            if pkf[SCHEMA.ITEM_IS_JOKER] > 0.5 and pkf[SCHEMA.ITEM_JOKER_NEG] <= 0.5:
                                dln = float(obs[i, ls + 14 + 2 * sl])
                                if dln > best_dln:
                                    best_dln, best_s = dln, sl
                        if best_s >= 0:
                            buckets["swap_pack"].append((obs[i].copy(), legal[i].copy(), best_s))
                    if len(buckets["pack_seal"]) < 400:
                        for sl in range(pn_slots):
                            pkf = obs[i, ps_off + sl * pw_feat : ps_off + (sl + 1) * pw_feat]
                            is_std_seal = (
                                pkf[SCHEMA.ITEM_IS_CARD] > 0.5
                                and pkf[card_off_in_item + 33 : card_off_in_item + 37].max() > 0.5
                            )
                            is_spec_seal = False
                            if pkf[SCHEMA.ITEM_IS_CONS] > 0.5 and n_cons > 0:
                                coh = pkf[3 + jw : 3 + jw + n_cons]
                                is_spec_seal = coh.max() > 0.5 and int(np.argmax(coh)) in seal_spec_ids
                            if is_std_seal or is_spec_seal:
                                buckets["pack_seal"].append((obs[i].copy(), legal[i].copy(), sl))
                                break

        with torch.no_grad():
            kind, slot, to, cards, _, _ = pp_ref.act(
                torch.from_numpy(obs).to(device), torch.from_numpy(legal).to(device), greedy=False, skip_value=True
            )
        k_np = kind.cpu().numpy()
        a_np = tp.to_moves(k_np, slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())
        _, done, _, refused, _ = env.step(k_np, a_np)
        blinds = np.where(done, 0, blinds + env.cleared.astype(np.int32))
        guard.after(k_np, refused, done)

        if all(
            len(buckets[k]) >= req
            for k, req in (("anchors", 3500), ("skip", 300), ("swap_shop", 250), ("vouch", 300), ("cash_burn", 350))
        ):
            break
    return buckets


def _build_cash_burn_target(torch: Any, ref_model: Any, batch: tuple[Any, ...] | None, shift: float = 0.30) -> Any:
    """Shift `shift` of LeaveShop probability mass onto legal spending actions proportionally."""
    if batch is None:
        return None
    f = torch.nn.functional
    with torch.no_grad():
        _, _, cls = ref_model.encode(batch[0])
        pr = f.softmax(ref_model.kind_logits(cls, batch[1]), dim=-1)
    spend_mask = torch.zeros_like(batch[1])
    for k in SPEND_KINDS:
        spend_mask[:, k] = batch[1][:, k]
    spend_p = pr * spend_mask.float()
    spend_sum = spend_p.sum(1, keepdim=True)
    # If ref puts ~0 on spend actions, distribute uniformly across legal spend actions
    spend_w = torch.where(
        spend_sum > 1e-4,
        spend_p / spend_sum.clamp_min(1e-6),
        spend_mask.float() / spend_mask.float().sum(1, keepdim=True).clamp_min(1.0),
    )
    take = pr[:, tp.LEAVE_SHOP : tp.LEAVE_SHOP + 1] * shift
    tgt = pr.clone()
    tgt[:, tp.LEAVE_SHOP : tp.LEAVE_SHOP + 1] = tgt[:, tp.LEAVE_SHOP : tp.LEAVE_SHOP + 1] - take
    tgt = tgt + take * spend_w
    return tgt


def _build_keep_tarot_target(torch: Any, ref_model: Any, batch: tuple[Any, ...] | None, shift: float = 0.50) -> Any:
    """Shift `shift` of Shop SellConsumable probability mass on S-tier Tarots onto other legal actions."""
    if batch is None:
        return None
    f = torch.nn.functional
    with torch.no_grad():
        _, _, cls = ref_model.encode(batch[0])
        pr = f.softmax(ref_model.kind_logits(cls, batch[1]), dim=-1)
    other_mask = batch[1].clone()
    other_mask[:, tp.SELL_CONSUMABLE] = False
    other_p = pr * other_mask.float()
    other_sum = other_p.sum(1, keepdim=True)
    other_w = torch.where(
        other_sum > 1e-4,
        other_p / other_sum.clamp_min(1e-6),
        other_mask.float() / other_mask.float().sum(1, keepdim=True).clamp_min(1.0),
    )
    take = pr[:, tp.SELL_CONSUMABLE : tp.SELL_CONSUMABLE + 1] * shift
    tgt = pr.clone()
    tgt[:, tp.SELL_CONSUMABLE : tp.SELL_CONSUMABLE + 1] = tgt[:, tp.SELL_CONSUMABLE : tp.SELL_CONSUMABLE + 1] - take
    tgt = tgt + take * other_w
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
    print("Harvesting fresh Stake-8 training states for Awakening v4...", flush=True)
    buckets = _harvest_states(
        torch, pp_ref, device, lay, vkeys, int(a.seed), int(a.threads), no_move_card=bool(getattr(a, "no_move_card", False))
    )
    print(
        f"Harvested ({time.time() - t0:.1f}s): "
        + ", ".join(f"{k}={len(v)}" for k, v in buckets.items()),
        flush=True,
    )

    b_anch = _pack(torch, device, buckets["anchors"])
    b_skip = _pack(torch, device, buckets["skip"])
    b_noskip = _pack(torch, device, buckets["no_skip"])
    b_sw_s = _pack(torch, device, buckets["swap_shop"], has_slot=True)
    b_sw_p = _pack(torch, device, buckets["swap_pack"], has_slot=True)
    b_vouch = _pack(torch, device, buckets["vouch"], has_slot=True)
    b_vcold = _pack(torch, device, buckets["vouch_cold"], has_slot=True)
    b_burn = _pack(torch, device, buckets["cash_burn"])
    b_rboss = _pack(torch, device, buckets["reroll_boss"])
    b_norboss = _pack(torch, device, buckets["no_reroll_boss"])
    b_pseal = _pack(torch, device, buckets["pack_seal"], has_slot=True)
    b_sjok = _pack(torch, device, buckets["s_joker"], has_slot=True)
    b_bau = _pack(torch, device, buckets["buy_and_use"])
    b_upk = _pack(torch, device, buckets["use_in_pack"])
    b_ktarot = _pack(torch, device, buckets["keep_tarot"])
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

    def ref_mix(batch: tuple[Any, ...] | None, k_id: int, mix: float = 0.20) -> Any:
        if batch is None:
            return None
        with torch.no_grad():
            _, _, cls = ref_model.encode(batch[0])
            pr = f.softmax(ref_model.kind_logits(cls, batch[1]), dim=-1)
        tgt = (1.0 - mix) * pr
        tgt[:, k_id] += mix
        return tgt

    tgt_skip = ref_mix(b_skip, tp.SKIP_BLIND, 0.20)
    tgt_noskip = ref_mix(b_noskip, tp.SELECT_BLIND, 0.70)
    tgt_sw_s = ref_mix(b_sw_s, tp.BUY, 0.20)
    tgt_sw_p = ref_mix(b_sw_p, tp.PACK_CHOOSE, 0.20)
    tgt_vouch = ref_mix(b_vouch, tp.REDEEM_VOUCHER, 0.20)
    tgt_vcold = ref_mix(b_vcold, tp.REDEEM_VOUCHER, 0.40)
    tgt_burn = _build_cash_burn_target(torch, ref_model, b_burn, 0.30)
    tgt_rboss = ref_mix(b_rboss, tp.REROLL_BOSS, 0.35)
    tgt_norboss = ref_mix(b_norboss, tp.SELECT_BLIND, 0.95)
    tgt_pseal = ref_mix(b_pseal, tp.PACK_CHOOSE, 0.20)
    tgt_sjok = ref_mix(b_sjok, tp.BUY, 0.25)
    tgt_bau = ref_mix(b_bau, tp.BUY_AND_USE, 0.25)
    tgt_upk = ref_mix(b_upk, tp.USE_CONSUMABLE, 0.20)
    tgt_ktarot = _build_keep_tarot_target(torch, ref_model, b_ktarot, 0.65)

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
                f"  [{tag:6s}] anchor_KL={kl_a:.5f} | P(A1_Skip)={kp(b_skip, tp.SKIP_BLIND):.3f} | "
                f"P(A1_TrapSkip)={kp(b_noskip, tp.SKIP_BLIND):.3f} | "
                f"P(SwapShop)={ksp(b_sw_s, tp.BUY, 'shop_row'):.3f} | "
                f"P(SwapPack)={ksp(b_sw_p, tp.PACK_CHOOSE, 'pack'):.3f} | "
                f"P(ColdVouch)={ksp(b_vcold, tp.REDEEM_VOUCHER, 'shop_vouchers'):.3f} | "
                f"P(SVouch)={ksp(b_vouch, tp.REDEEM_VOUCHER, 'shop_vouchers'):.3f} | "
                f"P(Leave@Burn)={kp(b_burn, tp.LEAVE_SHOP):.3f} | "
                f"P(PackSeal)={ksp(b_pseal, tp.PACK_CHOOSE, 'pack'):.3f} | "
                f"P(SJoker)={ksp(b_sjok, tp.BUY, 'shop_row'):.3f} | "
                f"P(BuyAndUse)={kp(b_bau, tp.BUY_AND_USE):.3f} | "
                f"P(UseInPack)={kp(b_upk, tp.USE_CONSUMABLE):.3f} | "
                f"P(SellSTier)={kp(b_ktarot, tp.SELL_CONSUMABLE):.3f} | "
                f"P(RerollBoss@Lethal)={kp(b_rboss, tp.REROLL_BOSS):.3f} | "
                f"P(RerollBoss@Safe)={kp(b_norboss, tp.REROLL_BOSS):.3f}",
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
        sw: float = 0.35,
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
        if g_name is not None and bsl is not None and k_id is not None:
            kt = torch.full((bx.shape[0],), k_id, dtype=torch.long, device=device)
            sl_l, sok = model.slot_logits(h, pres, cls, kt)
            sl_l, sok = pp.refine_slot_logits(bx, kt, sl_l, sok)
            tok = model.spans[g_name][0] + bsl
            valid = sok.gather(1, tok[:, None]).squeeze(1)
            if valid.any():
                lps = f.log_softmax(sl_l[valid], dim=-1)
                loss = loss + sw * (-lps.gather(1, tok[valid, None]).squeeze(1).mean())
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

        step_term(b_skip, tgt_skip, tp.SKIP_BLIND, None, 0.8, 0.0)
        step_term(b_noskip, tgt_noskip, tp.SELECT_BLIND, None, 1.2, 0.0)
        step_term(b_sw_s, tgt_sw_s, tp.BUY, "shop_row", 0.8, 0.35)
        step_term(b_sw_p, tgt_sw_p, tp.PACK_CHOOSE, "pack", 0.8, 0.35)
        step_term(b_vouch, tgt_vouch, tp.REDEEM_VOUCHER, "shop_vouchers", 0.8, 0.35)
        step_term(b_vcold, tgt_vcold, tp.REDEEM_VOUCHER, "shop_vouchers", 1.4, 0.55)
        step_term(b_burn, tgt_burn, None, None, 0.9, 0.0)
        step_term(b_rboss, tgt_rboss, tp.REROLL_BOSS, None, 0.9, 0.0)
        step_term(b_norboss, tgt_norboss, tp.SELECT_BLIND, None, 1.8, 0.0)
        step_term(b_pseal, tgt_pseal, tp.PACK_CHOOSE, "pack", 0.8, 0.40)
        step_term(b_sjok, tgt_sjok, tp.BUY, "shop_row", 0.9, 0.40)
        step_term(b_bau, tgt_bau, tp.BUY_AND_USE, None, 0.6, 0.0)
        step_term(b_upk, tgt_upk, tp.USE_CONSUMABLE, None, 0.6, 0.0)
        step_term(b_ktarot, tgt_ktarot, None, None, 0.9, 0.0)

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
    ap = argparse.ArgumentParser(description="Full-head KL-locked Awakening v2 for Balatro Gold Stake policy.")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--steps", type=int, default=90)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl-weight", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=777456)
    ap.add_argument("--no-move-card", action="store_true", help="Disable MoveCard on the awakened checkpoint.")
    run_awaken(ap.parse_args())


if __name__ == "__main__":
    main()
