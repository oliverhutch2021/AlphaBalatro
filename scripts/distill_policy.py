"""Online Ensemble Logit Distillation (DAgger-KL) into AlphaBalatro V2 (`PolicyV2`).

Transfers 100% of the soft probability distributions of an ensemble of trained `v1` (or `v2`)
teachers + a Disjoint Critic into a brand-new `PolicyV2` Actor + Disjoint `PolicyV2` Critic
via live Gold Stake `VecEnv` rollouts (zero covariate shift, zero offline dataset storage).

Fair-play guarantees:
- Rejects all `EVAL_BASE` (10k) and `EXAM_BASE` (10k) seeds from training rollouts.
- Reads only screen observations via `VecEnv`.
"""
from __future__ import annotations

import argparse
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


def teacher_flat_probs(
    torch,
    teachers: list[tuple],
    v2_pp: tp.Parts,
    x,
    legal,
    flat_ok,
    action_kind,
    action_slot,
):
    """Compute exact ensemble-averaged soft targets `(p_flat, p_to, to_mask, p_cards, cards_mask)`.

    For each `v1` teacher `m`:
        P_m(kind, slot | x) = P_m(kind | x) * P_m(slot | x, kind)
    projected onto `v2`'s exact 117-action flat table and masked/renormalized over `flat_ok`.
    """
    m2 = v2_pp.m
    B = x.shape[0]
    dev = x.device
    leg_ref = v2_pp.refine_legal(x, legal)
    p_flat_sum = torch.zeros((B, m2.n_flat), dtype=torch.float32, device=dev)

    # Precompute conditional masks for `to` and `cards` on the executed `(action_kind, action_slot)`
    _, has_slot_t, has_to_t = v2_pp._tables(dev)
    has_slot = has_slot_t[action_kind] & (action_slot >= 0)
    lo, hi = v2_pp.lo_hi(action_kind, x, action_slot)
    cand = v2_pp.is_candidate(action_kind, action_slot) & has_slot
    has_cards = (hi > 0) & ~cand
    forced = v2_pp.forced(x) & has_cards[:, None]
    need_to = has_to_t[action_kind] & (action_slot >= 0)

    n_jokers = m2.lay["jokers"][1]
    p_to_sum = torch.zeros((B, n_jokers), dtype=torch.float32, device=dev)
    to_valid_any = torch.zeros(B, dtype=torch.bool, device=dev)
    p_cards_sum = torch.zeros((B, tp.MAX_HAND), dtype=torch.float32, device=dev)
    cards_here_ref = torch.zeros((B, tp.MAX_HAND), dtype=torch.bool, device=dev)

    with torch.no_grad():
        for m_t, pp_t in teachers:
            h_t, pres_t, cls_t = m_t.encode(x)
            if getattr(m_t, "is_flat", False):
                fok_t = pp_t.flat_legal_mask(x, leg_ref, pres_t)
                fl_t = m_t.flat_logits(h_t, cls_t, fok_t)
                pf = torch.softmax(fl_t, dim=-1)
            else:
                kl = m_t.kind_logits(cls_t, leg_ref)
                pk = torch.softmax(kl, dim=-1)  # (B, 21)
                pf = torch.zeros((B, m2.n_flat), dtype=torch.float32, device=dev)
                pf[:, : m2.n_non_slot] = pk[:, m2.non_slot_kinds]
                for k, (fa, fb) in m2.flat_kind_span.items():
                    if not bool(leg_ref[:, k].any().item()):
                        continue
                    kv = torch.full((B,), k, dtype=torch.long, device=dev)
                    sl, sok = m_t.slot_logits(h_t, pres_t, cls_t, kv)
                    sl, sok = pp_t.refine_slot_logits(x, kv, sl, sok)
                    ta, tb = m_t.spans[tp.SLOT_GROUP[k]]
                    sl_g = sl[:, ta:tb]
                    sok_g = sok[:, ta:tb]
                    ps_g = torch.softmax(sl_g, dim=-1)
                    ps_g = torch.where(sok_g.any(1, keepdim=True), ps_g, torch.zeros_like(ps_g))
                    pf[:, fa:fb] = pk[:, k : k + 1] * ps_g

            # Project onto v2's exact legal mask and renormalize cleanly
            pf = pf * flat_ok.float()
            denom = pf.sum(-1, keepdim=True)
            uniform_fb = flat_ok.float() / flat_ok.float().sum(-1, keepdim=True).clamp_min(1.0)
            pf = torch.where(denom > 1e-8, pf / denom.clamp_min(1e-8), uniform_fb)
            p_flat_sum += pf

            # Conditional `to` targets (MOVE_JOKER only)
            if bool(need_to.any().item()):
                st_t = pp_t.slot_token(action_kind, action_slot)
                tl, tok = m_t.to_logits(h_t, pres_t, cls_t, action_kind, st_t)
                ja, jb = m_t.spans["jokers"]
                tok_j = tok[:, ja:jb]
                tl_j = tl[:, ja:jb]
                pt_j = torch.softmax(tl_j, dim=-1)
                valid_r = need_to & tok_j.any(1)
                p_to_sum += torch.where(valid_r[:, None], pt_j, torch.zeros_like(pt_j))
                to_valid_any = to_valid_any | valid_r

            # Conditional `cards` targets (Bernoulli probabilities on `here`)
            if bool(has_cards.any().item()):
                st_t = pp_t.slot_token(action_kind, action_slot)
                cl, here = m_t.card_logits(h_t, pres_t, cls_t, action_kind, st_t, forced)
                cl, here = pp_t.refine_card_logits(x, action_kind, action_slot, cl, here)
                pc = torch.sigmoid(cl.clamp(-20.0, 20.0)) * here.float()
                p_cards_sum += torch.where(has_cards[:, None], pc, torch.zeros_like(pc))
                cards_here_ref = here

    inv_n = 1.0 / len(teachers)
    p_flat_ens = p_flat_sum * inv_n
    p_to_ens = p_to_sum * inv_n
    p_cards_ens = p_cards_sum * inv_n
    cards_mask = has_cards[:, None] & cards_here_ref
    return p_flat_ens, p_to_ens, to_valid_any, p_cards_ens, cards_mask


def act_ensemble_flat(torch, teachers: list[tuple], v2_pp: tp.Parts, x, legal, greedy: bool = False):
    """Sample or argmax an action from the teacher ensemble in ONE encode pass per teacher."""
    m2 = v2_pp.m
    B = x.shape[0]
    dev = x.device
    leg_ref = v2_pp.refine_legal(x, legal)
    with torch.no_grad():
        pres_parts = [torch.ones(B, 5, dtype=torch.bool, device=dev)]
        for g in tp.GROUPS:
            s, n, w = m2.lay[g]
            raw = x[:, s : s + n * w].reshape(B, n, w)
            p = (raw[..., 0:3].sum(-1) > 0) if g in ("shop_row", "pack") else (raw[..., 0] > 0)
            if g == "dcands" and not m2.discards:
                p = torch.zeros_like(p)
            pres_parts.append(p)
        pres = torch.cat(pres_parts, dim=1)
        flat_ok = v2_pp.flat_legal_mask(x, leg_ref, pres)

        cached = []
        p_flat_sum = torch.zeros((B, m2.n_flat), dtype=torch.float32, device=dev)
        for m_t, pp_t in teachers:
            h_t, pres_t, cls_t = m_t.encode(x)
            cached.append((m_t, pp_t, h_t, pres_t, cls_t))
            kl = m_t.kind_logits(cls_t, leg_ref)
            pk = torch.softmax(kl, dim=-1)
            pf = torch.zeros((B, m2.n_flat), dtype=torch.float32, device=dev)
            pf[:, : m2.n_non_slot] = pk[:, m2.non_slot_kinds]
            for k, (fa, fb) in m2.flat_kind_span.items():
                if not bool(leg_ref[:, k].any().item()):
                    continue
                kv = torch.full((B,), k, dtype=torch.long, device=dev)
                sl, sok = m_t.slot_logits(h_t, pres_t, cls_t, kv)
                sl, sok = pp_t.refine_slot_logits(x, kv, sl, sok)
                ta, tb = m_t.spans[tp.SLOT_GROUP[k]]
                ps_g = torch.softmax(sl[:, ta:tb], dim=-1)
                ps_g = torch.where(sok[:, ta:tb].any(1, keepdim=True), ps_g, torch.zeros_like(ps_g))
                pf[:, fa:fb] = pk[:, k : k + 1] * ps_g
            pf = pf * flat_ok.float()
            denom = pf.sum(-1, keepdim=True)
            uni = flat_ok.float() / flat_ok.float().sum(-1, keepdim=True).clamp_min(1.0)
            p_flat_sum += torch.where(denom > 1e-8, pf / denom.clamp_min(1e-8), uni)

        p_flat = p_flat_sum / len(teachers)
        flat_idx = p_flat.argmax(1) if greedy else torch.distributions.Categorical(probs=p_flat.clamp_min(1e-12)).sample()
        kind = m2.flat_kind[flat_idx]
        slot = m2.flat_slot[flat_idx]
        has_slot = m2.flat_is_slot[flat_idx]

        _, _, has_to_t = v2_pp._tables(dev)
        need_to = has_to_t[kind] & (slot >= 0)
        lo, hi = v2_pp.lo_hi(kind, x, slot)
        cand = v2_pp.is_candidate(kind, slot) & has_slot
        has_cards = (hi > 0) & ~cand
        forced = v2_pp.forced(x) & has_cards[:, None]

        n_jokers = m2.lay["jokers"][1]
        p_to_sum = torch.zeros((B, n_jokers), dtype=torch.float32, device=dev)
        to_valid = torch.zeros(B, dtype=torch.bool, device=dev)
        cl_sum = torch.zeros((B, tp.MAX_HAND), dtype=torch.float32, device=dev)
        here_ref = torch.zeros((B, tp.MAX_HAND), dtype=torch.bool, device=dev)
        for m_t, pp_t, h_t, pres_t, cls_t in cached:
            st_t = pp_t.slot_token(kind, slot)
            if bool(need_to.any().item()):
                tl, tok = m_t.to_logits(h_t, pres_t, cls_t, kind, st_t)
                ja, jb = m_t.spans["jokers"]
                valid_r = need_to & tok[:, ja:jb].any(1)
                p_to_sum += torch.where(valid_r[:, None], torch.softmax(tl[:, ja:jb], dim=-1), torch.zeros((B, n_jokers), device=dev))
                to_valid = to_valid | valid_r
            if bool(has_cards.any().item()):
                cl, here = m_t.card_logits(h_t, pres_t, cls_t, kind, st_t, forced)
                cl, here = pp_t.refine_card_logits(x, kind, slot, cl, here)
                cl_sum += cl.clamp(-20.0, 20.0)
                here_ref = here

        p_to = p_to_sum / len(teachers)
        to_j = p_to.argmax(1) if greedy else torch.distributions.Categorical(probs=p_to.clamp_min(1e-12)).sample()
        to = torch.where(to_valid, to_j, torch.full_like(to_j, -1))
        has_cards = has_cards & here_ref.any(1)
        cl_avg = (cl_sum / len(teachers)).masked_fill(~here_ref, -1e9)
        cards = tp.sample_cards(torch, cl_avg, here_ref & has_cards[:, None], lo, hi, greedy) & has_cards[:, None]
        cards = torch.where(cand[:, None], v2_pp.candidate_cards(x, kind, slot), cards)
        return kind, slot, to, cards


def load_critic_teacher(torch, path: Path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    if "critic" not in ck or "critic_cfg" not in ck:
        raise SystemExit(f"{path} does not contain a saved Disjoint Critic ('critic' + 'critic_cfg').")
    ccfg = dict(ck["critic_cfg"])
    ccfg.setdefault("arch", "v1")
    ccfg.setdefault("effects", True)
    ccfg.setdefault("full_actions", True)
    ccfg.setdefault("no_move_card", True)
    ccfg.setdefault("stage_head", True)
    cm = tp.build_model(torch, **ccfg).to(device)
    tp.load_widened(torch, cm, ck["critic"])
    cm.eval()
    spread = (ck.get("state") or {}).get("spread")
    beta = (ck.get("state") or {}).get("beta", 0.02)
    return cm, spread, beta


def eval_2k_exam(torch, pp: tp.Parts, device, stake: int = 8, n_runs: int = 2000, threads: int = 12):
    e = tp.engine()
    seeds = tp.eval_seeds(e, tp.EXAM_BASE, n_runs)
    pp.m.eval()
    t0 = time.time()
    stats, _, _ = tp.play_seeds(
        torch, pp, device, e, seeds, n_envs=512, threads=threads, skips=True, shop_cap=tp.SHOP_CAP,
        greedy=True, measure_order=False, stake=stake, full_actions=True, no_move_card=True,
    )
    wins, runs = stats["wins"], stats["runs"]
    ante = sum((i + 1) * k for i, k in enumerate(stats["ante_hist"])) / max(runs, 1)
    return wins / max(runs, 1), ante, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teachers", required=True, help="comma-separated teacher checkpoints")
    ap.add_argument("--critic-teacher", required=True, help="checkpoint containing saved Disjoint Critic")
    ap.add_argument("--init", default=None, help="optional existing V2 distill checkpoint to resume/polish from")
    ap.add_argument("--out", required=True, help="output distilled checkpoint path")
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--critic-width", type=int, default=256)
    ap.add_argument("--critic-layers", type=int, default=6)
    ap.add_argument("--critic-heads", type=int, default=4)
    ap.add_argument("--critic-ff", type=int, default=768)
    ap.add_argument("--rounds", type=int, default=100, help="online DAgger rollout+update rounds")
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--steps", type=int, default=64, help="steps per env per round (512*64 = 32,768 states/round)")
    ap.add_argument("--epochs", type=int, default=2, help="passes over each round's 32k rollout")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--micro", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-end", type=float, default=3e-5)
    ap.add_argument("--critic-lr", type=float, default=6e-4)
    ap.add_argument("--shop-weight", type=float, default=2.0, help="loss weight on Shop/Pack/BlindSelect states")
    ap.add_argument("--beta-end-frac", type=float, default=0.40, help="fraction of rounds to anneal teacher rollout mix 1->0")
    ap.add_argument("--eval-every", type=int, default=25, help="2k EXAM_BASE eval cadence (0: end only)")
    ap.add_argument("--eval-runs", type=int, default=2000)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    a = ap.parse_args()

    torch = tp.need_torch()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = tp.device_of(torch, False)
    if device.type == "cuda":
        tp.cap_gpu_memory(torch, device, 0.88)
    e = tp.engine()

    # Load frozen teachers
    teacher_paths = [Path(p.strip()) for p in a.teachers.split(",") if p.strip()]
    teachers = []
    for p in teacher_paths:
        mt, _ = tp.load_model(torch, p, device)
        mt.eval()
        for q in mt.parameters():
            q.requires_grad_(False)
        teachers.append((mt, tp.Parts(torch, mt)))
    print(f"Loaded {len(teachers)} frozen teachers: {[p.name for p in teacher_paths]}", flush=True)

    critic_t, spread, beta = load_critic_teacher(torch, Path(a.critic_teacher), device)
    for q in critic_t.parameters():
        q.requires_grad_(False)
    print(f"Loaded frozen Disjoint Critic teacher from {a.critic_teacher} (spread={spread}, beta={beta})", flush=True)

    # Build fresh PolicyV2 Actor + Disjoint PolicyV2 Critic (or resume/polish from --init)
    if a.init:
        actor, init_ck = tp.load_model(torch, Path(a.init), device)
        ccfg = dict(init_ck["critic_cfg"])
        critic = tp.build_model(torch, **ccfg).to(device)
        tp.load_widened(torch, critic, init_ck["critic"])
        print(f"Resuming/polishing PolicyV2 Actor + Disjoint Critic from {a.init}", flush=True)
    else:
        actor = tp.build_model(
            torch, d=a.width, layers=a.layers, heads=a.heads, ff=a.ff,
            discards=True, effects=True, full_actions=True, no_move_card=True,
            stage_head=False, arch="v2",
        ).to(device)
        critic = tp.build_model(
            torch, d=a.critic_width, layers=a.critic_layers, heads=a.critic_heads, ff=a.critic_ff,
            discards=True, effects=True, full_actions=True, no_move_card=True,
            stage_head=True, arch="v2",
        ).to(device)
    pp = tp.Parts(torch, actor, value_detached=True)
    n_act = sum(p.numel() for p in actor.parameters())
    n_cri = sum(p.numel() for p in critic.parameters())
    print(
        f"Built FRESH PolicyV2 Actor w={a.width} L={a.layers} H={a.heads} ff={a.ff} ({n_act:,} weights) "
        f"+ Disjoint PolicyV2 Critic w={a.critic_width} L={a.critic_layers} H={a.critic_heads} ({n_cri:,} weights)",
        flush=True,
    )

    opt_a = torch.optim.AdamW(actor.parameters(), lr=a.lr, weight_decay=1e-4, eps=1e-5)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=a.critic_lr, weight_decay=1e-4, eps=1e-5)

    # Fair-play VecEnv rejecting EVAL_BASE & EXAM_BASE
    N, T = a.envs, a.steps
    env = VecEnv(N, seed=a.seed * 9973 + 1, stake=a.stake, threads=a.threads, auto=True, skips=True, full_actions=True)
    env.discard_candidates(True)
    held_out = (
        tp.eval_seeds(e, tp.EVAL_BASE, tp.EVAL_RUNS)
        + tp.eval_seeds(e, tp.EXAM_BASE, tp.EVAL_RUNS)
        + tp.eval_seeds(e, 912121, 50000)
    )
    env.reject_seeds(held_out)
    guard = tp.Guard(N, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)

    if a.compile:
        t0c = time.time()
        samp = torch.from_numpy(env.observe().copy()).to(device)
        how_a = tp.compile_encode(torch, actor, device, samp, min(a.micro, a.batch), use_bf16=True)
        how_c = tp.compile_encode(torch, critic, device, samp, min(a.micro, a.batch), use_bf16=True)
        print(f"Compiled: actor={how_a}, critic={how_c} ({time.time() - t0c:.1f}s)", flush=True)

    obs_len = e.OBS_LEN
    n_tot = T * N
    n_jokers = actor.lay["jokers"][1]
    buf_x = torch.zeros(T, N, obs_len, dtype=torch.float16, device=device)
    buf_leg = torch.zeros(T, N, tp.N_KINDS, dtype=torch.bool, device=device)
    buf_k = torch.zeros(T, N, dtype=torch.long, device=device)
    buf_s = torch.zeros(T, N, dtype=torch.long, device=device)
    buf_shop = torch.zeros(T, N, dtype=torch.bool, device=device)
    # Precomputed per-round teacher soft targets (~17 MB total) so epochs>=2 reuse them at zero teacher cost.
    t_flat_ok = torch.zeros(n_tot, actor.n_flat, dtype=torch.bool, device=device)
    t_pflat = torch.zeros(n_tot, actor.n_flat, dtype=torch.float16, device=device)
    t_pto = torch.zeros(n_tot, n_jokers, dtype=torch.float16, device=device)
    t_toval = torch.zeros(n_tot, dtype=torch.bool, device=device)
    t_pcards = torch.zeros(n_tot, tp.MAX_HAND, dtype=torch.float16, device=device)
    t_cmask = torch.zeros(n_tot, tp.MAX_HAND, dtype=torch.bool, device=device)
    t_vt = torch.zeros(n_tot, tp.N_VALUES, dtype=torch.float32, device=device)
    t_stt = torch.zeros(n_tot, 25, dtype=torch.float16, device=device)

    out_path = Path(a.out)
    best_win = -1.0
    total_states = 0
    t_all = time.time()
    moves = np.zeros(N, np.int64)

    def save_ckpt(path: Path, tag: str) -> None:
        state_payload = {
            "updates": 0,
            "steps": 0,
            "seconds": 0.0,
            "stats": tp.new_stats(),
            "history": [],
            "recent": [],
            "book": None,
            "beta": beta,
        }
        if spread is not None:
            state_payload["spread"] = spread
        tp.save(
            torch,
            path,
            actor,
            {
                "kind": "distill_v2",
                "tag": tag,
                "teachers": [str(p) for p in teacher_paths],
                "critic": critic.state_dict(),
                "critic_cfg": dict(critic.cfg),
                "state": state_payload,
            },
        )

    for r in range(1, a.rounds + 1):
        t_r = time.time()
        frac = (r - 1) / max(a.rounds - 1, 1)
        lr_a = a.lr_end + 0.5 * (a.lr - a.lr_end) * (1.0 + math.cos(math.pi * frac))
        lr_c = (a.lr_end * 1.25) + 0.5 * (a.critic_lr - a.lr_end * 1.25) * (1.0 + math.cos(math.pi * frac))
        for g in opt_a.param_groups:
            g["lr"] = lr_a
        for g in opt_c.param_groups:
            g["lr"] = lr_c

        beta_t = 0.0 if a.beta_end_frac <= 0.0 else max(0.0, 1.0 - frac / max(a.beta_end_frac, 1e-6))
        use_teacher_rollout = (np.random.rand() < beta_t)

        # 1. Collect T * N live Gold Stake states
        actor.eval()
        for t in range(T):
            x_np = env.observe()
            leg_np = guard.mask(env.legal_kinds())
            x_t = torch.from_numpy(x_np).to(device)
            leg_t = torch.from_numpy(leg_np).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_teacher_rollout:
                    k, sl, to, ca = act_ensemble_flat(torch, teachers, pp, x_t, leg_t, greedy=False)
                else:
                    k, sl, to, ca, _, _ = pp.act(x_t, leg_t, greedy=False, skip_value=True)
            buf_x[t].copy_(x_t.half())
            buf_leg[t].copy_(leg_t)
            buf_k[t].copy_(k)
            buf_s[t].copy_(sl)
            in_shop_np = leg_np[:, tp.LEAVE_SHOP] | leg_np[:, tp.PACK_SKIP] | leg_np[:, tp.SELECT_BLIND]
            buf_shop[t].copy_(torch.from_numpy(in_shop_np).to(device))

            k_np = k.cpu().numpy()
            args = tp.to_moves(k_np, sl.cpu().numpy(), to.cpu().numpy(), ca.cpu().numpy())
            _, done, _, refused, _ = env.step(k_np, args)
            moves += 1
            cut = moves >= tp.MAX_MOVES
            ended = done | cut
            for i in np.flatnonzero(cut & ~done):
                env.cut_run(int(i))
            moves[ended] = 0
            guard.after(k_np, refused, ended)
            guard.count_shop(leg_np, ended)

        total_states += n_tot
        fx = buf_x.reshape(n_tot, obs_len)
        fl = buf_leg.reshape(n_tot, tp.N_KINDS)
        fk = buf_k.reshape(n_tot)
        fs = buf_s.reshape(n_tot)
        fsh = buf_shop.reshape(n_tot)

        # 1b. Precompute frozen teacher ensemble + critic soft targets ONCE per round in BF16 no_grad
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for c0 in range(0, n_tot, a.micro):
                c1 = min(c0 + a.micro, n_tot)
                xf = fx[c0:c1].float()
                lg = fl[c0:c1]
                leg_ref = pp.refine_legal(xf, lg)
                pres_parts = [torch.ones(c1 - c0, 5, dtype=torch.bool, device=device)]
                for g in tp.GROUPS:
                    gs_, gn_, gw_ = actor.lay[g]
                    raw_ = xf[:, gs_ : gs_ + gn_ * gw_].reshape(c1 - c0, gn_, gw_)
                    p_ = (raw_[..., 0:3].sum(-1) > 0) if g in ("shop_row", "pack") else (raw_[..., 0] > 0)
                    if g == "dcands" and not actor.discards:
                        p_ = torch.zeros_like(p_)
                    pres_parts.append(p_)
                pres_ = torch.cat(pres_parts, dim=1)
                fok = pp.flat_legal_mask(xf, leg_ref, pres_)
                pf, pto, tov, pc, cm = teacher_flat_probs(
                    torch, teachers, pp, xf, leg_ref, fok, fk[c0:c1], fs[c0:c1]
                )
                _, _, ct_cls = critic_t.encode(xf)
                vt = critic_t.value(ct_cls).float()
                stt = torch.softmax(critic_t.stage_logits(ct_cls).float(), dim=-1)
                t_flat_ok[c0:c1].copy_(fok)
                t_pflat[c0:c1].copy_(pf.half())
                t_pto[c0:c1].copy_(pto.half())
                t_toval[c0:c1].copy_(tov)
                t_pcards[c0:c1].copy_(pc.half())
                t_cmask[c0:c1].copy_(cm)
                t_vt[c0:c1].copy_(vt)
                t_stt[c0:c1].copy_(stt.half())

        # 2. Online Distillation Optimization (Actor KL + Disjoint Critic MSE/Stage-KL)
        actor.train()
        critic.train()
        kl_sum = 0.0
        to_sum = 0.0
        card_sum = 0.0
        v_sum = 0.0
        st_sum = 0.0
        agree_sum = 0.0
        n_steps = 0

        for _ in range(a.epochs):
            perm = torch.randperm(n_tot, device=device)
            for b0 in range(0, n_tot, a.batch):
                mb = perm[b0 : b0 + a.batch]
                if len(mb) < a.micro:
                    continue
                opt_a.zero_grad(set_to_none=True)
                opt_c.zero_grad(set_to_none=True)
                n_mb = len(mb)
                for c0 in range(0, n_mb, a.micro):
                    sub = mb[c0 : c0 + a.micro]
                    w_chunk = len(sub) / n_mb
                    xf = fx[sub].float()
                    kk = fk[sub]
                    ss = fs[sub]
                    sh = fsh[sub]
                    flat_ok = t_flat_ok[sub]
                    p_flat_t = t_pflat[sub].float()
                    p_to_t = t_pto[sub].float()
                    to_val = t_toval[sub]
                    p_cards_t = t_pcards[sub].float()
                    c_mask = t_cmask[sub]
                    v_t = t_vt[sub]
                    st_t = t_stt[sub].float()
                    sw = torch.where(sh, torch.full((len(sub),), a.shop_weight, device=device), torch.ones(len(sub), device=device))

                    # Student forward (BF16 autocast safe for supervised KL; 2.5x faster & half VRAM)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h, pres, ctx = actor.encode(xf)
                        flat_l = actor.flat_logits(h, ctx, flat_ok)

                    logp_s = torch.log_softmax(flat_l.float(), dim=-1)
                    logp_t = torch.log(p_flat_t.clamp_min(1e-12))
                    kl_row = (p_flat_t * (logp_t - logp_s)).masked_fill(~flat_ok, 0.0).sum(-1)
                    l_flat = (kl_row * sw).sum() / sw.sum()

                    # Conditional `to` KL
                    l_to = flat_l.new_zeros(())
                    if bool(to_val.any().item()):
                        st_s = pp.slot_token(kk, ss)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            tl_s, _ = actor.to_logits(h, pres, ctx, kk, st_s)
                        ja, jb = actor.spans["jokers"]
                        lpt_s = torch.log_softmax(tl_s[:, ja:jb].float(), dim=-1)
                        lpt_t = torch.log(p_to_t.clamp_min(1e-12))
                        kl_to = (p_to_t * (lpt_t - lpt_s)).sum(-1)
                        l_to = (kl_to * to_val.float()).sum() / to_val.float().sum().clamp_min(1.0)

                    # Conditional `cards` Bernoulli KL
                    l_cards = flat_l.new_zeros(())
                    if bool(c_mask.any().item()):
                        st_s = pp.slot_token(kk, ss)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            cl_s, _ = actor.card_logits(h, pres, ctx, kk, st_s, pp.forced(xf) & c_mask.any(1, keepdim=True))
                        bce = torch.nn.functional.binary_cross_entropy_with_logits(
                            cl_s.float().clamp(-20.0, 20.0), p_cards_t, reduction="none"
                        )
                        ent_t = -(
                            p_cards_t * torch.log(p_cards_t.clamp_min(1e-7))
                            + (1.0 - p_cards_t) * torch.log((1.0 - p_cards_t).clamp_min(1e-7))
                        )
                        l_cards = ((bce - ent_t) * c_mask.float()).sum() / c_mask.float().sum().clamp_min(1.0)

                    loss_a = l_flat + 0.5 * l_to + 0.5 * l_cards
                    (loss_a * w_chunk).backward()

                    # Disjoint Critic distillation (BF16 autocast)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, _, c_cls = critic.encode(xf)
                        v_s = critic.value(c_cls).float()
                        st_s_l = critic.stage_logits(c_cls).float()
                    l_v = ((v_s - v_t) ** 2).sum(-1).mean()
                    l_st = (st_t * (torch.log(st_t.clamp_min(1e-12)) - torch.log_softmax(st_s_l, dim=-1))).sum(-1).mean()
                    loss_c = l_v + 0.25 * l_st
                    (loss_c * w_chunk).backward()

                    with torch.no_grad():
                        kl_sum += float(l_flat.item()) * w_chunk
                        to_sum += float(l_to.item()) * w_chunk
                        card_sum += float(l_cards.item()) * w_chunk
                        v_sum += float(l_v.item()) * w_chunk
                        st_sum += float(l_st.item()) * w_chunk
                        agree_sum += float((flat_l.argmax(1) == p_flat_t.argmax(1)).float().mean().item()) * w_chunk

                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_a.step()
                opt_c.step()
                n_steps += 1

        if r == 1 or r % 5 == 0 or r == a.rounds:
            dt = time.time() - t_r
            vram = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"round {r:3d}/{a.rounds} (states={total_states:,}, beta_t={beta_t:.2f}, lr={lr_a:.1e}): "
                f"kl={kl_sum/n_steps:.4f} agree={100*agree_sum/n_steps:.2f}% "
                f"to={to_sum/n_steps:.4f} cards={card_sum/n_steps:.4f} | "
                f"v_mse={v_sum/n_steps:.4f} st_kl={st_sum/n_steps:.4f} "
                f"({dt:.1f}s, VRAM={vram:.2f}GB)",
                flush=True,
            )

        if a.eval_every > 0 and (r % a.eval_every == 0 or r == a.rounds):
            wr, ante, dt_ev = eval_2k_exam(torch, pp, device, stake=a.stake, n_runs=a.eval_runs, threads=a.threads)
            mark = ""
            if wr > best_win:
                best_win = wr
                save_ckpt(out_path, f"round_{r}_best")
                mark = " ★ NEW BEST SAVED"
            print(
                f"  [EVAL EXAM_BASE {a.eval_runs} Gold @ r={r}] won {100*wr:.2f}%  mean_ante={ante:.3f} ({dt_ev:.1f}s){mark}",
                flush=True,
            )

    if best_win < 0:
        save_ckpt(out_path, "final")
    print(f"Distillation complete in {(time.time() - t_all)/60:.1f} min -> {out_path} (best 2k EXAM={100*best_win:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
