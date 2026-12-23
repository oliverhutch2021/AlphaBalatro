"""Zero-sync GPU PPO gradient step, GAE, and curriculum schedules.

Replaces 18 forced `cudaStreamSynchronize()` calls per microbatch (`36,864` stalls/update) with a
single GPU accumulator vector transferred to CPU **once per minibatch** (`128` syncs/update, 288x fewer),
casts `fx[sub].float()` once per microbatch, and removes branching GPU syncs on `stage_head` loss.
"""
from __future__ import annotations

import contextlib
import math
from typing import Any

from balatro_meta.policy_schema import (
    DISCARD,
    FREE_DISCARD_SLOT,
    FREE_PLAY_SLOT,
    MOVE_CARD,
    MOVE_JOKER,
    OUTLIER_KINDS,
    PLAY,
    CriticSpec,
    DisjointCritic,
    PpoStepConfig,
    SharedCritic,
)

_METRIC_KEYS: tuple[str, ...] = (
    "policy",
    "value",
    "entropy",
    "clip",
    "kl",
    "kl_brake",
    "outliers_shop",
    "outliers_round",
    *OUTLIER_KINDS,
    "ent_shop_sum",
    "ent_shop_n",
    "ent_round_sum",
    "ent_round_n",
)


def outlier_masks(k: Any, sl: Any) -> list[tuple[str, Any]]:
    """Split moves into 5 disjoint masks: play/discard candidate vs free pick vs other."""
    play_c = (k == PLAY) & (sl >= 0) & (sl < FREE_PLAY_SLOT)
    play_f = (k == PLAY) & ~play_c
    disc_c = (k == DISCARD) & (sl >= 0) & (sl < FREE_DISCARD_SLOT)
    disc_f = (k == DISCARD) & ~disc_c
    other = ~(play_c | play_f | disc_c | disc_f)
    return list(zip(OUTLIER_KINDS, (play_c, play_f, disc_c, disc_f, other), strict=True))


def gae(xp: Any, r: Any, vals: Any, last_v: Any, done: Any, gamma: Any, lam: float) -> Any:
    """Multi-head GAE discounted by per-transition `gamma` (blind boundary = gamma_blind, else 1)."""
    steps = r.shape[0]
    adv = xp.zeros_like(r)
    g = xp.zeros_like(last_v)
    for t in range(steps - 1, -1, -1):
        nv = last_v if t == steps - 1 else vals[t + 1]
        nonterm = (1.0 - done[t])[:, None]
        gm = gamma[t][:, None]
        delta = r[t] + gm * nv * nonterm - vals[t]
        g = delta + gm * lam * nonterm * g
        adv[t] = g
    return adv


def critic_autocast(torch: Any, device: Any, bf16: bool, fallback_fn: Any) -> Any:
    """BF16 autocast for the Disjoint Critic on CUDA (MSE/CE regression is BF16-safe; Actor stays FP32)."""
    if bf16 and getattr(device, "type", "") == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return fallback_fn(torch, device)


def _stage_loss_no_sync(torch: Any, st_owner: Any, cls_st: Any, st_t: Any) -> Any:
    """Branchless, zero-GPU-sync auxiliary 25-stage cross-entropy (ignores `-1` targets cleanly)."""
    valid = (st_t >= 0).float()
    logits = st_owner.stage_logits(cls_st).float()
    ce = torch.nn.functional.cross_entropy(logits, st_t.clamp_min(0), reduction="none")
    return (ce * valid).sum() / valid.sum().clamp_min(1.0)


def _warmup_disjoint_step(
    torch: Any,
    autocast_fn: Any,
    critic_spec: DisjointCritic,
    x_f: Any,
    fret_sub: Any,
    fstage_sub: Any,
    cfg: PpoStepConfig,
    weight: float,
    device: Any,
    acc: Any,
    priv_f: Any = None,
) -> None:
    critic_model = critic_spec.model
    with critic_autocast(torch, device, critic_spec.bf16, autocast_fn):
        _, _, c_cls = critic_model.encode(x_f, priv=priv_f) if priv_f is not None else critic_model.encode(x_f)
        v = critic_model.value(c_cls).float()
    vl = ((v - fret_sub) ** 2).sum(-1).mean()
    loss = cfg.value_coef * vl
    if fstage_sub is not None and cfg.stage_coef > 0.0 and getattr(critic_model, "has_stage_head", False):
        loss = loss + cfg.stage_coef * _stage_loss_no_sync(torch, critic_model, c_cls, fstage_sub.long())
    (loss * weight).backward()
    acc[1] += vl.detach() * weight


def _step_metrics(
    torch: Any,
    pg: Any,
    vl: Any,
    el: Any,
    ratio: Any,
    log_ratio: Any,
    ent: Any,
    fk_sub: Any,
    fs_sub: Any,
    fsh_sub: Any,
    clip: float,
    w: float,
) -> Any:
    """Pack all 17 per-microbatch metrics into one GPU vector (1 kernel instead of 17 scatter writes)."""
    lr_d = log_ratio.detach()
    lr1 = lr_d.clamp(-1.0, 1.0)
    far = lr_d.abs() > 2.0
    zero = lr_d.new_zeros(())
    if fsh_sub is not None:
        sh_f = fsh_sub.float()
        rd_f = (~fsh_sub).float()
        out_shop = (far & fsh_sub).sum().float()
        out_round = (far & ~fsh_sub).sum().float()
        ent_s_sum = (ent.detach() * sh_f).sum()
        ent_s_n = sh_f.sum()
        ent_r_sum = (ent.detach() * rd_f).sum()
        ent_r_n = rd_f.sum()
    else:
        out_shop = zero
        out_round = far.sum().float()
        ent_s_sum = ent_s_n = ent_r_sum = ent_r_n = zero
    kind_outs = [(far & mask).sum().float() for _, mask in outlier_masks(fk_sub, fs_sub)]
    return torch.stack(
        [
            pg.detach() * w,
            vl.detach() * w,
            el.detach() * w,
            ((ratio.detach() - 1.0).abs() > clip).float().mean() * w,
            ((ratio.detach() - 1.0) - lr_d).mean() * w,
            ((torch.exp(lr1) - 1.0) - lr1).mean() * w,
            out_shop,
            out_round,
            *kind_outs,
            ent_s_sum,
            ent_s_n,
            ent_r_sum,
            ent_r_n,
        ]
    )


def ppo_grads(
    torch: Any,
    pp: Any,
    batch: tuple[Any, ...],
    mb: Any,
    micro: int,
    device: Any,
    clip: float,
    value_coef: float,
    ent_coef: float,
    warm: bool,
    shop_ent_mult: float = 1.0,
    dual_clip: float = 0.0,
    stage_coef: float = 0.0,
    critic: Any = None,
    autocast_fn: Any = None,
    critic_bf16: bool = False,
    shop_uni_coef: float = 0.0,
    fovr: Any = None,
    solver_bc_coef: float = 0.0,
) -> dict[str, float]:
    """Accumulate PPO gradients over minibatch `mb` in `micro`-sized chunks with ONE GPU->CPU sync."""
    if autocast_fn is None:
        def autocast_fn(_t: Any, _d: Any) -> Any:
            return contextlib.nullcontext()

    cfg = PpoStepConfig(
        clip=clip,
        value_coef=value_coef,
        ent_coef=ent_coef,
        warm=warm,
        shop_ent_mult=shop_ent_mult,
        dual_clip=dual_clip,
        stage_coef=stage_coef,
        shop_uni_coef=shop_uni_coef,
        solver_bc_coef=solver_bc_coef,
    )
    critic_spec: CriticSpec = (
        DisjointCritic(critic, bf16=critic_bf16) if critic is not None else SharedCritic(detached=pp.value_detached)
    )

    fx, fl, fk, fs, ft, fc, flp, fadv, fret, *rest = batch
    fsh = rest[0] if len(rest) >= 1 else None
    fstage = rest[1] if len(rest) >= 2 else None
    fpriv = rest[2] if len(rest) >= 3 else None
    n = len(mb)
    acc = torch.zeros(len(_METRIC_KEYS), dtype=torch.float32, device=device)

    for c in range(0, n, micro):
        sub = mb[c : c + micro]
        w = len(sub) / n
        x_f = fx[sub].float()
        fstage_sub = fstage[sub] if fstage is not None else None
        priv_f = fpriv[sub].float() if fpriv is not None else None

        if isinstance(critic_spec, DisjointCritic) and cfg.warm:
            _warmup_disjoint_step(
                torch, autocast_fn, critic_spec, x_f, fret[sub], fstage_sub, cfg, w, device, acc, priv_f=priv_f
            )
            continue

        with autocast_fn(torch, device):
            lp, ent, v_actor = pp.evaluate(x_f, fl[sub], fk[sub], fs[sub], ft[sub], fc[sub])
        if isinstance(critic_spec, DisjointCritic):
            with critic_autocast(torch, device, critic_spec.bf16, autocast_fn):
                _, _, c_cls = (
                    critic_spec.model.encode(x_f, priv=priv_f)
                    if priv_f is not None
                    else critic_spec.model.encode(x_f)
                )
                v = critic_spec.model.value(c_cls).float()
        else:
            c_cls = pp.last_cls
            v = v_actor

        ovr_sub = fovr[sub] if fovr is not None else None
        log_ratio = (lp - flp[sub]).clamp(-20.0, 20.0)
        if ovr_sub is not None:
            log_ratio = torch.where(ovr_sub, torch.zeros_like(log_ratio), log_ratio)
        ratio = torch.exp(log_ratio)
        adv = fadv[sub]
        surr = torch.min(ratio * adv, ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv)
        if cfg.dual_clip > 0.0:
            surr = torch.where(adv < 0, torch.max(surr, cfg.dual_clip * adv), surr)
        if ovr_sub is not None:
            keep_f = (~ovr_sub).float()
            pg = -(surr * keep_f).sum() / keep_f.sum().clamp_min(1.0)
        else:
            pg = -surr.mean()
        vl = ((v - fret[sub]) ** 2).sum(-1).mean()
        el = ent.mean()

        fsh_sub = fsh[sub] if fsh is not None else None
        ew = ent if fsh_sub is None else ent * torch.where(fsh_sub, cfg.shop_ent_mult, 1.0)
        fk_sub = fk[sub]
        is_free = (fk_sub == MOVE_CARD) | (fk_sub == MOVE_JOKER)
        ew = torch.where(is_free, torch.zeros_like(ew), ew)
        if ovr_sub is not None:
            ew = torch.where(ovr_sub, torch.zeros_like(ew), ew)
        loss = cfg.value_coef * vl if cfg.warm else pg + cfg.value_coef * vl - cfg.ent_coef * ew.mean()
        if not cfg.warm and cfg.solver_bc_coef > 0.0 and ovr_sub is not None:
            ovr_f = ovr_sub.float()
            ovr_n = ovr_f.sum()
            bc_loss = -(lp.clamp_min(-15.0) * ovr_f).sum() / ovr_n.clamp_min(1.0)
            loss = loss + cfg.solver_bc_coef * bc_loss * (ovr_n > 0).float()
        if not cfg.warm and cfg.shop_uni_coef > 0.0 and fsh_sub is not None:
            uni_ce = getattr(pp, "last_uni_ce", None)
            if uni_ce is not None:
                # Principled KL-to-Uniform shop exploration: constant non-vanishing gradient on collapsed legal
                # vouchers/jokers/swaps (unlike Shannon entropy whose gradient vanishes as p -> 0).
                sh_m = fsh_sub.float()
                loss = loss + cfg.shop_uni_coef * (uni_ce * sh_m).sum() / sh_m.sum().clamp_min(1.0)

        st_owner = critic_spec.model if isinstance(critic_spec, DisjointCritic) else pp.m
        if fstage_sub is not None and cfg.stage_coef > 0.0 and getattr(st_owner, "has_stage_head", False):
            cls_st = c_cls.detach() if (isinstance(critic_spec, SharedCritic) and critic_spec.detached) else c_cls
            loss = loss + cfg.stage_coef * _stage_loss_no_sync(torch, st_owner, cls_st, fstage_sub.long())

        (loss * w).backward()

        with torch.no_grad():
            acc = acc + _step_metrics(
                torch, pg, vl, el, ratio, log_ratio, ent, fk_sub, fs[sub], fsh_sub, cfg.clip, w
            )

    vals = acc.cpu().tolist()
    out: dict[str, float] = {k: vals[i] for i, k in enumerate(_METRIC_KEYS[:13])}
    out["entropy_shop"] = vals[13] / vals[14] if vals[14] > 0.0 else 0.0
    out["entropy_round"] = vals[15] / vals[16] if vals[16] > 0.0 else 0.0
    return out


def scheduled_snapshot_prob(start: float, end: float | None, update: int, total_updates: int | None) -> float:
    """Linear curriculum annealing for Ante 3-7 snapshot restarts."""
    if start <= 0.0 and (end is None or end <= 0.0):
        return 0.0
    s = max(0.0, min(1.0, float(start)))
    if end is None or total_updates is None or total_updates <= 1:
        return s
    e = max(0.0, min(1.0, float(end)))
    frac = max(0.0, min(1.0, float(update) / float(total_updates - 1)))
    return s + (e - s) * frac


def scheduled_lr(lr_start: float, lr_end: float | None, update: int, total_updates: int | None) -> float:
    """Half-cosine LR annealing from `lr_start` to `lr_end` across `[0, total_updates - 1]`."""
    if lr_end is None or total_updates is None or total_updates <= 1:
        return float(lr_start)
    frac = max(0.0, min(1.0, float(update) / float(total_updates - 1)))
    return float(lr_end) + 0.5 * (float(lr_start) - float(lr_end)) * (1.0 + math.cos(math.pi * frac))


def scheduled_ent_coef(ent_start: float, ent_end: float | None, update: int, total_updates: int | None) -> float:
    """Linear entropy annealing from `ent_start` to `ent_end` across `[0, total_updates - 1]`."""
    if ent_end is None or total_updates is None or total_updates <= 1:
        return float(ent_start)
    frac = max(0.0, min(1.0, float(update) / float(total_updates - 1)))
    return float(ent_start) + (float(ent_end) - float(ent_start)) * frac


def parse_stakes(stake: int = 1, stakes_spec: str | None = None) -> list[int]:
    """Parse `--stake` / `--stakes` into a validated list of stakes (1..8)."""
    raw = [int(x.strip()) for x in stakes_spec.split(",") if x.strip()] if stakes_spec else [int(stake)]
    if not raw or any(s < 1 or s > 8 for s in raw):
        raise ValueError(f"stakes must be integers in 1..8, got {raw!r}")
    return raw
