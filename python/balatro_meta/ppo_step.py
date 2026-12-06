"""Zero-sync GPU PPO gradient step, GAE, and curriculum schedules.

Replaces 18 forced `cudaStreamSynchronize()` calls per microbatch (`36,864` stalls/update) with a
single GPU accumulator vector transferred to CPU **once per minibatch** (`128` syncs/update, 288x fewer),
casts `fx[sub].float()` once per microbatch, and removes branching GPU syncs on `stage_head` loss.
"""
from __future__ import annotations

import math
from typing import Any

from balatro_meta.policy_schema import (
    DISCARD,
    FREE_DISCARD_SLOT,
    FREE_KINDS,
    FREE_PLAY_SLOT,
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


def _stage_loss_no_sync(torch: Any, st_owner: Any, cls_st: Any, st_t: Any) -> Any:
    """Branchless, zero-GPU-sync auxiliary 25-stage cross-entropy (ignores `-1` targets cleanly)."""
    valid = (st_t >= 0).float()
    ce = torch.nn.functional.cross_entropy(st_owner.stage_logits(cls_st), st_t.clamp_min(0), reduction="none")
    return (ce * valid).sum() / valid.sum().clamp_min(1.0)


def _warmup_disjoint_step(
    torch: Any,
    autocast_fn: Any,
    critic_model: Any,
    x_f: Any,
    fret_sub: Any,
    fstage_sub: Any,
    cfg: PpoStepConfig,
    weight: float,
    device: Any,
    acc: Any,
) -> None:
    with autocast_fn(torch, device):
        _, _, c_cls = critic_model.encode(x_f)
        v = critic_model.value(c_cls)
    vl = ((v - fret_sub) ** 2).sum(-1).mean()
    loss = cfg.value_coef * vl
    if fstage_sub is not None and cfg.stage_coef > 0.0 and getattr(critic_model, "has_stage_head", False):
        loss = loss + cfg.stage_coef * _stage_loss_no_sync(torch, critic_model, c_cls, fstage_sub.long())
    (loss * weight).backward()
    acc[1] += vl.detach() * weight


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
) -> dict[str, float]:
    """Accumulate PPO gradients over minibatch `mb` in `micro`-sized chunks with ONE GPU->CPU sync."""
    if autocast_fn is None:
        import contextlib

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
    )
    critic_spec: CriticSpec = DisjointCritic(critic) if critic is not None else SharedCritic(detached=pp.value_detached)

    fx, fl, fk, fs, ft, fc, flp, fadv, fret, *rest = batch
    fsh = rest[0] if len(rest) >= 1 else None
    fstage = rest[1] if len(rest) >= 2 else None
    n = len(mb)
    acc = torch.zeros(len(_METRIC_KEYS), dtype=torch.float32, device=device)
    free_t = torch.tensor(FREE_KINDS, dtype=fk.dtype, device=device)

    for c in range(0, n, micro):
        sub = mb[c : c + micro]
        w = len(sub) / n
        x_f = fx[sub].float()
        fstage_sub = fstage[sub] if fstage is not None else None

        if isinstance(critic_spec, DisjointCritic) and cfg.warm:
            _warmup_disjoint_step(
                torch, autocast_fn, critic_spec.model, x_f, fret[sub], fstage_sub, cfg, w, device, acc
            )
            continue

        with autocast_fn(torch, device):
            lp, ent, v_actor = pp.evaluate(x_f, fl[sub], fk[sub], fs[sub], ft[sub], fc[sub])
            if isinstance(critic_spec, DisjointCritic):
                _, _, c_cls = critic_spec.model.encode(x_f)
                v = critic_spec.model.value(c_cls)
            else:
                c_cls = pp.last_cls
                v = v_actor

        log_ratio = (lp - flp[sub]).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        adv = fadv[sub]
        surr = torch.min(ratio * adv, ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv)
        if cfg.dual_clip > 0.0:
            surr = torch.where(adv < 0, torch.max(surr, cfg.dual_clip * adv), surr)
        pg = -surr.mean()
        vl = ((v - fret[sub]) ** 2).sum(-1).mean()
        el = ent.mean()

        ew = ent if fsh is None else ent * torch.where(fsh[sub], cfg.shop_ent_mult, 1.0)
        is_free = torch.isin(fk[sub], free_t)
        ew = torch.where(is_free, torch.zeros_like(ew), ew)
        loss = cfg.value_coef * vl if cfg.warm else pg + cfg.value_coef * vl - cfg.ent_coef * ew.mean()

        st_owner = critic_spec.model if isinstance(critic_spec, DisjointCritic) else pp.m
        if fstage_sub is not None and cfg.stage_coef > 0.0 and getattr(st_owner, "has_stage_head", False):
            cls_st = c_cls.detach() if (isinstance(critic_spec, SharedCritic) and critic_spec.detached) else c_cls
            loss = loss + cfg.stage_coef * _stage_loss_no_sync(torch, st_owner, cls_st, fstage_sub.long())

        (loss * w).backward()

        # Pure on-device metric accumulation (ZERO cudaStreamSynchronize inside the microbatch loop!).
        with torch.no_grad():
            lr_d = log_ratio.detach()
            lr1 = lr_d.clamp(-1.0, 1.0)
            far = lr_d.abs() > 2.0
            acc[0] += pg.detach() * w
            acc[1] += vl.detach() * w
            acc[2] += el.detach() * w
            acc[3] += ((ratio.detach() - 1.0).abs() > cfg.clip).float().mean() * w
            acc[4] += ((ratio.detach() - 1.0) - lr_d).mean() * w
            acc[5] += ((torch.exp(lr1) - 1.0) - lr1).mean() * w
            if fsh is not None:
                sh = fsh[sub]
                sh_f = sh.float()
                rd_f = (~sh).float()
                acc[6] += (far & sh).sum().float()
                acc[7] += (far & ~sh).sum().float()
                acc[13] += (ent.detach() * sh_f).sum()
                acc[14] += sh_f.sum()
                acc[15] += (ent.detach() * rd_f).sum()
                acc[16] += rd_f.sum()
            else:
                acc[7] += far.sum().float()
            k_sub, sl_sub = fk[sub], fs[sub]
            for j, (_, mask) in enumerate(outlier_masks(k_sub, sl_sub)):
                acc[8 + j] += (far & mask).sum().float()

    # Single GPU -> CPU sync per minibatch!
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
