"""Paired-Seed Dr.GRPO (Group Relative Policy Optimization) for AlphaBalatro.

Eliminates the two biggest bottlenecks of standard PPO on Gold Stake Balatro:
1. Seed-luck variance (~60-70% of Gold Stake outcome): runs `G` parallel copies (default 8)
   on the EXACT SAME Balatro seed (`n_seeds x G = 2,048` envs) to full episode completion,
   centering rewards strictly within each seed group (`A = (R - mean_seed(R)) / std_global`).
   - Free-win seeds (`8/8`) contribute exact zero noise.
   - Only swing seeds (`1/8..7/8`) drive strong win gradients, giving joint multi-step credit
     to coupled strategies (e.g. `Director's Cut -> RerollBoss`, `Tarot Merchant -> deck fixing`).
2. Disjoint Critic cash confounding (`V(s')` bias): requires NO Critic network at all (zero
   value bootstrapping, zero Critic VRAM, ~2x faster learning steps).

Fair-play & compatibility:
- Rejects all 10,000 `EVAL_BASE` and 10,000 `EXAM_BASE` seeds.
- Policy sees only screen observations (`VecEnv.observe_subset`).
- Saves checkpoints, 10k Gold `EVAL_BASE` telemetry, and JSONL logs in the exact format read
  by `scripts/train_policy.py` and the live viewer (`localhost:8790`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))

import train_policy as tp  # noqa: E402
from balatro_meta import ppo_step as ppo_mod  # noqa: E402
from balatro_meta.env import VecEnv  # noqa: E402


def pack_cards_u32(cards_bool: np.ndarray) -> np.ndarray:
    bits = (1 << np.arange(cards_bool.shape[-1], dtype=np.uint32))[None, :]
    return (cards_bool.astype(np.uint32) * bits).sum(axis=-1, dtype=np.uint32)


def unpack_cards_bool_torch(torch, packed_u32, device, width: int = tp.MAX_HAND):
    shifts = torch.arange(width, dtype=torch.int64, device=device)[None, :]
    return ((packed_u32.to(device=device, dtype=torch.int64)[:, None] >> shifts) & 1).bool()


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def run_group_rollouts(
    torch,
    pp: tp.Parts,
    env: VecEnv,
    seeds: list[str],
    group_size: int,
    device,
    max_steps: int = 550,
    shop_temp: float = 1.0,
):
    """Roll out `len(seeds)` seeds x `group_size` identical copies each to complete episode end.

    Returns `(traj_dict_cpu, ep_won, ep_blinds, ep_ante, ep_moves, play_s)`.
    """
    t0 = time.time()
    n_seeds = len(seeds)
    N = n_seeds * group_size
    assert N == env.n, f"env.n={env.n} != {n_seeds}*{group_size}"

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

    chunks_env: list[np.ndarray] = []
    chunks_x: list[np.ndarray] = []
    chunks_leg: list[np.ndarray] = []
    chunks_k: list[np.ndarray] = []
    chunks_s: list[np.ndarray] = []
    chunks_to: list[np.ndarray] = []
    chunks_c: list[np.ndarray] = []
    chunks_lp: list[np.ndarray] = []
    chunks_sh: list[np.ndarray] = []

    pp.m.eval()
    obs_len = tp.engine().OBS_LEN
    obs_buf = np.empty((N, obs_len), dtype=np.float32)
    leg_buf = np.empty((N, tp.N_KINDS), dtype=np.uint8)

    for _ in range(max_steps):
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

        # Subset Guard masking (exact parity with Guard.mask)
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
        with torch.no_grad():
            if abs(shop_temp - 1.0) < 1e-6:
                k_t, s_t, to_t, c_t, lp_t, _ = pp.act(x_t, leg_t, greedy=False, skip_value=True)
            else:
                # Copy 0 of each seed group uses T=1.0; copies 1..G-1 use shop_temp in Shop/Pack/BlindSelect.
                # Always record exact behavior logp under T=1.0 policy? No — record exact sampling logp
                # so importance ratio r = pi_theta / pi_behavior is unbiased.
                m_net = pp.m
                span_start, has_slot_t, has_to_t = pp._tables(device)
                leg_ref = pp.refine_legal(x_t, leg_t)
                h, pres, cls = m_net.encode(x_t)
                kl = m_net.kind_logits(cls, leg_ref)
                is_macro = leg_ref[:, tp.LEAVE_SHOP] | leg_ref[:, tp.PACK_SKIP] | leg_ref[:, tp.SELECT_BLIND]
                is_explore_copy = torch.from_numpy((act_idx % group_size) > 0).to(device)
                inv_t = torch.where(
                    is_macro & is_explore_copy,
                    torch.full((m,), 1.0 / shop_temp, device=device),
                    torch.ones(m, device=device),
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
                # Exact behavior logp of the sampled move
                lp_t = tp.cat_logp(torch, kl_s, k_t)
                lp_t = lp_t + torch.where(has_slot, tp.cat_logp(torch, sl_s, slot_tok), 0.0)
                to_tok = pp.slot_token(k_t, to_t)
                lp_t = lp_t + torch.where(has_to, tp.cat_logp(torch, tl, to_tok), 0.0)
                lp_t = lp_t + torch.where(has_cards, pp._cards_logp(torch, cl, here, c_t, lo, hi), 0.0)

        k_np = k_t.cpu().numpy()
        s_np = s_t.cpu().numpy()
        to_np = to_t.cpu().numpy()
        c_np = c_t.cpu().numpy()
        lp_np = lp_t.cpu().numpy().astype(np.float32)

        chunks_env.append(act_idx.astype(np.int32))
        chunks_x.append(x_view.astype(np.float16).copy())
        chunks_leg.append(leg_sub.copy())
        chunks_k.append(k_np.astype(np.int16))
        chunks_s.append(s_np.astype(np.int16))
        chunks_to.append(to_np.astype(np.int16))
        chunks_c.append(pack_cards_u32(c_np))
        chunks_lp.append(lp_np)
        chunks_sh.append(in_shop.copy())

        args_np = tp.to_moves(k_np, s_np, to_np, c_np)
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

        # Update subset Guard state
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

    traj = {
        "env_id": np.concatenate(chunks_env),
        "x": np.concatenate(chunks_x, axis=0),
        "legal": np.concatenate(chunks_leg, axis=0),
        "kind": np.concatenate(chunks_k),
        "slot": np.concatenate(chunks_s),
        "to": np.concatenate(chunks_to),
        "cards_u32": np.concatenate(chunks_c),
        "logp": np.concatenate(chunks_lp),
        "in_shop": np.concatenate(chunks_sh),
    }
    return traj, ep_won, ep_blinds, ep_ante, ep_moves, time.time() - t0


def compute_dr_grpo_advantages(
    ep_won: np.ndarray,
    ep_blinds: np.ndarray,
    group_size: int,
    swing_depth_w: float = 0.04,
    brick_depth_w: float = 0.20,
) -> tuple[np.ndarray, dict[str, float]]:
    """Dr.GRPO within-seed centered episode advantage normalized by global std (zero seed-luck noise)."""
    n_seeds = len(ep_won) // group_size
    wg = ep_won.reshape(n_seeds, group_size).astype(np.float32)
    bg = ep_blinds.reshape(n_seeds, group_size).astype(np.float32) / 24.0
    wins_per_seed = wg.sum(axis=1, keepdims=True)
    any_win = wins_per_seed > 0.5
    all_win = wins_per_seed >= (group_size - 0.5)
    dw = np.where(all_win, 0.0, np.where(any_win, swing_depth_w, brick_depth_w))
    r_g = wg + dw * bg
    adv_g = r_g - r_g.mean(axis=1, keepdims=True)
    # Exact zero on all-win seeds
    adv_g = np.where(all_win, 0.0, adv_g)
    std = float(adv_g.std())
    if std > 1e-6:
        adv_g = adv_g / std
    stats = {
        "brick_frac": float((wins_per_seed == 0).mean()),
        "swing_frac": float(((wins_per_seed > 0) & (wins_per_seed < group_size)).mean()),
        "easy_frac": float((wins_per_seed == group_size).mean()),
        "mean_win": float(wg.mean()),
    }
    return adv_g.reshape(-1).astype(np.float32), stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="checkpoint directory (viewer-compatible)")
    ap.add_argument("--init", required=True, help="starting policy checkpoint (also frozen KL reference)")
    ap.add_argument("--report", default=None)
    ap.add_argument("--seeds-per-update", type=int, default=256, help="unique Gold seeds per update")
    ap.add_argument("--group-size", type=int, default=8, help="identical copies per seed (256*8 = 2,048 runs)")
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--micro", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--lr-end", type=float, default=4e-6)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--dual-clip", type=float, default=3.0)
    ap.add_argument("--ref-kl-coef", type=float, default=0.015, help="DeepSeek-R1 KL anchor to frozen reference")
    ap.add_argument("--ent-coef", type=float, default=0.001)
    ap.add_argument("--shop-ent-mult", type=float, default=2.0)
    ap.add_argument("--shop-uni-coef", type=float, default=0.00015, help="clamped 1.5% floor on collapsed shop actions")
    ap.add_argument("--shop-temp", type=float, default=1.0, help="optional exploration temp in Shop/Pack for copies 1..G-1")
    ap.add_argument("--shop-adv-mult", type=float, default=1.0, help="optional advantage multiplier on Shop/Pack moves")
    ap.add_argument("--brick-depth-weight", type=float, default=0.20, help="depth weight on 0/G brick seeds")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-runs", type=int, default=10000)
    ap.add_argument("--eval-envs", type=int, default=2048)
    ap.add_argument("--max-updates", type=int, default=60)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    torch = tp.need_torch()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = tp.device_of(torch, False)
    e = tp.engine()

    folder = Path(a.dir)
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder / "latest.pt"
    log_jsonl = ROOT / "results/policy" / f"{folder.name}-log.jsonl"

    if latest.exists():
        model, ck = tp.load_model(torch, latest, device)
        state = ck["state"]
        print(f"Resuming Paired-Seed GRPO from {latest} at u={state['updates']}", flush=True)
    else:
        model, ck = tp.load_model(torch, Path(a.init), device)
        state = {
            "updates": 0,
            "steps": 0,
            "seconds": 0.0,
            "stats": tp.new_stats(),
            "history": [],
            "recent": [],
            "book": None,
            "evals": [],
            "seed_cursor": 0,
        }
        print(f"Starting Paired-Seed GRPO from {a.init} (G={a.group_size}, {a.seeds_per_update} seeds/update)", flush=True)

    ref, _ = tp.load_model(torch, Path(a.init), device)
    ref.eval()
    for q in ref.parameters():
        q.requires_grad_(False)
    pp = tp.Parts(torch, model, value_detached=True)
    pp_ref = tp.Parts(torch, ref, value_detached=True)

    opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
    if latest.exists() and "opt" in ck:
        opt.load_state_dict(ck["opt"])

    N = a.seeds_per_update * a.group_size
    env = VecEnv(N, seed=a.seed * 100003 + 7, stake=a.stake, threads=a.threads, auto=True, skips=True, full_actions=True)
    env.discard_candidates(True)
    held_out = tp.eval_seeds(e, tp.EVAL_BASE, max(a.eval_runs, tp.EVAL_RUNS)) + tp.eval_seeds(e, tp.EXAM_BASE, tp.EVAL_RUNS)
    held_set = set(held_out)
    env.reject_seeds(held_out)

    # Compile encode() for training microbatch (keep eager for shrinking-batch rollout!)
    # Note: model.encode is called with variable m during rollout, so we keep it eager FP32/TF32
    # (for w256 on 4070 Ti, eager FP32/TF32 runs 2,048 complete episodes in ~28s with zero recompile overhead!).
    train_seed_base = 8_800_000 + a.seed * 1_000_003
    seed_cursor = int(state.get("seed_cursor", 0))
    stop = {"now": False}

    def on_signal(*_):
        stop["now"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    def next_fresh_seeds(k: int) -> list[str]:
        nonlocal seed_cursor
        out = []
        while len(out) < k:
            sd = e.run_seed(train_seed_base, seed_cursor)
            seed_cursor += 1
            if sd not in held_set:
                out.append(sd)
        return out

    evals_jsonl = folder / "evals.jsonl"

    def evaluate_and_record(eval_model, u: int, steps: int) -> None:
        """The 10,000 unseen Gold seeds, greedy; recorded in the state, in <dir>/evals.jsonl (what the viewer reads)
        and printed. Telemetry is written after the record and can never stop the run."""
        eval_model.eval()
        t_ev = time.time()
        ev_seeds = tp.eval_seeds(e, tp.EVAL_BASE, a.eval_runs)
        st_ev, stages_ev, book_ev = tp.play_seeds(
            torch, tp.Parts(torch, eval_model, value_detached=True), device, e, ev_seeds, n_envs=a.eval_envs,
            threads=a.threads, skips=True, shop_cap=tp.SHOP_CAP, greedy=True, measure_order=False,
            stake=a.stake, full_actions=True, no_move_card=True,
        )
        wins_ev, runs_ev = st_ev["wins"], st_ev["runs"]
        lo, hi = tp.wilson(wins_ev, runs_ev)
        ante_ev = sum((i + 1) * k for i, k in enumerate(st_ev["ante_hist"])) / max(runs_ev, 1)
        ev_rec = {
            "update": u,
            "updates": u,
            "steps": steps,
            "runs": runs_ev,
            "wins": wins_ev,
            "win_rate": round(wins_ev / max(runs_ev, 1), 5),
            "win_ci": [round(lo, 5), round(hi, 5)],
            "mean_ante": round(ante_ev, 4),
            "eval_stake": a.stake,
            "survival": tp.survival(st_ev["ante_hist"]),
        }
        state.setdefault("evals", []).append(dict(ev_rec))
        state["evals"].sort(key=lambda r: r.get("update", 0))
        append_jsonl(evals_jsonl, {**ev_rec, "run_stages": "".join(stages_ev)})  # stage letters, for pairing
        print(
            f"eval at update {u} ({steps:,} moves): won {100*wins_ev/max(runs_ev, 1):.2f}% "
            f"({100*lo:.2f}% to {100*hi:.2f}%) of {runs_ev:,}, mean final ante {ante_ev:.2f}, "
            f"alive {ev_rec['survival']} ({time.time()-t_ev:.0f} s)",
            flush=True,
        )
        try:
            tel = book_ev.telemetry
            if tel.jokers or tel.stacks:
                (folder / f"telemetry-u{u:06d}.json").write_text(json.dumps(tel.summarize(min_offered=10), indent=2))
        except Exception as exc:  # noqa: BLE001 - telemetry is a readout, never a reason to stop
            print(f"telemetry for update {u} not written: {type(exc).__name__}: {exc}", flush=True)

    # Evaluations lost to a crash: every eval-<u>.pt in the folder up to the resumed update without a record is
    # evaluated now, from that checkpoint (before 10 Dec the run crashed after each evaluation, before saving it).
    if a.eval_every > 0:
        done_u = {int(r.get("update", r.get("updates", -1))) for r in state.get("evals", [])}
        for ckp in sorted(folder.glob("eval-*.pt")):
            try:
                cu = int(ckp.stem.split("-")[1])
            except (IndexError, ValueError):
                continue
            if cu in done_u or cu > state["updates"]:
                continue
            ck_model, ck_ck = tp.load_model(torch, ckp, device)
            ck_steps = int(((ck_ck.get("state") or {}).get("steps")) or 0)
            print(f"evaluating update {cu} again from {ckp.name} (its evaluation was not saved)", flush=True)
            evaluate_and_record(ck_model, cu, ck_steps)
            del ck_model
            tp.save(torch, latest, model, {"opt": opt.state_dict(), "state": state, "kind": "grpo"})

    t_start = time.time()
    seconds0 = float(state.get("seconds", 0.0))

    while state["updates"] < a.max_updates and not stop["now"]:
        u = int(state["updates"]) + 1
        cur_lr = ppo_mod.scheduled_lr(a.lr, a.lr_end, u - 1, a.max_updates)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        batch_seeds = next_fresh_seeds(a.seeds_per_update)
        traj, ep_won, ep_blinds, ep_ante, ep_moves, play_s = run_group_rollouts(
            torch, pp, env, batch_seeds, a.group_size, device, max_steps=550, shop_temp=a.shop_temp
        )
        ep_adv, gstats = compute_dr_grpo_advantages(
            ep_won, ep_blinds, a.group_size, swing_depth_w=0.04, brick_depth_w=a.brick_depth_weight
        )

        # Broadcast episode advantages with exact Dr.GRPO episode-length normalization so every episode in a
        # seed group carries equal total gradient mass (eliminates long-win vs short-loss length bias: sum_g = 0).
        mean_len = float(np.maximum(ep_moves, 1).mean())
        ep_adv_len = ep_adv * (mean_len / np.maximum(ep_moves.astype(np.float32), 1.0))
        step_adv = ep_adv_len[traj["env_id"]]
        if abs(a.shop_adv_mult - 1.0) > 1e-6:
            step_adv = np.where(traj["in_shop"], step_adv * a.shop_adv_mult, step_adv)
        keep_idx = np.flatnonzero(np.abs(step_adv) > 1e-6)
        n_total_moves = len(step_adv)
        n_kept = len(keep_idx)

        # Learn on GPU in microbatches streamed cleanly from CPU RAM (peak VRAM < 4.5 GB!)
        t_learn = time.time()
        model.train()
        pg_sum = ent_sum = kl_sum = ref_kl_sum = clip_sum = first_kl_sum = 0.0
        ent_s_sum = ent_s_n = ent_r_sum = ent_r_n = 0.0
        n_mb_done = 0

        for ep in range(a.epochs):
            perm = keep_idx[np.random.permutation(n_kept)]
            for b0 in range(0, n_kept, a.minibatch):
                mb = perm[b0 : b0 + a.minibatch]
                if len(mb) < a.micro:
                    continue
                opt.zero_grad(set_to_none=True)
                n_mb = len(mb)
                for c0 in range(0, n_mb, a.micro):
                    sub = mb[c0 : c0 + a.micro]
                    w = len(sub) / n_mb
                    xf = torch.from_numpy(traj["x"][sub]).to(device, dtype=torch.float32, non_blocking=True)
                    lg = torch.from_numpy(traj["legal"][sub]).to(device, non_blocking=True)
                    kk = torch.from_numpy(traj["kind"][sub]).to(device, dtype=torch.long, non_blocking=True)
                    ss = torch.from_numpy(traj["slot"][sub]).to(device, dtype=torch.long, non_blocking=True)
                    tt = torch.from_numpy(traj["to"][sub]).to(device, dtype=torch.long, non_blocking=True)
                    cc = unpack_cards_bool_torch(torch, torch.from_numpy(traj["cards_u32"][sub]), device)
                    lp_old = torch.from_numpy(traj["logp"][sub]).to(device, non_blocking=True)
                    adv = torch.from_numpy(step_adv[sub]).to(device, non_blocking=True)
                    sh = torch.from_numpy(traj["in_shop"][sub]).to(device, non_blocking=True)

                    lp, ent, _ = pp.evaluate(xf, lg, kk, ss, tt, cc)
                    log_ratio = (lp - lp_old).clamp(-20.0, 20.0)
                    ratio = torch.exp(log_ratio)
                    surr = torch.min(ratio * adv, ratio.clamp(1.0 - a.clip, 1.0 + a.clip) * adv)
                    if a.dual_clip > 0.0:
                        surr = torch.where(adv < 0, torch.max(surr, a.dual_clip * adv), surr)
                    pg_loss = -surr.mean()

                    # DeepSeek-R1 unbiased KL anchor to frozen reference checkpoint
                    ref_kl = pg_loss.new_zeros(())
                    if a.ref_kl_coef > 0.0:
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            lp_ref, _, _ = pp_ref.evaluate(xf, lg, kk, ss, tt, cc)
                        d_ref = (lp_ref.float() - lp).clamp(-10.0, 10.0)
                        ref_kl = (torch.exp(d_ref) - d_ref - 1.0).mean()

                    ew = ent * torch.where(sh, a.shop_ent_mult, 1.0)
                    is_free = (kk == tp.MOVE_CARD) | (kk == tp.MOVE_JOKER)
                    ew = torch.where(is_free, torch.zeros_like(ew), ew)
                    loss = pg_loss + a.ref_kl_coef * ref_kl - a.ent_coef * ew.mean()
                    if a.shop_uni_coef > 0.0 and getattr(pp, "last_uni_ce", None) is not None:
                        sh_f = sh.float()
                        loss = loss + a.shop_uni_coef * (pp.last_uni_ce * sh_f).sum() / sh_f.sum().clamp_min(1.0)
                    (loss * w).backward()

                    with torch.no_grad():
                        lr_d = log_ratio.detach()
                        pg_sum += float(pg_loss.item()) * w
                        ent_sum += float(ent.detach().mean().item()) * w
                        kl_sum += float(((ratio.detach() - 1.0) - lr_d).mean().item()) * w
                        ref_kl_sum += float(ref_kl.detach().item()) * w
                        clip_sum += float(((ratio.detach() - 1.0).abs() > a.clip).float().mean().item()) * w
                        if n_mb_done == 0 and ep == 0:
                            first_kl_sum += float(((ratio.detach() - 1.0) - lr_d).mean().item()) * w
                        sh_f = sh.float()
                        rd_f = (~sh).float()
                        ent_s_sum += float((ent.detach() * sh_f).sum().item())
                        ent_s_n += float(sh_f.sum().item())
                        ent_r_sum += float((ent.detach() * rd_f).sum().item())
                        ent_r_n += float(rd_f.sum().item())

                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                n_mb_done += 1

        learn_s = time.time() - t_learn
        # Update viewer stats
        stats = state["stats"]
        stats["runs"] += N
        stats["wins"] += int(ep_won.sum())
        stats["moves"] += int(n_total_moves)
        for an in ep_ante:
            stats["ante_hist"][int(an) - 1] += 1
        recent = state["recent"]
        for w_i, a_i in zip(ep_won, ep_ante):
            recent.append((int(w_i), int(a_i)))
        if len(recent) > 10000:
            del recent[:-5000]
        last = recent[-2000:]
        rec_win = sum(x for x, _ in last) / max(len(last), 1)
        rec_ante = sum(y for _, y in last) / max(len(last), 1)
        state["updates"] = u
        state["steps"] = int(state["steps"]) + n_total_moves
        state["seconds"] = seconds0 + (time.time() - t_start)
        state["seed_cursor"] = seed_cursor

        ent_s = ent_s_sum / max(ent_s_n, 1.0)
        ent_r = ent_r_sum / max(ent_r_n, 1.0)
        kl_avg = kl_sum / max(n_mb_done, 1)
        rkl_avg = ref_kl_sum / max(n_mb_done, 1)
        clip_avg = clip_sum / max(n_mb_done, 1)
        pg_avg = pg_sum / max(n_mb_done, 1)
        vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        rate = n_total_moves / max(play_s + learn_s, 1e-6)
        print(
            f"update {u:3d}: {stats['runs']:,} runs, last 2,000: won {100*rec_win:.2f}%, "
            f"mean final ante {rec_ante:.2f}; seeds brick/swing/easy "
            f"{100*gstats['brick_frac']:.0f}%/{100*gstats['swing_frac']:.0f}%/{100*gstats['easy_frac']:.0f}%, "
            f"policy {pg_avg:.4f}, kl {kl_avg:.4f} (first {first_kl_sum:.5f}), ref_kl {rkl_avg:.4f}, "
            f"clipped {clip_avg:.3f}, entropy shop/round {ent_s:.3f}/{ent_r:.3f}, "
            f"play/learn {play_s:.0f}/{learn_s:.0f} s, {rate:,.0f} moves/s, VRAM {vram_gb:.1f}GB",
            flush=True,
        )
        append_jsonl(
            log_jsonl,
            {
                "update": u,
                "steps": state["steps"],
                "seconds": round(state["seconds"], 1),
                "lr": cur_lr,
                "policy": round(pg_avg, 5),
                "value": 0.0,
                "kl": round(kl_avg, 5),
                "ref_kl": round(rkl_avg, 5),
                "first_kl": round(first_kl_sum, 5),
                "clip": round(clip_avg, 5),
                "entropy": round(ent_sum / max(n_mb_done, 1), 5),
                "entropy_shop": round(ent_s, 5),
                "entropy_round": round(ent_r, 5),
                "play_s": round(play_s, 1),
                "learn_s": round(learn_s, 1),
                "gpu_peak_gb": round(vram_gb, 2),
                "recent_win_rate": round(rec_win, 5),
                "recent_mean_ante": round(rec_ante, 4),
                "brick_frac": round(gstats["brick_frac"], 4),
                "swing_frac": round(gstats["swing_frac"], 4),
                "easy_frac": round(gstats["easy_frac"], 4),
                "braked": False,
            },
        )
        state["history"].append(
            {
                "update": u,
                "runs": stats["runs"],
                "moves": state["steps"],
                "win_rate": round(rec_win, 5),
                "mean_ante": round(rec_ante, 4),
            }
        )
        tp.save(torch, latest, model, {"opt": opt.state_dict(), "state": state, "kind": "grpo"})

        # Periodic 10,000-seed unseen Gold EVAL_BASE evaluation
        if a.eval_every > 0 and u % a.eval_every == 0:
            eval_path = folder / f"eval-{u:06d}.pt"
            tp.save(torch, eval_path, model, {"state": state, "kind": "grpo"})
            evaluate_and_record(model, u, state["steps"])
            model.train()
            tp.save(torch, latest, model, {"opt": opt.state_dict(), "state": state, "kind": "grpo"})

    if a.report:
        rp = Path(a.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps({"evals": state.get("evals", []), "updates": state["updates"], "runs": state["stats"]["runs"]}, indent=2))
    print(f"Paired-Seed GRPO finished: u={state['updates']}, runs={state['stats']['runs']:,}.", flush=True)


if __name__ == "__main__":
    main()
