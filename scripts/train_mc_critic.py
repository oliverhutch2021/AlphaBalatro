#!/usr/bin/env python3
"""Collect exact Monte Carlo full-run outcomes under `p2 u60 + rsolve` and train a dedicated
non-myopic Disjoint Value Transformer for Fair-Play Neural Search (`az_search.py --critic-model`).

Two subcommands:
  1. `collect`: Run `VecEnv` with `p2 u60` (stochastic in macro shop/pack/skip phases for rich
     off-greedy state coverage, greedy + `solve_rounds_fast` in rounds), strictly excluding
     EVAL_BASE (9001), EXAM_BASE (5003), and RESERVE_BASE (912121). Saves compact float16 shards
     labelled with exact Monte Carlo `(won, ending_stage, final_ante)`.
  2. `train`: First benchmarks `p2 u60`'s existing PPO Disjoint Critic on the held-out validation
     shard (Log-Loss, Brier, AUROC, 25-stage CE), then trains a dedicated MC Value Transformer
     with AdamW + Cosine LR + BF16 and saves `best.pt` compatible with `az_search.py --critic-model`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_policy as tp
from balatro_meta import VecEnv
from balatro_meta import policy_schema as schema


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Fast exact AUROC via rank sum."""
    y = y_true.astype(np.bool_)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y) + 1, dtype=np.float64)
    pos_rank_sum = float(ranks[y].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _eval_probs(y_win: np.ndarray, y_stage: np.ndarray, p_win: np.ndarray, stage_ce: float) -> dict:
    p = np.clip(p_win.astype(np.float64), 1e-6, 1.0 - 1e-6)
    y = y_win.astype(np.float64)
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    auc = _auroc(y_win, p)
    return {
        "n": int(len(y)),
        "win_rate": float(y.mean()),
        "pred_mean": float(p.mean()),
        "brier": brier,
        "logloss": logloss,
        "auroc": auc,
        "stage_ce": float(stage_ce),
    }


def cmd_collect(a: argparse.Namespace) -> None:
    torch = tp.need_torch()
    torch.set_float32_matmul_precision("high")
    device = tp.device_of(torch, False)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)

    model, _ = tp.load_model(torch, Path(a.model), device)
    model.eval()
    pp = tp.Parts(torch, model)
    e = tp.engine()
    obs_len = e.OBS_LEN

    out_dir = Path(a.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("shard_*.npz"))
    shard_idx = len(existing)

    env = VecEnv(
        a.envs,
        seed=a.seed,
        stake=a.stake,
        threads=a.threads,
        auto=True,
        skips=True,
        full_actions=True,
    )
    env.discard_candidates(model.discards)

    # Strict seed separation: exclude EVAL_BASE, EXAM_BASE, and RESERVE_BASE.
    held_out = (
        tp.eval_seeds(e, tp.EVAL_BASE, 50_000)
        + tp.eval_seeds(e, tp.EXAM_BASE, 50_000)
        + tp.eval_seeds(e, 912121, 50_000)
    )
    env.reject_seeds(held_out)

    n = a.envs
    guard = tp.Guard(n, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)
    blinds_cleared = np.zeros(n, dtype=np.int32)
    ep_steps = np.zeros(n, dtype=np.int32)

    # Per-env episode trajectory buffers: list of (obs_fp16, ante_u8, is_macro_u8)
    ep_bufs: list[list[tuple[np.ndarray, int, int]]] = [[] for _ in range(n)]

    # Shard accumulator
    sh_obs: list[np.ndarray] = []
    sh_won: list[int] = []
    sh_stage: list[int] = []
    sh_ante: list[int] = []
    sh_macro: list[int] = []

    def flush_shard() -> None:
        nonlocal shard_idx, sh_obs, sh_won, sh_stage, sh_ante, sh_macro
        if not sh_obs:
            return
        path = out_dir / f"shard_{shard_idx:04d}.npz"
        np.savez_compressed(
            path,
            obs=np.stack(sh_obs, axis=0),
            won=np.asarray(sh_won, dtype=np.uint8),
            stage=np.asarray(sh_stage, dtype=np.uint8),
            ante=np.asarray(sh_ante, dtype=np.uint8),
            is_macro=np.asarray(sh_macro, dtype=np.uint8),
        )
        print(
            f"  [shard {shard_idx:04d}] saved {len(sh_obs):,} states "
            f"(win={100*np.mean(sh_won):.2f}%, macro={100*np.mean(sh_macro):.1f}%) -> {path}",
            flush=True,
        )
        shard_idx += 1
        sh_obs, sh_won, sh_stage, sh_ante, sh_macro = [], [], [], [], []

    gs = int(tp.layout()["global"][0])
    runs_done = 0
    wins_done = 0
    ante_sum = 0.0
    total_states = 0
    t0 = time.time()
    last_log = t0

    print(
        f"Collecting {a.runs:,} Gold Stake MC trajectories "
        f"(envs={n}, threads={a.threads}, rsolve={a.round_solver}, macro_temp={a.macro_temp}, "
        f"round_keep={a.round_keep}) -> {out_dir}",
        flush=True,
    )

    while runs_done < a.runs:
        obs = env.observe()
        leg_bool = guard.mask(env.legal_kinds())
        is_round = leg_bool[:, schema.PLAY] | leg_bool[:, schema.DISCARD]

        # Record observations BEFORE stepping: 100% of macro states, `round_keep` fraction of round states.
        antes_now = np.clip(np.rint(obs[:, gs] * 8.0), 1, 9).astype(np.int32)
        keep_round = rng.random(n) < a.round_keep
        for i in range(n):
            if (not is_round[i]) or keep_round[i]:
                ep_bufs[i].append((obs[i].astype(np.float16), int(antes_now[i]), int(not is_round[i])))

        # Choose moves: stochastic in macro phases (for off-greedy coverage), greedy in rounds.
        k_np = np.empty(n, dtype=np.int64)
        a_np = np.empty(n, dtype=np.uint64)
        with torch.no_grad():
            for s in range(0, n, a.micro):
                e_i = min(s + a.micro, n)
                x_t = torch.from_numpy(obs[s:e_i]).to(device, non_blocking=True)
                l_t = torch.from_numpy(leg_bool[s:e_i]).to(device, non_blocking=True)
                ir_sub = is_round[s:e_i]
                # Sample all, then overwrite round rows with greedy if requested.
                if a.macro_temp > 0.0:
                    kind_s, slot_s, to_s, cards_s, _, _ = pp.act(x_t, l_t, greedy=False, skip_value=True)
                    ks = kind_s.cpu().numpy()
                    ss = slot_s.cpu().numpy()
                    ts = to_s.cpu().numpy()
                    cs = cards_s.cpu().numpy()
                    if ir_sub.any():
                        idx_r = np.flatnonzero(ir_sub)
                        x_r = x_t[idx_r]
                        l_r = l_t[idx_r]
                        kr, sr, tr, cr, _, _ = pp.act(x_r, l_r, greedy=True, skip_value=True)
                        ks[idx_r] = kr.cpu().numpy()
                        ss[idx_r] = sr.cpu().numpy()
                        ts[idx_r] = tr.cpu().numpy()
                        cs[idx_r] = cr.cpu().numpy()
                else:
                    kind_s, slot_s, to_s, cards_s, _, _ = pp.act(x_t, l_t, greedy=True, skip_value=True)
                    ks = kind_s.cpu().numpy()
                    ss = slot_s.cpu().numpy()
                    ts = to_s.cpu().numpy()
                    cs = cards_s.cpu().numpy()
                k_np[s:e_i] = ks
                a_np[s:e_i] = tp.to_moves(ks, ss, ts, cs)

        # Apply fast fair-play round solver on round steps.
        if a.round_solver > 0:
            rows = [i for i in range(n) if k_np[i] in (schema.PLAY, schema.DISCARD)]
            if rows:
                solved = env._env.solve_rounds_fast(
                    rows,
                    [int(k_np[i]) for i in rows],
                    [int(a_np[i]) for i in rows],
                    int(a.round_solver),
                )
                for i, (verdict, sk, sa, _, _) in zip(rows, solved, strict=True):
                    if verdict == 3:  # Verdict::Changed
                        k_np[i] = sk
                        a_np[i] = np.uint64(sa)

        _, done, _, refused, _ = env.step(k_np, a_np)
        cleared = env.cleared
        blinds_cleared += cleared.astype(np.int32)
        ep_steps += 1
        cut = (ep_steps >= 800) & (~done)
        ended = done | cut
        guard.after(k_np, refused, ended)
        guard.count_shop(leg_bool, ended)

        if ended.any():
            endings = dict(env.take_endings()) if done.any() else {}
            for i in np.flatnonzero(done | cut):
                ii = int(i)
                end = endings[ii] if done[ii] else env.cut_run(ii)
                won = int(bool(end["won"]))
                stage = int(tp.evaluation_stage(end, int(blinds_cleared[ii])))
                f_ante = min(max(int(end["ante"]), 1), 9)
                for ob16, an, is_m in ep_bufs[ii]:
                    sh_obs.append(ob16)
                    sh_won.append(won)
                    sh_stage.append(stage)
                    sh_ante.append(an)
                    sh_macro.append(is_m)
                    total_states += 1
                ep_bufs[ii].clear()
                blinds_cleared[ii] = 0
                ep_steps[ii] = 0
                runs_done += 1
                wins_done += won
                ante_sum += f_ante
                if len(sh_obs) >= a.shard_size:
                    flush_shard()

        now = time.time()
        if now - last_log >= 30.0:
            el = now - t0
            wr = 100.0 * wins_done / max(1, runs_done)
            ma = ante_sum / max(1, runs_done)
            print(
                f"  [{runs_done:6d}/{a.runs}] WR={wr:5.2f}% ante={ma:.2f} | "
                f"states={total_states:,} | {runs_done / max(1.0, el):.2f} runs/s ({el:.0f}s)",
                flush=True,
            )
            last_log = now

    flush_shard()
    el = time.time() - t0
    print(
        f"Collection complete: {runs_done:,} runs, WR={100*wins_done/max(1,runs_done):.2f}%, "
        f"ante={ante_sum/max(1,runs_done):.2f}, {total_states:,} states in {el:.1f}s",
        flush=True,
    )


def cmd_train(a: argparse.Namespace) -> None:
    torch = tp.need_torch()
    F = torch.nn.functional
    torch.set_float32_matmul_precision("high")
    device = tp.device_of(torch, False)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    data_dir = Path(a.data_dir).expanduser()
    shards = sorted(data_dir.glob("shard_*.npz"))
    if len(shards) < 2:
        raise SystemExit(f"Need at least 2 shards in {data_dir} (found {len(shards)}).")

    val_shards = shards[-a.val_shards :]
    tr_shards = list(shards[: -a.val_shards])
    if a.extra_data_dir:
        for ed in [s.strip() for s in a.extra_data_dir.split(",") if s.strip()]:
            extra_sh = sorted(Path(ed).expanduser().glob("shard_*.npz"))
            tr_shards.extend(extra_sh)
    print(f"Streaming {len(tr_shards)} train shards + loading {len(val_shards)} val shard(s)...", flush=True)

    def load_shard(p: Path):
        d = np.load(p)
        is_mac = d["is_macro"] if "is_macro" in d else (1 - d["is_round"].astype(np.uint8))
        return d["obs"], d["won"], d["stage"], d["ante"], is_mac

    va_obs_l, va_won_l, va_st_l, va_an_l, va_mac_l = [], [], [], [], []
    for p in val_shards:
        o, w, st, an, mc = load_shard(p)
        va_obs_l.append(o)
        va_won_l.append(w)
        va_st_l.append(st)
        va_an_l.append(an)
        va_mac_l.append(mc)
    va_obs = np.concatenate(va_obs_l, axis=0)
    va_won = np.concatenate(va_won_l, axis=0)
    va_stage = np.concatenate(va_st_l, axis=0)
    va_ante = np.concatenate(va_an_l, axis=0)
    va_macro = np.concatenate(va_mac_l, axis=0)
    del va_obs_l, va_won_l, va_st_l, va_an_l, va_mac_l
    print(
        f"  Val: {len(va_obs):,} states (WR={100*va_won.mean():.2f}%, macro={100*va_macro.mean():.1f}%)",
        flush=True,
    )

    def eval_critic(net, sig_win: float, tag: str) -> dict:
        net.eval()
        n_v = len(va_obs)
        p_blend = np.empty(n_v, dtype=np.float32)
        p_stage = np.empty(n_v, dtype=np.float32)
        p_td = np.empty(n_v, dtype=np.float32)
        ce_sum = 0.0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, n_v, a.batch):
                e_i = min(s + a.batch, n_v)
                x = torch.from_numpy(va_obs[s:e_i].astype(np.float32)).to(device, non_blocking=True)
                y_st = torch.from_numpy(va_stage[s:e_i].astype(np.int64)).to(device, non_blocking=True)
                _, _, cls = net.encode(x)
                v_raw = net.value(cls)
                vt = ((v_raw[:, 0] if v_raw.dim() == 2 else v_raw).float() * sig_win).clamp(0.0, 1.0)
                st_log = net.stage_logits(cls).float()
                ce_sum += float(F.cross_entropy(st_log, y_st, reduction="sum").item())
                ps = torch.softmax(st_log, dim=-1)[:, 24]
                p_td[s:e_i] = vt.cpu().numpy()
                p_stage[s:e_i] = ps.cpu().numpy()
                p_blend[s:e_i] = (0.5 * vt + 0.5 * ps).cpu().numpy()
        ce = ce_sum / max(1, n_v)
        m_all = _eval_probs(va_won, va_stage, p_blend, ce)
        m_st = _eval_probs(va_won, va_stage, p_stage, ce)
        mask_a16 = (va_ante <= 6) & (va_macro == 1)
        m_a16 = _eval_probs(va_won[mask_a16], va_stage[mask_a16], p_blend[mask_a16], ce)
        print(
            f"  [{tag}] ALL blend: logloss={m_all['logloss']:.4f} brier={m_all['brier']:.4f} "
            f"auc={m_all['auroc']:.4f} stCE={ce:.4f} | stage_win: ll={m_st['logloss']:.4f} "
            f"auc={m_st['auroc']:.4f} | A1-6 macro: ll={m_a16['logloss']:.4f} "
            f"brier={m_a16['brier']:.4f} auc={m_a16['auroc']:.4f}",
            flush=True,
        )
        return {"all": m_all, "stage": m_st, "a16_macro": m_a16}

    # Baseline benchmark: evaluate init checkpoint's PPO Disjoint Critic on the exact same validation set!
    init_ck = torch.load(a.init, map_location="cpu", weights_only=False)
    base_cfg = dict(init_ck.get("critic_cfg") or init_ck["cfg"])
    base_cfg.setdefault("stage_head", True)
    base_cfg.setdefault("arch", "v1")
    base_spread = tp.Spread(state=(init_ck.get("state") or {}).get("spread"))
    base_sig = float(base_spread.sigma()[0])
    if "critic" in init_ck:
        base_c = tp.build_model(torch, **base_cfg).to(device)
        tp.load_widened(torch, base_c, init_ck["critic"])
        print(f"\nBaseline PPO Critic ({a.init}, sig_win={base_sig:.4f}):", flush=True)
        eval_critic(base_c, base_sig, "PPO-base")
        del base_c
        torch.cuda.empty_cache()

    # Build target MC Value Transformer (warm-started if dims match, else fresh wider model).
    cfg = dict(base_cfg)
    cfg["d"] = int(a.width)
    cfg["layers"] = int(a.layers)
    cfg["heads"] = int(a.heads)
    cfg["ff"] = int(a.width * 3)
    cfg["stage_head"] = True
    net = tp.build_model(torch, **cfg).to(device)
    train_sig = 1.0
    if (
        a.warm_start
        and "critic" in init_ck
        and cfg["d"] == base_cfg.get("d")
        and cfg["layers"] == base_cfg.get("layers")
        and cfg["heads"] == base_cfg.get("heads")
    ):
        tp.load_widened(torch, net, init_ck["critic"])
        train_sig = base_sig
        print(f"Warm-started MC Critic from {a.init} ({cfg['d']}w x {cfg['layers']}L x {cfg['heads']}H, train_sig={train_sig:.4f}).", flush=True)
    else:
        print(f"Initialized fresh MC Critic ({cfg['d']}w x {cfg['layers']}L x {cfg['heads']}H).", flush=True)

    n_params = sum(p.numel() for p in net.parameters())
    print(f"MC Value Transformer params: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    est_steps_per_ep = len(tr_shards) * math.ceil(200_000 / a.batch)
    total_steps = a.epochs * est_steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=a.lr * 0.05)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ll = 1e9
    history = []

    for ep in range(1, a.epochs + 1):
        net.train()
        t_ep = time.time()
        loss_sum = 0.0
        st_sum = 0.0
        win_sum = 0.0
        nb = 0
        shard_order = list(tr_shards)
        np.random.shuffle(shard_order)
        for sp in shard_order:
            tr_obs, tr_won, tr_stage, _, _ = load_shard(sp)
            perm = np.random.permutation(len(tr_obs))
            if a.subsample < 1.0:
                perm = perm[: max(1, int(len(perm) * a.subsample))]
            for s in range(0, len(perm), a.batch):
                idx = perm[s : s + a.batch]
                x = torch.from_numpy(tr_obs[idx].astype(np.float32)).to(device, non_blocking=True)
                yw = torch.from_numpy(tr_won[idx].astype(np.float32)).to(device, non_blocking=True)
                yst = torch.from_numpy(tr_stage[idx].astype(np.int64)).to(device, non_blocking=True)
                yd = yst.float() / 24.0

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, _, cls = net.encode(x)
                    v_raw = net.value(cls).float()
                    st_log = net.stage_logits(cls).float()
                    l_st = F.cross_entropy(st_log, yst)
                    v0 = (v_raw[:, 0] if v_raw.dim() == 2 else v_raw) * train_sig
                    l_win = F.mse_loss(v0, yw)
                    l_dep = F.mse_loss(v_raw[:, 1], yd) if v_raw.dim() == 2 else 0.0
                    loss = l_st + 2.0 * l_win + 0.5 * l_dep
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                loss_sum += float(loss.item())
                st_sum += float(l_st.item())
                win_sum += float(l_win.item())
                nb += 1
            del tr_obs, tr_won, tr_stage, perm

        dt = time.time() - t_ep
        print(
            f"\nEpoch {ep}/{a.epochs} ({dt:.1f}s) train: loss={loss_sum/nb:.4f} "
            f"stCE={st_sum/nb:.4f} winMSE={win_sum/nb:.4f} lr={sched.get_last_lr()[0]:.2e}",
            flush=True,
        )
        m = eval_critic(net, train_sig, f"ep{ep:02d}")
        history.append({"epoch": ep, **m})
        ll = m["all"]["logloss"]
        if ll < best_ll:
            best_ll = ll
            ckpt = {
                "cfg": init_ck["cfg"],
                "critic": net.state_dict(),
                "critic_cfg": cfg,
                "state": {"spread": {"ms": [train_sig * train_sig, 1.0], "batches": 1000}},
                "mc_metrics": m,
                "mc_epoch": ep,
            }
            torch.save(ckpt, out_dir / "best.pt")
            print(f"  -> Saved new best MC Critic (val logloss={ll:.4f}) to {out_dir / 'best.pt'}", flush=True)

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2))
    print(f"\nDone! Best val logloss={best_ll:.4f} saved at {out_dir / 'best.pt'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect")
    c.add_argument("--model", required=True)
    c.add_argument("--out-dir", default="~/.cache/balatro-meta/mc_critic_v1")
    c.add_argument("--stake", type=int, default=8)
    c.add_argument("--runs", type=int, default=12000)
    c.add_argument("--envs", type=int, default=1024)
    c.add_argument("--threads", type=int, default=12)
    c.add_argument("--micro", type=int, default=512)
    c.add_argument("--round-solver", type=int, default=3)
    c.add_argument("--macro-temp", type=float, default=1.0)
    c.add_argument("--round-keep", type=float, default=0.25)
    c.add_argument("--shard-size", type=int, default=200000)
    c.add_argument("--seed", type=int, default=202601)

    t = sub.add_parser("train")
    t.add_argument("--data-dir", default="~/.cache/balatro-meta/mc_critic_v1")
    t.add_argument("--extra-data-dir", default="", help="Optional comma-separated extra shard directories for training")
    t.add_argument("--init", required=True)
    t.add_argument("--out-dir", default="models/policy/mc-critic-v1")
    t.add_argument("--width", type=int, default=256)
    t.add_argument("--layers", type=int, default=6)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--warm-start", action="store_true")
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--wd", type=float, default=1e-2)
    t.add_argument("--subsample", type=float, default=1.0)
    t.add_argument("--val-shards", type=int, default=1)
    t.add_argument("--seed", type=int, default=42)

    a = p.parse_args()
    if a.cmd == "collect":
        cmd_collect(a)
    else:
        cmd_train(a)


if __name__ == "__main__":
    main()
