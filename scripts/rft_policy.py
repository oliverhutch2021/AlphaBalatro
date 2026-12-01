"""Fair-play Rejection-Sampled Self-Imitation (RFT / Expert Iteration) for Balatro policy models.

Workflow (100% fair-play: screen observations only, EVAL_BASE and EXAM_BASE seeds strictly rejected):
  1. harvest: roll out fresh games on high stakes (e.g. 6,7,8,8), keeping ONLY winning 8-Ante trajectories
              in compact chunked .npz files (~4 KB/move).
  2. train:   KL-regularized supervised fine-tuning on those winning trajectories (value head frozen so
              100%-win data never biases the critic; Gold Stake wins upweighted via --stake-weights).
  3. compare: paired unseen-seed A/B gate comparing base vs RFT checkpoint on Pure Gold Stake (Stake 8).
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

import diagnose_policy as dp
import train_policy as tp


def parse_stake_weights(spec: str | None) -> dict[int, float]:
    """Parse `--stake-weights` like '6:1.0,7:1.5,8:2.5' into a stake -> positive weight dict."""
    out: dict[int, float] = {}
    if not spec:
        return out
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        k_s, v_s = part.split(":", 1)
        st, w = int(k_s.strip()), float(v_s.strip())
        if st < 1 or st > 8 or w <= 0.0:
            raise ValueError(f"invalid stake weight entry {part!r}")
        out[st] = w
    return out


def pack_cards_u32(cards: np.ndarray) -> np.ndarray:
    """Pack (B, MAX_HAND) bool card masks into (B,) uint32 bitmasks."""
    bits = (1 << np.arange(cards.shape[1], dtype=np.uint32))[None, :]
    return (cards.astype(np.uint32) * bits).sum(axis=1, dtype=np.uint32)


def unpack_cards_bool(packed: np.ndarray, width: int = tp.MAX_HAND) -> np.ndarray:
    """Unpack (B,) uint32 bitmasks back into (B, width) bool arrays."""
    bits = (1 << np.arange(width, dtype=np.uint32))[None, :]
    return ((packed[:, None].astype(np.uint32) & bits) != 0)


def act_with_temp(torch, pp: tp.Parts, x, legal, temp: float = 1.0):
    """Sample actions from `pp` with optional temperature scaling on kind & slot logits."""
    if abs(temp - 1.0) < 1e-6:
        return pp.act(x, legal, greedy=False)
    m = pp.m
    inv_t = 1.0 / max(float(temp), 1e-3)
    h, present, cls = m.encode(x)
    kl = m.kind_logits(cls, legal)
    kl_t = torch.where(kl > -1e8, kl * inv_t, kl)
    kind = torch.distributions.Categorical(logits=kl_t).sample()
    sl, sok = m.slot_logits(h, present, cls, kind)
    has_slot = torch.isin(kind, torch.tensor(list(tp.SLOT_GROUP), device=x.device)) & sok.any(1)
    sl_t = torch.where(sl > -1e8, sl * inv_t, sl)
    st = torch.distributions.Categorical(logits=sl_t).sample()
    st = torch.where(has_slot, st, torch.zeros_like(st))
    slot = torch.zeros_like(kind)
    for k, g in tp.SLOT_GROUP.items():
        slot = torch.where(kind == k, st - m.spans[g][0], slot)
    slot = torch.where(has_slot, slot, torch.full_like(slot, -1))
    slot_tok = pp.slot_token(kind, slot)
    tl, tok = m.to_logits(h, present, cls, kind, slot_tok)
    has_to = torch.isin(kind, torch.tensor(tp.HAS_TO, device=x.device)) & tok.any(1)
    tt = torch.distributions.Categorical(logits=tl).sample()
    to = torch.zeros_like(kind)
    for k in tp.HAS_TO:
        to = torch.where(kind == k, tt - m.spans[tp.SLOT_GROUP[k]][0], to)
    to = torch.where(has_to, to, torch.full_like(to, -1))
    lo, hi = pp.lo_hi(kind, x, slot)
    cand = pp.is_candidate(kind, slot) & has_slot
    has_cards = (hi > 0) & ~cand
    cl, here = m.card_logits(h, present, cls, kind, slot_tok, pp.forced(x) & has_cards[:, None])
    has_cards = has_cards & here.any(1)
    cards = tp.sample_cards(torch, cl, here, lo, hi, greedy=False) & has_cards[:, None]
    cards = torch.where(cand[:, None], pp.candidate_cards(x, kind, slot), cards)
    logp = tp.cat_logp(torch, kl, kind)
    logp = logp + torch.where(has_slot, tp.cat_logp(torch, sl, slot_tok), torch.zeros_like(logp))
    to_tok = pp.slot_token(kind, to)
    logp = logp + torch.where(has_to, tp.cat_logp(torch, tl, to_tok), torch.zeros_like(logp))
    if has_cards.any():
        idx = has_cards.nonzero(as_tuple=True)[0]
        logp = logp.index_add(0, idx, tp.cards_logp(torch, cl[idx], here[idx], cards[idx], lo[idx], hi[idx]))
    return kind, slot, to, cards, logp, m.value(cls)


def flush_chunk(out_dir: Path, chunk_idx: int, runs: list[dict]) -> Path:
    """Write a batch of winning trajectories to a compact compressed/uncompressed .npz chunk."""
    obs = np.concatenate([r["obs"] for r in runs], axis=0)
    legal = np.concatenate([r["legal"] for r in runs], axis=0)
    kind = np.concatenate([r["kind"] for r in runs], axis=0)
    slot = np.concatenate([r["slot"] for r in runs], axis=0)
    to = np.concatenate([r["to"] for r in runs], axis=0)
    cards = np.concatenate([r["cards"] for r in runs], axis=0)
    stake = np.concatenate([np.full(len(r["kind"]), r["stake"], dtype=np.uint8) for r in runs], axis=0)
    run_id = np.concatenate([np.full(len(r["kind"]), r["run_id"], dtype=np.int32) for r in runs], axis=0)
    path = out_dir / f"chunk-{chunk_idx:04d}.npz"
    np.savez(path, obs=obs, legal=legal, kind=kind, slot=slot, to=to, cards=cards, stake=stake, run_id=run_id)
    return path


def harvest(a) -> dict:
    """Roll out fresh games on specified stakes and save ONLY winning 8-Ante trajectories."""
    torch = tp.need_torch()
    tp.fast_float32(torch, a)
    from balatro_meta.env import VecEnv

    e = tp.engine()
    device = tp.device_of(torch, a.cpu)
    model, _ = tp.load_model(torch, Path(a.model), device)
    model.eval()
    fa = bool(a.full_actions or getattr(model, "full_actions", False))
    nmc = bool(a.no_move_card or getattr(model, "no_move_card", False))
    if fa and not getattr(model, "full_actions", False):
        model.set_full_actions(True)
    if nmc and not getattr(model, "no_move_card", False):
        model.set_no_move_card(True)
    pp = tp.Parts(torch, model, value_detached=True)

    stakes = tp.parse_stakes(a.stake, a.stakes)
    N = int(a.envs)
    env = VecEnv(N, seed=int(a.seed), stake=stakes[0], threads=int(a.threads),
                 auto=True, skips=bool(a.skips), full_actions=fa)
    if len(stakes) > 1:
        env.set_stakes(stakes)
    env.discard_candidates(getattr(model, "discards", True))
    # Fair-play guarantee: never harvest any EVAL_BASE or EXAM_BASE seed.
    held_out = tp.eval_seeds(e, tp.EVAL_BASE, tp.EVAL_RUNS) + tp.eval_seeds(e, tp.EXAM_BASE, tp.EVAL_RUNS)
    env.reject_seeds(held_out)
    env_stakes = [stakes[i % len(stakes)] for i in range(N)]

    guard = tp.Guard(N, skips=bool(a.skips), shop_cap=int(a.shop_cap), full_actions=fa, no_move_card=nmc)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("chunk-*.npz"):
        old.unlink()

    # Per-env active trajectory buffers (cleared immediately on loss so RAM stays tiny).
    ep_obs: list[list[np.ndarray]] = [[] for _ in range(N)]
    ep_leg: list[list[np.ndarray]] = [[] for _ in range(N)]
    ep_k: list[list[int]] = [[] for _ in range(N)]
    ep_s: list[list[int]] = [[] for _ in range(N)]
    ep_t: list[list[int]] = [[] for _ in range(N)]
    ep_c: list[list[int]] = [[] for _ in range(N)]
    moves = np.zeros(N, dtype=np.int64)

    pending_wins: list[dict] = []
    chunk_idx = 0
    total_runs = 0
    total_wins = 0
    total_win_moves = 0
    stake_runs: dict[int, int] = {s: 0 for s in sorted(set(stakes))}
    stake_wins: dict[int, int] = {s: 0 for s in sorted(set(stakes))}
    trunc = 0
    held_set = set(held_out)
    t0 = time.time()
    last_print = t0
    x_np = env.observe()

    print(f"Harvesting winning runs from {a.model} across stakes {stakes} (N={N}, temp={a.temp:.2f}, "
          f"target_wins={a.target_wins}, max_runs={a.max_runs})...", flush=True)

    while total_wins < a.target_wins and total_runs < a.max_runs:
        x = torch.from_numpy(x_np).to(device)
        legal_np = guard.mask(env.legal_kinds())
        legal = torch.from_numpy(legal_np).to(device)
        with torch.no_grad(), tp.autocast(torch, device):
            kind, slot, to, cards, _, _ = act_with_temp(torch, pp, x, legal, temp=a.temp)
        k_np = kind.cpu().numpy()
        s_np = slot.cpu().numpy()
        t_np = to.cpu().numpy()
        c_np = cards.cpu().numpy()
        c_u32 = pack_cards_u32(c_np)
        x_f16 = x_np.astype(np.float16)

        args = tp.to_moves(k_np, s_np, t_np, c_np)
        _, done, won, refused, _ = env.step(k_np, args)
        moves += 1
        cut = (moves >= tp.MAX_MOVES) & ~done
        ended = done | cut

        # Record only non-refused moves (guard ensures refused moves are rare anyway).
        for i in range(N):
            if not refused[i]:
                ep_obs[i].append(x_f16[i].copy())
                ep_leg[i].append(legal_np[i].copy())
                ep_k[i].append(int(k_np[i]))
                ep_s[i].append(int(s_np[i]))
                ep_t[i].append(int(t_np[i]))
                ep_c[i].append(int(c_u32[i]))
            if ended[i]:
                st_i = env_stakes[i]
                total_runs += 1
                stake_runs[st_i] += 1
                if bool(won[i]) and len(ep_k[i]) > 0:
                    total_wins += 1
                    stake_wins[st_i] += 1
                    total_win_moves += len(ep_k[i])
                    pending_wins.append({
                        "run_id": total_wins,
                        "stake": st_i,
                        "obs": np.stack(ep_obs[i], axis=0),
                        "legal": np.stack(ep_leg[i], axis=0),
                        "kind": np.asarray(ep_k[i], dtype=np.uint8),
                        "slot": np.asarray(ep_s[i], dtype=np.int8),
                        "to": np.asarray(ep_t[i], dtype=np.int8),
                        "cards": np.asarray(ep_c[i], dtype=np.uint32),
                    })
                    if len(pending_wins) >= a.chunk_wins:
                        flush_chunk(out_dir, chunk_idx, pending_wins)
                        chunk_idx += 1
                        pending_wins.clear()
                ep_obs[i].clear()
                ep_leg[i].clear()
                ep_k[i].clear()
                ep_s[i].clear()
                ep_t[i].clear()
                ep_c[i].clear()
                moves[i] = 0
                if cut[i]:
                    env.cut_run(i)
                    seed_next = e.run_seed(int(a.seed) + 99991, trunc)
                    while seed_next in held_set:
                        trunc += 1
                        seed_next = e.run_seed(int(a.seed) + 99991, trunc)
                    env.set_seed(i, seed_next)
                    trunc += 1

        guard.after(k_np, refused, ended)
        guard.count_shop(legal_np, ended)
        x_np = env.observe()

        now = time.time()
        if now - last_print >= 15.0:
            dt = now - t0
            per_st = ", ".join(
                f"S{s}:{stake_wins[s]}/{stake_runs[s]}({stake_wins[s]/max(stake_runs[s],1)*100:.1f}%)"
                for s in sorted(stake_runs)
            )
            print(f"[{dt:5.0f}s] runs={total_runs:,} wins={total_wins:,}/{a.target_wins} "
                  f"({total_wins/max(total_runs,1)*100:.2f}%, {total_win_moves:,} win moves) | {per_st}", flush=True)
            last_print = now

    if pending_wins:
        flush_chunk(out_dir, chunk_idx, pending_wins)
        chunk_idx += 1
        pending_wins.clear()

    dt = time.time() - t0
    manifest = {
        "kind": "rft_harvest",
        "model": tp.shown(a.model),
        "stakes": stakes,
        "temp": float(a.temp),
        "seed": int(a.seed),
        "runs": total_runs,
        "wins": total_wins,
        "win_moves": total_win_moves,
        "chunks": chunk_idx,
        "per_stake": {
            str(s): {"runs": stake_runs[s], "wins": stake_wins[s],
                     "win_rate": round(stake_wins[s] / max(stake_runs[s], 1), 5)}
            for s in sorted(stake_runs)
        },
        "seconds": round(dt, 1),
    }
    tp.write_json(out_dir / "manifest.json", manifest)
    print(f"Harvest done in {dt:.1f}s: {total_wins:,} wins / {total_runs:,} runs ({total_win_moves:,} moves, "
          f"{chunk_idx} chunks) -> {out_dir}", flush=True)
    return manifest


def kind_kl_div(torch, ref_logits, cur_logits):
    """Exact categorical KL(p_ref || p_cur) over legal move kinds (masked logits <= -1e8 ignored)."""
    valid = ref_logits > -1e8
    # Replace masked entries cleanly before log_softmax to avoid NaNs.
    r_clean = torch.where(valid, ref_logits.float(), torch.full_like(ref_logits.float(), -1e9))
    c_clean = torch.where(valid, cur_logits.float(), torch.full_like(cur_logits.float(), -1e9))
    log_p_ref = torch.log_softmax(r_clean, dim=-1)
    log_p_cur = torch.log_softmax(c_clean, dim=-1)
    p_ref = torch.where(valid, torch.exp(log_p_ref), torch.zeros_like(log_p_ref))
    diff = torch.where(valid, log_p_ref - log_p_cur, torch.zeros_like(log_p_ref))
    return (p_ref * diff).sum(dim=-1).clamp(min=0.0)


def train_rft(a) -> dict:
    """KL-regularized supervised fine-tuning on harvested winning trajectories (value head frozen)."""
    torch = tp.need_torch()
    tp.fast_float32(torch, a)
    device = tp.device_of(torch, a.cpu)
    torch.manual_seed(int(a.seed))
    rng = np.random.default_rng(int(a.seed))

    data_dir = Path(a.data)
    chunks = sorted(data_dir.glob("chunk-*.npz"))
    if not chunks:
        raise SystemExit(f"no chunk-*.npz files found in {data_dir}")

    # Load all harvested winning transitions into RAM (typically 200k-800k moves = ~1-3 GB in fp16).
    obs_l, leg_l, k_l, s_l, t_l, c_l, st_l, rid_l = [], [], [], [], [], [], [], []
    for p in chunks:
        z = np.load(p)
        obs_l.append(z["obs"])
        leg_l.append(z["legal"])
        k_l.append(z["kind"])
        s_l.append(z["slot"])
        t_l.append(z["to"])
        c_l.append(z["cards"])
        st_l.append(z["stake"])
        rid_l.append(z["run_id"])
    obs = np.concatenate(obs_l, axis=0)
    legal = np.concatenate(leg_l, axis=0)
    kind = np.concatenate(k_l, axis=0)
    slot = np.concatenate(s_l, axis=0)
    to = np.concatenate(t_l, axis=0)
    cards_u32 = np.concatenate(c_l, axis=0)
    stake = np.concatenate(st_l, axis=0)
    run_id = np.concatenate(rid_l, axis=0)
    del obs_l, leg_l, k_l, s_l, t_l, c_l, st_l, rid_l

    # Split train / held-out validation strictly by whole run_id.
    unique_runs = np.unique(run_id)
    rng.shuffle(unique_runs)
    n_val_runs = max(1, round(len(unique_runs) * float(a.val_frac))) if len(unique_runs) >= 5 else 0
    val_run_set = set(unique_runs[:n_val_runs].tolist())
    is_val = np.isin(run_id, list(val_run_set)) if n_val_runs > 0 else np.zeros(len(run_id), dtype=bool)
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)

    w_map = parse_stake_weights(a.stake_weights)
    weights = np.ones(len(kind), dtype=np.float32)
    for st_k, w_v in w_map.items():
        weights[stake == st_k] = float(w_v)

    # Load target model and frozen KL-anchor reference copy.
    model, init_ck = tp.load_model(torch, Path(a.init), device)
    ref_model, _ = tp.load_model(torch, Path(a.init), device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Freeze value head so 100%-win RFT trajectories NEVER bias the critic toward V=1.0.
    value_ids = {id(p) for p in model.value_head.parameters()}
    train_params = []
    for p in model.parameters():
        if id(p) in value_ids:
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            train_params.append(p)

    pp = tp.Parts(torch, model, value_detached=True)
    opt = torch.optim.AdamW(train_params, lr=float(a.lr), weight_decay=float(a.weight_decay), eps=1e-5)

    B = int(a.batch)
    micro = min(int(a.micro), B)
    steps_per_ep = max(1, math.ceil(len(train_idx) / B))
    total_steps = steps_per_ep * int(a.epochs)
    t0 = time.time()

    def eval_split(indices: np.ndarray) -> dict:
        if len(indices) == 0:
            return {"nll": None, "kl": None, "kind_acc": None}
        model.eval()
        tot_w = 0.0
        nll_sum = 0.0
        kl_sum = 0.0
        k_hit = 0.0
        with torch.no_grad():
            for off in range(0, len(indices), micro):
                sub = indices[off:off + micro]
                x = torch.from_numpy(obs[sub].astype(np.float32)).to(device)
                lg = torch.from_numpy(legal[sub]).to(device)
                kd = torch.from_numpy(kind[sub].astype(np.int64)).to(device)
                sl = torch.from_numpy(slot[sub].astype(np.int64)).to(device)
                tt = torch.from_numpy(to[sub].astype(np.int64)).to(device)
                cd = torch.from_numpy(unpack_cards_bool(cards_u32[sub])).to(device)
                sw = torch.from_numpy(weights[sub]).to(device)
                with tp.autocast(torch, device):
                    lp, _, _ = pp.evaluate(x, lg, kd, sl, tt, cd)
                    _, _, cls_cur = model.encode(x)
                    kl_cur = model.kind_logits(cls_cur, lg)
                    _, _, cls_ref = ref_model.encode(x)
                    kl_ref = ref_model.kind_logits(cls_ref, lg)
                kld = kind_kl_div(torch, kl_ref, kl_cur)
                nll_sum += float((-lp.float() * sw).sum())
                kl_sum += float(kld.sum())
                k_hit += float((kl_cur.argmax(1) == kd).float().sum())
                tot_w += float(sw.sum())
        n = float(len(indices))
        return {
            "nll": round(nll_sum / max(tot_w, 1e-8), 5),
            "kl": round(kl_sum / max(n, 1.0), 5),
            "kind_acc": round(k_hit / max(n, 1.0), 4),
        }

    base_val = eval_split(val_idx)
    print(f"RFT train: {len(train_idx):,} train moves, {len(val_idx):,} val moves ({len(unique_runs):,} winning runs) | "
          f"base val={base_val} | lr={a.lr:.1e}, kl_coef={a.kl_coef}, stake_weights={w_map}", flush=True)

    best_score = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict] = []
    gstep = 0

    for ep in range(int(a.epochs)):
        t_ep = time.time()
        perm = rng.permutation(train_idx)
        model.train()
        tr_nll = tr_kl = 0.0
        n_steps = 0
        for off in range(0, len(perm), B):
            mb = perm[off:off + B]
            frac = min(1.0, gstep / max(total_steps - 1, 1))
            lr_now = float(a.lr_end) + 0.5 * (float(a.lr) - float(a.lr_end)) * (1.0 + math.cos(math.pi * frac))
            for g in opt.param_groups:
                g["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            mb_n = len(mb)
            mb_nll = mb_kl = 0.0
            for c in range(0, mb_n, micro):
                sub = mb[c:c + micro]
                scale = len(sub) / mb_n
                x = torch.from_numpy(obs[sub].astype(np.float32)).to(device)
                lg = torch.from_numpy(legal[sub]).to(device)
                kd = torch.from_numpy(kind[sub].astype(np.int64)).to(device)
                sl = torch.from_numpy(slot[sub].astype(np.int64)).to(device)
                tt = torch.from_numpy(to[sub].astype(np.int64)).to(device)
                cd = torch.from_numpy(unpack_cards_bool(cards_u32[sub])).to(device)
                sw = torch.from_numpy(weights[sub]).to(device)
                with torch.no_grad(), tp.autocast(torch, device):
                    _, _, cls_ref = ref_model.encode(x)
                    kl_ref = ref_model.kind_logits(cls_ref, lg)
                with tp.autocast(torch, device):
                    lp, _, _ = pp.evaluate(x, lg, kd, sl, tt, cd)
                    _, _, cls_cur = model.encode(x)
                    kl_cur = model.kind_logits(cls_cur, lg)
                nll_loss = (-lp.float() * sw).sum() / sw.sum().clamp(min=1e-6)
                kl_loss = kind_kl_div(torch, kl_ref, kl_cur).mean()
                loss = nll_loss + float(a.kl_coef) * kl_loss
                (loss * scale).backward()
                mb_nll += float(nll_loss.detach()) * scale
                mb_kl += float(kl_loss.detach()) * scale
            torch.nn.utils.clip_grad_norm_(train_params, float(a.max_grad))
            opt.step()
            tr_nll += mb_nll
            tr_kl += mb_kl
            n_steps += 1
            gstep += 1

        val_m = eval_split(val_idx)
        score = val_m["nll"] if val_m["nll"] is not None else (tr_nll / max(n_steps, 1))
        if score <= best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ep_row = {
            "epoch": ep + 1,
            "train_nll": round(tr_nll / max(n_steps, 1), 5),
            "train_kl": round(tr_kl / max(n_steps, 1), 5),
            "val": val_m,
            "seconds": round(time.time() - t_ep, 1),
        }
        history.append(ep_row)
        print(f"epoch {ep + 1}/{a.epochs}: train nll={ep_row['train_nll']:.4f} kl={ep_row['train_kl']:.4f} | "
              f"val={val_m} ({ep_row['seconds']:.1f}s)", flush=True)

    model.load_state_dict(best_state)
    # Preserve critic spreads & beta cleanly from init checkpoint so PPO resumes seamlessly.
    init_state = init_ck.get("state") or {}
    saved_state = {}
    if "spread" in init_state:
        saved_state["spread"] = init_state["spread"]
    if "beta" in init_state:
        saved_state["beta"] = init_state["beta"]
    out_path = Path(a.out)
    tp.save(torch, out_path, model, {"kind": "rft", "init": tp.shown(a.init), "data": tp.shown(a.data),
                                     "state": saved_state})
    report = {
        "kind": "rft_train",
        "init": tp.shown(a.init),
        "data": tp.shown(a.data),
        "out": tp.shown(out_path),
        "train_moves": len(train_idx),
        "val_moves": len(val_idx),
        "winning_runs": len(unique_runs),
        "kl_coef": float(a.kl_coef),
        "stake_weights": w_map,
        "base_val": base_val,
        "history": history,
        "seconds": round(time.time() - t0, 1),
    }
    if a.report:
        tp.write_json(Path(a.report), report)
    print(f"Saved RFT checkpoint -> {out_path} ({report['seconds']:.1f}s)", flush=True)
    return report


def compare_rft(a) -> dict:
    """Paired unseen-seed A/B gate comparing base vs RFT checkpoint at a target stake."""
    torch = tp.need_torch()
    tp.fast_float32(torch, a)
    e = tp.engine()
    device = tp.device_of(torch, a.cpu)
    seeds = tp.eval_seeds(e, tp.EVAL_BASE, int(a.runs))
    results = []
    for label, path_s in (("base", a.base), ("cand", a.cand)):
        m, _ = tp.load_model(torch, Path(path_s), device)
        m.eval()
        fa = bool(a.full_actions or getattr(m, "full_actions", False))
        nmc = bool(a.no_move_card or getattr(m, "no_move_card", False))
        if fa and not getattr(m, "full_actions", False):
            m.set_full_actions(True)
        if nmc and not getattr(m, "no_move_card", False):
            m.set_no_move_card(True)
        pp = tp.Parts(torch, m, value_detached=True)
        t0 = time.time()
        stats, stages, book = tp.play_seeds(
            torch, pp, device, e, seeds, int(a.envs), int(a.threads), bool(a.skips),
            tp.SHOP_CAP, greedy=True, stake=int(a.stake), full_actions=fa, no_move_card=nmc,
        )
        dt = time.time() - t0
        wr = stats["wins"] / max(stats["runs"], 1)
        ante = sum((i + 1) * k for i, k in enumerate(stats["ante_hist"])) / max(stats["runs"], 1)
        pr = book.fields().get("per_run") or {}
        print(f"[{label}] Stake {a.stake} ({a.runs} seeds): win={wr*100:.2f}% ({stats['wins']}/{stats['runs']}), "
              f"ante={ante:.3f}, packs={pr.get('packs',0):.2f}, rerolls={pr.get('rerolls',0):.2f} ({dt:.1f}s)",
              flush=True)
        results.append({"label": label, "model": tp.shown(path_s), "win_rate": round(wr, 5),
                        "mean_ante": round(ante, 4), "stages": stages, "seconds": round(dt, 1)})
    paired = dp.paired_stats(results[0]["stages"], results[1]["stages"])
    print(f"Paired diff (cand - base): {paired['win_rate_diff']*100:+.2f} pp "
          f"(only_base={paired['only_a_won']}, only_cand={paired['only_b_won']}, p={paired['p_value']:.4f}, "
          f"blinds_diff={paired['blinds_diff']:+.3f})", flush=True)
    out = {"stake": int(a.stake), "runs": int(a.runs), "base": {k: v for k, v in results[0].items() if k != "stages"},
           "cand": {k: v for k, v in results[1].items() if k != "stages"}, "paired": paired}
    if a.out:
        tp.write_json(Path(a.out), out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Fair-play Rejection-Sampled Self-Imitation (RFT) for Balatro policies.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cpu", action="store_true")
    common.add_argument("--bf16", action="store_true")
    common.add_argument("--threads", type=int, default=14)
    common.add_argument("--full-actions", action="store_true")
    common.add_argument("--no-move-card", action="store_true")
    common.add_argument("--skips", action="store_true")

    h = sub.add_parser("harvest", parents=[common])
    h.add_argument("--model", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--stake", type=int, default=8)
    h.add_argument("--stakes", type=str, default="6,7,8,8")
    h.add_argument("--envs", type=int, default=1024)
    h.add_argument("--target-wins", type=int, default=3000)
    h.add_argument("--max-runs", type=int, default=60000)
    h.add_argument("--chunk-wins", type=int, default=200)
    h.add_argument("--temp", type=float, default=1.05)
    h.add_argument("--shop-cap", type=int, default=tp.SHOP_CAP)
    h.add_argument("--seed", type=int, default=777001)

    t = sub.add_parser("train", parents=[common])
    t.add_argument("--init", required=True)
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--report", type=str, default=None)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--micro", type=int, default=256)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--lr-end", type=float, default=5e-6)
    t.add_argument("--kl-coef", type=float, default=0.5)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--max-grad", type=float, default=0.5)
    t.add_argument("--val-frac", type=float, default=0.1)
    t.add_argument("--stake-weights", type=str, default="6:1.0,7:1.5,8:2.5")
    t.add_argument("--seed", type=int, default=42)

    c = sub.add_parser("compare", parents=[common])
    c.add_argument("--base", required=True)
    c.add_argument("--cand", required=True)
    c.add_argument("--stake", type=int, default=8)
    c.add_argument("--runs", type=int, default=1000)
    c.add_argument("--envs", type=int, default=1024)
    c.add_argument("--out", type=str, default=None)

    a = ap.parse_args()
    if a.cmd == "harvest":
        harvest(a)
    elif a.cmd == "train":
        train_rft(a)
    else:
        compare_rft(a)


if __name__ == "__main__":
    main()
