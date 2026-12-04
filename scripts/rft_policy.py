"""Fair-play Rejection-Sampled Self-Imitation (RFT / Expert Iteration) + Joint Critic Training.

Workflow (100% fair-play: screen observations only, EVAL_BASE and EXAM_BASE seeds strictly rejected):
  1. harvest: roll out fresh games on high stakes (e.g. Pure Gold Stake 8) with optional
              shop temperature and BlindSelect SkipBlind / RerollBoss exploration. Saves ALL
              winning 8-Ante trajectories, plus an importance-sampled share (`--loss-keep`) of
              losing runs with exact `(won, end_stage, pos, critic_weight)` labels for unbiased
              joint critic calibration.
  2. train:   either KL-regularized fine-tuning (`--init`) OR fresh larger-architecture training
              (`--fresh --width 384 --layers 6 --heads 6 --stage-head`) combining:
                - Policy NLL on winning trajectories (100% winning Shop/Pack/BlindSelect lines)
                - Optional round-only imitation weight on losing runs (`--round-loss-weight`)
                - Importance-weighted undetached Critic loss (`V_win`, `V_depth`, 25-way `end_stage` CE)
  3. compare: paired unseen-seed A/B gate comparing base vs candidate checkpoint on Pure Gold Stake.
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


def act_with_temp(torch, pp: tp.Parts, x, legal, temp: float = 1.0, shop_temp: float | None = None):
    """Sample actions from `pp` with optional temperature scaling (separate round vs shop/pack temp)
    and full slot/card legality refinement (0% refusals)."""
    stemp = float(temp if shop_temp is None else shop_temp)
    if abs(temp - 1.0) < 1e-6 and abs(stemp - 1.0) < 1e-6:
        return pp.act(x, legal, greedy=False)
    m = pp.m
    h, present, cls = m.encode(x)
    in_shop = legal[:, tp.LEAVE_SHOP] | legal[:, tp.PACK_SKIP]
    inv_t = torch.where(
        in_shop,
        torch.full((x.shape[0],), 1.0 / max(stemp, 1e-3), device=x.device),
        torch.full((x.shape[0],), 1.0 / max(float(temp), 1e-3), device=x.device),
    )[:, None]
    kl = m.kind_logits(cls, legal)
    kl_t = torch.where(kl > -1e8, kl * inv_t, kl)
    kind = torch.distributions.Categorical(logits=kl_t).sample()
    sl, sok = m.slot_logits(h, present, cls, kind)
    sl, sok = pp.refine_slot_logits(x, kind, sl, sok)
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
    cl, here = pp.refine_card_logits(x, kind, slot, cl, here)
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
    """Write a batch of trajectories to a compact .npz chunk."""
    obs = np.concatenate([r["obs"] for r in runs], axis=0)
    legal = np.concatenate([r["legal"] for r in runs], axis=0)
    kind = np.concatenate([r["kind"] for r in runs], axis=0)
    slot = np.concatenate([r["slot"] for r in runs], axis=0)
    to = np.concatenate([r["to"] for r in runs], axis=0)
    cards = np.concatenate([r["cards"] for r in runs], axis=0)
    pos = np.concatenate([r["pos"] for r in runs], axis=0)
    stake = np.concatenate([np.full(len(r["kind"]), r["stake"], dtype=np.uint8) for r in runs], axis=0)
    run_id = np.concatenate([np.full(len(r["kind"]), r["run_id"], dtype=np.int32) for r in runs], axis=0)
    won = np.concatenate([np.full(len(r["kind"]), r["won"], dtype=np.uint8) for r in runs], axis=0)
    end_stage = np.concatenate([np.full(len(r["kind"]), r["end_stage"], dtype=np.uint8) for r in runs], axis=0)
    c_weight = np.concatenate(
        [np.full(len(r["kind"]), r["critic_weight"], dtype=np.float32) for r in runs], axis=0
    )
    path = out_dir / f"chunk-{chunk_idx:04d}.npz"
    np.savez(
        path,
        obs=obs, legal=legal, kind=kind, slot=slot, to=to, cards=cards,
        pos=pos, stake=stake, run_id=run_id, won=won, end_stage=end_stage,
        critic_weight=c_weight,
    )
    return path


def harvest(a) -> dict:
    """Roll out fresh games on specified stakes, saving ALL winning trajectories plus an
    importance-sampled share (`--loss-keep`) of losing runs for unbiased joint critic calibration."""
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
    if getattr(a, "allow_move_card", False) and getattr(model, "no_move_card", False):
        model.set_no_move_card(False)
        nmc = False
    pp = tp.Parts(torch, model, value_detached=True)

    stakes = tp.parse_stakes(a.stake, a.stakes)
    N = int(a.envs)
    env = VecEnv(N, seed=int(a.seed), stake=stakes[0], threads=int(a.threads),
                 auto=True, skips=bool(a.skips), full_actions=fa)
    if len(stakes) > 1:
        env.set_stakes(stakes)
    env.discard_candidates(getattr(model, "discards", True))
    held_out = tp.eval_seeds(e, tp.EVAL_BASE, tp.EVAL_RUNS) + tp.eval_seeds(e, tp.EXAM_BASE, tp.EVAL_RUNS)
    env.reject_seeds(held_out)
    env_stakes = [stakes[i % len(stakes)] for i in range(N)]

    guard = tp.Guard(N, skips=bool(a.skips), shop_cap=int(a.shop_cap), full_actions=fa, no_move_card=nmc)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("chunk-*.npz"):
        old.unlink()

    rng = np.random.default_rng(int(a.seed) + 1337)
    loss_keep = float(np.clip(a.loss_keep, 0.0, 1.0))
    skip_early = float(a.skip_explore_early)
    skip_late = float(a.skip_explore_late)
    boss_reroll_p = float(a.reroll_boss_explore)
    shop_temp = float(a.shop_temp) if a.shop_temp is not None else float(a.temp)

    # Half the envs use skip exploration (if enabled) so we harvest both standard and skip-rich winning lines.
    env_skip_active = np.zeros(N, dtype=bool)
    if skip_early > 0.0 or skip_late > 0.0:
        env_skip_active[: max(1, (N * 2) // 3)] = True

    ep_obs: list[list[np.ndarray]] = [[] for _ in range(N)]
    ep_leg: list[list[np.ndarray]] = [[] for _ in range(N)]
    ep_k: list[list[int]] = [[] for _ in range(N)]
    ep_s: list[list[int]] = [[] for _ in range(N)]
    ep_t: list[list[int]] = [[] for _ in range(N)]
    ep_c: list[list[int]] = [[] for _ in range(N)]
    ep_pos: list[list[int]] = [[] for _ in range(N)]
    moves = np.zeros(N, dtype=np.int64)
    blinds = np.zeros(N, dtype=np.int64)
    ep_skips = np.zeros(N, dtype=np.int64)
    ep_rboss = np.zeros(N, dtype=np.int64)

    pending: list[dict] = []
    chunk_idx = 0
    saved_run_id = 0
    total_runs = 0
    total_wins = 0
    total_kept_losses = 0
    total_win_moves = 0
    total_loss_moves = 0
    wins_with_skip = 0
    wins_with_rboss = 0
    total_win_skips = 0
    stake_runs: dict[int, int] = {s: 0 for s in sorted(set(stakes))}
    stake_wins: dict[int, int] = {s: 0 for s in sorted(set(stakes))}
    trunc = 0
    held_set = set(held_out)
    t0 = time.time()
    last_print = t0
    x_np = env.observe()

    print(
        f"Harvesting from {a.model} across stakes {stakes} (N={N}, temp={a.temp:.2f}, shop_temp={shop_temp:.2f}, "
        f"skip_explore={skip_early:.2f}/{skip_late:.2f}, rboss={boss_reroll_p:.2f}, loss_keep={loss_keep:.2f}, "
        f"target_wins={a.target_wins}, max_runs={a.max_runs})...",
        flush=True,
    )

    while total_wins < a.target_wins and total_runs < a.max_runs:
        x = torch.from_numpy(x_np).to(device)
        legal_np = guard.mask(env.legal_kinds())
        legal = torch.from_numpy(legal_np).to(device)
        pos_now = env.positions_now()
        ante_now = env.antes()
        with torch.no_grad(), tp.autocast(torch, device):
            kind, slot, to, cards, _, _ = act_with_temp(
                torch, pp, x, legal, temp=a.temp, shop_temp=shop_temp
            )
        k_np = kind.cpu().numpy()
        s_np = slot.cpu().numpy()
        t_np = to.cpu().numpy()
        c_np = cards.cpu().numpy()

        # Exploratory BlindSelect overrides (natural selection via winning-run filtering!)
        if skip_early > 0.0 or skip_late > 0.0:
            can_skip = env_skip_active & legal_np[:, tp.SKIP_BLIND] & (k_np == tp.SELECT_BLIND)
            if can_skip.any():
                probs = np.where(ante_now <= 2, skip_early, np.where(ante_now <= 6, skip_late, 0.0))
                do_skip = can_skip & (rng.random(N) < probs)
                if do_skip.any():
                    k_np[do_skip] = tp.SKIP_BLIND
                    s_np[do_skip] = -1
                    t_np[do_skip] = -1
                    c_np[do_skip] = False
        if boss_reroll_p > 0.0:
            can_rb = legal_np[:, tp.REROLL_BOSS] & (k_np == tp.SELECT_BLIND)
            if can_rb.any():
                do_rb = can_rb & (rng.random(N) < boss_reroll_p)
                if do_rb.any():
                    k_np[do_rb] = tp.REROLL_BOSS
                    s_np[do_rb] = -1
                    t_np[do_rb] = -1
                    c_np[do_rb] = False

        c_u32 = pack_cards_u32(c_np)
        x_f16 = x_np.astype(np.float16)

        args = tp.to_moves(k_np, s_np, t_np, c_np)
        _, done, won, refused, ante_end = env.step(k_np, args)
        cleared = env.cleared
        moves += 1
        blinds += cleared.astype(np.int64)
        cut = (moves >= tp.MAX_MOVES) & ~done
        ended = done | cut

        for i in range(N):
            if not refused[i]:
                ep_obs[i].append(x_f16[i].copy())
                ep_leg[i].append(legal_np[i].copy())
                ep_k[i].append(int(k_np[i]))
                ep_s[i].append(int(s_np[i]))
                ep_t[i].append(int(t_np[i]))
                ep_c[i].append(int(c_u32[i]))
                ep_pos[i].append(int(pos_now[i]))
                if int(k_np[i]) == tp.SKIP_BLIND:
                    ep_skips[i] += 1
                elif int(k_np[i]) == tp.REROLL_BOSS:
                    ep_rboss[i] += 1
            if ended[i]:
                st_i = env_stakes[i]
                total_runs += 1
                stake_runs[st_i] += 1
                is_win = bool(won[i]) and not bool(cut[i])
                keep_loss = (not is_win) and (not bool(cut[i])) and loss_keep > 0.0 and (rng.random() < loss_keep)
                if (is_win or keep_loss) and len(ep_k[i]) > 0:
                    saved_run_id += 1
                    estage = 24 if is_win else tp.ended_stage(int(blinds[i]), int(ante_end[i]))
                    if is_win:
                        total_wins += 1
                        stake_wins[st_i] += 1
                        total_win_moves += len(ep_k[i])
                        if ep_skips[i] > 0:
                            wins_with_skip += 1
                            total_win_skips += int(ep_skips[i])
                        if ep_rboss[i] > 0:
                            wins_with_rboss += 1
                        cw = 1.0
                    else:
                        total_kept_losses += 1
                        total_loss_moves += len(ep_k[i])
                        cw = 1.0 / loss_keep
                    pending.append({
                        "run_id": saved_run_id,
                        "stake": st_i,
                        "won": int(is_win),
                        "end_stage": int(estage),
                        "critic_weight": float(cw),
                        "obs": np.stack(ep_obs[i], axis=0),
                        "legal": np.stack(ep_leg[i], axis=0),
                        "kind": np.asarray(ep_k[i], dtype=np.uint8),
                        "slot": np.asarray(ep_s[i], dtype=np.int8),
                        "to": np.asarray(ep_t[i], dtype=np.int8),
                        "cards": np.asarray(ep_c[i], dtype=np.uint32),
                        "pos": np.asarray(ep_pos[i], dtype=np.uint8),
                    })
                    if len(pending) >= a.chunk_runs:
                        flush_chunk(out_dir, chunk_idx, pending)
                        chunk_idx += 1
                        pending.clear()
                ep_obs[i].clear()
                ep_leg[i].clear()
                ep_k[i].clear()
                ep_s[i].clear()
                ep_t[i].clear()
                ep_c[i].clear()
                ep_pos[i].clear()
                moves[i] = 0
                blinds[i] = 0
                ep_skips[i] = 0
                ep_rboss[i] = 0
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
            print(
                f"[{dt:5.0f}s] runs={total_runs:,} wins={total_wins:,}/{a.target_wins} "
                f"({total_wins/max(total_runs,1)*100:.2f}%, {total_win_moves:,}w/{total_loss_moves:,}l moves, "
                f"skip_wins={wins_with_skip}, rboss_wins={wins_with_rboss}) | {per_st}",
                flush=True,
            )
            last_print = now

    if pending:
        flush_chunk(out_dir, chunk_idx, pending)
        chunk_idx += 1
        pending.clear()

    dt = time.time() - t0
    manifest = {
        "kind": "rft_harvest",
        "model": tp.shown(a.model),
        "stakes": stakes,
        "temp": float(a.temp),
        "shop_temp": shop_temp,
        "skip_explore_early": skip_early,
        "skip_explore_late": skip_late,
        "reroll_boss_explore": boss_reroll_p,
        "loss_keep": loss_keep,
        "seed": int(a.seed),
        "runs": total_runs,
        "wins": total_wins,
        "kept_losses": total_kept_losses,
        "win_moves": total_win_moves,
        "loss_moves": total_loss_moves,
        "wins_with_skip": wins_with_skip,
        "mean_skips_in_wins": round(total_win_skips / max(total_wins, 1), 3),
        "wins_with_rboss": wins_with_rboss,
        "chunks": chunk_idx,
        "per_stake": {
            str(s): {"runs": stake_runs[s], "wins": stake_wins[s],
                     "win_rate": round(stake_wins[s] / max(stake_runs[s], 1), 5)}
            for s in sorted(stake_runs)
        },
        "seconds": round(dt, 1),
    }
    tp.write_json(out_dir / "manifest.json", manifest)
    print(
        f"Harvest done in {dt:.1f}s: {total_wins:,} wins + {total_kept_losses:,} kept losses / {total_runs:,} runs "
        f"({total_win_moves:,}w + {total_loss_moves:,}l moves, skip_wins={wins_with_skip}, {chunk_idx} chunks) -> {out_dir}",
        flush=True,
    )
    return manifest


def kind_kl_div(torch, ref_logits, cur_logits):
    """Exact categorical KL(p_ref || p_cur) over legal move kinds (masked logits <= -1e8 ignored)."""
    valid = ref_logits > -1e8
    r_clean = torch.where(valid, ref_logits.float(), torch.full_like(ref_logits.float(), -1e9))
    c_clean = torch.where(valid, cur_logits.float(), torch.full_like(cur_logits.float(), -1e9))
    log_p_ref = torch.log_softmax(r_clean, dim=-1)
    log_p_cur = torch.log_softmax(c_clean, dim=-1)
    p_ref = torch.where(valid, torch.exp(log_p_ref), torch.zeros_like(log_p_ref))
    diff = torch.where(valid, log_p_ref - log_p_cur, torch.zeros_like(log_p_ref))
    return (p_ref * diff).sum(dim=-1).clamp(min=0.0)


def train_rft(a) -> dict:
    """Train either a fine-tuned RFT policy (`--init`) or a fresh larger-capacity model (`--fresh`)
    with joint undetached Value + 25-way Ending-Stage auxiliary supervision."""
    torch = tp.need_torch()
    f = torch.nn.functional
    tp.fast_float32(torch, a)
    device = tp.device_of(torch, a.cpu)
    torch.manual_seed(int(a.seed))
    rng = np.random.default_rng(int(a.seed))

    data_dir = Path(a.data)
    chunks = sorted(data_dir.glob("chunk-*.npz"))
    if not chunks:
        raise SystemExit(f"no chunk-*.npz files found in {data_dir}")

    # Pre-scan chunk lengths so we preallocate once (halves peak RAM vs np.concatenate!).
    total_n = 0
    obs_dim = 0
    leg_dim = 0
    has_critic_labels = True
    chunk_lens: list[int] = []
    for p in chunks:
        with np.load(p) as z:
            sh = z["obs"].shape
            chunk_lens.append(sh[0])
            total_n += sh[0]
            obs_dim = sh[1]
            leg_dim = z["legal"].shape[1]
            if "won" not in z:
                has_critic_labels = False

    obs = np.empty((total_n, obs_dim), dtype=np.float16)
    legal = np.empty((total_n, leg_dim), dtype=bool)
    kind = np.empty(total_n, dtype=np.uint8)
    slot = np.empty(total_n, dtype=np.int8)
    to = np.empty(total_n, dtype=np.int8)
    cards_u32 = np.empty(total_n, dtype=np.uint32)
    stake = np.empty(total_n, dtype=np.uint8)
    run_id = np.empty(total_n, dtype=np.int32)
    won = np.empty(total_n, dtype=np.uint8)
    end_stage = np.empty(total_n, dtype=np.uint8)
    pos = np.empty(total_n, dtype=np.uint8)
    critic_w = np.empty(total_n, dtype=np.float32)

    cur = 0
    for p, n_c in zip(chunks, chunk_lens):
        nxt = cur + n_c
        with np.load(p) as z:
            obs[cur:nxt] = z["obs"]
            legal[cur:nxt] = z["legal"]
            kind[cur:nxt] = z["kind"]
            slot[cur:nxt] = z["slot"]
            to[cur:nxt] = z["to"]
            cards_u32[cur:nxt] = z["cards"]
            stake[cur:nxt] = z["stake"]
            run_id[cur:nxt] = z["run_id"]
            if "won" in z:
                won[cur:nxt] = z["won"]
                end_stage[cur:nxt] = z["end_stage"]
                pos[cur:nxt] = z["pos"]
                critic_w[cur:nxt] = z["critic_weight"]
            else:
                won[cur:nxt] = 1
                end_stage[cur:nxt] = 24
                pos[cur:nxt] = 0
                critic_w[cur:nxt] = 1.0
        cur = nxt

    # Split train / held-out validation strictly by whole run_id.
    unique_runs = np.unique(run_id)
    rng.shuffle(unique_runs)
    n_val_runs = max(1, round(len(unique_runs) * float(a.val_frac))) if len(unique_runs) >= 5 else 0
    val_run_set = set(unique_runs[:n_val_runs].tolist())
    is_val = np.isin(run_id, list(val_run_set)) if n_val_runs > 0 else np.zeros(len(run_id), dtype=bool)
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)

    # Policy weights: 1.0 on winning trajectories (optionally scaled by stake);
    # on losing runs, 0.0 for Shop/Pack/BlindSelect, and `--round-loss-weight` for Round moves only.
    w_map = parse_stake_weights(a.stake_weights)
    in_round = legal[:, tp.PLAY] | legal[:, tp.DISCARD]
    pol_w = np.where(won > 0, 1.0, np.where(in_round, float(a.round_loss_weight), 0.0)).astype(np.float32)
    for st_k, w_v in w_map.items():
        pol_w[stake == st_k] *= float(w_v)

    # Exact PPO-compatible return targets for joint critic training.
    gamma_b = float(a.gamma_blind)
    depth_power = float(a.depth_power)
    blinds_left = np.maximum(24 - pos.astype(np.int32), 0)
    y_win = np.where(won > 0, gamma_b ** blinds_left, 0.0).astype(np.float32)
    y_depth = (
        tp.depth_potential(np.maximum(end_stage.astype(np.float32), pos.astype(np.float32)), depth_power)
        - tp.depth_potential(pos.astype(np.float32), depth_power)
    ).astype(np.float32)

    train_critic = bool(a.train_critic and has_critic_labels and (won == 0).any())
    if train_critic:
        cw_tr = critic_w[train_idx].astype(np.float64)
        cw_sum = max(float(cw_tr.sum()), 1.0)
        ms_win = float((cw_tr * (y_win[train_idx].astype(np.float64) ** 2)).sum() / cw_sum)
        ms_dep = float((cw_tr * (y_depth[train_idx].astype(np.float64) ** 2)).sum() / cw_sum)
        sig_win = max(math.sqrt(ms_win), 0.05)
        sig_dep = max(math.sqrt(ms_dep), 0.005)
        spread_state = {"ms": [ms_win, ms_dep], "batches": 200}
    else:
        sig_win, sig_dep = 0.25, 0.30
        spread_state = None

    ref_model = None
    init_ck = {}
    if a.fresh:
        model = tp.build_model(
            torch,
            d=int(a.width),
            layers=int(a.layers),
            heads=int(a.heads),
            ff=int(a.width) * 3,
            discards=True,
            effects=True,
            full_actions=True,
            no_move_card=bool(a.no_move_card),
            stage_head=bool(a.stage_head),
        ).to(device)
        train_params = list(model.parameters())
        for p in train_params:
            p.requires_grad_(True)
        pp = tp.Parts(torch, model, value_detached=not train_critic)
        print(
            f"Building FRESH policy w={a.width}, L={a.layers}, H={a.heads}, stage_head={a.stage_head} "
            f"({sum(p.numel() for p in model.parameters()):,} weights, joint_critic={train_critic}, "
            f"spread=[{sig_win:.4f}, {sig_dep:.4f}])",
            flush=True,
        )
    else:
        if not a.init:
            raise SystemExit("Pass either --init CHECKPOINT or --fresh")
        model, init_ck = tp.load_model(torch, Path(a.init), device)
        if float(a.kl_coef) > 0.0:
            ref_model, _ = tp.load_model(torch, Path(a.init), device)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
        if train_critic:
            train_params = list(model.parameters())
            for p in train_params:
                p.requires_grad_(True)
            pp = tp.Parts(torch, model, value_detached=False)
        else:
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
    warmup_steps = min(int(a.warmup_steps), max(total_steps // 10, 1))
    t0 = time.time()

    # Global column index for ante & shop phase to track Ante 1-2 Shop R^2 calibration live!
    gs, _, _ = model.lay["global"]
    ante_col = gs + 7  # ante / 8.0
    shop_col = gs + 4  # Phase::Shop one-hot

    def eval_split(indices: np.ndarray) -> dict:
        if len(indices) == 0:
            return {"nll": None}
        model.eval()
        tot_pw = nll_sum = kl_sum = k_hit = k_tot = 0.0
        v_loss_sum = st_loss_sum = cw_sum = 0.0
        pred_w_all, true_w_all, cw_all, is_a12_shop = [], [], [], []
        with torch.no_grad():
            for off in range(0, len(indices), micro):
                sub = indices[off:off + micro]
                x = torch.from_numpy(obs[sub].astype(np.float32)).to(device)
                lg = torch.from_numpy(legal[sub]).to(device)
                kd = torch.from_numpy(kind[sub].astype(np.int64)).to(device)
                sl = torch.from_numpy(slot[sub].astype(np.int64)).to(device)
                tt = torch.from_numpy(to[sub].astype(np.int64)).to(device)
                cd = torch.from_numpy(unpack_cards_bool(cards_u32[sub])).to(device)
                pw = torch.from_numpy(pol_w[sub]).to(device)
                cw_t = torch.from_numpy(critic_w[sub]).to(device)
                yw_t = torch.from_numpy(y_win[sub]).to(device)
                yd_t = torch.from_numpy(y_depth[sub]).to(device)
                es_t = torch.from_numpy(end_stage[sub].astype(np.int64)).to(device)
                with tp.autocast(torch, device):
                    lp, _, v = pp.evaluate(x, lg, kd, sl, tt, cd)
                    _, _, cls_cur = model.encode(x)
                    kl_cur = model.kind_logits(cls_cur, lg)
                    st_log = model.stage_logits(cls_cur)
                nll_sum += float((-lp.float() * pw).sum())
                tot_pw += float(pw.sum())
                win_m = won[sub] > 0
                if win_m.any():
                    wm_t = torch.from_numpy(win_m).to(device)
                    k_hit += float(((kl_cur.argmax(1) == kd) & wm_t).float().sum())
                    k_tot += float(win_m.sum())
                if ref_model is not None:
                    with tp.autocast(torch, device):
                        _, _, cls_ref = ref_model.encode(x)
                        kl_ref = ref_model.kind_logits(cls_ref, lg)
                    kl_sum += float(kind_kl_div(torch, kl_ref, kl_cur).sum())
                if train_critic:
                    vw_p = v[:, tp.WIN].float() * sig_win
                    vd_p = v[:, tp.DEPTH].float() * sig_dep
                    vl = ((v[:, tp.WIN].float() - yw_t / sig_win) ** 2 + (v[:, tp.DEPTH].float() - yd_t / sig_dep) ** 2)
                    v_loss_sum += float((vl * cw_t).sum())
                    if st_log is not None:
                        sl_ce = f.cross_entropy(st_log, es_t, reduction="none")
                        st_loss_sum += float((sl_ce * cw_t).sum())
                    cw_sum += float(cw_t.sum())
                    pred_w_all.append(vw_p.cpu().numpy())
                    true_w_all.append(won[sub].astype(np.float32))
                    cw_all.append(critic_w[sub])
                    a12 = (obs[sub, shop_col] > 0.5) & (obs[sub, ante_col] <= 2.1 / 8.0)
                    is_a12_shop.append(a12)

        res = {
            "nll": round(nll_sum / max(tot_pw, 1e-8), 5),
            "win_kind_acc": round(k_hit / max(k_tot, 1.0), 4),
        }
        if ref_model is not None:
            res["kl"] = round(kl_sum / max(float(len(indices)), 1.0), 5)
        if train_critic and cw_sum > 0:
            res["v_mse"] = round(v_loss_sum / cw_sum, 4)
            if model.has_stage_head:
                res["stage_ce"] = round(st_loss_sum / cw_sum, 4)
            pw_np = np.concatenate(pred_w_all)
            tw_np = np.concatenate(true_w_all)
            cw_np = np.concatenate(cw_all).astype(np.float64)
            mean_y = float((cw_np * tw_np).sum() / cw_np.sum())
            mse_p = float((cw_np * ((np.clip(pw_np, 0, 1) - tw_np) ** 2)).sum() / cw_np.sum())
            var_y = float((cw_np * ((tw_np - mean_y) ** 2)).sum() / cw_np.sum())
            res["v_r2"] = round(1.0 - mse_p / max(var_y, 1e-9), 4)
            a12_m = np.concatenate(is_a12_shop)
            if a12_m.sum() >= 50:
                cw12 = cw_np[a12_m]
                y12 = tw_np[a12_m]
                p12 = np.clip(pw_np[a12_m], 0, 1)
                my12 = float((cw12 * y12).sum() / cw12.sum())
                mp12 = float((cw12 * ((p12 - y12) ** 2)).sum() / cw12.sum())
                vy12 = float((cw12 * ((y12 - my12) ** 2)).sum() / cw12.sum())
                res["a12_shop_r2"] = round(1.0 - mp12 / max(vy12, 1e-9), 4)
        return res

    base_val = eval_split(val_idx)
    n_win_runs = int(len(np.unique(run_id[won > 0])))
    n_loss_runs = int(len(np.unique(run_id[won == 0])))
    print(
        f"RFT train: {len(train_idx):,} train moves, {len(val_idx):,} val moves "
        f"({n_win_runs:,} wins + {n_loss_runs:,} losses) | base val={base_val} | "
        f"lr={a.lr:.1e}->{a.lr_end:.1e}, round_loss_w={a.round_loss_weight}, "
        f"v_coef={a.value_coef}, st_coef={a.stage_coef}",
        flush=True,
    )

    best_score = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict] = []
    gstep = 0

    for ep in range(int(a.epochs)):
        t_ep = time.time()
        perm = rng.permutation(train_idx)
        model.train()
        tr_nll = tr_v = tr_st = 0.0
        n_steps = 0
        for off in range(0, len(perm), B):
            mb = perm[off:off + B]
            if gstep < warmup_steps:
                lr_now = float(a.lr) * float(gstep + 1) / float(warmup_steps)
            else:
                frac = min(1.0, (gstep - warmup_steps) / max(total_steps - warmup_steps - 1, 1))
                lr_now = float(a.lr_end) + 0.5 * (float(a.lr) - float(a.lr_end)) * (1.0 + math.cos(math.pi * frac))
            for g in opt.param_groups:
                g["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            mb_n = len(mb)
            mb_nll = mb_v = mb_st = 0.0
            for c in range(0, mb_n, micro):
                sub = mb[c:c + micro]
                scale = len(sub) / mb_n
                x = torch.from_numpy(obs[sub].astype(np.float32)).to(device)
                lg = torch.from_numpy(legal[sub]).to(device)
                kd = torch.from_numpy(kind[sub].astype(np.int64)).to(device)
                sl = torch.from_numpy(slot[sub].astype(np.int64)).to(device)
                tt = torch.from_numpy(to[sub].astype(np.int64)).to(device)
                cd = torch.from_numpy(unpack_cards_bool(cards_u32[sub])).to(device)
                pw = torch.from_numpy(pol_w[sub]).to(device)
                with tp.autocast(torch, device):
                    h, present, cls_cur = model.encode(x)
                    # Policy log-prob computed using the single encode pass (no double encode!).
                    kl_cur = model.kind_logits(cls_cur, lg)
                    logp = tp.cat_logp(torch, kl_cur, kd)
                    sl_l, sok = model.slot_logits(h, present, cls_cur, kd)
                    sl_l, sok = pp.refine_slot_logits(x, kd, sl_l, sok)
                    has_slot = torch.isin(kd, torch.tensor(list(tp.SLOT_GROUP), device=device)) & sok.any(1)
                    slot_tok = pp.slot_token(kd, sl)
                    logp = logp + torch.where(has_slot, tp.cat_logp(torch, sl_l, slot_tok), torch.zeros_like(logp))
                    tl_l, tok = model.to_logits(h, present, cls_cur, kd, slot_tok)
                    has_to = torch.isin(kd, torch.tensor(tp.HAS_TO, device=device)) & tok.any(1)
                    to_tok = pp.slot_token(kd, tt)
                    logp = logp + torch.where(has_to, tp.cat_logp(torch, tl_l, to_tok), torch.zeros_like(logp))
                    lo, hi = pp.lo_hi(kd, x, sl)
                    has_cards = (hi > 0) & ~(pp.is_candidate(kd, sl) & has_slot)
                    cl_l, here = model.card_logits(h, present, cls_cur, kd, slot_tok, pp.forced(x) & has_cards[:, None])
                    cl_l, here = pp.refine_card_logits(x, kd, sl, cl_l, here)
                    has_cards = has_cards & here.any(1)
                    if has_cards.any():
                        idx_c = has_cards.nonzero(as_tuple=True)[0]
                        logp = logp.index_add(
                            0, idx_c, tp.cards_logp(torch, cl_l[idx_c], here[idx_c], cd[idx_c], lo[idx_c], hi[idx_c])
                        )
                    v = model.value(cls_cur if train_critic else cls_cur.detach())
                    st_log = model.stage_logits(cls_cur) if (train_critic and model.has_stage_head) else None

                pw_sum = pw.sum()
                if float(pw_sum.item()) > 1e-6:
                    nll_loss = (-logp.float() * pw).sum() / pw_sum
                else:
                    nll_loss = logp.float().sum() * 0.0
                loss = nll_loss

                if ref_model is not None and float(a.kl_coef) > 0.0:
                    with torch.no_grad(), tp.autocast(torch, device):
                        _, _, cls_ref = ref_model.encode(x)
                        kl_ref = ref_model.kind_logits(cls_ref, lg)
                    loss = loss + float(a.kl_coef) * kind_kl_div(torch, kl_ref, kl_cur).mean()

                if train_critic:
                    cw_t = torch.from_numpy(critic_w[sub]).to(device)
                    yw_t = torch.from_numpy(y_win[sub]).to(device)
                    yd_t = torch.from_numpy(y_depth[sub]).to(device)
                    cw_den = cw_t.sum().clamp(min=1e-6)
                    vl = (
                        (v[:, tp.WIN].float() - yw_t / sig_win) ** 2
                        + (v[:, tp.DEPTH].float() - yd_t / sig_dep) ** 2
                    )
                    v_loss = (vl * cw_t).sum() / cw_den
                    loss = loss + float(a.value_coef) * v_loss
                    mb_v += float(v_loss.detach()) * scale
                    if st_log is not None:
                        es_t = torch.from_numpy(end_stage[sub].astype(np.int64)).to(device)
                        st_loss = (f.cross_entropy(st_log, es_t, reduction="none") * cw_t).sum() / cw_den
                        loss = loss + float(a.stage_coef) * st_loss
                        mb_st += float(st_loss.detach()) * scale

                (loss * scale).backward()
                mb_nll += float(nll_loss.detach()) * scale
            torch.nn.utils.clip_grad_norm_(train_params, float(a.max_grad))
            opt.step()
            tr_nll += mb_nll
            tr_v += mb_v
            tr_st += mb_st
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
            "train_v": round(tr_v / max(n_steps, 1), 4),
            "train_st": round(tr_st / max(n_steps, 1), 4),
            "val": val_m,
            "seconds": round(time.time() - t_ep, 1),
        }
        history.append(ep_row)
        print(
            f"epoch {ep + 1}/{a.epochs}: train nll={ep_row['train_nll']:.4f} v={ep_row['train_v']:.4f} "
            f"st={ep_row['train_st']:.4f} | val={val_m} ({ep_row['seconds']:.1f}s)",
            flush=True,
        )

    model.load_state_dict(best_state)
    init_state = init_ck.get("state") or {}
    saved_state = {}
    if spread_state is not None:
        saved_state["spread"] = spread_state
    elif "spread" in init_state:
        saved_state["spread"] = init_state["spread"]
    saved_state["beta"] = float(a.init_beta) if a.init_beta is not None else init_state.get("beta", 0.15)
    out_path = Path(a.out)
    tp.save(
        torch, out_path, model,
        {"kind": "rft_fresh" if a.fresh else "rft", "init": tp.shown(a.init) if a.init else "fresh",
         "data": tp.shown(a.data), "state": saved_state},
    )
    report = {
        "kind": "rft_train",
        "fresh": bool(a.fresh),
        "cfg": dict(model.cfg),
        "init": tp.shown(a.init) if a.init else "fresh",
        "data": tp.shown(a.data),
        "out": tp.shown(out_path),
        "train_moves": len(train_idx),
        "val_moves": len(val_idx),
        "winning_runs": n_win_runs,
        "losing_runs": n_loss_runs,
        "round_loss_weight": float(a.round_loss_weight),
        "train_critic": train_critic,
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
        print(
            f"[{label}] Stake {a.stake} ({a.runs} seeds): win={wr*100:.2f}% ({stats['wins']}/{stats['runs']}), "
            f"ante={ante:.3f}, skips={pr.get('skips',0):.2f}, packs={pr.get('packs',0):.2f}, "
            f"rerolls={pr.get('rerolls',0):.2f}, enh={pr.get('enhanced_cards',0):.2f}, "
            f"seals={pr.get('seal_cards',0):.2f} ({dt:.1f}s)",
            flush=True,
        )
        results.append({
            "label": label, "model": tp.shown(path_s), "win_rate": round(wr, 5),
            "mean_ante": round(ante, 4), "per_run": pr, "stages": stages, "seconds": round(dt, 1),
        })
    paired = dp.paired_stats(results[0]["stages"], results[1]["stages"])
    print(
        f"Paired diff (cand - base): {paired['win_rate_diff']*100:+.2f} pp "
        f"(only_base={paired['only_a_won']}, only_cand={paired['only_b_won']}, p={paired['p_value']:.4f}, "
        f"blinds_diff={paired['blinds_diff']:+.3f})",
        flush=True,
    )
    out = {
        "stake": int(a.stake), "runs": int(a.runs),
        "base": {k: v for k, v in results[0].items() if k != "stages"},
        "cand": {k: v for k, v in results[1].items() if k != "stages"},
        "paired": paired,
    }
    if a.out:
        tp.write_json(Path(a.out), out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Fair-play RFT + Joint Critic pipeline for Balatro policies.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cpu", action="store_true")
    common.add_argument("--bf16", action="store_true")
    common.add_argument("--threads", type=int, default=14)
    common.add_argument("--full-actions", action="store_true")
    common.add_argument("--no-move-card", action="store_true")
    common.add_argument("--allow-move-card", action="store_true")
    common.add_argument("--skips", action="store_true")

    h = sub.add_parser("harvest", parents=[common])
    h.add_argument("--model", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--stake", type=int, default=8)
    h.add_argument("--stakes", type=str, default=None)
    h.add_argument("--envs", type=int, default=1024)
    h.add_argument("--target-wins", type=int, default=4000)
    h.add_argument("--max-runs", type=int, default=65000)
    h.add_argument("--chunk-runs", type=int, default=400)
    h.add_argument("--temp", type=float, default=1.0)
    h.add_argument("--shop-temp", type=float, default=None, help="Optional separate temperature in shops/packs")
    h.add_argument("--skip-explore-early", type=float, default=0.0, help="Prob to explore SkipBlind on Ante 1-2")
    h.add_argument("--skip-explore-late", type=float, default=0.0, help="Prob to explore SkipBlind on Ante 3-6")
    h.add_argument("--reroll-boss-explore", type=float, default=0.0, help="Prob to explore RerollBoss when legal")
    h.add_argument("--loss-keep", type=float, default=0.0, help="Share of losing runs kept for joint critic calibration")
    h.add_argument("--shop-cap", type=int, default=tp.SHOP_CAP)
    h.add_argument("--seed", type=int, default=777001)

    t = sub.add_parser("train", parents=[common])
    t.add_argument("--init", type=str, default=None)
    t.add_argument("--fresh", action="store_true", help="Build a fresh network instead of loading --init")
    t.add_argument("--width", type=int, default=384)
    t.add_argument("--layers", type=int, default=6)
    t.add_argument("--heads", type=int, default=6)
    t.add_argument("--stage-head", action="store_true", help="Include 25-way ending-stage aux head")
    t.add_argument("--train-critic", action="store_true", help="Train undetached Value + Stage heads jointly")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--report", type=str, default=None)
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--micro", type=int, default=128)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--lr-end", type=float, default=2e-5)
    t.add_argument("--warmup-steps", type=int, default=200)
    t.add_argument("--kl-coef", type=float, default=0.0)
    t.add_argument("--round-loss-weight", type=float, default=0.25, help="Round-only policy weight on losing runs")
    t.add_argument("--value-coef", type=float, default=0.5)
    t.add_argument("--stage-coef", type=float, default=0.3)
    t.add_argument("--gamma-blind", type=float, default=0.995)
    t.add_argument("--depth-power", type=float, default=2.0)
    t.add_argument("--init-beta", type=float, default=0.15)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--max-grad", type=float, default=1.0)
    t.add_argument("--val-frac", type=float, default=0.05)
    t.add_argument("--stake-weights", type=str, default="")
    t.add_argument("--seed", type=int, default=42)

    c = sub.add_parser("compare", parents=[common])
    c.add_argument("--base", required=True)
    c.add_argument("--cand", required=True)
    c.add_argument("--stake", type=int, default=8)
    c.add_argument("--runs", type=int, default=2000)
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
