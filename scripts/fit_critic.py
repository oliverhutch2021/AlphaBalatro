"""Fit the separate critic offline on the policy's own play, before training uses it (S, 10 Dec).

At Gold the critic explained between 0.11 and 0.64 of the win outcome from run to run: a learning signal that noisy
stalls any trainer. Here the actor is frozen and plays fresh runs as training does (sampled moves, the learner's
engine, the same guard and reward); each position's Monte Carlo return (win, depth) is worked out from how its run
really ended, and the critic is fitted to those returns, chunk by chunk, never holding more than one chunk of
positions. Positions whose run is still going at the window's end, or is cut at MAX_MOVES, are not used, so no
target contains the critic's own guess.

A held-out set (other seeds, never trained on) is played first; each head's explained variance on it is reported
before the fit and after every chunk. The fitted critic is saved into a copy of the checkpoint (actor unchanged,
spread kept beside it) for `ppo --init`.

    python scripts/fit_critic.py --model models/policy/gold-w256-v23/eval-000060.pt \
        --out models/policy/gold-w256-v23-critic-fit.pt --report results/policy/critic-fit-v23.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))

import train_policy as tp  # noqa: E402


def play_chunk(torch, pp, env, guard, device, n: int, t_steps: int, gamma_blind: float, depth_power: float,
               keep_every: int = 1):
    """Play `t_steps` moves on every env with the frozen actor; return (obs, returns, valid) for the positions
    whose run ended by losing or winning inside the window (Monte Carlo returns, no bootstrap)."""
    obs_len = env.observe().shape[1]
    obs = np.zeros((t_steps, n, obs_len), dtype=np.float16)
    rews = np.zeros((t_steps, n, tp.N_VALUES))
    gam = np.ones((t_steps, n))
    done_a = np.zeros((t_steps, n), dtype=bool)
    cut_a = np.zeros((t_steps, n), dtype=bool)
    high, phi = np.zeros(n, np.int64), np.zeros(n)
    moves = np.zeros(n, np.int64)
    for t in range(t_steps):
        x_np = env.observe()
        obs[t] = x_np
        legal_np = guard.mask(env.legal_kinds())
        with torch.no_grad(), tp.autocast(torch, device):
            kind, slot, to, cards, _, _ = pp.act(torch.from_numpy(x_np.copy()).to(device),
                                                 torch.from_numpy(legal_np).to(device), skip_value=True)
        k = kind.cpu().numpy()
        _, done, won, refused, _ = env.step(k, tp.to_moves(k, slot.cpu().numpy(), to.cpu().numpy(),
                                                           cards.cpu().numpy()))
        moves += 1
        r, g, high_now, phi_now = tp.shaped(high, phi, env.position, env.progress, env.cleared, done, won,
                                            gamma_blind, depth_power=depth_power)
        rews[t, :, tp.WIN] = won * tp.WIN_REWARD
        rews[t, :, tp.DEPTH] = r - won * tp.WIN_REWARD - refused * tp.REFUSED_COST - np.isin(k, tp.FREE) * tp.FREE_COST
        cut = (moves >= tp.MAX_MOVES) & ~done
        for i in np.flatnonzero(cut):
            env.cut_run(int(i))
        if done.any():
            env.take_endings()
        ended = done | cut
        gam[t], done_a[t], cut_a[t] = g, done, cut
        high, phi = np.where(ended, 0, high_now), np.where(ended, 0.0, phi_now)
        moves[ended] = 0
        guard.after(k, refused, ended)
        guard.count_shop(legal_np, ended)
    # Monte Carlo returns, and which positions have one: their run ended by a loss or a win (not a cut) in the window.
    rets = np.zeros((t_steps, n, tp.N_VALUES))
    valid = np.zeros((t_steps, n), dtype=bool)
    acc = np.zeros((n, tp.N_VALUES))
    has_end = np.zeros(n, dtype=bool)
    for t in range(t_steps - 1, -1, -1):
        ending = done_a[t] | cut_a[t]
        acc = np.where(ending[:, None], 0.0, acc)
        has_end = np.where(done_a[t], True, np.where(cut_a[t], False, has_end))
        acc = rews[t] + gam[t][:, None] * acc
        rets[t] = acc
        valid[t] = has_end
    if keep_every > 1:
        valid[np.arange(t_steps) % keep_every != 0] = False
    sel = valid.reshape(-1)
    return obs.reshape(-1, obs_len)[sel], rets.reshape(-1, tp.N_VALUES)[sel]


def values_of(torch, critic, device, obs: np.ndarray, sigma: np.ndarray, batch: int = 512) -> np.ndarray:
    """The critic's values in returns (outputs times the spread)."""
    out = np.zeros((len(obs), tp.N_VALUES))
    critic.eval()
    with torch.no_grad():
        for i in range(0, len(obs), batch):
            x = torch.from_numpy(obs[i:i + batch].astype(np.float32)).to(device)
            _, _, cls = critic.encode(x)
            out[i:i + batch] = critic.value(cls).float().cpu().numpy() * sigma
    return out


def explained(rets: np.ndarray, vals: np.ndarray) -> dict:
    out = {}
    for h, name in ((tp.WIN, "win"), (tp.DEPTH, "depth")):
        var = float(rets[:, h].var())
        out[name] = round(1.0 - float((rets[:, h] - vals[:, h]).var()) / var, 4) if var > 1e-12 else None
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="checkpoint whose actor plays (and whose critic, if any, starts)")
    ap.add_argument("--out", required=True, help="the checkpoint with the fitted critic")
    ap.add_argument("--report", default=None)
    ap.add_argument("--stakes", default="5,6,7,8", help="stakes the runs are played at, round-robin over envs")
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--steps", type=int, default=2048, help="moves per env per chunk (runs must end inside it)")
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--heldout-envs", type=int, default=128)
    ap.add_argument("--heldout-keep", type=int, default=60_000, help="held-out positions kept (a random subset)")
    ap.add_argument("--epochs", type=int, default=2, help="passes over each chunk")
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--micro", type=int, default=256, help="positions through the critic at once (GPU memory)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--gamma-blind", type=float, default=0.995, help="as the run that will use this critic")
    ap.add_argument("--depth-power", type=float, default=2.0, help="as the run that will use this critic")
    ap.add_argument("--no-skips", action="store_true", help="the Gold runs train with blind skips allowed")
    ap.add_argument("--critic-width", type=int, default=256, help="only if the checkpoint has no critic")
    ap.add_argument("--critic-layers", type=int, default=6)
    ap.add_argument("--critic-heads", type=int, default=4)
    ap.add_argument("--gate", type=float, default=0.5, help="held-out explained variance the win head must reach")
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)

    torch = tp.need_torch()
    tp.fast_float32(torch, a)
    from balatro_meta.env import VecEnv

    e = tp.engine()
    device = tp.device_of(torch, a.cpu)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model, ck = tp.load_model(torch, Path(a.model), device)
    model.eval()
    pp = tp.Parts(torch, model)
    if "critic" in ck and "critic_cfg" in ck:
        critic = tp.build_model(torch, **dict(ck["critic_cfg"])).to(device)
        tp.load_widened(torch, critic, ck["critic"])
        start = "the checkpoint's critic"
    else:
        d = a.critic_width
        critic = tp.build_model(torch, d, a.critic_layers, a.critic_heads, d * 3, discards=model.discards,
                                effects=bool(model.cfg.get("effects", False)),
                                full_actions=bool(getattr(model, "full_actions", False)),
                                no_move_card=bool(getattr(model, "no_move_card", False))).to(device)
        critic.load_state_dict(model.state_dict(), strict=False)
        start = "a new critic warm-started from the actor"
    st = ck.get("state") or {}
    spread = tp.Spread(state=st.get("spread"))
    stakes = [int(s) for s in a.stakes.split(",") if s.strip()]
    fa = bool(getattr(model, "full_actions", False))
    nmc = bool(getattr(model, "no_move_card", False))
    held_out_seeds = tp.eval_seeds(e, tp.EVAL_BASE, tp.EVAL_RUNS) + tp.eval_seeds(e, tp.EXAM_BASE, tp.EVAL_RUNS)
    print(f"Fitting {start} ({sum(p.numel() for p in critic.parameters()):,} weights) on {a.model}'s own play at "
          f"stakes {stakes}: {a.chunks} chunks of {a.envs} x {a.steps} moves, gamma_blind {a.gamma_blind}.",
          flush=True)

    def make_env(seed: int, n: int):
        env = VecEnv(n, seed=seed, stake=stakes[0], threads=a.threads, auto=True, skips=not a.no_skips,
                     full_actions=fa)
        if len(stakes) > 1:
            env.set_stakes(stakes)
        env.discard_candidates(model.discards)
        env.reject_seeds(held_out_seeds)
        return env, tp.Guard(n, skips=not a.no_skips, shop_cap=tp.SHOP_CAP, full_actions=fa, no_move_card=nmc)

    # The held-out set: its own seeds, played once, never trained on.
    t0 = time.time()
    h_env, h_guard = make_env(a.seed * 7_919 + 1, a.heldout_envs)
    h_obs, h_ret = play_chunk(torch, pp, h_env, h_guard, device, a.heldout_envs, a.steps, a.gamma_blind,
                              a.depth_power)
    if len(h_obs) > a.heldout_keep:
        pick = rng.choice(len(h_obs), a.heldout_keep, replace=False)
        h_obs, h_ret = h_obs[pick], h_ret[pick]
    del h_env
    sigma = np.array(spread.sigma())
    before = explained(h_ret, values_of(torch, critic, device, h_obs, sigma))
    print(f"held-out: {len(h_obs):,} positions ({time.time() - t0:.0f} s); explained before the fit: "
          f"win {before['win']}, depth {before['depth']}", flush=True)

    import copy

    # The critic kept is the one that explains the held-out win outcome best (the start counts, so a fit that makes
    # it worse saves the critic as it came).
    best = {"win": before["win"] if before["win"] is not None else -1e9, "depth": before["depth"], "chunk": 0,
            "critic": copy.deepcopy(critic.state_dict()), "spread": spread.state()}
    opt = torch.optim.Adam(critic.parameters(), lr=a.lr, eps=1e-5)
    env, guard = make_env(a.seed * 1_000_003 + 17, a.envs)
    history = []
    for c in range(1, a.chunks + 1):
        t_c = time.time()
        obs, ret = play_chunk(torch, pp, env, guard, device, a.envs, a.steps, a.gamma_blind, a.depth_power)
        t_play = time.time() - t_c
        spread.update(torch, critic, torch.from_numpy(ret))  # rescales the head so its outputs in returns hold
        sigma = np.array(spread.sigma())
        tgt = ret / sigma
        critic.train()
        losses = []
        for _ in range(a.epochs):
            perm = rng.permutation(len(obs))
            for i in range(0, len(perm), a.minibatch):
                idx = perm[i:i + a.minibatch]
                opt.zero_grad(set_to_none=True)
                total = 0.0
                # In micro-batches, as PPO learns (a 2,048-position pass through the 6-layer critic ran the 12 GB card
                # past its memory, which WSL reports as "CUDA driver error: device not ready").
                for j in range(0, len(idx), a.micro):
                    sub = idx[j:j + a.micro]
                    x = torch.from_numpy(obs[sub].astype(np.float32)).to(device)
                    y = torch.from_numpy(tgt[sub].astype(np.float32)).to(device)
                    _, _, cls = critic.encode(x)
                    loss = ((critic.value(cls).float() - y) ** 2).mean() * (len(sub) / len(idx))
                    loss.backward()
                    total += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt.step()
                losses.append(total)
        ev = explained(h_ret, values_of(torch, critic, device, h_obs, sigma))
        row = {"chunk": c, "positions": int(len(obs)), "loss": round(float(np.mean(losses)), 5),
               "heldout_win": ev["win"], "heldout_depth": ev["depth"], "sigma": [round(s, 5) for s in sigma],
               "play_s": round(t_play, 1), "fit_s": round(time.time() - t_c - t_play, 1)}
        history.append(row)
        if ev["win"] is not None and ev["win"] > best["win"]:
            best = {"win": ev["win"], "depth": ev["depth"], "chunk": c,
                    "critic": copy.deepcopy(critic.state_dict()), "spread": spread.state()}
        print(f"chunk {c}/{a.chunks}: {len(obs):,} positions, loss {row['loss']:.4f}, held-out explained win "
              f"{ev['win']}, depth {ev['depth']} (play {t_play:.0f} s, fit {row['fit_s']:.0f} s)", flush=True)
        del obs, ret, tgt

    after = {"heldout_win": best["win"] if best["chunk"] else before["win"], "heldout_depth": best["depth"]}
    critic.load_state_dict(best["critic"])
    passed = after["heldout_win"] is not None and after["heldout_win"] >= a.gate
    out_ck = {k: v for k, v in ck.items() if k not in ("cfg", "model", "layout", "layout_version", "critic_opt")}
    out_ck["critic"] = critic.state_dict()
    out_ck["critic_cfg"] = dict(critic.cfg)
    out_ck["state"] = {**st, "spread": best["spread"]}
    report = {"model": a.model, "out": a.out, "stakes": stakes, "gamma_blind": a.gamma_blind,
              "heldout_positions": int(len(h_obs)), "before": before,
              "after": {"win": after["heldout_win"], "depth": after["heldout_depth"]}, "best_chunk": best["chunk"],
              "gate": a.gate, "passed": bool(passed), "history": history,
              "seconds": round(time.time() - t0, 1)}
    out_ck["critic_fit"] = {k: v for k, v in report.items() if k != "history"}
    tp.save(torch, Path(a.out), model, out_ck)
    print(f"Saved {a.out}. Held-out explained variance, win {before['win']} -> {after['heldout_win']}, depth "
          f"{before['depth']} -> {after['heldout_depth']}; gate (win >= {a.gate}): "
          f"{'PASS' if passed else 'FAIL'}.", flush=True)
    if a.report:
        tp.write_json(Path(a.report), report)
    return report


if __name__ == "__main__":
    r = main()
    sys.exit(0 if r["passed"] else 3)
