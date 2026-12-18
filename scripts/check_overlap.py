"""The overlapped play (`--overlap`, `train_policy.act_and_step` with a split) must give the same games as the plain
play: the same seeds and the same network, played once in one piece and once split in two halves, step by step.
Likeliest moves, so the moves themselves are fixed; snapshot restarts on, so the split stepping's restarts are
checked too. Exits non-zero on any difference.

    python scripts/check_overlap.py --model models/policy/gold-w256-v23/eval-000060.pt --envs 64 --steps 300
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))

import train_policy as tp  # noqa: E402


def play(torch, pp, critic, model, device, n, steps, split, seed, threads):
    from balatro_meta.env import VecEnv

    fa = bool(getattr(model, "full_actions", False))
    nmc = bool(getattr(model, "no_move_card", False))
    env = VecEnv(n, seed=seed, stake=5, threads=threads, auto=True, skips=True, full_actions=fa)
    env.set_stakes([5, 6, 7, 8])
    env.discard_candidates(model.discards)
    env.set_snapshots(0.25, 4, 7)
    guard = tp.Guard(n, skips=True, shop_cap=tp.SHOP_CAP, full_actions=fa, no_move_card=nmc)
    out = {k: [] for k in ("kind", "args", "done", "won", "refused", "ante", "cleared", "position", "logp", "v",
                           "obs")}
    for _ in range(steps):
        x_np = env.observe()
        legal_np = guard.mask(env.legal_kinds())
        x = torch.from_numpy(x_np.copy()).to(device)
        legal = torch.from_numpy(legal_np).to(device)
        parts, kind_np, args, done, won, refused, ante = tp.act_and_step(
            torch, pp, critic, env, x, legal, device, split=split, greedy=True)
        env.take_endings()
        guard.after(kind_np, refused, done)
        guard.count_shop(legal_np, done)
        out["kind"].append(kind_np.copy())
        out["args"].append(np.asarray(args).copy())
        out["done"].append(done.copy())
        out["won"].append(won.copy())
        out["refused"].append(refused.copy())
        out["ante"].append(ante.copy())
        out["cleared"].append(env.cleared.copy())
        out["position"].append(env.position.copy())
        out["logp"].append(parts[4].float().cpu().numpy())
        out["v"].append(parts[5].float().cpu().numpy())
        out["obs"].append(x_np.copy())
    return {k: np.stack(v) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    torch = tp.need_torch()
    tp.engine()
    device = tp.device_of(torch, a.cpu)
    model, ck = tp.load_model(torch, Path(a.model), device)
    model.eval()
    pp = tp.Parts(torch, model)
    critic = None
    if "critic" in ck and "critic_cfg" in ck:
        critic = tp.build_model(torch, **dict(ck["critic_cfg"])).to(device)
        tp.load_widened(torch, critic, ck["critic"])
        critic.eval()
    plain = play(torch, pp, critic, model, device, a.envs, a.steps, 0, a.seed, a.threads)
    split = play(torch, pp, critic, model, device, a.envs, a.steps, a.envs // 2, a.seed, a.threads)
    bad = 0
    for k in ("kind", "args", "done", "won", "refused", "ante", "cleared", "position", "obs"):
        same = np.array_equal(plain[k], split[k])
        if not same:
            first = np.argwhere((plain[k] != split[k]).reshape(a.steps, -1).any(1))
            print(f"DIFFER {k}: first at step {int(first[0][0]) if len(first) else '?'}")
            bad += 1
        else:
            print(f"same   {k}")
    for k in ("logp", "v"):
        d = float(np.abs(plain[k] - split[k]).max())
        print(f"max abs difference {k}: {d:.2e}")
    ends = int(plain["done"].sum())
    print(f"{a.envs} games x {a.steps} steps, {ends} runs ended; "
          f"{'IDENTICAL' if bad == 0 else f'{bad} fields differ'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
