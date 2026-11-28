"""S's value probe (lab #38, 25 Nov): does the critic pay the learner to hoard?

    python scripts/value_probe.py --model models/policy/smoke-3/eval-000300.pt [--states 3000] [--cpu] \
        [--out results/policy/value-probe.json]

Shop states from the network's own play (likeliest moves, the evaluator's seeds), at antes 4 to 8 with $40 or more,
the first decision of each shop. Each state's two value heads are read with its money as it is, then with $10 and $20
less (only the money's two input features change: ln(1 + money) and money / 25; everything else held). Reported:
the mean change in the win head (points of winning chance) and in the depth head (in blinds: 0.04 of reward a
blind), by ante and by money band. S's line: if $20 off $80 costs more than about a tenth of a blind, the critic is
paying the learner to hoard.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "python"))

import train_policy as tp  # noqa: E402

ANTE_COL, MONEY_LOG_COL, MONEY_COL = 6, 8, 9   # observe::encode: ante / 8, ln(1 + money), money / 25
BLIND = 0.04                                   # the depth reward of a blind (shaped(): 0.04 x position)


class Collector:
    """Takes the first decision of each shop at antes 4-8 with $40 or more, until `want` states."""

    def __init__(self, n: int, want: int):
        self.seen = np.zeros(n, dtype=bool)
        self.want = want
        self.rows: list[np.ndarray] = []

    def __call__(self, env, kind, args, legal, slot_run):
        if len(self.rows) >= self.want:
            return kind, args
        shop = env.shop()
        x = None
        for i in range(len(kind)):
            if slot_run[i] < 0 or not shop[i, 0]:
                self.seen[i] = False
                continue
            if self.seen[i]:
                continue
            self.seen[i] = True
            if shop[i, 1] < 40:
                continue
            if x is None:
                x = env.observe()
            ante = round(float(x[i, ANTE_COL]) * 8)
            if 4 <= ante <= 8 and len(self.rows) < self.want:
                self.rows.append(x[i].copy())
        return kind, args


def with_money(x: np.ndarray, delta: float) -> np.ndarray:
    y = x.copy()
    m = np.maximum(y[:, MONEY_COL] * 25.0 - delta, 0.0)
    y[:, MONEY_LOG_COL] = np.log1p(m)
    y[:, MONEY_COL] = m / 25.0
    return y


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--states", type=int, default=3000)
    p.add_argument("--runs", type=int, default=2000)
    p.add_argument("--envs", type=int, default=500)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", default="results/policy/value-probe.json")
    a = p.parse_args()
    torch = tp.need_torch()
    dev = tp.device_of(torch, a.cpu)
    model, ck = tp.load_model(torch, Path(a.model), dev)
    model.eval()
    st = ck.get("state", {})
    if not st.get("spread"):
        raise SystemExit("the checkpoint keeps no spreads: values can't be read in reward units")
    sig = np.array(tp.Spread(state=st["spread"]).sigma())
    pp = tp.Parts(torch, model)
    e = tp.engine()
    seeds = tp.eval_seeds(e, tp.EVAL_BASE, a.runs)
    col = Collector(min(a.envs, a.runs), a.states)
    tp.play_seeds(torch, pp, dev, e, seeds, min(a.envs, a.runs), a.threads, False, tp.SHOP_CAP, intervene=col)
    X = np.stack(col.rows)

    def values(x):
        out = []
        with torch.no_grad():
            for c in range(0, len(x), 512):
                _, _, cls = model.encode(torch.from_numpy(x[c:c + 512]).to(dev))
                out.append(model.value(cls).cpu().numpy())
        return np.concatenate(out) * sig

    v0 = values(X)
    money = X[:, MONEY_COL] * 25.0
    ante = np.rint(X[:, ANTE_COL] * 8).astype(int)
    res = {"model": a.model, "states": int(len(X)), "money_mean": round(float(money.mean()), 1), "by_delta": {}}
    for delta in (10, 20):
        dv = v0 - values(with_money(X, delta))   # what losing `delta` dollars costs, by the critic
        win_pts = dv[:, tp.WIN] * 100
        depth_bl = dv[:, tp.DEPTH] / BLIND
        def summary(mask):
            n = int(mask.sum())
            if n == 0:
                return None
            d = depth_bl[mask]
            return {"n": n, "win_points": round(float(win_pts[mask].mean()), 3),
                    "depth_blinds": round(float(d.mean()), 3),
                    "depth_blinds_se": round(float(d.std() / math.sqrt(n)), 3)}
        res["by_delta"][str(delta)] = {
            "all": summary(np.ones(len(X), bool)),
            "by_ante": {str(k): summary(ante == k) for k in range(4, 9)},
            "by_money": {band: summary(m) for band, m in (("40-59", (money >= 40) & (money < 60)),
                                                          ("60-89", (money >= 60) & (money < 90)),
                                                          ("90+", money >= 90))},
        }
        r = res["by_delta"][str(delta)]["all"]
        print(f"-${delta}: depth {r['depth_blinds']:+.3f} blinds (SE {r['depth_blinds_se']:.3f}), "
              f"win {r['win_points']:+.3f} points, on {r['n']} states (mean money ${res['money_mean']})", flush=True)
    beta = float((ck.get("state") or {}).get("beta", 1.0))
    m80 = res["by_delta"]["20"]["by_money"]["60-89"]
    comb_blinds = (None if m80 is None
                   else round(m80["depth_blinds"] + (m80["win_points"] / 100.0) / (BLIND * max(beta, 1e-6)), 3))
    res["s_line"] = {
        "rule": "$20 off about $80 costs > 0.1 blind in combined PPO value (V_win/beta + V_depth) -> critic pays to hoard",
        "beta": beta,
        "depth_blinds_60_89": None if m80 is None else m80["depth_blinds"],
        "win_points_60_89": None if m80 is None else m80["win_points"],
        "combined_blinds_60_89": comb_blinds,
        "reads": None if comb_blinds is None else ("pays to hoard" if comb_blinds > 0.1 else "no"),
    }
    tp.write_json(Path(a.out), res)
    print(f"S's line: {res['s_line']}; written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
