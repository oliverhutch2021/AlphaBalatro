"""S's spend test (lab #38, 25 Nov): is the learner's hoarding a hole that costs it runs?

    python scripts/spend_test.py --model models/policy/smoke-3/eval-000300.pt [--runs 2000] [--cpu] \
        [--out results/policy/spend-test.json]

The network plays the evaluator's first `--runs` seeds three times, with its likeliest moves:
  base  as it plays;
  R     whenever its move in a shop is Leave Shop and money - the reroll's price >= 25 (the interest cap), the engine
        rerolls instead (at most 20 a shop); the network then chooses again on the new row;
  RV    as R, and first the engine redeems the shop's voucher when money - its price >= 25.
Reported for each arm: wins and blinds beaten a run, paired with base seed by seed (the 95% range), survival by
ante, the economy at each shop by ante, the forced moves a run, and what was bought in shops after a forced reroll.
S's reading, fixed before the test: +1.0 blinds a run or +3 points won with the 95% range above 0 confirms the hole;
within +-0.5 blinds hoarding costs little at this level; below, the network buys worse on more rows.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "python"))

import train_policy as tp  # noqa: E402

CAP = 25          # the money that earns the most interest (no interest vouchers)
MAX_FORCED = 20   # forced rerolls a shop


class Spender:
    """The engine's hand in a shop: rerolls (and, with vouchers, redeems first) when the network would leave rich."""

    def __init__(self, n: int, vouchers: bool):
        self.vouchers = vouchers
        self.forced = np.zeros(n, dtype=np.int64)   # forced rerolls in the shop now
        self.after = np.zeros(n, dtype=bool)        # a forced reroll happened in this shop
        self.counts = {"rerolls": 0, "vouchers": 0, "buys_after": 0, "shops_with_forced": 0}

    def __call__(self, env, kind, args, legal, slot_run):
        shop = env.shop()
        kind, args = kind.copy(), args.copy()
        for i in range(len(kind)):
            open_, money, reroll, voucher = shop[i]
            if slot_run[i] < 0:
                continue
            if not open_:
                self.forced[i], self.after[i] = 0, False
                continue
            if self.after[i] and kind[i] == tp.BUY:
                self.counts["buys_after"] += 1
            if kind[i] != tp.LEAVE_SHOP:
                continue
            if self.vouchers and voucher >= 0 and money - voucher >= CAP and legal[i, tp.REDEEM_VOUCHER]:
                kind[i], args[i] = tp.REDEEM_VOUCHER, 0
                self.counts["vouchers"] += 1
            elif self.forced[i] < MAX_FORCED and money - reroll >= CAP and legal[i, tp.REROLL]:
                kind[i], args[i] = tp.REROLL, 0
                if self.forced[i] == 0:
                    self.counts["shops_with_forced"] += 1
                self.forced[i] += 1
                self.after[i] = True
                self.counts["rerolls"] += 1
        return kind, args


def paired(a: str, b: str) -> dict:
    L = "ABCDEFGHIJKLMNOPQRSTUVWXY"
    n = min(len(a), len(b))
    d = [L.index(y) - L.index(x) for x, y in zip(a[:n], b[:n])]
    md = sum(d) / n
    se = math.sqrt(sum((v - md) ** 2 for v in d) / (n - 1) / n)
    wa, wb = sum(c == "Y" for c in a[:n]), sum(c == "Y" for c in b[:n])
    only_a = sum(x == "Y" and y != "Y" for x, y in zip(a[:n], b[:n]))
    only_b = sum(y == "Y" and x != "Y" for x, y in zip(a[:n], b[:n]))
    return {"blinds_diff": round(md, 3), "blinds_lo": round(md - 1.96 * se, 3), "blinds_hi": round(md + 1.96 * se, 3),
            "wins_diff_points": round(100 * (wb - wa) / n, 2), "won_only_by_arm": only_b, "won_only_by_base": only_a}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--runs", type=int, default=2000)
    p.add_argument("--envs", type=int, default=500)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--arms", default="base,R,RV")
    p.add_argument("--out", default="results/policy/spend-test.json")
    a = p.parse_args()
    torch = tp.need_torch()
    dev = tp.device_of(torch, a.cpu)
    model, _ = tp.load_model(torch, Path(a.model), dev)
    model.eval()
    pp = tp.Parts(torch, model)
    e = tp.engine()
    seeds = tp.eval_seeds(e, tp.EVAL_BASE, a.runs)
    out = {"model": a.model, "runs": a.runs, "seed_base": tp.EVAL_BASE, "cap": CAP, "max_forced": MAX_FORCED,
           "arms": {}}
    stages = {}
    for arm in a.arms.split(","):
        n = min(a.envs, a.runs)
        hook = None if arm == "base" else Spender(n, vouchers=(arm == "RV"))
        stats, st, book = tp.play_seeds(torch, pp, dev, e, seeds, n, a.threads, False, tp.SHOP_CAP, intervene=hook)
        stages[arm] = st
        f = book.fields()
        L = "ABCDEFGHIJKLMNOPQRSTUVWXY"
        row = {"won": round(stats["wins"] / stats["runs"], 4),
               "blinds_per_run": round(sum(L.index(c) for c in st) / len(st), 3),
               "survival_after_ante": [round(sum(L.index(c) >= 3 * k for c in st) / len(st), 4) for k in range(1, 9)],
               "economy": f.get("economy"), "per_run": f.get("per_run"),
               "strategy_health": f.get("strategy_health"),
               "jokers_bought_top": (f.get("jokers_bought") or [])[:12]}
        if hook is not None:
            row["forced_per_run"] = {k: round(v / stats["runs"], 3) for k, v in hook.counts.items()}
        if arm != "base" and "base" in stages:
            row["paired_with_base"] = paired(stages["base"], st)
        out["arms"][arm] = row
        print(f"{arm}: won {row['won']:.2%}, blinds a run {row['blinds_per_run']:.2f}"
              + (f", paired with base {row['paired_with_base']}" if "paired_with_base" in row else "")
              + (f", forced a run {row['forced_per_run']}" if hook is not None else ""), flush=True)
    tp.write_json(Path(a.out), out)
    print(f"written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
