#!/usr/bin/env python3
"""Summarize accumulated RunEnd telemetry from `.sync/telemetry/az_search_runs.jsonl`.

Reports:
  - Ante-conditional baseline win rates P(Win | Reached Ante k) for k=1..8
  - Skip Tag raw WR, Ante-adjusted (survivorship-corrected) +/- WR lift, pick %, and ante breakdown
  - Win rate by total skips taken (0, 1, 2+) and by skip ante (Ante 1, Ante 2-3, Ante 4+)
  - Top loss causes across accumulated high-WR search runs
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_runs(path: Path, stake: int | None = None, min_ts: int = 0) -> list[dict]:
    out = []
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if stake is not None and int(r.get("stake", 0)) != stake:
                continue
            if min_ts and int(r.get("ts", 0)) < min_ts:
                continue
            out.append(r)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze accumulated az_search RunEnd telemetry.")
    p.add_argument("--path", default=".sync/telemetry/az_search_runs.jsonl")
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--min-ts", type=int, default=0)
    p.add_argument("--min-n", type=int, default=3)
    a = p.parse_args()

    rows = load_runs(Path(a.path), stake=a.stake, min_ts=a.min_ts)
    if not rows:
        print(f"No runs found in {a.path} (stake={a.stake}, min_ts={a.min_ts}).")
        return

    n_tot = len(rows)
    w_tot = sum(1 for r in rows if r.get("won"))
    base_wr = 100.0 * w_tot / n_tot
    base_ante = sum(float(r.get("ante", 1)) for r in rows) / n_tot
    print(f"=== TELEMETRY SUMMARY (n={n_tot}, stake={a.stake}): WR={base_wr:.2f}% ({w_tot}/{n_tot}), mean_ante={base_ante:.2f} ===\n")

    # Ante-conditional baseline P(Win | Reached Ante k) to remove survivorship bias
    ante_base_wr: dict[int, float] = {}
    for k in range(1, 9):
        reached = [r for r in rows if r.get("won") or int(r.get("ante", 1)) >= k]
        w_k = sum(1 for r in reached if r.get("won"))
        ante_base_wr[k] = (100.0 * w_k / len(reached)) if reached else base_wr
    print("--- Ante-Conditional Baseline P(Win | Reached Ante k) ---")
    print("  " + " | ".join(f"A{k}:{ante_base_wr[k]:.1f}%" for k in range(1, 9)))

    # 1. Win rate by skips count
    by_sk: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        sk = int((r.get("info") or {}).get("skips", 0))
        bucket = "0 skips" if sk == 0 else ("1 skip" if sk == 1 else "2+ skips")
        by_sk[bucket].append(r)
    print("\n--- Win Rate by Blind Skips ---")
    for b in ("0 skips", "1 skip", "2+ skips"):
        sub = by_sk.get(b, [])
        if not sub:
            continue
        w = sum(1 for r in sub if r.get("won"))
        wr = 100.0 * w / len(sub)
        ma = sum(float(r.get("ante", 1)) for r in sub) / len(sub)
        print(f"  {b:10s}: {w:4d}/{len(sub):4d} = {wr:5.2f}% ({wr - base_wr:+5.2f} pp raw) | ante={ma:.2f}")

    # 1b. Skip timing breakdown (Ante 1 vs Ante 2-3 vs Ante 4+) for runs with skip_antes logged
    by_bucket: dict[str, list[tuple[bool, int]]] = defaultdict(list)
    for r in rows:
        sas = r.get("skip_antes") or []
        if not sas:
            continue
        first_a = min(max(int(sas[0]), 1), 8)
        bname = "Ante 1" if first_a == 1 else ("Ante 2-3" if first_a <= 3 else "Ante 4+")
        by_bucket[bname].append((bool(r.get("won")), first_a))
    if by_bucket:
        print("\n--- First-Skip Timing (Survivorship-Adjusted +/- WR) ---")
        for bname in ("Ante 1", "Ante 2-3", "Ante 4+"):
            sub = by_bucket.get(bname, [])
            if not sub:
                continue
            w = sum(1 for won_i, _ in sub if won_i)
            raw_wr = 100.0 * w / len(sub)
            exp_wr = sum(ante_base_wr[ak] for _, ak in sub) / len(sub)
            print(f"  {bname:10s}: {w:4d}/{len(sub):4d} = {raw_wr:5.2f}% | expected={exp_wr:5.2f}% | AdjLift={raw_wr - exp_wr:+5.2f} pp")

    # 2. Skip Tags raw & Ante-adjusted +/- WR lift
    tag_off: dict[str, int] = defaultdict(int)
    tag_sk_runs: dict[str, list[tuple[dict, int | None]]] = defaultdict(list)
    for r in rows:
        info = r.get("info") or {}
        sas = r.get("skip_antes") or []
        for item in info.get("tags_offered", []) or []:
            nm = item[0] if isinstance(item, list) else str(item)
            cnt = int(item[1]) if isinstance(item, list) and len(item) > 1 else 1
            tag_off[nm] += cnt
        seen_t = set()
        sk_list = info.get("tags_skipped", []) or []
        for idx_t, item in enumerate(sk_list):
            nm = item[0] if isinstance(item, list) else str(item)
            if nm not in seen_t:
                seen_t.add(nm)
                sk_ante = min(max(int(sas[idx_t]), 1), 8) if idx_t < len(sas) else None
                tag_sk_runs[nm].append((r, sk_ante))

    print("\n--- Skip Tags (Raw & Ante-Adjusted +/- WR Lift) ---")
    print(f"  {'Tag':20s} {'Skip':>5s} {'Off':>5s} {'Pick%':>6s} {'WR%':>7s} {'RawLift':>8s} {'AdjLift':>8s} {'AvgSkA':>6s} {'Ante':>5s}")
    tag_rows = []
    for nm, sub in tag_sk_runs.items():
        if len(sub) < a.min_n:
            continue
        w = sum(1 for r, _ in sub if r.get("won"))
        wr = 100.0 * w / len(sub)
        ma = sum(float(r.get("ante", 1)) for r, _ in sub) / len(sub)
        off = max(len(sub), tag_off.get(nm, len(sub)))
        pick = 100.0 * len(sub) / off
        with_a = [(r, ak) for r, ak in sub if ak is not None]
        if with_a:
            adj_lift = sum((100.0 if r.get("won") else 0.0) - ante_base_wr[ak] for r, ak in with_a) / len(with_a)
            avg_ska = sum(ak for _, ak in with_a) / len(with_a)
        else:
            adj_lift = wr - base_wr
            avg_ska = 0.0
        tag_rows.append((adj_lift, nm, len(sub), off, pick, wr, wr - base_wr, avg_ska, ma))
    tag_rows.sort(reverse=True)
    for adj, nm, skn, off, pick, wr, raw_l, avg_ska, ma in tag_rows:
        ska_s = f"A{avg_ska:.1f}" if avg_ska > 0 else "—"
        adj_s = f"{adj:+7.2f}pp" if avg_ska > 0 else "   n/a  "
        print(f"  {nm:20s} {skn:5d} {off:5d} {pick:5.1f}% {wr:6.2f}% {raw_l:+7.2f}pp {adj_s:>8s} {ska_s:>6s} {ma:5.2f}")

    # 3. Deadliest Bosses (losses only)
    boss_cnt: dict[str, int] = defaultdict(int)
    losses = [r for r in rows if not r.get("won")]
    for r in losses:
        boss_cnt[str((r.get("info") or {}).get("lost_to", "?"))] += 1
    print(f"\n--- Top Loss Causes (n={len(losses)} losses) ---")
    for nm, c in sorted(boss_cnt.items(), key=lambda t: t[1], reverse=True)[:10]:
        print(f"  {nm:20s}: {c:4d} ({100.0 * c / max(1, len(losses)):4.1f}% of losses)")


if __name__ == "__main__":
    main()
