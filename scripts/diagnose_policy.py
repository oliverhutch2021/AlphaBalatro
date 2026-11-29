"""One-command policy post-mortem: paired eval diff, strategy health, and 4-way Round-vs-Shop decomposition.

    # Post-mortem on one checkpoint (with 4-way Round-vs-Shop bottleneck decomposition)
    python scripts/diagnose_policy.py --model models/policy/smoke-5/eval-000600.pt --decompose --decompose-runs 200 --cpu

    # Paired seed-by-seed comparison of two checkpoints (e.g. smoke-6 vs smoke-5 at u100/u300/u600)
    python scripts/diagnose_policy.py \\
        --model models/policy/smoke-6/eval-000100.pt \\
        --compare models/policy/smoke-5/eval-000100.pt \\
        --runs 2000 --cpu --out results/policy/smoke6-vs-smoke5-u100.json

All runs play held-out seeds (`EVAL_BASE` or `--exam` for `EXAM_BASE`). Every comparison is paired seed-by-seed
with exact two-sided sign-test p-values (`compare_runs.sign_test`), 95% paired intervals, Ante 1-8 survival diffs,
strategy health metrics (vouchers/packs/rerolls/skips, Bull/Bootstraps reliance, top winning jokers), and optional
4-way Round-vs-Shop attribution using `VecEnv.round_moves()` and `VecEnv.shop_moves()`.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import compare_runs
import train_policy as tp

LETTERS = compare_runs.LETTERS
WIN = compare_runs.WIN


def paired_stats(stages_a: list[str], stages_b: list[str]) -> dict:
    """Paired seed-by-seed comparison of B (`stages_b`) minus A (`stages_a`)."""
    n = min(len(stages_a), len(stages_b))
    if n == 0:
        raise ValueError("no common seeds to compare")
    sa, sb = stages_a[:n], stages_b[:n]
    wa = [c == WIN for c in sa]
    wb = [c == WIN for c in sb]
    only_a = sum(x and not y for x, y in zip(wa, wb))
    only_b = sum(y and not x for x, y in zip(wa, wb))
    both = sum(x and y for x, y in zip(wa, wb))
    diff = (only_b - only_a) / n
    se = math.sqrt(max((only_a + only_b) / n - diff * diff, 0.0) / n)
    ba = [LETTERS.index(c) for c in sa]
    bb = [LETTERS.index(c) for c in sb]
    d = [y - x for x, y in zip(ba, bb)]
    md = sum(d) / n
    sd = math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    return {
        "seeds": n,
        "a_win_rate": sum(wa) / n,
        "b_win_rate": sum(wb) / n,
        "a_wins": sum(wa),
        "b_wins": sum(wb),
        "both_won": both,
        "only_a_won": only_a,
        "only_b_won": only_b,
        "win_rate_diff": diff,
        "win_rate_diff_ci": [diff - 1.96 * se, diff + 1.96 * se],
        "p_value": compare_runs.sign_test(only_b, only_a + only_b),
        "a_blinds": sum(ba) / n,
        "b_blinds": sum(bb) / n,
        "blinds_diff": md,
        "blinds_diff_ci": [md - 1.96 * sd / math.sqrt(n), md + 1.96 * sd / math.sqrt(n)],
    }


def _extract_health(stats: dict, book: tp.RunBook) -> dict:
    """Compact summary + strategy_health readout from a play_seeds run."""
    runs = max(int(stats["runs"]), 1)
    wins = int(stats["wins"])
    lo, hi = tp.wilson(wins, runs)
    hist = list(stats["ante_hist"])
    mean_ante = sum((i + 1) * c for i, c in enumerate(hist)) / runs
    surv = [round(100.0 * s, 2) for s in tp.survival(hist)]
    fields = book.fields()
    ro = fields.get("readouts") or {}
    sh = ro.get("strategy_health") or {}
    return {
        "runs": runs,
        "wins": wins,
        "win_rate": wins / runs,
        "win_ci": [lo, hi],
        "mean_ante": round(mean_ante, 3),
        "survival_pct": surv,
        "moves_per_run": round(stats["moves"] / runs, 1),
        "elapsed_s": round(stats.get("elapsed", 0.0), 1),
        "strategy_health": sh,
        "top_jokers_won": (fields.get("jokers") or {}).get("won", [])[:8],
        "top_lost_to": (fields.get("lost_to") or [])[:6],
    }


def _teacher_shop_intervene(env, kind_np, args, legal_np, slot_run):
    """Replace non-round (shop/pack/blind) moves with the teacher's moves, respecting Guard's shop cap."""
    tk, ta, in_shop = env.shop_moves()
    # Respect Guard's shop_cap mask: if Guard forced LeaveShop, don't let the teacher override it.
    forced_leave = legal_np[:, tp.LEAVE_SHOP] & (legal_np.sum(axis=1) == 1)
    use_teacher = in_shop & ~forced_leave
    return np.where(use_teacher, tk, kind_np), np.where(use_teacher, ta, args).astype(np.uint64)


def run_eval(torch, model_path: Path, device, e, seeds: list[str], n_envs: int, threads: int,
             skips: bool, shop_cap: int, engine_rounds: bool = False,
             teacher_shops: bool = False) -> tuple[dict, list[str], dict]:
    """Play `seeds` under one of the 4 Round-vs-Shop configurations."""
    model, ck = tp.load_model(torch, model_path, device)
    model.eval()
    pp = tp.Parts(torch, model, value_detached=True)
    intervene = _teacher_shop_intervene if teacher_shops else None
    stats, stages, book = tp.play_seeds(
        torch, pp, device, e, seeds, n_envs=n_envs, threads=threads,
        skips=skips, shop_cap=shop_cap, greedy=True,
        engine_rounds=engine_rounds, intervene=intervene,
    )
    meta = {
        "model": tp.shown(model_path),
        "updates": (ck.get("state") or {}).get("updates"),
        "steps": (ck.get("state") or {}).get("steps"),
    }
    return _extract_health(stats, book), stages, meta


def decompose_bottleneck(torch, model_path: Path, device, e, seeds: list[str],
                         n_envs: int, threads: int, skips: bool, shop_cap: int) -> dict:
    """4-way Round-vs-Shop factorial decomposition on the exact same seeds:
      (Policy Shop + Policy Round)  vs  (Policy Shop + Teacher Round)
      (Teacher Shop + Policy Round) vs  (Teacher Shop + Teacher Round)
    """
    from balatro_meta.env import VecEnv
    has_shop_moves = hasattr(VecEnv, "shop_moves") and hasattr(e.VecEnv, "shop_moves_into")

    print(f"\n== 4-Way Round-vs-Shop Decomposition ({len(seeds)} shared seeds) ==", flush=True)
    cells = {}
    stages_map = {}

    order = [
        ("policy_full", "Policy Shop + Policy Rounds", False, False),
        ("teacher_rounds", "Policy Shop + Teacher Rounds", True, False),
    ]
    if has_shop_moves:
        order.extend([
            ("teacher_shops", "Teacher Shop + Policy Rounds", False, True),
            ("teacher_full", "Teacher Shop + Teacher Rounds", True, True),
        ])
    else:
        print("  [note] installed _engine lacks VecEnv.shop_moves_into (rebuild bm-py after active training "
              "to unlock Teacher Shop + Policy Rounds); running 2-way Policy vs Teacher-Rounds.", flush=True)

    for key, label, eng_r, tea_s in order:
        t0 = time.time()
        summary, stages, _ = run_eval(
            torch, model_path, device, e, seeds, n_envs=n_envs, threads=threads,
            skips=skips, shop_cap=shop_cap, engine_rounds=eng_r, teacher_shops=tea_s,
        )
        cells[key] = summary
        stages_map[key] = stages
        print(f"  {label:30s}: {100 * summary['win_rate']:5.2f}% won "
              f"(ante {summary['mean_ante']:.2f}, {time.time() - t0:.1f}s)", flush=True)

    out = {"seeds": len(seeds), "cells": cells, "paired": {}}
    out["paired"]["round_gain_on_policy_shop"] = paired_stats(stages_map["policy_full"], stages_map["teacher_rounds"])
    if "teacher_shops" in stages_map:
        out["paired"]["shop_gain_on_policy_rounds"] = paired_stats(stages_map["policy_full"], stages_map["teacher_shops"])
        out["paired"]["total_gap_to_teacher"] = paired_stats(stages_map["policy_full"], stages_map["teacher_full"])
        r_pp = 100.0 * out["paired"]["round_gain_on_policy_shop"]["win_rate_diff"]
        s_pp = 100.0 * out["paired"]["shop_gain_on_policy_rounds"]["win_rate_diff"]
        tot_pp = 100.0 * out["paired"]["total_gap_to_teacher"]["win_rate_diff"]
        syn_pp = tot_pp - r_pp - s_pp
        out["attribution_pp"] = {
            "round_play_pp": round(r_pp, 2),
            "shop_economy_pp": round(s_pp, 2),
            "synergy_pp": round(syn_pp, 2),
            "total_gap_pp": round(tot_pp, 2),
            "primary_bottleneck": "shop_economy" if s_pp > r_pp else "round_play",
        }
        print("\n  Bottleneck Attribution (percentage points of win rate):", flush=True)
        print(f"    Replacing ONLY Rounds with Teacher : {r_pp:+6.2f} pp  "
              f"(p = {out['paired']['round_gain_on_policy_shop']['p_value']:.3g})", flush=True)
        print(f"    Replacing ONLY Shops  with Teacher : {s_pp:+6.2f} pp  "
              f"(p = {out['paired']['shop_gain_on_policy_rounds']['p_value']:.3g})", flush=True)
        print(f"    Synergy (both together - sum)      : {syn_pp:+6.2f} pp", flush=True)
        print(f"    Total gap to Teacher ceiling       : {tot_pp:+6.2f} pp  "
              f"-> primary bottleneck: {out['attribution_pp']['primary_bottleneck'].upper()}", flush=True)
    else:
        r_pp = 100.0 * out["paired"]["round_gain_on_policy_shop"]["win_rate_diff"]
        print(f"\n  Round-play gap (Teacher Rounds - Policy Rounds on Policy Shops): {r_pp:+.2f} pp "
              f"(p = {out['paired']['round_gain_on_policy_shop']['p_value']:.3g})", flush=True)
    return out


def _print_health(label: str, h: dict) -> None:
    lo, hi = h["win_ci"]
    print(f"\n== {label} ==")
    print(f"  Win rate:  {100 * h['win_rate']:.2f}% ({h['wins']}/{h['runs']}, 95% CI {100 * lo:.2f}-{100 * hi:.2f}%)")
    print(f"  Mean ante: {h['mean_ante']:.2f} | Moves/run: {h['moves_per_run']:.1f} | Time: {h['elapsed_s']:.1f}s")
    print("  Survival:  " + "  ".join(f"A{i + 1}:{v:.0f}%" for i, v in enumerate(h["survival_pct"])))
    sh = h.get("strategy_health") or {}
    if sh:
        print(f"  Strategy:  vouchers/run={sh.get('vouchers_per_run')}  packs/run={sh.get('packs_per_run')}  "
              f"skips/run={sh.get('skips_per_run')}  rerolls/run={sh.get('rerolls_per_run')}  "
              f"bull/boot_win_share={sh.get('bull_boot_win_share')}")
    if h.get("top_jokers_won"):
        top = ", ".join(f"{j[0]} ({100 * j[2]:.0f}%)" for j in h["top_jokers_won"][:5])
        print(f"  Top win jokers: {top}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="policy checkpoint (.pt) to diagnose")
    ap.add_argument("--compare", type=Path, default=None, help="optional baseline checkpoint (.pt) for paired A/B diff")
    ap.add_argument("--runs", type=int, default=500, help="seeds for main/paired evaluation (default 500)")
    ap.add_argument("--decompose", action="store_true", help="run 4-way Round-vs-Shop bottleneck decomposition")
    ap.add_argument("--decompose-runs", type=int, default=150, help="seeds for 4-way decomposition (default 150)")
    ap.add_argument("--exam", action="store_true", help="use EXAM_BASE seeds instead of EVAL_BASE")
    ap.add_argument("--envs", type=int, default=128, help="parallel VecEnv slots (default 128)")
    ap.add_argument("--threads", type=int, default=8, help="Rust worker threads (default 8)")
    ap.add_argument("--shop-cap", type=int, default=tp.SHOP_CAP)
    ap.add_argument("--skips", action="store_true", help="allow SkipBlind (off by default to match PPO training)")
    ap.add_argument("--cpu", action="store_true", help="force CPU inference (safe while GPU is training)")
    ap.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    a = ap.parse_args(argv)

    torch = tp.need_torch()
    device = tp.device_of(torch, a.cpu)
    e = tp.engine()
    base = tp.EXAM_BASE if a.exam else tp.EVAL_BASE
    skips = bool(a.skips)

    report: dict = {"kind": "policy_diagnosis", "seed_base": base, "device": str(device)}

    if a.runs > 0:
        seeds = tp.eval_seeds(e, base, a.runs)
        h_model, st_model, meta_model = run_eval(
            torch, a.model, device, e, seeds, a.envs, a.threads, skips, a.shop_cap,
        )
        report["model"] = {**meta_model, **h_model}
        _print_health(f"Model: {a.model}", h_model)

        if a.compare is not None:
            h_base, st_base, meta_base = run_eval(
                torch, a.compare, device, e, seeds, a.envs, a.threads, skips, a.shop_cap,
            )
            report["baseline"] = {**meta_base, **h_base}
            _print_health(f"Baseline: {a.compare}", h_base)
            ps = paired_stats(st_base, st_model)
            report["paired_diff"] = ps
            lo, hi = ps["win_rate_diff_ci"]
            blo, bhi = ps["blinds_diff_ci"]
            print("\n== Paired Comparison (Model minus Baseline) ==")
            print(f"  Win rate diff: {100 * ps['win_rate_diff']:+.2f} pp "
                  f"(95% CI {100 * lo:+.2f} to {100 * hi:+.2f}, p = {ps['p_value']:.3g})")
            print(f"  Blinds diff:   {ps['blinds_diff']:+.3f} blinds/run (95% CI {blo:+.3f} to {bhi:+.3f})")
            print(f"  Split seeds:   only Model won {ps['only_b_won']}, only Baseline won {ps['only_a_won']}, "
                  f"both won {ps['both_won']}")
            surv_diff = [round(m - b, 2) for m, b in zip(h_model["survival_pct"], h_base["survival_pct"])]
            print("  Survival diff: " + "  ".join(f"A{i + 1}:{v:+.1f}%" for i, v in enumerate(surv_diff)))

    if a.decompose:
        d_seeds = tp.eval_seeds(e, base, a.decompose_runs)
        report["decomposition"] = decompose_bottleneck(
            torch, a.model, device, e, d_seeds, min(a.envs, a.decompose_runs), a.threads, skips, a.shop_cap,
        )

    if a.out:
        tp.write_json(a.out, report)
        print(f"\nWrote diagnosis: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
