"""Build and refresh the embedded data inside docs/index.html (CPU-only).

Usage:
    python scripts/build_docs.py                # refresh metrics + showcase replays
    python scripts/build_docs.py --no-replays   # refresh metrics only (fast, no torch/engine)
    python scripts/build_docs.py --dump-json    # print the assembled JSON without editing docs/index.html

Safety & hygiene:
- Always forces CPU-only execution (CUDA_VISIBLE_DEVICES="") so GPU training jobs are untouched.
- Never reads personal/private paths (.sync/me/, .sync/gh-token) and never writes real names,
  usernames, hostnames, or raw home paths into docs/index.html.
- Zero Balatro art, scripts, or flavor text: only factual state numbers, card ranks/suits, and
  our own brief analytical notes.
"""
from __future__ import annotations

import os

# Must happen before torch or any native library is imported.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOCS_HTML = ROOT / "docs" / "index.html"
MODELS_POLICY = ROOT / "models" / "policy"
RESULTS_POLICY = ROOT / "results" / "policy"
TEACHER_SAMPLE = ROOT / ".sync" / "watch" / "teacher-data-6" / "samples" / "best-0000002055.json"

DATA_RE = re.compile(r"/\*\s*DATA_START\s*\*/.*?/\*\s*DATA_END\s*\*/", re.DOTALL)

# Verified fallback snapshots (used if models/ or results/policy/ files are absent in a fresh clone).
FALLBACK_POLICY_RUNS: list[dict[str, Any]] = [
    {
        "id": "smoke",
        "label": "smoke-1 (baseline PPO)",
        "color": "#7e8499",
        "dashed": True,
        "notes": "Raw 24-card head, stop-brake; stalled at 0.11% win rate.",
        "points": [
            {"u": 100, "steps": 52428800, "won": 0.01, "ante": 3.59},
            {"u": 200, "steps": 104857600, "won": 0.12, "ante": 3.51},
            {"u": 300, "steps": 157286400, "won": 0.11, "ante": 3.50},
        ],
    },
    {
        "id": "smoke-2",
        "label": "smoke-2 (+play cands)",
        "color": "#58b89c",
        "dashed": False,
        "notes": "Play candidates + halving brake; climbed to 18.67% (18.84% on 10k exam) before round-outlier brake drag.",
        "points": [
            {"u": 100, "steps": 52428800, "won": 2.09, "ante": 4.92},
            {"u": 200, "steps": 104857600, "won": 13.11, "ante": 6.24},
            {"u": 300, "steps": 157286400, "won": 18.67, "ante": 6.54},
        ],
    },
    {
        "id": "smoke-3",
        "label": "smoke-3 (+discard cands)",
        "color": "#a78bfa",
        "dashed": False,
        "notes": "Play + discard candidates; 0 brake breaches across all 300 updates, 17.88% won.",
        "points": [
            {"u": 100, "steps": 52428800, "won": 4.37, "ante": 5.55},
            {"u": 200, "steps": 104857600, "won": 11.28, "ante": 6.19},
            {"u": 300, "steps": 157286400, "won": 17.88, "ante": 6.59},
        ],
    },
    {
        "id": "smoke-4",
        "label": "smoke-4 (no discard cands)",
        "color": "#e66767",
        "dashed": True,
        "notes": "Dual-clip + clamped KL without discard candidates; free-pick drift pinned rate share at 0.14 from u280 and fell to 13.09%.",
        "points": [
            {"u": 100, "steps": 52428800, "won": 2.67, "ante": 4.85},
            {"u": 200, "steps": 104857600, "won": 11.76, "ante": 6.08},
            {"u": 300, "steps": 157286400, "won": 15.20, "ante": 6.26},
            {"u": 400, "steps": 209715200, "won": 15.44, "ante": 6.21},
            {"u": 500, "steps": 262144000, "won": 13.92, "ante": 5.72},
            {"u": 600, "steps": 314572800, "won": 13.09, "ante": 5.24},
        ],
    },
    {
        "id": "smoke-5",
        "label": "smoke-5 (cands + brake fix)",
        "color": "#f0b43c",
        "dashed": False,
        "notes": "Play & discard candidates + dual-clip + clamped KL; 0 brake breaches in 600 updates, 29.53% won (mean ante 7.06).",
        "points": [
            {"u": 100, "steps": 52428800, "won": 2.53, "ante": 5.12},
            {"u": 200, "steps": 104857600, "won": 12.75, "ante": 6.21},
            {"u": 300, "steps": 157286400, "won": 18.09, "ante": 6.57},
            {"u": 400, "steps": 209715200, "won": 25.21, "ante": 6.89},
            {"u": 500, "steps": 262144000, "won": 26.80, "ante": 7.03},
            {"u": 600, "steps": 314572800, "won": 29.53, "ante": 7.06},
        ],
    },
    {
        "id": "smoke-6",
        "label": "smoke-6 (audit + Phase B)",
        "color": "#3987e5",
        "dashed": False,
        "notes": "Boss reward fix, float64 card head, exact targets, item-effect features, and fair-copied Ante 3-7 snapshots; 35.81% on 10k eval (36.54% on 10k untouched exam, mean ante 7.32).",
        "points": [
            {"u": 100, "steps": 52428800, "won": 6.84, "ante": 5.71},
            {"u": 200, "steps": 104857600, "won": 14.96, "ante": 6.33},
            {"u": 300, "steps": 157286400, "won": 26.23, "ante": 6.93},
            {"u": 400, "steps": 209715200, "won": 28.30, "ante": 6.94},
            {"u": 500, "steps": 262144000, "won": 33.00, "ante": 7.18},
            {"u": 600, "steps": 314572800, "won": 35.81, "ante": 7.32},
        ],
    },
]

RUN_META: dict[str, dict[str, Any]] = {
    "smoke": {
        "label": "smoke-1 (baseline PPO)",
        "color": "#7e8499",
        "dashed": True,
        "notes": "Raw 24-card head, stop-brake; stalled at 0.11% win rate.",
    },
    "smoke-2": {
        "label": "smoke-2 (+play cands)",
        "color": "#58b89c",
        "dashed": False,
        "notes": "Play candidates + halving brake; climbed to 18.67% (18.84% on 10k exam) before round-outlier brake drag.",
    },
    "smoke-3": {
        "label": "smoke-3 (+discard cands)",
        "color": "#a78bfa",
        "dashed": False,
        "notes": "Play + discard candidates; 0 brake breaches across all 300 updates, 17.88% won.",
    },
    "smoke-4": {
        "label": "smoke-4 (no discard cands)",
        "color": "#e66767",
        "dashed": True,
        "notes": "Dual-clip + clamped KL without discard candidates; free-pick drift pinned rate share at 0.14 from u280 and fell to 13.09%.",
    },
    "smoke-5": {
        "label": "smoke-5 (cands + brake fix)",
        "color": "#f0b43c",
        "dashed": False,
        "notes": "Play & discard candidates + dual-clip + clamped KL; 0 brake breaches in 600 updates, 29.53% won (mean ante 7.06).",
    },
    "smoke-6": {
        "label": "smoke-6 (audit + Phase B)",
        "color": "#3987e5",
        "dashed": False,
        "notes": "Boss reward fix, float64 card head, exact targets, item-effect features, and fair-copied Ante 3-7 snapshots; 35.81% on 10k eval (36.54% on 10k untouched exam, mean ante 7.32).",
    },
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def load_policy_metrics() -> dict[str, Any]:
    """Read real PPO evals, logs, spend tests, and value probes (falling back gracefully)."""
    runs_by_id: dict[str, dict[str, Any]] = {r["id"]: dict(r) for r in FALLBACK_POLICY_RUNS}

    for run_id in ("smoke", "smoke-2", "smoke-3", "smoke-4", "smoke-5", "smoke-6"):
        eval_path = MODELS_POLICY / run_id / "evals.jsonl"
        eval_rows = read_jsonl(eval_path)
        meta = RUN_META[run_id]
        if eval_rows:
            pts = []
            for r in eval_rows:
                u = int(r.get("updates") or round(r.get("steps", 0) / 524288))
                pt: dict[str, Any] = {
                    "u": u,
                    "steps": int(r.get("steps", 0)),
                    "won": round(float(r.get("win_rate", 0.0)) * 100, 2),
                    "ante": round(float(r.get("mean_ante", 0.0)), 2),
                }
                if r.get("win_ci"):
                    pt["ci"] = [round(float(x) * 100, 2) for x in r["win_ci"]]
                if r.get("survival"):
                    pt["surv"] = [round(float(x) * 100, 1) for x in r["survival"]]
                if r.get("explained"):
                    pt["ev"] = [round(float(x), 3) for x in r["explained"]]
                if r.get("seconds"):
                    pt["eval_s"] = round(float(r["seconds"]), 1)
                pts.append(pt)
            entry = {
                "id": run_id,
                "label": meta["label"],
                "color": meta["color"],
                "dashed": meta["dashed"],
                "notes": meta["notes"],
                "points": pts,
            }
            runs_by_id[run_id] = entry

        # Attach log summary + downsampled training progression curve if available
        log_path = MODELS_POLICY / run_id / "train_log.jsonl"
        if not log_path.is_file():
            log_path = RESULTS_POLICY / f"{run_id}-log.jsonl"
        log_rows = read_jsonl(log_path)
        if log_rows:
            if run_id not in runs_by_id:
                runs_by_id[run_id] = {
                    "id": run_id,
                    "label": meta["label"],
                    "color": meta["color"],
                    "dashed": meta["dashed"],
                    "notes": meta["notes"],
                    "points": [],
                }
            last = log_rows[-1]
            breaches = sum(1 for r in log_rows if r.get("braked"))
            mean_rs = sum(float(r.get("rate_share", 1.0)) for r in log_rows) / len(log_rows)
            fp = [float(r["free_play_share"]) for r in log_rows if r.get("free_play_share") is not None]
            fd = [float(r["free_discard_share"]) for r in log_rows if r.get("free_discard_share") is not None]
            # Downsample training curve to <= 65 points [update, mean_ante, win_pct]
            step_n = max(1, len(log_rows) // 60)
            idxs = list(range(0, len(log_rows), step_n))
            if idxs[-1] != len(log_rows) - 1:
                idxs.append(len(log_rows) - 1)
            curve = []
            for j in idxs:
                lr = log_rows[j]
                u_v = int(lr.get("update", j + 1))
                ma_v = lr.get("recent_mean_ante")
                wr_v = lr.get("recent_win_rate")
                if ma_v is not None and wr_v is not None:
                    curve.append([u_v, round(float(ma_v), 2), round(100.0 * float(wr_v), 2)])
            runs_by_id[run_id]["curve"] = curve
            best_tr_win = max((100.0 * float(r.get("recent_win_rate") or 0.0) for r in log_rows), default=0.0)
            runs_by_id[run_id]["log"] = {
                "updates": int(last.get("update", len(log_rows))),
                "steps": int(last.get("steps", 0)),
                "hours": round(float(last.get("seconds", 0.0)) / 3600.0, 2),
                "braked_updates": breaches,
                "mean_rate_share": round(mean_rs, 4),
                "free_play_pct": round(100.0 * sum(fp) / len(fp), 2) if fp else None,
                "free_discard_pct": round(100.0 * sum(fd) / len(fd), 2) if fd else None,
                "recent_mean_ante": round(float(last.get("recent_mean_ante") or 0.0), 2),
                "recent_win_pct": round(100.0 * float(last.get("recent_win_rate") or 0.0), 2),
                "best_recent_win_pct": round(best_tr_win, 2),
            }

    ordered_ids = [k for k in ("smoke", "smoke-2", "smoke-3", "smoke-4", "smoke-5", "smoke-6") if k in runs_by_id]
    policy_runs = [runs_by_id[k] for k in ordered_ids]

    # Pick the best finished neural run for headline KPIs
    best_run = runs_by_id.get("smoke-5")
    best_pt = best_run["points"][-1] if best_run and best_run.get("points") else {"u": 600, "won": 29.53, "ante": 7.06}
    for r in policy_runs:
        if r.get("points"):
            top = max(r["points"], key=lambda p: p["won"])
            if top["won"] > best_pt["won"]:
                best_run = r
                best_pt = top

    # Smoke-6 live status + structured active progress block
    s6 = runs_by_id.get("smoke-6")
    active: dict[str, Any] = {
        "id": "smoke-6",
        "update": 0,
        "target": 600,
        "pct": 0.0,
        "mean_ante": 1.0,
        "win_pct": 0.0,
        "best_win_pct": 0.0,
        "next_eval_u": 100,
        "hours": 0.0,
    }
    if s6 and s6.get("log"):
        lg6 = s6["log"]
        u6 = int(lg6["updates"])
        active = {
            "id": "smoke-6",
            "update": u6,
            "target": 600,
            "pct": round(min(100.0, 100.0 * u6 / 600.0), 1),
            "mean_ante": lg6.get("recent_mean_ante", 1.0),
            "win_pct": lg6.get("recent_win_pct", 0.0),
            "best_win_pct": lg6.get("best_recent_win_pct", 0.0),
            "next_eval_u": min(600, ((u6 // 100) + 1) * 100),
            "hours": lg6.get("hours", 0.0),
        }
    if s6 and s6.get("points"):
        s6_status = f"Evaluated through u{s6['points'][-1]['u']} ({s6['points'][-1]['won']:.2f}% won, ante {s6['points'][-1]['ante']:.2f})"
    elif s6 and s6.get("log"):
        s6_status = (f"Training on PC · u{active['update']}/600 ({active['pct']:.0f}%) · "
                     f"live ante {active['mean_ante']:.2f} · win {active['win_pct']:.2f}%")
    else:
        s6_status = "Training on PC (600-update validation of audit + Phase B upgrades)"

    # Spend tests
    spend_tests = [
        {"model": "smoke-3 u300", "runs": 2000, "base_won": 16.55, "r_won": 8.20, "rv_won": 10.00,
         "base_blinds": 18.08, "r_blinds": 17.27, "rv_blinds": 17.24},
        {"model": "smoke-4 u400", "runs": 2000, "base_won": 14.70, "r_won": 6.85, "rv_won": 7.50,
         "base_blinds": 16.84, "r_blinds": 16.15, "rv_blinds": 16.14},
    ]
    for idx, (fname, label) in enumerate([
        ("spend-test-smoke-3-300.json", "smoke-3 u300"),
        ("spend-test-smoke-4-400.json", "smoke-4 u400"),
    ]):
        p = RESULTS_POLICY / fname
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            arms = d.get("arms", {})
            if all(k in arms for k in ("base", "R", "RV")):
                spend_tests[idx] = {
                    "model": label,
                    "runs": int(d.get("runs", 2000)),
                    "base_won": round(arms["base"]["won"] * 100, 2),
                    "r_won": round(arms["R"]["won"] * 100, 2),
                    "rv_won": round(arms["RV"]["won"] * 100, 2),
                    "base_blinds": round(arms["base"]["blinds_per_run"], 2),
                    "r_blinds": round(arms["R"]["blinds_per_run"], 2),
                    "rv_blinds": round(arms["RV"]["blinds_per_run"], 2),
                }

    # Value probe
    value_probe = {
        "states": 3000,
        "money_mean": 79.5,
        "delta20_win_pts": 1.58,
        "delta20_depth_blinds": -0.03,
        "ante4_win_pts": 1.19,
        "ante8_win_pts": 2.73,
    }
    vp_path = RESULTS_POLICY / "value-probe-smoke-3-300.json"
    if vp_path.is_file():
        vp = json.loads(vp_path.read_text(encoding="utf-8"))
        d20 = (vp.get("by_delta") or {}).get("20") or {}
        if d20.get("all"):
            value_probe = {
                "states": int(vp.get("states", 3000)),
                "money_mean": round(float(vp.get("money_mean", 79.5)), 1),
                "delta20_win_pts": round(float(d20["all"]["win_points"]), 2),
                "delta20_depth_blinds": round(float(d20["all"]["depth_blinds"]), 2),
                "ante4_win_pts": round(float(d20["by_ante"]["4"]["win_points"]), 2),
                "ante8_win_pts": round(float(d20["by_ante"]["8"]["win_points"]), 2),
            }

    # Best neural run summary (automatically promotes smoke-6 over smoke-5 when it leads)
    best_id = best_run["id"] if best_run else "smoke-5"
    best_summary = {
        "updates": best_pt["u"],
        "win_rate": best_pt["won"],
        "win_ci": best_pt.get("ci", [28.64, 30.43]),
        "mean_ante": best_pt["ante"],
        "survival": best_pt.get("surv", [98.7, 97.3, 95.9, 91.3, 80.1, 65.1, 48.5, 29.5]),
        "explained_win": best_pt.get("ev", [0.551, 0.915])[0],
        "explained_depth": best_pt.get("ev", [0.551, 0.915])[1],
        "eval_seconds": best_pt.get("eval_s", 131.5),
        "best_run_id": best_id,
        "training_runs": 2896938,
        "training_steps": 314572800,
        "training_hours": 15.8,
        "braked_updates": 0,
        "free_play_pct": 1.29,
        "free_discard_pct": 0.30,
    }
    best_rep = RESULTS_POLICY / f"{best_id}.json"
    if best_rep.is_file():
        db = json.loads(best_rep.read_text(encoding="utf-8"))
        best_summary["training_runs"] = int(db.get("runs", best_summary["training_runs"]))
        best_summary["training_steps"] = int(db.get("steps", best_summary["training_steps"]))
        best_summary["training_hours"] = round(float(db.get("seconds", 56838.7)) / 3600.0, 1)
    if runs_by_id.get(best_id, {}).get("log"):
        lg = runs_by_id[best_id]["log"]
        best_summary["braked_updates"] = lg["braked_updates"]
        if lg.get("free_play_pct") is not None:
            best_summary["free_play_pct"] = lg["free_play_pct"]
        if lg.get("free_discard_pct") is not None:
            best_summary["free_discard_pct"] = lg["free_discard_pct"]

    return {
        "runs": policy_runs,
        "best": best_summary,
        "active": active,
        "smoke6_status": s6_status,
        "spend_tests": spend_tests,
        "value_probe": value_probe,
        "smoke2_exam_won": 18.84,
    }


# ------------------------------------------------------------------ Replay curation
SUIT_MAP = {"S": "S", "H": "H", "C": "C", "D": "D"}
RANK_MAP = {"T": "10", "J": "J", "Q": "Q", "K": "K", "A": "A"}


def fmt_card(c: dict[str, Any], played: bool = False) -> dict[str, Any]:
    key = c.get("key") or "S_A"
    parts = key.split("_", 1)
    s = SUIT_MAP.get(parts[0], parts[0]) if len(parts) == 2 else "S"
    r_raw = parts[1] if len(parts) == 2 else "A"
    r = RANK_MAP.get(r_raw, r_raw)
    out: dict[str, Any] = {"r": r, "s": s}
    if c.get("enhancement"):
        out["e"] = str(c["enhancement"])
    if c.get("edition"):
        out["ed"] = str(c["edition"])
    if c.get("seal"):
        out["sl"] = str(c["seal"])
    if c.get("debuff"):
        out["db"] = True
    if played:
        out["p"] = True
    return out


def fmt_joker(j: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": j["name"],
        "mult": round(float(j.get("mult") or 0.0), 2),
        "x_mult": round(float(j.get("x_mult") or 1.0), 2),
        "chips": round(float(j.get("chips") or 0.0), 2),
        "edition": j.get("edition"),
        "rarity": int(j.get("rarity") or 1),
    }
    if j.get("counter"):
        out["counter"] = int(j["counter"])
    return out


def top_levels(v: dict[str, Any]) -> list[list[Any]]:
    lvs = [
        [h["name"], int(h["level"])]
        for h in (v.get("hand_levels") or [])
        if int(h.get("level", 1)) > 1
    ]
    lvs.sort(key=lambda x: (-x[1], x[0]))
    return lvs[:4]


def current_blind_info(v: dict[str, Any], in_round: bool = False) -> tuple[str, int]:
    name = v.get("blind_name")
    target = v.get("blind_score")
    if in_round and name and target:
        return str(name), round(float(target))
    blinds = v.get("blinds") or {}
    if in_round:
        for k in ("small", "big", "boss"):
            b = blinds.get(k)
            if b and b.get("status") == "CURRENT":
                return str(b.get("name") or k.title()), round(float(b.get("score") or 0))
    for status in ("SELECT", "UPCOMING"):
        for k in ("small", "big", "boss"):
            b = blinds.get(k)
            if b and b.get("status") == status:
                return f"Shop → {b.get('name') or k.title()}", round(float(b.get("score") or 0))
    return ("Victory" if v.get("won") else "Shop"), 0


def build_curated_frames(
    seed: str,
    moves: list[tuple[int, int]],
    plan: list[tuple[int, str, str | None, str]],
) -> list[dict[str, Any]]:
    """Replay `moves` in e.Game(seed) and extract curated frames at exact step indices.

    `plan` entries are `(step_idx, action_label, milestone_tag_or_None, factual_note)`.
    """
    from balatro_meta import _engine as e

    plan_by_step = {step: (action_lbl, milestone, note) for step, action_lbl, milestone, note in plan}
    g = e.Game(seed)
    frames: list[dict[str, Any]] = []
    for idx, (k, a) in enumerate(moves):
        before = g.view()
        g.step(k, a)
        after = g.view()
        if idx not in plan_by_step:
            continue
        action_lbl, milestone, note = plan_by_step[idx]
        is_play = (k == 6)
        hand_src = before.get("hand") or after.get("hand") or []
        hand_cards = [fmt_card(c, played=(is_play and bool((a >> i) & 1))) for i, c in enumerate(hand_src)]
        played_cards = [fmt_card(c) for i, c in enumerate(before.get("hand") or []) if is_play and ((a >> i) & 1)]
        hand_score = round(after["chips"] - before["chips"]) if is_play else 0
        blind_name, target = current_blind_info(before if is_play else after, in_round=is_play)
        chips_now = round(after["chips"]) if is_play else round(after.get("chips") or 0)

        if is_play:
            lh = after.get("last_hand") or "Hand"
            detail = f"{lh} for {hand_score:,}"
            if after.get("won"):
                detail += " · RUN WON"
            elif after.get("state") == "ROUND_EVAL":
                detail += " · blind cleared"
        else:
            dm = int(after["money"] - before["money"])
            dm_s = f" (+${dm})" if dm > 0 else (f" (-${-dm})" if dm < 0 else "")
            detail = f"{action_lbl}{dm_s}"

        frame: dict[str, Any] = {
            "step": idx + 1,
            "ante": min(int(before["ante"] if is_play else after["ante"]), 8),
            "blind": blind_name,
            "target": target,
            "chips": chips_now,
            "money": int(after["money"]),
            "hands_left": int(after["hands_left"]),
            "discards_left": int(after["discards_left"]),
            "phase": "VICTORY" if after.get("won") else str(after["state"]),
            "action": action_lbl,
            "detail": detail,
            "hand_cards": hand_cards,
            "played_cards": played_cards,
            "last_hand": str(after.get("last_hand") or "") if is_play else "",
            "hand_score": hand_score,
            "jokers": [fmt_joker(j) for j in (after.get("jokers") or [])],
            "hand_levels_top": top_levels(after),
            "vouchers": list(after.get("vouchers") or []),
            "note": note,
        }
        if milestone:
            frame["milestone"] = milestone
        frames.append(frame)
    return frames


def generate_teacher_showcase() -> dict[str, Any] | None:
    if not TEACHER_SAMPLE.is_file():
        return None
    try:
        from balatro_meta import _engine as _  # noqa: F401
    except ImportError:
        return None
    sample = json.loads(TEACHER_SAMPLE.read_text(encoding="utf-8"))
    seed = str(sample["seed"])
    moves = [(int(k), int(a)) for k, a in sample["moves"]]

    plan = [
        (3, "Play Straight", "Ante 1", "Opens with a one-hand Straight for 308 against the 300 Small Blind target."),
        (6, "Open Buffoon Pack → Half Joker", None, "Takes Half Joker from the opening Buffoon Pack for immediate early-ante +20 Mult."),
        (7, "Buy Mail-In Rebate", None, "Adds Mail-In Rebate ($4) to fund the mid-game economy by discarding target ranks."),
        (14, "Play Four of a Kind", None, "Clears Ante 1 Big Blind in one hand (728 vs 450) with Four of a Kind."),
        (16, "Buy Brainstorm", "Pivot", "Locks in Brainstorm early ($10) — copying the leftmost joker will multiply the whole build."),
        (28, "Play Pair vs The Hook", None, "Beats Ante 1 boss The Hook in one hand (1,260 vs 600) while banking $25 for max interest."),
        (49, "Buy Hanging Chad", None, "Adds Hanging Chad to retrigger the first scored card twice — laying the retrigger core."),
        (62, "Redeem Director's Cut", None, "Adds Banner for temporary chips and buys Director's Cut voucher ($10) as boss insurance."),
        (81, "Sell Banner, Buy Ancient Joker", "Core Engine", "Ante 3 pivot: drops Banner for Ancient Joker, whose suit ×1.5 Mult per scored card pairs with Brainstorm and Hanging Chad."),
        (94, "Play Full House", None, "Ancient Joker + Brainstorm + Hanging Chad detonate Ante 3 Small Blind for 41,416 (20× the 2,000 target)."),
        (122, "Buy Abstract Joker & Seed Money", None, "Swaps Half Joker for Abstract Joker and redeems Seed Money to raise the interest cap to $10/round."),
        (157, "Buy Glass Joker", "Glass Scaling", "Ante 4 shop: brings in Glass Joker ($78 left), then turns Arcana packs into Justice (Glass) and Hanged Man deck cuts."),
        (197, "Play Two Pair vs The Goad", None, "One-shots Ante 4 boss The Goad for 120,528 against a 10,000 target."),
        (201, "Redeem Grabber", None, "Buys Grabber (+1 hand per round) with $77 still in reserve."),
        (241, "Play Full House vs The Flint", None, "Clears Ante 5 boss The Flint (halved base chips/mult) in one hand: 98,697 vs 22,000."),
        (266, "Play Full House", None, "Blasts through Ante 6 Small Blind for 462,420 after setting up the draw."),
        (278, "Sell Abstract, Buy Seltzer", "Double Retrigger", "Final piece: replaces flat Mult with Seltzer to retrigger every scored card alongside Hanging Chad."),
        (309, "Play Glass Flush vs The Manacle", "Peak Hand", "A♠ A♠ Q♠ 6♠ 4♠ with Spades on Ancient Joker, copied by Brainstorm, Glass cards, and double retriggers: 16,629,409,391 vs 40,000."),
        (354, "Play Flush vs The Mark", None, "Ante 7 boss The Mark (face cards drawn face down) falls in one Flush for 97,385,339 vs 70,000."),
        (370, "Play Full House", None, "Ante 8 Small Blind cleared in one hand (4,371,932 vs 50,000) with $103 banked."),
        (402, "Play Pair vs Cerulean Bell", "Victory", "Final boss Cerulean Bell cleared in one Pair (255,113 vs 100,000). Finishes with $123, 4 vouchers, and Flush Lv 6."),
    ]
    frames = build_curated_frames(seed, moves, plan)
    return {
        "id": "teacher",
        "title": "Teacher Champion (Search + 14-Net Value)",
        "badge": "75.6% White Exam",
        "seed": seed,
        "total_moves": len(moves),
        "best_hand": 16629409391,
        "final_money": 123,
        "final_boss": "Cerulean Bell",
        "summary": "Search-guided champion building an exponential Ancient Joker + Brainstorm + Hanging Chad + Glass Joker + Seltzer engine, peaking at 16.63 billion against The Manacle.",
        "frames": frames,
    }


def generate_ppo_showcase() -> dict[str, Any] | None:
    ckpt = MODELS_POLICY / "smoke-5" / "eval-000600.pt"
    if not ckpt.is_file():
        return None
    try:
        import torch
        from balatro_meta.env import VecEnv
    except ImportError:
        return None

    sys.path.insert(0, str(ROOT / "scripts"))
    import train_policy as tp

    seed = "O6LRNN2D"
    dev = torch.device("cpu")
    model, _ = tp.load_model(torch, ckpt, dev)
    model.eval()
    pp = tp.Parts(torch, model)

    env = VecEnv(1, seed=0, threads=2, auto=True, skips=False)
    env.discard_candidates(getattr(model, "discards", True))
    env.set_seed(0, seed)
    guard = tp.Guard(1, skips=False, shop_cap=tp.SHOP_CAP)
    ppo_moves: list[tuple[int, int]] = []
    for _ in range(tp.MAX_MOVES):
        x = torch.from_numpy(env.observe())
        legal_np = guard.mask(env.legal_kinds())
        with torch.no_grad():
            kind, slot, to, cards, _, _ = pp.act(x, torch.from_numpy(legal_np), greedy=True)
        kind_np = kind.numpy()
        args = tp.to_moves(kind_np, slot.numpy(), to.numpy(), cards.numpy())
        _, done, _won, refused, _ = env.step(kind_np, args)
        if done[0]:
            ppo_moves = [(int(k), int(a)) for k, a in env.ended_moves(0)]
            break
        guard.after(kind_np, refused, done)
        guard.count_shop(legal_np, done)

    if not ppo_moves:
        return None

    plan = [
        (3, "Play Straight", "Ante 1", "Zero-search policy clears Ante 1 Small Blind in two Straights (296 + 324 = 620 vs 300)."),
        (5, "Buy Clever Joker", None, "Opens its build with Clever Joker (+80 Chips on Two Pair) in the first shop."),
        (7, "Buffoon Pack → Raised Fist", None, "Picks Raised Fist from the pack for reliable early Mult from cards held in hand."),
        (13, "Buffoon Pack → Flash Card", "Scaling Mult", "Grabs Flash Card in Ante 1 — every shop reroll will permanently add +2 Mult for the rest of the run."),
        (16, "Play Three of a Kind vs The Hook", None, "Clears Ante 1 boss The Hook in one hand (663 vs 600)."),
        (18, "Buy Gros Michel", None, "Adds Gros Michel (+15 Mult), planting the seed for Cavendish later if it goes extinct."),
        (23, "Play Full House", None, "Smashes Ante 2 Small Blind for 6,708 against an 800 target."),
        (25, "Buy Seeing Double", None, "Adds Seeing Double (×2 Mult when a Club and another suit score together)."),
        (31, "Sell Raised Fist, Buy Card Sharp", "xMult Core", "Swaps Raised Fist for Card Sharp (×3 Mult on repeated hand types) — two ×Mult jokers locked in by Ante 2."),
        (55, "Play Pair vs The Window", None, "Follows a Straight with a Pair to beat Ante 3 boss The Window (4,480 vs 4,000)."),
        (63, "Sell Clever Joker, Buy Blue Joker", None, "Upgrades Clever Joker into Blue Joker for unconditional deck-sized +Chips on every hand type."),
        (75, "Play Card Sharp Pair vs The Flint", None, "Repeats Pair on Ante 4 boss The Flint to trigger Card Sharp ×3 for 15,756 (21,112 vs 10,000)."),
        (84, "Gros Michel Extinct → Buy Ice Cream", None, "Gros Michel goes extinct after Ante 5 Small Blind; the policy immediately patches the open slot with Ice Cream."),
        (101, "Play Full House vs The Serpent", None, "Navigates Ante 5 boss The Serpent (draw 3 after play/discard) to finish at 31,303 vs 22,000."),
        (115, "Play Card Sharp Pair", None, "Active shop rerolls have pumped Flash Card past +30 Mult; a repeated Pair scores 28,416 to clear Ante 6 Big Blind."),
        (119, "Sell Ice Cream, Buy Cavendish", "Cavendish Pivot", "Gros Michel's extinction pays off! The network sells decaying Ice Cream and buys Cavendish (×3 Mult) in Ante 6."),
        (124, "Play Two Pair vs The Water", None, "Zero discards on The Water: plays back-to-back Two Pairs (30,192 + 37,944 = 68,136 vs 40,000)."),
        (145, "Play Two Pair vs The Plant", "Peak Hand", "Face cards debuffed on Ante 7 boss The Plant, yet Card Sharp + Seeing Double + Cavendish + Flash Card hit 87,696 in one Two Pair!"),
        (151, "Play Two Pair", None, "Ante 8 Small Blind falls to an 84,672 Card Sharp Two Pair (122,652 vs 50,000)."),
        (173, "Play Pair (Clutch Clear)", "Clutch +48", "Ante 8 Big Blind nail-biter: Flush + Full House + final Pair lands at 75,048 against 75,000 — winning by 48 chips!"),
        (184, "Play Pair vs Verdant Leaf", None, "Instead of selling a joker for Verdant Leaf, the network powers straight through debuffed cards with +52 Mult Flash Card + triple ×Mult: 45,684."),
        (185, "Play Final Pair vs Verdant Leaf", "Victory", "Third Pair scores 43,740 (105,300 vs 100,000) to win White Stake with zero lookahead, zero vouchers, all hands Lv 1, and $26 left!"),
    ]
    frames = build_curated_frames(seed, ppo_moves, plan)
    return {
        "id": "ppo",
        "title": "Zero-Search Neural PPO (smoke-5 u600)",
        "badge": "29.5% White · 0 Lookahead",
        "seed": seed,
        "total_moves": len(ppo_moves),
        "best_hand": 87696,
        "final_money": 26,
        "final_boss": "Verdant Leaf",
        "summary": "Pure 2M-weight transformer playing from screen tokens alone in ~13 ms/run. Scales Flash Card to +52 Mult via rerolls, converts Gros Michel extinction into Cavendish, and beats Verdant Leaf through debuffed cards.",
        "frames": frames,
    }


def extract_existing_replays(html: str) -> dict[str, Any] | None:
    m = DATA_RE.search(html)
    if not m:
        return None
    block = m.group(0)
    jstart = block.find("{")
    jend = block.rfind("}")
    if jstart < 0 or jend < 0:
        return None
    try:
        old = json.loads(block[jstart:jend + 1])
        return old.get("replays")
    except (ValueError, KeyError, TypeError):
        return None


def assemble_data(skip_replays: bool = False) -> dict[str, Any]:
    policy = load_policy_metrics()
    replays: dict[str, Any] = {}
    existing = extract_existing_replays(DOCS_HTML.read_text(encoding="utf-8")) if DOCS_HTML.is_file() else None

    if not skip_replays:
        t_show = generate_teacher_showcase()
        p_show = generate_ppo_showcase()
        if t_show:
            replays["teacher"] = t_show
        if p_show:
            replays["ppo"] = p_show

    if existing:
        replays.setdefault("teacher", existing.get("teacher"))
        replays.setdefault("ppo", existing.get("ppo"))

    # Remove None entries cleanly
    replays = {k: v for k, v in replays.items() if v}

    return {
        "updated": dt.date.today().strftime("%-d %b %Y") if os.name != "nt" else dt.date.today().strftime("%d %b %Y").lstrip("0"),
        "policy": policy,
        "replays": replays,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Refresh embedded data in docs/index.html (CPU-only).")
    ap.add_argument("--no-replays", action="store_true", help="Skip regenerating engine/PPO showcase replays.")
    ap.add_argument("--dump-json", action="store_true", help="Print JSON to stdout without writing docs/index.html.")
    a = ap.parse_args()

    data = assemble_data(skip_replays=a.no_replays)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))

    if a.dump_json:
        print(payload)
        return

    if not DOCS_HTML.is_file():
        raise SystemExit(f"Missing {DOCS_HTML}")

    html = DOCS_HTML.read_text(encoding="utf-8")
    if not DATA_RE.search(html):
        raise SystemExit("docs/index.html is missing /* DATA_START */ ... /* DATA_END */ markers.")

    replacement = f"/* DATA_START */\n  const SITE_DATA = {payload};\n  /* DATA_END */"
    new_html = DATA_RE.sub(lambda _: replacement, html, count=1)
    DOCS_HTML.write_text(new_html, encoding="utf-8")

    # Summary printout (public-safe)
    best = data["policy"]["best"]
    r_info = {k: f"{v['seed']} ({len(v['frames'])} frames)" for k, v in data["replays"].items()}
    print(f"Updated docs/index.html ({len(new_html):,} bytes)")
    print(f"  Policy best: {best['best_run_id']} u{best['updates']} = {best['win_rate']:.2f}% won (ante {best['mean_ante']:.2f})")
    print(f"  smoke-6:     {data['policy']['smoke6_status']}")
    print(f"  Replays:     {r_info}")


if __name__ == "__main__":
    main()
