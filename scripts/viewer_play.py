"""Live PPO dashboard data and interactive play / CPU bot advice for the viewer.

Keeps PyTorch strictly on CPU (never touches CUDA so a GPU training job is undisturbed).
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from watch import MOVE_NAMES, ROOT, STAKE_NAMES, card_name, describe, fresh_seed

DEFAULT_MODELS_DIR = ROOT / "models" / "policy"
DEFAULT_RESULTS_DIR = ROOT / "results" / "policy"
ACTIVE_WINDOW_S = 360.0
SERIES_MAX_POINTS = 150
EVAL_PT_RE = re.compile(r"^eval-(\d+)\.pt$")
CHECKPOINT_NAME_RE = re.compile(r"^(?:best|latest|eval-\d+)\.pt$")
MULTI_STAKE_RE = re.compile(r"Multi-stake training across stakes \[([0-9,\s]+)\]\s*\(evaluator on stake (\d+)\)")
SINGLE_STAKE_RE = re.compile(r"Training and evaluating at stake (\d+)")
START_FROM_RE = re.compile(r"Starting from ([^\s]+?)\.?$")
SHORT_STAKE_NAMES = {
    1: "White", 2: "Red", 3: "Green", 4: "Black",
    5: "Blue", 6: "Purple", 7: "Orange", 8: "Gold",
}


def _describe_stakes(train_stakes: list[int], eval_stake: int) -> dict[str, Any]:
    """Human-readable labels + canonical comparison keys for a run's stake configuration."""
    if not train_stakes:
        train_stakes = [eval_stake or 1]
    uniq = sorted(set(train_stakes))
    is_mixed = len(uniq) > 1
    eval_name = SHORT_STAKE_NAMES.get(eval_stake, f"Stake {eval_stake}")
    if not is_mixed:
        st = uniq[0]
        nm = SHORT_STAKE_NAMES.get(st, f"Stake {st}")
        train_label = f"Pure {nm} Stake" if st > 1 else "White Stake"
        short_stake = nm
    else:
        counts = collections.Counter(train_stakes)
        tot = len(train_stakes)
        if len(set(counts.values())) == 1 and uniq == list(range(uniq[0], uniq[-1] + 1)):
            lo_nm = SHORT_STAKE_NAMES.get(uniq[0], str(uniq[0]))
            hi_nm = SHORT_STAKE_NAMES.get(uniq[-1], str(uniq[-1]))
            train_label = f"{lo_nm} -> {hi_nm} equal mix ({uniq[0]}-{uniq[-1]})"
            short_stake = f"{uniq[0]}-{uniq[-1]} mix"
        else:
            parts = [f"{SHORT_STAKE_NAMES.get(s, str(s))} {round(counts[s] * 100 / tot)}%" for s in uniq]
            train_label = " · ".join(parts)
            short_parts = [f"{s}×{counts[s]}" if counts[s] > 1 else str(s) for s in uniq]
            short_stake = "/".join(short_parts)
    return {
        "train_stakes": list(train_stakes),
        "eval_stake": int(eval_stake),
        "stake_sig": ",".join(str(s) for s in train_stakes),
        "is_mixed": is_mixed,
        "train_label": train_label,
        "eval_label": f"Pure {eval_name} Stake" if eval_stake > 1 else "White Stake",
        "eval_short": eval_name,
        "short_stake": short_stake,
    }


def _parse_run_meta(run_name: str, log_path: Path, cmdlines: list[list[str]]) -> dict[str, Any]:
    """Extract stake mix, eval stake, init lineage, and target updates from process cmdline / log header."""
    train_stakes: list[int] | None = None
    eval_stake: int | None = None
    init_from: str | None = None
    target_updates: int | None = None

    # 1. Check active command line first (most authoritative when running)
    for argv in cmdlines:
        matched = False
        for i, arg in enumerate(argv):
            norm = arg.rstrip("/").replace("\\", "/")
            if norm.endswith(f"/{run_name}") or (norm == run_name and i > 0 and argv[i - 1] in ("--dir", "-d")):
                matched = True
                break
        if not matched:
            continue
        for i, arg in enumerate(argv[:-1]):
            val = argv[i + 1]
            if arg == "--stakes":
                try:
                    vals = [int(x.strip()) for x in val.split(",") if x.strip()]
                    if vals:
                        train_stakes = vals
                        eval_stake = vals[-1]
                except ValueError:
                    pass
            elif arg == "--stake" and train_stakes is None:
                try:
                    st = int(val)
                    train_stakes = [st]
                    eval_stake = st
                except ValueError:
                    pass
            elif arg == "--max-updates":
                try:
                    target_updates = int(val)
                except ValueError:
                    pass
            elif arg == "--init":
                p = Path(val)
                init_from = f"{p.parent.name}/{p.name}" if p.parent.name else p.name
        break

    # 2. Fall back to reading the first 40 lines of .sync/logs/<run_name>.log
    if log_path.is_file():
        try:
            with log_path.open("r", encoding="utf-8", errors="replace") as fh:
                head = [fh.readline() for _ in range(40)]
            for ln in head:
                if not ln:
                    continue
                if train_stakes is None:
                    m = MULTI_STAKE_RE.search(ln)
                    if m:
                        vals = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
                        if vals:
                            train_stakes = vals
                            eval_stake = int(m.group(2))
                            continue
                    m2 = SINGLE_STAKE_RE.search(ln)
                    if m2:
                        st = int(m2.group(1))
                        train_stakes = [st]
                        eval_stake = st
                        continue
                if init_from is None:
                    m3 = START_FROM_RE.search(ln.strip())
                    if m3:
                        p = Path(m3.group(1))
                        init_from = f"{p.parent.name}/{p.name}" if p.parent.name else p.name
        except OSError:
            pass

    # 2b. Check matching launch script .sync/logs/run_<name>.sh for --max-updates when not currently running
    if target_updates is None:
        sh_path = log_path.parent / f"run_{run_name.replace('-', '_')}.sh"
        if sh_path.is_file():
            try:
                m_mu = re.search(r"--max-updates\s+(\d+)", sh_path.read_text(encoding="utf-8", errors="replace"))
                if m_mu:
                    target_updates = int(m_mu.group(1))
            except OSError:
                pass

    if train_stakes is None:
        train_stakes = [1]
    if eval_stake is None:
        eval_stake = train_stakes[-1]
    meta = _describe_stakes(train_stakes, eval_stake)
    if init_from:
        meta["init_from"] = init_from
    if target_updates:
        meta["target_updates"] = target_updates
    return meta


def _finite(val: Any) -> Any:
    """Replace non-finite floats (NaN/Inf from older logs) with None so JSON stays valid."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, list):
        return [_finite(x) for x in val]
    if isinstance(val, dict):
        return {k: _finite(v) for k, v in val.items()}
    return val


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rows
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            rows.append(_finite(obj))
    return rows


def _outliers_total(row: dict) -> int | None:
    if row.get("outliers_total") is not None:
        try:
            return int(row["outliers_total"])
        except (TypeError, ValueError):
            return None
    sh = row.get("outliers_shop")
    rd = row.get("outliers_round")
    if sh is None and rd is None:
        return None
    return int(sh or 0) + int(rd or 0)


def _moves_per_s(row: dict, prev: dict | None) -> float | None:
    if row.get("moves_per_s") is not None:
        return _finite(row["moves_per_s"])
    steps = row.get("steps")
    prev_steps = prev.get("steps") if prev else None
    upd = row.get("update")
    dsteps: float | None = None
    if steps is not None and prev_steps is not None and steps > prev_steps:
        dsteps = float(steps - prev_steps)
    elif steps is not None and upd and upd > 0:
        dsteps = float(steps) / float(upd)
    play_s = row.get("play_s")
    learn_s = row.get("learn_s")
    if dsteps is not None and play_s is not None and learn_s is not None:
        dt = float(play_s) + float(learn_s)
        if dt > 0:
            return round(dsteps / dt, 1)
    seconds = row.get("seconds")
    if steps is not None and seconds is not None and float(seconds) > 0:
        return round(float(steps) / float(seconds), 1)
    return None


def _downsample_indices(n: int, limit: int = SERIES_MAX_POINTS) -> list[int]:
    if n <= limit:
        return list(range(n))
    return [round(i * (n - 1) / (limit - 1)) for i in range(limit)]


def _extract_latest(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    row = rows[-1]
    prev = rows[-2] if len(rows) >= 2 else None
    return {
        "update": row.get("update"),
        "steps": row.get("steps"),
        "seconds": row.get("seconds"),
        "moves_per_s": _moves_per_s(row, prev),
        "gpu_peak_gb": row.get("gpu_peak_gb"),
        "gpu_reserved_gb": row.get("gpu_reserved_gb"),
        "micro": row.get("micro"),
        "lr": row.get("lr"),
        "beta": row.get("beta"),
        "kl": row.get("kl"),
        "clip": row.get("clip"),
        "entropy_shop": row.get("entropy_shop"),
        "entropy_round": row.get("entropy_round"),
        "free_play_share": row.get("free_play_share"),
        "free_discard_share": row.get("free_discard_share"),
        "outliers_total": _outliers_total(row),
        "outliers_play_free": row.get("outliers_play_free"),
        "breaches": row.get("breaches"),
        "recent_win_rate": row.get("recent_win_rate"),
        "recent_mean_ante": row.get("recent_mean_ante"),
        "policy": row.get("policy"),
        "value": row.get("value"),
        "explained_win": row.get("explained_win"),
        "explained_depth": row.get("explained_depth"),
        "stake_win_rate": row.get("stake_win_rate"),
    }


def _extract_series(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    out: list[dict] = []
    for idx in _downsample_indices(len(rows), SERIES_MAX_POINTS):
        row = rows[idx]
        prev = rows[idx - 1] if idx > 0 else None
        vram = row.get("gpu_peak_gb")
        if vram is None:
            vram = row.get("gpu_reserved_gb")
        out.append({
            "u": row.get("update"),
            "ante": row.get("recent_mean_ante"),
            "win": row.get("recent_win_rate"),
            "kl": row.get("kl"),
            "clip": row.get("clip"),
            "ent_s": row.get("entropy_shop"),
            "ent_r": row.get("entropy_round"),
            "free_p": row.get("free_play_share"),
            "out": _outliers_total(row),
            "mps": _moves_per_s(row, prev),
            "vram": vram,
        })
    return out


def _extract_eval(row: dict) -> dict:
    per_run = row.get("per_run") if isinstance(row.get("per_run"), dict) else {}
    strat = row.get("strategy_health") if isinstance(row.get("strategy_health"), dict) else {}
    vouchers = row.get("vouchers_per_run")
    if vouchers is None and "vouchers" in per_run:
        vouchers = per_run.get("vouchers")
    packs = row.get("packs_per_run")
    if packs is None and "packs" in per_run:
        packs = per_run.get("packs")
    rerolls = row.get("rerolls_per_run")
    if rerolls is None and "rerolls" in per_run:
        rerolls = per_run.get("rerolls")
    bb_share = row.get("bull_bootstraps_win_share")
    if bb_share is None and "bull_bootstraps_win_share" in strat:
        bb_share = strat.get("bull_bootstraps_win_share")
    out = {
        "updates": row.get("updates"),
        "win_rate": row.get("win_rate"),
        "win_ci": row.get("win_ci"),
        "mean_ante": row.get("mean_ante"),
        "survival": row.get("survival"),
        "vouchers_per_run": vouchers,
        "packs_per_run": packs,
        "rerolls_per_run": rerolls,
        "bull_bootstraps_win_share": bb_share,
    }
    for k in (
        "money_at_end_per_run", "money_earned_per_run", "money_spent_per_run", "spend_ratio",
        "planets_per_run", "tarots_per_run", "spectrals_per_run",
        "hand_levels_gained_per_run", "max_hand_level_per_run",
        "deck_size_per_run", "enhanced_cards_per_run", "edition_cards_per_run", "seal_cards_per_run",
        "jokers_sold_per_run", "eternals_bought_per_run", "perishables_bought_per_run", "rentals_bought_per_run",
    ):
        v = row.get(k)
        if v is None:
            pr_key = k.removesuffix("_per_run")
            if pr_key in ("planets", "tarots", "spectrals"):
                pr_key = f"{pr_key}_used"
            if pr_key in per_run:
                v = per_run.get(pr_key)
        if v is not None:
            out[k] = v
    cohorts = row.get("cohorts")
    if isinstance(cohorts, dict) and cohorts:
        out["cohorts"] = cohorts
    return out


def _tail_log(path: Path, n: int = 8) -> list[str]:
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 8192))
            lines = f.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [ln.rstrip() for ln in lines if ln.strip()][-n:]


_ATTEMPT_RE = re.compile(r"^=== \[([^\]]+)\] .*attempt (\d+) ===")
_EXIT_RE = re.compile(r"^=== \[([^\]]+)\] exit code (-?\d+) ===")
_ERROR_RE = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt)\b.*")


def _run_health(log_path: Path, active: bool) -> dict[str, Any]:
    """Whether a run is running, crashed, finished or stopped, read from its .sync/logs/<run>.log.

    Wrapper scripts write '=== [time] <run> attempt N ===' and '=== [time] exit code N ===' around each try, so a
    crash that the wrapper restarted is told apart from a clean run; a Python traceback's last line is the error."""
    out: dict[str, Any] = {"state": "running" if active else "stopped", "crashes": 0, "error": None,
                           "error_time": None, "attempt": None}
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 400_000))
            lines = fh.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return out
    last_exit: int | None = None
    last_kind = None  # "attempt", "exit", "error", "finished" or "update": the last event in the log
    err_time = None
    for ln in lines:
        m = _ATTEMPT_RE.match(ln)
        if m:
            out["attempt"] = int(m.group(2))
            last_kind = "attempt"
            continue
        m = _EXIT_RE.match(ln)
        if m:
            last_exit = int(m.group(2))
            if last_exit not in (0, 130):
                out["crashes"] += 1
                err_time = m.group(1)
            last_kind = "exit"
            continue
        if _ERROR_RE.match(ln.strip()) and not ln.startswith(" "):
            out["error"] = ln.strip()[:300]
            last_kind = "error"
            continue
        low = ln.lower()
        if "finished" in low or low.startswith("done:"):
            last_kind = "finished"
        elif low.startswith("update ") or low.startswith("eval at update"):
            last_kind = "update"
    out["error_time"] = err_time
    if active:
        out["state"] = "restarted" if out["crashes"] else "running"
    elif last_kind == "finished" or (last_kind == "exit" and last_exit in (0, 130)):
        out["state"] = "finished"
    elif last_kind in ("error", "exit") or (last_exit is not None and last_exit not in (0, 130)):
        out["state"] = "crashed"
    return out


def _running_python_cmdlines() -> list[list[str]]:
    """Read active python process cmdlines from /proc (Linux/WSL); empty on platforms without /proc."""
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    me = os.getpid()
    found: list[list[str]] = []
    try:
        entries = list(proc.iterdir())
    except OSError:
        return []
    for p in entries:
        if not p.name.isdigit():
            continue
        pid = int(p.name)
        if pid == me:
            continue
        try:
            raw = (p / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        parts = [s.decode("utf-8", errors="replace") for s in raw.split(b"\x00") if s]
        if not parts:
            continue
        exe = Path(parts[0]).name.lower()
        if "python" in exe or any(a.endswith(".py") for a in parts[1:3]):
            found.append(parts)
    return found


def _process_references_dir(cmdlines: list[list[str]], run_dir: Path) -> bool:
    name = run_dir.name
    try:
        resolved = str(run_dir.resolve())
    except OSError:
        resolved = str(run_dir)
    suffix = f"/{name}"
    for argv in cmdlines:
        for i, arg in enumerate(argv):
            norm = arg.rstrip("/").replace("\\", "/")
            if not norm:
                continue
            if norm == resolved or norm.endswith((suffix, f"{suffix}.pt")):
                return True
            if norm == name and i > 0 and argv[i - 1] in ("--dir", "-d"):
                return True
    return False


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _extract_imitate(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    meta: dict[str, Any] = {}
    steps: list[dict] = []
    epochs: list[dict] = []
    for r in rows:
        ev = r.get("event")
        if ev == "meta":
            meta.update(r)
        elif ev == "step":
            steps.append({
                "step": int(r.get("step", 0)),
                "epoch": int(r.get("epoch", 1)),
                "loss": _opt_float(r.get("loss")),
                "moves_per_s": _opt_float(r.get("moves_per_s")),
            })
        elif ev == "epoch":
            epochs.append({
                "epoch": int(r.get("epoch", 0)),
                "judge_nll": _opt_float(r.get("judge_nll")),
                "same_move": _opt_float(r.get("same_move")),
                "same_kind": _opt_float(r.get("same_kind")),
                "play_cand_match": _opt_float(r.get("play_cand_match")),
                "discard_cand_match": _opt_float(r.get("discard_cand_match")),
                "seconds": _opt_float(r.get("seconds")),
            })
    last_s = steps[-1] if steps else {}
    last_e = epochs[-1] if epochs else {}
    total_steps = int(meta.get("total_steps") or last_s.get("total_steps") or 0)
    total_epochs = int(meta.get("total_epochs") or 0)
    cur_step = int(last_s.get("step") or 0)
    cur_epoch = int(last_s.get("epoch") or last_e.get("epoch") or 1)
    if last_e and last_e.get("epoch", 0) >= cur_epoch and total_epochs and last_e["epoch"] == total_epochs:
        cur_step = max(cur_step, total_steps)
    latest = {
        "step": cur_step,
        "total_steps": total_steps,
        "epoch": cur_epoch,
        "total_epochs": total_epochs,
        "loss": last_s.get("loss"),
        "moves_per_s": last_s.get("moves_per_s"),
        "judge_nll": last_e.get("judge_nll"),
        "same_move": last_e.get("same_move"),
        "same_kind": last_e.get("same_kind"),
        "weights": meta.get("weights"),
        "train_moves": meta.get("train_moves"),
        "judge_moves": meta.get("judge_moves"),
        "batch": meta.get("batch"),
        "micro": meta.get("micro"),
    }
    return {"latest": latest, "series": steps, "epochs": epochs}


class PolicyRuns:
    """Scans models/policy/*/{train_log.jsonl,evals.jsonl,*.pt} with lightweight mtime caching."""

    def __init__(self, models_dir: Path = DEFAULT_MODELS_DIR, refresh: float = 1.0) -> None:
        self.models_dir = Path(models_dir)
        self.refresh = max(0.0, float(refresh))
        self.lock = threading.Lock()
        self._file_cache: dict[Path, tuple[int, int, Any]] = {}
        self._proc_cache: tuple[float, list[list[str]]] = (0.0, [])

    def _read_cached_jsonl(self, path: Path, kind: str) -> tuple[float | None, Any]:
        try:
            st = path.stat()
        except OSError:
            self._file_cache.pop(path, None)
            return None, None
        sig = (st.st_mtime_ns, st.st_size)
        hit = self._file_cache.get(path)
        if hit is not None and hit[0] == sig[0] and hit[1] == sig[1]:
            return st.st_mtime, hit[2]
        rows = _read_jsonl(path)
        if kind == "train":
            parsed = (_extract_latest(rows), _extract_series(rows))
        elif kind == "imitate":
            parsed = _extract_imitate(rows)
        else:
            parsed = [_extract_eval(r) for r in rows]
        self._file_cache[path] = (sig[0], sig[1], parsed)
        return st.st_mtime, parsed

    def _cmdlines(self, now: float) -> list[list[str]]:
        if now - self._proc_cache[0] >= self.refresh:
            self._proc_cache = (now, _running_python_cmdlines())
        return self._proc_cache[1]

    def _read_cached_json(self, path: Path) -> dict | None:
        try:
            st = path.stat()
        except OSError:
            return None
        sig = (st.st_mtime_ns, st.st_size)
        hit = self._file_cache.get(path)
        if hit is not None and hit[0] == sig[0] and hit[1] == sig[1]:
            return hit[2]
        try:
            raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            return None
        parsed = _extract_eval(raw) if isinstance(raw, dict) else None
        if parsed is not None and isinstance(raw, dict) and raw.get("label"):
            parsed["label"] = str(raw["label"])
        self._file_cache[path] = (sig[0], sig[1], parsed)
        return parsed

    def _load_ladders(self) -> list[dict]:
        """Load saved Stake 1..8 ladder evaluations from results/policy/*-stakes-*.json and ladder-*-stake*.json."""
        if not DEFAULT_RESULTS_DIR.is_dir():
            return []
        ladders: list[tuple[float, dict]] = []
        try:
            files = sorted(DEFAULT_RESULTS_DIR.glob("*-stakes-*.json"))
        except OSError:
            files = []
        for p in files:
            try:
                st = p.stat()
            except OSError:
                continue
            sig = (st.st_mtime_ns, st.st_size)
            hit = self._file_cache.get(p)
            if hit is not None and hit[0] == sig[0] and hit[1] == sig[1]:
                parsed = hit[2]
            else:
                try:
                    raw = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                except (OSError, ValueError):
                    continue
                if not isinstance(raw, list) or not raw:
                    continue
                rows = []
                for item in raw:
                    if not isinstance(item, dict) or "stake" not in item or "win_rate" not in item:
                        continue
                    rows.append({
                        "stake": int(item["stake"]),
                        "name": str(item.get("name") or SHORT_STAKE_NAMES.get(int(item["stake"]), "")),
                        "win_rate": _opt_float(item.get("win_rate")),
                        "mean_ante": _opt_float(item.get("mean_ante")),
                        "runs": int(item.get("runs") or 0),
                    })
                runs_n = max((r["runs"] for r in rows), default=0)
                parsed = {"id": p.stem, "label": p.stem.replace("-stakes-", " u"), "runs": runs_n, "rows": rows}
                self._file_cache[p] = (sig[0], sig[1], parsed)
            ladders.append((st.st_mtime, parsed))

        # Also group per-stake ladder files: results/policy/ladder-<name>-stake<1..8>.json
        try:
            per_stake = sorted(DEFAULT_RESULTS_DIR.glob("ladder-*-stake[1-8].json"))
        except OSError:
            per_stake = []
        groups: dict[str, list[tuple[int, Path, float]]] = {}
        for p in per_stake:
            m = re.fullmatch(r"ladder-(.+)-stake([1-8])", p.stem)
            if not m:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            groups.setdefault(m.group(1), []).append((int(m.group(2)), p, st.st_mtime))
        for gid, items in groups.items():
            items.sort(key=lambda x: x[0])
            rows = []
            max_mtime = 0.0
            for stake_num, p, mtime in items:
                max_mtime = max(max_mtime, mtime)
                try:
                    st = p.stat()
                    sig = (st.st_mtime_ns, st.st_size)
                    hit = self._file_cache.get(p)
                    if hit is not None and hit[0] == sig[0] and hit[1] == sig[1]:
                        row = hit[2]
                    else:
                        raw = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                        if not isinstance(raw, dict) or "win_rate" not in raw:
                            continue
                        row = {
                            "stake": stake_num,
                            "name": SHORT_STAKE_NAMES.get(stake_num, ""),
                            "win_rate": _opt_float(raw.get("win_rate")),
                            "mean_ante": _opt_float(raw.get("mean_ante")),
                            "runs": int(raw.get("runs") or 0),
                        }
                        self._file_cache[p] = (sig[0], sig[1], row)
                    rows.append(row)
                except (OSError, ValueError):
                    continue
            if rows:
                runs_n = max((r["runs"] for r in rows), default=0)
                label = gid.replace("-", " ")
                ladders.append((max_mtime, {"id": f"ladder-{gid}", "label": label, "runs": runs_n, "rows": rows}))

        ladders.sort(key=lambda x: x[0])
        return [item for _, item in ladders]

    def summary(self) -> dict:
        with self.lock:
            now = time.time()
            if not self.models_dir.is_dir():
                return {"runs": [], "checkpoints": []}
            cmdlines = self._cmdlines(now)
            runs: list[dict] = []
            run_order: dict[str, tuple[int, float, str]] = {}
            eval_wins: dict[str, dict[int, float]] = {}

            try:
                subdirs = [p for p in self.models_dir.iterdir() if p.is_dir()]
            except OSError:
                subdirs = []

            for d in subdirs:
                tl = d / "train_log.jsonl"
                if not tl.exists():  # trainers that log beside their report (grpo_policy.py) are shown too
                    alt = DEFAULT_RESULTS_DIR / f"{d.name}-log.jsonl"
                    if alt.exists():
                        tl = alt
                ev = d / "evals.jsonl"
                im = d / "imitate_log.jsonl"
                tl_mtime, tl_parsed = self._read_cached_jsonl(tl, "train")
                ev_mtime, ev_parsed = self._read_cached_jsonl(ev, "eval")
                im_mtime, im_parsed = self._read_cached_jsonl(im, "imitate")
                evals = ev_parsed if isinstance(ev_parsed, list) else []
                win_map: dict[int, float] = {}
                for e in evals:
                    if e.get("updates") is not None and e.get("win_rate") is not None:
                        win_map[int(e["updates"])] = float(e["win_rate"])
                eval_wins[d.name] = win_map

                if tl_mtime is None and ev_mtime is None and im_mtime is not None and im_parsed is not None:
                    active = bool(
                        (now - im_mtime) <= ACTIVE_WINDOW_S
                        or _process_references_dir(cmdlines, d)
                    )
                    runs.append({
                        "name": d.name,
                        "kind": "imitate",
                        "active": active,
                        "updated": round(im_mtime, 3),
                        "latest": im_parsed["latest"],
                        "series": im_parsed["series"],
                        "epochs": im_parsed["epochs"],
                        "evals": [],
                        "log": _tail_log(d / "imitate.log", 8),
                    })
                    run_order[d.name] = (0 if active else 1, -im_mtime, d.name)
                    continue

                if tl_mtime is None and ev_mtime is None:
                    continue

                latest, series = tl_parsed if tl_parsed is not None else (None, [])
                updated = max(t for t in (tl_mtime, ev_mtime) if t is not None)
                active = bool(
                    (tl_mtime is not None and (now - tl_mtime) <= ACTIVE_WINDOW_S)
                    or _process_references_dir(cmdlines, d)
                )
                log_path = ROOT / ".sync" / "logs" / f"{d.name}.log"
                runs.append({
                    "name": d.name,
                    "kind": "ppo",
                    "active": active,
                    "updated": round(updated, 3),
                    "meta": _parse_run_meta(d.name, log_path, cmdlines),
                    "latest": latest,
                    "series": series,
                    "evals": evals,
                    "profile": self._read_cached_json(d / "profile.json"),
                    "log": _tail_log(log_path, 8),
                    "health": _run_health(log_path, active),
                })
                run_order[d.name] = (0 if active else 1, -updated, d.name)

            runs.sort(key=lambda r: (0 if r["active"] else 1, -(r["updated"] or 0.0), r["name"]))

            checkpoints: list[dict] = []
            for d in subdirs:
                try:
                    pts = [p for p in d.iterdir() if p.is_file() and CHECKPOINT_NAME_RE.fullmatch(p.name)]
                except OSError:
                    continue
                win_map = eval_wins.get(d.name, {})
                for p in pts:
                    m = EVAL_PT_RE.fullmatch(p.name)
                    upd = int(m.group(1)) if m else None
                    wr = win_map.get(upd) if upd is not None else None
                    if p.name == "best.pt":
                        label = f"{d.name} · best"
                        prio = (0, 0)
                    elif p.name == "latest.pt":
                        label = f"{d.name} · latest"
                        prio = (1, 0)
                    else:
                        pct = f" ({wr:.1%})" if wr is not None else ""
                        label = f"{d.name} · u{upd}{pct}"
                        prio = (2, -(upd or 0))
                    try:
                        mtime = p.stat().st_mtime
                    except OSError:
                        mtime = 0.0
                    ro = run_order.get(d.name, (2, -mtime, d.name))
                    checkpoints.append({
                        "_sort": (ro, prio, p.name),
                        "id": f"{d.name}/{p.name}",
                        "run": d.name,
                        "label": label,
                        "win_rate": wr,
                    })

            checkpoints.sort(key=lambda c: c["_sort"])
            for c in checkpoints:
                del c["_sort"]
            return {"runs": runs, "checkpoints": checkpoints, "ladders": self._load_ladders()}


# ---------------------------------------------------------------------- CPU-only policy cache
class BotCache:
    """Thread-safe LRU cache (max 2) for CPU-only policy checkpoints."""

    def __init__(self, max_size: int = 2) -> None:
        self.max_size = max(1, int(max_size))
        self.lock = threading.Lock()
        self._items: collections.OrderedDict[tuple[str, int, int], tuple[Any, Any, list[float]]] = (
            collections.OrderedDict()
        )

    def get(self, path: Path) -> tuple[Any, Any, list[float]]:
        """Load or return cached (model, parts, sigma) on CPU. Never touches CUDA."""
        import torch
        import train_policy as tp

        resolved = Path(path).resolve()
        try:
            st = resolved.stat()
        except OSError as exc:
            raise ValueError(f"checkpoint not found: {path.name}") from exc
        key = (str(resolved), st.st_mtime_ns, st.st_size)

        with self.lock:
            hit = self._items.get(key)
            if hit is not None:
                self._items.move_to_end(key)
                return hit

        device = torch.device("cpu")
        try:
            model, ck = tp.load_model(torch, resolved, device)
        except (SystemExit, ValueError, RuntimeError, OSError, KeyError) as exc:
            raise ValueError(f"cannot load checkpoint {path.name}: {exc}") from None
        model.eval()
        parts = tp.Parts(torch, model)
        ck_state = ck.get("state") if isinstance(ck.get("state"), dict) else {}
        sp = ck_state.get("spread") or ck.get("spread")
        sigma = tp.Spread(state=sp).sigma() if sp else [1.0, 1.0]
        entry = (model, parts, [float(s) for s in sigma])

        with self.lock:
            self._items[key] = entry
            self._items.move_to_end(key)
            while len(self._items) > self.max_size:
                self._items.popitem(last=False)
        return entry


# ---------------------------------------------------------------------- view & move helpers
def _summary(v: dict) -> dict:
    return {
        "state": v["state"], "ante": v["ante"], "round": v["round"], "money": v["money"],
        "chips": v["chips"], "target": v.get("blind_score"), "blind": v.get("blind_name"),
        "hands_left": v["hands_left"], "discards_left": v["discards_left"], "won": v["won"],
    }


def _details(v: dict) -> dict:
    keep = (
        "state", "ante", "round", "money", "chips", "blind_score", "blind_name", "blind_reward",
        "blind_disabled", "hands_left", "discards_left", "hand_size", "joker_slots", "consumable_slots",
        "hand", "jokers", "consumables", "vouchers", "tags", "hand_levels", "last_hand", "deck_left",
        "deck_total", "reroll_cost", "won", "hands_played_run", "blinds", "cash_out", "pack_key",
        "pack_choices_left", "shop", "shop_vouchers", "pack", "deck_cards", "voucher_keys",
    )
    out = {k: v.get(k) for k in keep}
    out["shop_packs"] = [p for p in (v.get("shop_packs") or []) if p]
    return out


def _outcome(kind: int, before: dict, after: dict) -> str:
    dm = after["money"] - before["money"]
    money = f"+${dm}" if dm > 0 else (f"-${-dm}" if dm < 0 else "")
    if kind == 6:
        score = after["chips"] - before["chips"]
        text = f"{after.get('last_hand') or 'hand'} for {score:,.0f}"
        if after["state"] == "ROUND_EVAL":
            text += ", blind beaten"
        elif after["state"] == "GAME_OVER":
            text += ", run lost"
        return text
    if kind == 0:
        target = after.get("blind_score")
        return f"{after.get('blind_name') or 'blind'}" + (f", needs {target:,.0f}" if target else "")
    if kind == 20:
        old = ((before.get("blinds") or {}).get("boss") or {}).get("name") or "the boss"
        new = ((after.get("blinds") or {}).get("boss") or {}).get("name") or "a new boss"
        return f"{old} → {new}" + (f", {money}" if money else "")
    if kind == 1:
        gained = list(after.get("tags") or [])
        for t in before.get("tags") or []:
            if t in gained:
                gained.remove(t)
        return ", ".join(gained) if gained else "skipped"
    return money


def _chosen_cards(hand: list[dict], mask: int) -> list[dict]:
    return [c for i, c in enumerate(hand) if mask >> i & 1]


def _arg_cards(kind: int, arg: int) -> list[int]:
    if kind in (6, 7):
        bits = int(arg)
    elif kind in (17, 18):
        bits = int(arg) >> 8
    else:
        return []
    return [i for i in range(24) if (bits >> i) & 1]


def _arg_slot(kind: int, arg: int) -> int | None:
    if kind in (8, 9, 10, 12, 13, 14, 15, 16, 17, 18):
        return int(arg) & 0xFF
    return None


def _describe_move(kind: int, arg: int, game) -> str:
    if kind == 10:
        jokers = game.view().get("jokers") or []
        i = int(arg) & 0xFF
        if i < len(jokers) and jokers[i]:
            return f"sell a joker: {card_name(jokers[i])}"
    return describe(kind, arg, game)


_CONS_LIMITS_CACHE: dict[str, tuple[int, int]] | None = None


def _consumable_sel_limits() -> dict[str, tuple[int, int]]:
    global _CONS_LIMITS_CACHE
    if _CONS_LIMITS_CACHE is None:
        from balatro_meta import _engine
        keys = getattr(_engine, "CONSUMABLE_KEYS", ())
        limits = getattr(_engine, "CONSUMABLE_SEL_LIMITS", ())
        _CONS_LIMITS_CACHE = {k: (int(lo), int(hi)) for k, (lo, hi) in zip(keys, limits, strict=False)}
    return _CONS_LIMITS_CACHE


# ---------------------------------------------------------------------- interactive play session
class PlaySession:
    """Thread-safe interactive and live-bot Balatro session backed by balatro_meta._engine.Game."""

    def __init__(self, models_dir: Path = DEFAULT_MODELS_DIR, bot_cache: BotCache | None = None) -> None:
        self.models_dir = Path(models_dir)
        self.bot_cache = bot_cache or BotCache(max_size=2)
        self.lock = threading.RLock()
        self.active = False
        self.mode = "human"
        self.bot: str | None = None
        self.seed = ""
        self.stake = 1
        self.game = None
        self.moves: list[dict] = []
        self.move_list: list[tuple[int, int]] = []
        self.last_advice: dict | None = None

    def _apply_one(self, game, moves: list[dict], move_list: list[tuple[int, int]], kind: int, arg: int) -> tuple[bool, str | None]:
        before = game.view()
        what = describe(kind, arg, game)
        if not game.step(kind, arg):
            return False, f"illegal move: {what}"
        after = game.view()
        move: dict[str, Any] = {
            "n": len(moves) + 1,
            "kind": kind,
            "what": what,
            "detail": _outcome(kind, before, after),
            "t": time.time(),
            **_summary(after),
        }
        if kind in (6, 7):
            move["cards"] = _chosen_cards(before["hand"], arg)
        if kind == 6:
            move["hand"] = after.get("last_hand")
            move["score"] = after["chips"] - before["chips"]
        if after["state"] == "SHOP" and before["state"] != "SHOP":
            move["shows"] = [card_name(i) for i in after.get("shop") or []]
        elif after["state"] == "SMODS_BOOSTER_OPENED":
            move["shows"] = [card_name(i) for i in after.get("pack") or []]
        moves.append(move)
        move_list.append((kind, arg))
        return True, None

    def start(self, seed: str | None = None, stake: int = 1, mode: str = "human", bot: str | None = None,
              initial_moves: list[tuple[int, int]] | None = None) -> dict:
        from balatro_meta._engine import Game

        with self.lock:
            st = int(stake)
            if not 1 <= st <= 8:
                raise ValueError(f"invalid stake {st}: must be 1..8")
            seed_str = str(seed).strip() if seed else fresh_seed()
            game = Game(seed_str, st)
            moves: list[dict] = []
            move_list: list[tuple[int, int]] = []
            if initial_moves:
                for k, a in initial_moves:
                    ok, err = self._apply_one(game, moves, move_list, int(k), int(a))
                    if not ok:
                        raise ValueError(f"replay failed at move {len(moves) + 1}: {err}")
            self.active = True
            self.mode = str(mode or "human")
            self.bot = str(bot) if bot else None
            self.seed = game.seed
            self.stake = int(game.stake)
            self.game = game
            self.moves = moves
            self.move_list = move_list
            self.last_advice = None
            return self.public_state()

    def stop(self) -> dict:
        with self.lock:
            self.active = False
            self.game = None
            self.moves = []
            self.move_list = []
            self.last_advice = None
            return self.public_state()

    def legal_payload(self, raw_view: dict | None = None) -> dict:
        with self.lock:
            if self.game is None:
                return {"legal_kinds": [False] * len(MOVE_NAMES), "sel_limits": {"consumables": [], "pack": []}}
            v = raw_view if raw_view is not None else self.game.view()
            limits = _consumable_sel_limits()
            cons_limits = [limits.get((c or {}).get("key", ""), (0, 0)) for c in (v.get("consumables") or [])]
            pack_limits = [limits.get((c or {}).get("key", ""), (0, 0)) for c in (v.get("pack") or [])]
            return {
                "legal_kinds": [bool(x) for x in self.game.legal_kinds()],
                "sel_limits": {"consumables": cons_limits, "pack": pack_limits},
            }

    def step(self, kind: int, arg: int) -> tuple[bool, str | None, dict]:
        with self.lock:
            if not self.active or self.game is None:
                return False, "no active run", self.public_state()
            if self.game.over:
                return False, "run is over", self.public_state()
            try:
                k, a = int(kind), int(arg)
            except (TypeError, ValueError):
                return False, "invalid move arguments", self.public_state()
            if not 0 <= k < len(MOVE_NAMES) or a < 0:
                return False, "move out of range", self.public_state()
            ok, err = self._apply_one(self.game, self.moves, self.move_list, k, a)
            if ok:
                self.last_advice = None
            return ok, err, self.public_state()

    def undo(self) -> tuple[bool, dict]:
        from balatro_meta._engine import Game

        with self.lock:
            if not self.active or self.game is None or not self.move_list:
                return False, self.public_state()
            target_moves = self.move_list[:-1]
            game = Game(self.seed, self.stake)
            moves: list[dict] = []
            move_list: list[tuple[int, int]] = []
            for k, a in target_moves:
                ok, err = self._apply_one(game, moves, move_list, k, a)
                if not ok:
                    raise RuntimeError(f"undo replay failed: {err}")
            self.game = game
            self.moves = moves
            self.move_list = move_list
            self.last_advice = None
            return True, self.public_state()

    def _resolve_checkpoint(self, bot_spec: str) -> Path:
        if not bot_spec or "\\" in bot_spec or ".." in bot_spec or bot_spec.startswith("/"):
            raise ValueError(f"invalid checkpoint id: {bot_spec!r}")
        if not bot_spec.endswith(".pt"):
            raise ValueError(f"invalid checkpoint id: {bot_spec!r}")
        base = self.models_dir.resolve()
        candidate = (base / bot_spec).resolve()
        if not candidate.is_relative_to(base) or not candidate.is_file():
            raise ValueError(f"checkpoint not found: {bot_spec}")
        return candidate

    def _policy_advice(self, bot_spec: str) -> dict:
        import torch
        import train_policy as tp
        from balatro_meta.env import VecEnv

        ckpt_path = self._resolve_checkpoint(bot_spec)
        model, parts, sigma = self.bot_cache.get(ckpt_path)

        env = VecEnv(1, seed=0, stake=self.stake, threads=1, auto=False, skips=True)
        env.discard_candidates(bool(getattr(model, "discards", True)))
        env.set_seed(0, self.seed)
        k_arr = np.zeros(1, dtype=np.int64)
        a_arr = np.zeros(1, dtype=np.uint64)
        for k, a in self.move_list:
            k_arr[0] = k
            a_arr[0] = a
            _, done, _, refused, _ = env.step(k_arr, a_arr)
            if refused[0]:
                raise ValueError(f"replay desync at move ({k}, {a})")
            if done[0]:
                raise ValueError("replay ended before current position")

        obs_np = env.observe().copy()
        legal_np = env.legal_kinds()
        x = torch.from_numpy(obs_np)
        legal = torch.from_numpy(legal_np)

        try:
            with torch.no_grad():
                h, present, cls = model.encode(x)
                kl = model.kind_logits(cls, legal)
                k_probs = torch.softmax(kl[0], dim=-1)

                # Greedy move (identical to train_policy.Parts.act(greedy=True)).
                kind_t = kl.argmax(1)
                sl, sok = model.slot_logits(h, present, cls, kind_t)
                has_slot = torch.isin(kind_t, torch.tensor(list(tp.SLOT_GROUP))) & sok.any(1)
                st = torch.where(has_slot, sl.argmax(1), torch.zeros_like(kind_t))
                slot_t = torch.zeros_like(kind_t)
                for k_id, g_name in tp.SLOT_GROUP.items():
                    slot_t = torch.where(kind_t == k_id, st - model.spans[g_name][0], slot_t)
                slot_t = torch.where(has_slot, slot_t, torch.full_like(slot_t, -1))
                slot_tok = parts.slot_token(kind_t, slot_t)
                tl, tok = model.to_logits(h, present, cls, kind_t, slot_tok)
                has_to = torch.isin(kind_t, torch.tensor(tp.HAS_TO)) & tok.any(1)
                tt = tl.argmax(1)
                to_t = torch.zeros_like(kind_t)
                for k_id in tp.HAS_TO:
                    to_t = torch.where(kind_t == k_id, tt - model.spans[tp.SLOT_GROUP[k_id]][0], to_t)
                to_t = torch.where(has_to, to_t, torch.full_like(to_t, -1))
                lo, hi = parts.lo_hi(kind_t, x, slot_t)
                cand = parts.is_candidate(kind_t, slot_t) & has_slot
                has_cards = (hi > 0) & ~cand
                cl, here = model.card_logits(h, present, cls, kind_t, slot_tok, parts.forced(x) & has_cards[:, None])
                has_cards = has_cards & here.any(1)
                cards_t = tp.sample_cards(torch, cl, here, lo, hi, greedy=True) & has_cards[:, None]
                cards_t = torch.where(cand[:, None], parts.candidate_cards(x, kind_t, slot_t), cards_t)

                kind_i = int(kind_t[0])
                slot_i = int(slot_t[0])
                to_i = int(to_t[0])
                cards_np = cards_t.numpy()
                arg_i = int(tp.to_moves(np.array([kind_i]), np.array([slot_i]), np.array([to_i]), cards_np)[0])
                val = model.value(cls)[0].numpy()

                # Top-5 legal (kind, slot) options with probabilities.
                ok_kinds = legal[0] & model.allowed
                if not ok_kinds.any():
                    ok_kinds = legal[0]
                merged: dict[tuple[int, int], dict[str, Any]] = {}

                def record_option(k_opt: int, a_opt: int, s_opt: int | None, prob: float) -> None:
                    probe = self.game.copy()
                    if not probe.step(k_opt, a_opt):
                        return
                    key = (k_opt, a_opt)
                    if key in merged:
                        merged[key]["prob"] += prob
                        return
                    merged[key] = {
                        "kind": k_opt,
                        "arg": a_opt,
                        "slot": s_opt,
                        "cards": _arg_cards(k_opt, a_opt),
                        "what": _describe_move(k_opt, a_opt, self.game),
                        "prob": prob,
                    }

                for k_opt in range(tp.N_KINDS):
                    if not bool(ok_kinds[k_opt]):
                        continue
                    pk = float(k_probs[k_opt])
                    k_one = torch.tensor([k_opt], dtype=torch.long)
                    if k_opt in tp.SLOT_GROUP:
                        sl_k, sok_k = model.slot_logits(h, present, cls, k_one)
                        if bool(sok_k[0].any()):
                            s_probs = torch.softmax(sl_k[0], dim=-1)
                            span_a, span_b = model.spans[tp.SLOT_GROUP[k_opt]]
                            for tok_idx in range(span_a, span_b):
                                if not bool(sok_k[0, tok_idx]):
                                    continue
                                s_opt = tok_idx - span_a
                                p_opt = pk * float(s_probs[tok_idx])
                                s_one = torch.tensor([s_opt], dtype=torch.long)
                                st_one = torch.tensor([tok_idx], dtype=torch.long)
                                to_opt = -1
                                if k_opt in tp.HAS_TO:
                                    tl_k, tok_k = model.to_logits(h, present, cls, k_one, st_one)
                                    if not bool(tok_k[0].any()):
                                        continue
                                    to_opt = int(tl_k.argmax(1)[0]) - span_a
                                lo_k, hi_k = parts.lo_hi(k_one, x, s_one)
                                is_cand_k = bool(parts.is_candidate(k_one, s_one)[0])
                                if is_cand_k:
                                    c_opt = parts.candidate_cards(x, k_one, s_one).numpy()
                                elif int(hi_k[0]) > 0:
                                    cl_k, here_k = model.card_logits(h, present, cls, k_one, st_one, parts.forced(x))
                                    if bool(here_k.any()):
                                        c_opt = tp.sample_cards(torch, cl_k, here_k, lo_k, hi_k, greedy=True).numpy()
                                    else:
                                        c_opt = np.zeros((1, tp.MAX_HAND), dtype=bool)
                                else:
                                    c_opt = np.zeros((1, tp.MAX_HAND), dtype=bool)
                                a_opt = int(tp.to_moves(np.array([k_opt]), np.array([s_opt]),
                                                        np.array([to_opt]), c_opt)[0])
                                record_option(k_opt, a_opt, s_opt, p_opt)
                            continue
                    # Kind with no slot (or hidden discard candidates).
                    if k_opt in (tp.PLAY, tp.DISCARD):
                        lo_k, hi_k = parts.lo_hi(k_one, x, torch.tensor([-1]))
                        cl_k, here_k = model.card_logits(
                            h, present, cls, k_one, torch.tensor([0]), parts.forced(x)
                        )
                        c_opt = (
                            tp.sample_cards(torch, cl_k, here_k, lo_k, hi_k, greedy=True).numpy()
                            if bool(here_k.any())
                            else np.zeros((1, tp.MAX_HAND), dtype=bool)
                        )
                        a_opt = int(tp.to_moves(np.array([k_opt]), np.array([-1]), np.array([-1]), c_opt)[0])
                    else:
                        a_opt = 0
                    record_option(k_opt, a_opt, None, pk)

                top_moves = sorted(merged.values(), key=lambda o: -o["prob"])[:5]
                for opt in top_moves:
                    opt["prob"] = round(float(opt["prob"]), 4)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"policy inference failed for {bot_spec}: {exc}") from None

        v_win = float(val[0] * sigma[0])
        v_depth = float(val[1] * sigma[1])
        return {
            "bot": bot_spec,
            "kind": kind_i,
            "arg": arg_i,
            "what": _describe_move(kind_i, arg_i, self.game),
            "cards": _arg_cards(kind_i, arg_i),
            "slot": None if slot_i < 0 else slot_i,
            "v_win": round(v_win, 4) if math.isfinite(v_win) else None,
            "v_depth": round(v_depth, 4) if math.isfinite(v_depth) else None,
            "top_moves": top_moves,
        }

    def advice(self, bot_spec: str | None = None) -> dict | None:
        with self.lock:
            if not self.active or self.game is None:
                raise ValueError("no active run")
            if self.game.over:
                self.last_advice = None
                return None
            spec = str(bot_spec or self.bot or "teacher")
            if spec == "teacher":
                kind, arg = self.game.teacher_move()
                vv = self.game.value_view(len(self.move_list)) if hasattr(self.game, "value_view") else None
                what = _describe_move(kind, arg, self.game)
                slot = _arg_slot(kind, arg)
                cards = _arg_cards(kind, arg)
                teacher_info = None
                if vv:
                    teacher_info = {
                        "chances": [[round(t), round(c, 3)] for t, c in vv["chances"]],
                        "main": vv["main"],
                        "total": round(vv["total"]),
                        "value": round(float(vv.get("value", 0.0)), 3),
                        "plan": list(vv.get("plan", [])),
                    }
                adv = {
                    "bot": "teacher",
                    "kind": int(kind),
                    "arg": int(arg),
                    "what": what,
                    "cards": cards,
                    "slot": slot,
                    "v_win": None,
                    "v_depth": None,
                    "top_moves": [{"kind": int(kind), "arg": int(arg), "slot": slot,
                                   "cards": cards, "what": what, "prob": 1.0}],
                    "teacher": teacher_info,
                }
            elif spec == "greedy":
                kind, arg = self.game.greedy_move()
                what = _describe_move(kind, arg, self.game)
                slot = _arg_slot(kind, arg)
                cards = _arg_cards(kind, arg)
                adv = {
                    "bot": "greedy",
                    "kind": int(kind),
                    "arg": int(arg),
                    "what": what,
                    "cards": cards,
                    "slot": slot,
                    "v_win": None,
                    "v_depth": None,
                    "top_moves": [{"kind": int(kind), "arg": int(arg), "slot": slot,
                                   "cards": cards, "what": what, "prob": 1.0}],
                }
            else:
                adv = self._policy_advice(spec)
            self.last_advice = adv
            return adv

    def bot_step(self, bot_spec: str | None = None) -> tuple[bool, str | None, dict]:
        with self.lock:
            if not self.active or self.game is None:
                return False, "no active run", self.public_state()
            if self.game.over:
                return False, "run is over", self.public_state()
            adv = self.advice(bot_spec)
            if adv is None:
                return False, "run is over", self.public_state()
            ok, err = self._apply_one(self.game, self.moves, self.move_list, int(adv["kind"]), int(adv["arg"]))
            if not ok:
                gk, ga = self.game.greedy_move()
                g_what = _describe_move(gk, ga, self.game)
                ok, err = self._apply_one(self.game, self.moves, self.move_list, int(gk), int(ga))
                adv = {**adv, "fallback": True, "applied_kind": int(gk), "applied_arg": int(ga),
                       "applied_what": g_what}
            self.last_advice = adv
            return ok, err, self.public_state()

    def public_state(self) -> dict:
        with self.lock:
            raw = self.game.view() if self.game is not None else None
            legal = self.legal_payload(raw)
            stake_name = STAKE_NAMES[self.stake - 1] if 1 <= self.stake <= len(STAKE_NAMES) else "White Stake"
            return {
                "active": self.active,
                "mode": self.mode,
                "bot": self.bot,
                "seed": self.seed,
                "stake": self.stake,
                "stake_name": stake_name,
                "over": bool(self.game.over) if self.game is not None else False,
                "won": bool(raw["won"]) if raw is not None else False,
                "n_moves": len(self.moves),
                "moves": list(self.moves),
                "view": _details(raw) if raw is not None else None,
                "legal_kinds": legal["legal_kinds"],
                "sel_limits": legal["sel_limits"],
                "advice": self.last_advice,
            }
