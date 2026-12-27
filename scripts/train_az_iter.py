#!/usr/bin/env python3
"""AlphaZero Iteration-1 Joint Policy + Value Transformer Trainer.

Trains a larger `PolicyV2` (`w384 L8`, ~12M params) or `PolicyV1` Transformer directly on
full-game search+`rsolve` trajectory shards written by `scripts/az_search.py --record-dir`:
  - Policy loss: exact multi-head NLL (`Parts.evaluate`) over BOTH `rsolve` round moves
    (mapped onto play/discard candidate slots via `match_candidate_slots`) AND 2-ply
    `MC Critic` macro moves, with outcome weighting (`--win-weight`) and phase balancing
    (`--macro-weight`).
  - Value + Stage loss: exact Monte Carlo `(won, ending_stage)` supervision so the trained
    checkpoint also provides a calibrated value/stage head compatible with `az_search.py`.
  - Streams shards from disk with BF16 autocast (< 5 GB VRAM on RTX 4070 Ti) and runs fast
    zero-search greedy evaluation on `EXAM_BASE (5003)` after each epoch.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))

import az_search as az  # noqa: E402
import train_policy as tp  # noqa: E402


def _load_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as d:
        return {k: d[k] for k in ("obs", "legal", "kind", "arg", "ante", "is_round", "won", "stage")}


def _filter_and_decode(sh: dict[str, np.ndarray], wins_only: bool = False) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    kind = sh["kind"].astype(np.int64)
    keep = (~np.isin(kind, tp.NEVER)) & (kind != tp.CASH_OUT)
    if wins_only:
        keep &= sh["won"].astype(np.int64) > 0
    out = {k: v[keep] for k, v in sh.items()}
    parts = tp.to_parts(out["kind"].astype(np.int64), out["arg"].astype(np.uint64))
    return out, parts


def train_az_iteration(
    torch,
    data_dir: Path,
    out_dir: Path,
    device,
    arch: str = "v2",
    width: int = 384,
    layers: int = 8,
    heads: int = 8,
    ff: int = 1024,
    init_path: str = "",
    epochs: int = 4,
    batch: int = 1024,
    micro: int = 256,
    lr: float = 3e-4,
    wd: float = 1e-2,
    win_weight: float = 1.5,
    macro_weight: float = 1.5,
    late_weight: float = 1.25,
    val_coef: float = 0.25,
    wins_only: bool = False,
    kl_coef: float = 0.0,
    val_shards: int = 1,
    eval_runs: int = 500,
    eval_base: int = tp.EXAM_BASE,
    threads: int = 12,
    seed: int = 42,
) -> dict:
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(data_dir.expanduser().glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.npz found in {data_dir}")
    n_val = min(max(1, val_shards), max(1, len(shards) - 1)) if len(shards) > 1 else 0
    tr_shards = shards[:-n_val] if n_val > 0 else shards
    va_shards = shards[-n_val:] if n_val > 0 else shards[:1]

    ref_pp = None
    if init_path:
        model, _ = tp.load_model(torch, Path(init_path), device)
        if kl_coef > 0.0:
            ref_m, _ = tp.load_model(torch, Path(init_path), device)
            ref_m.eval()
            for p_r in ref_m.parameters():
                p_r.requires_grad_(False)
            ref_pp = tp.Parts(torch, ref_m)
    else:
        model = tp.build_model(
            torch,
            d=width,
            layers=layers,
            heads=heads,
            ff=ff,
            discards=True,
            effects=True,
            full_actions=True,
            no_move_card=True,
            stage_head=True,
            arch=arch,
        ).to(device)
    pp = tp.Parts(torch, model)
    n_params = sum(p.numel() for p in model.parameters())
    cfg = getattr(model, "cfg", {})
    print(
        f"AZ Iter Trainer: arch={getattr(model, 'arch', 'v1')} d={cfg.get('d', width)} L={cfg.get('layers', layers)} "
        f"H={cfg.get('heads', heads)} ff={cfg.get('ff', ff)} "
        f"({n_params:,} params) | shards={len(tr_shards)} train, {len(va_shards)} val | "
        f"batch={batch} micro={micro} lr={lr:.1e} win_w={win_weight} macro_w={macro_weight}",
        flush=True,
    )

    # Estimate total optimizer steps across training shards
    total_tr_rows = 0
    for sp in tr_shards:
        with np.load(sp) as d:
            if wins_only:
                total_tr_rows += int((d["won"] > 0).sum())
            else:
                total_tr_rows += int(d["kind"].shape[0])
    steps_per_ep = max(1, math.ceil(total_tr_rows / batch))
    total_steps = max(1, epochs * steps_per_ep)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=total_steps, pct_start=0.05, div_factor=10.0, final_div_factor=50.0
    )
    use_bf16 = getattr(device, "type", str(device)) == "cuda"

    def _eval_val() -> dict:
        model.eval()
        nll_all = nll_mac = nll_rnd = 0.0
        acc_all = acc_mac = acc_rnd = 0.0
        n_all = n_mac = n_rnd = 0
        st_ce_sum = 0.0
        with torch.no_grad():
            for sp in va_shards:
                sh, parts = _filter_and_decode(_load_shard(sp))
                n = len(sh["kind"])
                for s in range(0, n, micro):
                    e = min(s + micro, n)
                    x = torch.from_numpy(sh["obs"][s:e].astype(np.float32)).to(device, non_blocking=True)
                    leg = torch.from_numpy(sh["legal"][s:e].astype(bool)).to(device, non_blocking=True)
                    ki = torch.from_numpy(parts["kind"][s:e]).to(device, non_blocking=True)
                    si = torch.from_numpy(parts["slot"][s:e]).to(device, non_blocking=True)
                    ti = torch.from_numpy(parts["to"][s:e]).to(device, non_blocking=True)
                    ci = torch.from_numpy(parts["cards"][s:e]).to(device, non_blocking=True)
                    si_m = tp.match_candidate_slots(torch, model, x, ki, si, ci)
                    yst = torch.from_numpy(sh["stage"][s:e].astype(np.int64)).to(device, non_blocking=True)
                    ir = torch.from_numpy(sh["is_round"][s:e].astype(bool)).to(device, non_blocking=True)

                    with torch.amp.autocast("cuda" if use_bf16 else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
                        lp, _, _ = pp.evaluate(x, leg, ki, si_m, ti, ci)
                        if getattr(model, "has_stage_head", False):
                            st_ce = F.cross_entropy(model.stage_logits(pp.last_cls).float(), yst, reduction="sum")
                        else:
                            st_ce = torch.zeros((), device=device)
                        gk, gs_p, gt, gc, _, _ = pp.act(x, leg, greedy=True, skip_value=True)

                    same = (gk == ki) & (gs_p == si_m) & (gt == ti) & (gc == ci).all(1)
                    lp_f = lp.float()
                    valid_pi = lp_f > -50.0
                    neg_lp = torch.where(valid_pi, -lp_f, torch.zeros_like(lp_f))
                    m_mac = (~ir) & valid_pi
                    m_rnd = ir & valid_pi
                    n_all += int(valid_pi.sum().item())
                    nll_all += float(neg_lp.sum().item())
                    acc_all += float((same & valid_pi).sum().item())
                    st_ce_sum += float(st_ce.item())
                    if m_mac.any():
                        n_mac += int(m_mac.sum().item())
                        nll_mac += float(neg_lp[m_mac].sum().item())
                        acc_mac += float(same[m_mac].sum().item())
                    if m_rnd.any():
                        n_rnd += int(m_rnd.sum().item())
                        nll_rnd += float(neg_lp[m_rnd].sum().item())
                        acc_rnd += float(same[m_rnd].sum().item())
        model.train()
        return {
            "n": n_all,
            "nll": nll_all / max(1, n_all),
            "acc": acc_all / max(1, n_all),
            "nll_macro": nll_mac / max(1, n_mac),
            "acc_macro": acc_mac / max(1, n_mac),
            "nll_round": nll_rnd / max(1, n_rnd),
            "acc_round": acc_rnd / max(1, n_rnd),
            "stage_ce": st_ce_sum / max(1, n_all),
        }

    eval_seeds = tp.eval_seeds(tp.engine(), eval_base, eval_runs) if eval_runs > 0 else []
    history: list[dict] = []
    best_metric = -1e9
    step_count = 0

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        order = list(tr_shards)
        np.random.shuffle(order)
        tr_pi_sum = tr_v_sum = 0.0
        tr_n = 0

        for sp in order:
            sh, parts = _filter_and_decode(_load_shard(sp), wins_only=wins_only)
            n = len(sh["kind"])
            if n == 0:
                continue
            perm = np.random.permutation(n)

            for s in range(0, n, batch):
                b_idx = perm[s : s + batch]
                bn = len(b_idx)
                opt.zero_grad(set_to_none=True)

                for c in range(0, bn, micro):
                    idx = b_idx[c : c + micro]
                    w_scale = len(idx) / float(bn)
                    x = torch.from_numpy(sh["obs"][idx].astype(np.float32)).to(device, non_blocking=True)
                    leg = torch.from_numpy(sh["legal"][idx].astype(bool)).to(device, non_blocking=True)
                    ki = torch.from_numpy(parts["kind"][idx]).to(device, non_blocking=True)
                    si = torch.from_numpy(parts["slot"][idx]).to(device, non_blocking=True)
                    ti = torch.from_numpy(parts["to"][idx]).to(device, non_blocking=True)
                    ci = torch.from_numpy(parts["cards"][idx]).to(device, non_blocking=True)
                    si_m = tp.match_candidate_slots(torch, model, x, ki, si, ci)

                    yw = torch.from_numpy(sh["won"][idx].astype(np.float32)).to(device, non_blocking=True)
                    yst = torch.from_numpy(sh["stage"][idx].astype(np.int64)).to(device, non_blocking=True)
                    ir = torch.from_numpy(sh["is_round"][idx].astype(bool)).to(device, non_blocking=True)
                    an = torch.from_numpy(sh["ante"][idx].astype(np.int64)).to(device, non_blocking=True)

                    sw = torch.ones_like(yw)
                    if win_weight != 1.0:
                        sw = torch.where(yw > 0.5, sw * win_weight, sw)
                    if macro_weight != 1.0:
                        sw = torch.where(~ir, sw * macro_weight, sw)
                    if late_weight != 1.0:
                        sw = torch.where(an >= 5, sw * late_weight, sw)
                    sw = sw / sw.mean().clamp(min=1e-6)

                    with torch.amp.autocast("cuda" if use_bf16 else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
                        lp, _, v_pred = pp.evaluate(x, leg, ki, si_m, ti, ci)
                        lp_f = lp.float()
                        valid_pi = lp_f > -50.0
                        w_eff = torch.where(valid_pi, sw, torch.zeros_like(sw))
                        pi_loss = -(w_eff * torch.where(valid_pi, lp_f, torch.zeros_like(lp_f))).sum() / w_eff.sum().clamp(min=1e-6)
                        if ref_pp is not None and kl_coef > 0.0:
                            with torch.no_grad():
                                lp_ref, _, _ = ref_pp.evaluate(x, leg, ki, si_m, ti, ci)
                            lp_ref_f = lp_ref.float()
                            v_both = valid_pi & (lp_ref_f > -50.0)
                            kl_pen = torch.where(v_both, (lp_f - lp_ref_f).pow(2), torch.zeros_like(lp_f)).sum() / v_both.float().sum().clamp(min=1.0)
                            pi_loss = pi_loss + kl_coef * kl_pen
                        if val_coef > 0.0 and getattr(model, "has_stage_head", False):
                            st_loss = F.cross_entropy(model.stage_logits(pp.last_cls).float(), yst)
                            v_win = v_pred[:, 0].float() if v_pred.dim() == 2 else v_pred.float()
                            v_dep = v_pred[:, 1].float() if v_pred.dim() == 2 else (yst.float() / 24.0)
                            v_loss = st_loss + 2.0 * F.mse_loss(v_win, yw) + 0.5 * F.mse_loss(v_dep, yst.float() / 24.0)
                            loss = (pi_loss + val_coef * v_loss) * w_scale
                        else:
                            v_loss = torch.zeros((), device=device)
                            loss = pi_loss * w_scale

                    loss.backward()
                    tr_pi_sum += float(pi_loss.item()) * len(idx)
                    tr_v_sum += float(v_loss.item()) * len(idx)
                    tr_n += len(idx)

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step_count < total_steps:
                    sched.step()
                step_count += 1
            del sh, parts

        val_m = _eval_val()
        rec: dict = {
            "epoch": ep,
            "seconds": round(time.time() - t_ep, 1),
            "train_pi": tr_pi_sum / max(1, tr_n),
            "train_v": tr_v_sum / max(1, tr_n),
            "val": val_m,
        }
        msg = (
            f"Epoch {ep}/{epochs} ({rec['seconds']:.1f}s) | "
            f"tr_pi={rec['train_pi']:.4f} tr_v={rec['train_v']:.4f} | "
            f"val_nll={val_m['nll']:.4f} acc={100*val_m['acc']:.1f}% "
            f"(macro={100*val_m['acc_macro']:.1f}%, round={100*val_m['acc_round']:.1f}%) "
            f"stCE={val_m['stage_ce']:.3f}"
        )

        metric = -val_m["nll"]
        if eval_runs > 0:
            model.eval()
            ev = az.run_greedy_baseline(torch, pp, eval_seeds, stake=8, threads=threads, device=device)
            rec["greedy_eval"] = {k: v for k, v in ev.items() if k not in ("won", "ante")}
            metric = float(ev["win_rate"]) + 1e-4 * float(ev["mean_ante"])
            msg += f" | GREEDY({eval_runs}): {ev['wins']}/{ev['n']} = {100*ev['win_rate']:.2f}% (ante={ev['mean_ante']:.2f})"
            model.train()

        print(msg, flush=True)
        history.append(rec)

        ep_path = out_dir / f"epoch-{ep:02d}.pt"
        ex = {"state": {"spread": {"ms": [1.0, 1.0], "batches": 1000}}}
        tp.save(torch, ep_path, model, extra=ex)
        if metric > best_metric:
            best_metric = metric
            tp.save(torch, out_dir / "best.pt", model, extra=ex)
            print(f"  -> Saved new best checkpoint to {out_dir / 'best.pt'}", flush=True)

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"out_dir": str(out_dir), "history": history, "best_metric": best_metric}


def main() -> None:
    p = argparse.ArgumentParser(description="AlphaZero Iteration-1 Joint Policy + Value Transformer Trainer")
    p.add_argument("--data-dir", required=True, help="Directory of shard_*.npz written by az_search.py --record-dir")
    p.add_argument("--out-dir", required=True, help="Output directory for checkpoints & history")
    p.add_argument("--init", default="", help="Optional parent checkpoint to fine-tune")
    p.add_argument("--arch", default="v2", choices=("v1", "v2"))
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ff", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--micro", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--win-weight", type=float, default=1.5)
    p.add_argument("--macro-weight", type=float, default=1.5)
    p.add_argument("--late-weight", type=float, default=1.25)
    p.add_argument("--val-coef", type=float, default=0.25)
    p.add_argument("--wins-only", action="store_true", help="Search-guided RFT: train only on winning trajectories (won == 1)")
    p.add_argument("--kl-coef", type=float, default=0.0, help="Quadratic log-prob KL anchor to frozen --init parent")
    p.add_argument("--val-shards", type=int, default=1)
    p.add_argument("--eval-runs", type=int, default=500, help="Zero-search greedy eval runs per epoch on EXAM_BASE (0=off)")
    p.add_argument("--eval-base", type=int, default=tp.EXAM_BASE)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    torch = tp.need_torch()
    torch.set_float32_matmul_precision("high")
    device = tp.device_of(torch, a.cpu)
    train_az_iteration(
        torch,
        Path(a.data_dir),
        Path(a.out_dir),
        device,
        arch=a.arch,
        width=a.width,
        layers=a.layers,
        heads=a.heads,
        ff=a.ff,
        init_path=a.init,
        epochs=a.epochs,
        batch=a.batch,
        micro=a.micro,
        lr=a.lr,
        wd=a.wd,
        win_weight=a.win_weight,
        macro_weight=a.macro_weight,
        late_weight=a.late_weight,
        val_coef=a.val_coef,
        wins_only=a.wins_only,
        kl_coef=a.kl_coef,
        val_shards=a.val_shards,
        eval_runs=a.eval_runs,
        eval_base=a.eval_base,
        threads=a.threads,
        seed=a.seed,
    )


if __name__ == "__main__":
    main()
