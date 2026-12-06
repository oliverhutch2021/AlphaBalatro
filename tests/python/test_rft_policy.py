"""Unit tests for scripts/rft_policy.py (CPU-only, zero GPU impact)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import rft_policy as rp
import train_policy as tp


def test_parse_stake_weights_valid_and_invalid():
    assert rp.parse_stake_weights(None) == {}
    assert rp.parse_stake_weights("") == {}
    assert rp.parse_stake_weights("6:1.0, 7:1.5, 8:2.5") == {6: 1.0, 7: 1.5, 8: 2.5}
    with pytest.raises(ValueError):
        rp.parse_stake_weights("0:1.0")
    with pytest.raises(ValueError):
        rp.parse_stake_weights("8:0.0")
    with pytest.raises(ValueError):
        rp.parse_stake_weights("9:2.0")


def test_pack_unpack_cards_roundtrip():
    rng = np.random.default_rng(7)
    cards = rng.random((16, tp.MAX_HAND)) > 0.7
    packed = rp.pack_cards_u32(cards)
    assert packed.dtype == np.uint32
    unpacked = rp.unpack_cards_bool(packed, tp.MAX_HAND)
    np.testing.assert_array_equal(unpacked, cards)


def test_kind_kl_div_zero_and_positive_with_masked_logits():
    torch = tp.need_torch()
    ref = torch.tensor([[2.0, 1.0, -1e9, -1e9], [0.5, -1e9, 0.5, -1e9]], dtype=torch.float32)
    # Identical distributions have zero KL
    kl0 = rp.kind_kl_div(torch, ref, ref)
    assert torch.allclose(kl0, torch.zeros_like(kl0), atol=1e-6)
    # Shifted distribution has strictly positive finite KL; masked entries never produce NaN
    cur = torch.tensor([[0.0, 2.0, -1e9, -1e9], [1.5, -1e9, -0.5, -1e9]], dtype=torch.float32)
    kl1 = rp.kind_kl_div(torch, ref, cur)
    assert torch.isfinite(kl1).all()
    assert (kl1 > 0.05).all()


def test_act_with_temp_produces_valid_moves():
    from balatro_meta.env import VecEnv

    torch = tp.need_torch()
    torch.manual_seed(0)
    model = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True,
                           full_actions=True, no_move_card=True)
    model.eval()
    pp = tp.Parts(torch, model, value_detached=True)
    env = VecEnv(4, seed=11, stake=8, threads=1, auto=True, skips=True, full_actions=True)
    guard = tp.Guard(4, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)
    x = torch.from_numpy(env.observe())
    leg_np = guard.mask(env.legal_kinds())
    leg = torch.from_numpy(leg_np)
    for temp in (1.0, 1.15):
        with torch.no_grad():
            kind, _slot, _to, _cards, logp, val = rp.act_with_temp(torch, pp, x, leg, temp=temp)
        assert kind.shape == (4,)
        assert torch.isfinite(logp).all() and torch.isfinite(val).all()
        for i in range(4):
            assert bool(leg_np[i, int(kind[i].item())])
            assert int(kind[i].item()) != tp.MOVE_CARD


def test_rft_train_freezes_value_head_and_preserves_spread_and_beta(tmp_path: Path):
    from balatro_meta.env import VecEnv

    torch = tp.need_torch()
    torch.manual_seed(3)
    model = tp.build_model(torch, d=32, layers=1, heads=2, ff=64, discards=True, effects=True,
                           full_actions=True, no_move_card=True)
    # Give value head non-zero weights so we can verify bit-for-bit freeze
    with torch.no_grad():
        for p in model.value_head.parameters():
            p.uniform_(-0.2, 0.2)
    init_val_weights = [p.detach().clone() for p in model.value_head.parameters()]
    init_kind_weights = [p.detach().clone() for p in model.kind_head.parameters()]

    init_path = tmp_path / "init.pt"
    saved_spread = {"ms": [0.12, 0.08], "batches": 50}
    tp.save(torch, init_path, model, {"state": {"spread": saved_spread, "beta": 0.75}})

    # Collect a handful of genuine Stake 8 observations/moves into two synthetic winning runs
    env = VecEnv(2, seed=21, stake=8, threads=1, auto=True, skips=True, full_actions=True)
    guard = tp.Guard(2, skips=True, shop_cap=tp.SHOP_CAP, full_actions=True, no_move_card=True)
    pp = tp.Parts(torch, model, value_detached=True)
    runs_buf = [{k: [] for k in ("obs", "legal", "kind", "slot", "to", "cards")} for _ in range(2)]
    x_np = env.observe()
    for _ in range(12):
        leg_np = guard.mask(env.legal_kinds())
        with torch.no_grad():
            kd, sl, tt, cd, _, _ = pp.act(torch.from_numpy(x_np), torch.from_numpy(leg_np))
        k_np, s_np, t_np, c_np = kd.numpy(), sl.numpy(), tt.numpy(), cd.numpy()
        c_u32 = rp.pack_cards_u32(c_np)
        for i in range(2):
            runs_buf[i]["obs"].append(x_np[i].astype(np.float16).copy())
            runs_buf[i]["legal"].append(leg_np[i].copy())
            runs_buf[i]["kind"].append(int(k_np[i]))
            runs_buf[i]["slot"].append(int(s_np[i]))
            runs_buf[i]["to"].append(int(t_np[i]))
            runs_buf[i]["cards"].append(int(c_u32[i]))
        args = tp.to_moves(k_np, s_np, t_np, c_np)
        _, done, _, ref, _ = env.step(k_np, args)
        guard.after(k_np, ref, done)
        guard.count_shop(leg_np, done)
        x_np = env.observe()

    data_dir = tmp_path / "rft_data"
    data_dir.mkdir()
    packed_runs = []
    for rid, st in enumerate((6, 8), start=1):
        b = runs_buf[rid - 1]
        packed_runs.append({
            "run_id": rid,
            "stake": st,
            "won": 1,
            "end_stage": 24,
            "critic_weight": 1.0,
            "obs": np.stack(b["obs"], axis=0),
            "legal": np.stack(b["legal"], axis=0),
            "kind": np.asarray(b["kind"], dtype=np.uint8),
            "slot": np.asarray(b["slot"], dtype=np.int8),
            "to": np.asarray(b["to"], dtype=np.int8),
            "cards": np.asarray(b["cards"], dtype=np.uint32),
            "pos": np.arange(len(b["kind"]), dtype=np.int32),
        })
    rp.flush_chunk(data_dir, 0, packed_runs)

    out_path = tmp_path / "rft_out.pt"
    report_path = tmp_path / "rft_report.json"
    args_ns = argparse.Namespace(
        cpu=True, bf16=False, init=str(init_path), fresh=False, width=32, layers=1, heads=2,
        stage_head=False, train_critic=False, data=str(data_dir), out=str(out_path),
        report=str(report_path), epochs=2, batch=8, micro=8, chunk_group=3, compile=False,
        lr=5e-3, lr_end=1e-3, warmup_steps=0, kl_coef=0.25, round_loss_weight=0.0,
        value_coef=0.5, stage_coef=0.3, gamma_blind=0.995, depth_power=2.0, init_beta=None,
        weight_decay=0.0, max_grad=1.0, val_frac=0.0, stake_weights="6:1.0,8:2.5", seed=7,
    )
    rep = rp.train_rft(args_ns)
    assert rep["winning_runs"] == 2 and rep["train_moves"] == 24
    assert out_path.is_file() and report_path.is_file()

    # Reload and verify: value_head frozen bit-for-bit, kind_head updated, spread & beta preserved
    m2, ck2 = tp.load_model(torch, out_path, torch.device("cpu"))
    for p0, p1 in zip(init_val_weights, m2.value_head.parameters(), strict=True):
        assert torch.equal(p0, p1), "RFT must freeze value_head so 100%-win data never biases the critic"
    moved = any(not torch.equal(p0, p1) for p0, p1 in zip(init_kind_weights, m2.kind_head.parameters(), strict=True))
    assert moved, "RFT must update policy weights"
    assert ck2["state"]["spread"] == saved_spread
    assert ck2["state"]["beta"] == pytest.approx(0.75)
