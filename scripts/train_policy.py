"""The network that learns to play Balatro (make train): it copies the teacher, then improves by PPO on the GPU.

    python scripts/train_policy.py imitate --data ~/.cache/balatro-meta/data/moves-1 --out models/policy/imitate.pt
    python scripts/train_policy.py ppo --init models/policy/imitate.pt --dir models/policy --hours 8
    python scripts/train_policy.py eval --model models/policy/latest.pt --runs 5000 --seed 1 --out results/train/eval.json

It reads only the screen (observe.rs: `encode`), as a set of objects: the cards in hand, the jokers in order, the
consumables, the shop's cards, vouchers and packs, an open pack's cards, and one token for everything else (money,
hands, discards, the blind, the ante, hand levels, the deck). A transformer reads them together, so joker order and
card positions are part of what it sees. It picks a kind of move (only kinds the game allows now), then the slot
(which joker to sell, which shop card to buy...), where to move it, and which cards to play, throw or target, each
over the objects present. A second head estimates what the run will still earn.

- imitate: behaviour cloning on the teacher's moves (`baseline --record-moves`, `make teacher-moves`), runs split
  whole between training and judging. The value head learns what each position went on to earn.
- ppo: thousands of runs at once on all threads (the engine), the network on the GPU. Rewarded for every blind beaten
  (1/24 each) and for winning (+1); a refused move costs a little. Checkpoints every few minutes; rerunning resumes.
  Live numbers and runs to replay go to $BM_WATCH_DIR for make watch.
- eval: plays given seeds (the baseline job's: `run_seed(base, i)`, so the teacher's runs on the same seeds compare
  run by run) with its most likely moves, into a report like the baseline job's.

Moves the real game's bridge can't make (buy and use at once, boss reroll) and display-only sorting are never chosen.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))

from balatro_meta import policy_schema as SCHEMA  # noqa: E402
from balatro_meta import ppo_step as ppo_mod  # noqa: E402
from balatro_meta.telemetry import TelemetryBook  # noqa: E402

N_KINDS = 21
# Move kinds (env.rs).
SELECT_BLIND, SKIP_BLIND, CASH_OUT, LEAVE_SHOP, SORT_RANK, SORT_SUIT, PLAY, DISCARD, MOVE_CARD, MOVE_JOKER, \
    SELL_JOKER, REROLL, BUY, BUY_AND_USE, REDEEM_VOUCHER, OPEN_BOOSTER, SELL_CONSUMABLE, USE_CONSUMABLE, \
    PACK_CHOOSE, PACK_SKIP, REROLL_BOSS = range(N_KINDS)
NEVER = (SORT_RANK, SORT_SUIT, BUY_AND_USE, REROLL_BOSS)  # Stage-0 masked kinds
NEVER_FULL = (SORT_RANK, SORT_SUIT)  # Cosmetic-only masked kinds when --full-actions unlocks BuyAndUse + RerollBoss
FREE = (MOVE_CARD, MOVE_JOKER)  # moves that change nothing but order
MAX_HAND = 24
N_JOKER_TOKENS = 152  # joker kinds + empty + face down (observe.rs: joker_token)
GROUPS = ("hand", "jokers", "consumables", "shop_row", "shop_vouchers", "boosters", "pack", "cands", "dcands")
GLOBAL_PARTS = ("global", "hand_levels", "deck", "vouchers", "pack_booster", "tail", "learner")
# Which group a kind's slot points into; kinds with a target "to" (moves) and with cards to pick.
SLOT_GROUP = {MOVE_CARD: "hand", MOVE_JOKER: "jokers", SELL_JOKER: "jokers", BUY: "shop_row",
              BUY_AND_USE: "shop_row", REDEEM_VOUCHER: "shop_vouchers", OPEN_BOOSTER: "boosters",
              SELL_CONSUMABLE: "consumables", USE_CONSUMABLE: "consumables", PACK_CHOOSE: "pack",
              PLAY: "cands", DISCARD: "dcands"}
# Play candidates (lab #38, after the exchange evaluation: the teacher's play took ante-1 deaths from 17% to 2%): in a
# round the engine offers its PLAY_CANDS best plays (learner::play_candidates, best first) as tokens, then a free pick.
# A play points at one: a candidate plays its cards (no card term); the free pick (slot FREE_SLOT), or no candidates
# shown at all (a screen-only recording), picks cards with the card head as before. Each candidate token's card
# columns (from CAND_CARDS) are the hand positions it plays.
PLAY_CANDS = 8
FREE_SLOT = PLAY_CANDS
CAND_CARDS = 24
# Discard candidates (lab #38, smoke-3): the planner's plans as throws (learner::discard_candidates), then a free
# pick (slot D_FREE), the same way: a candidate throws its cards, the free pick uses the card head.
DISCARD_CANDS = 8
D_FREE = DISCARD_CANDS
DCAND_CARDS = 16
HAS_TO = (MOVE_CARD, MOVE_JOKER)
# Cards picked: (fewest, most) for each kind that picks cards.
CARD_RANGE = {PLAY: (1, 5), DISCARD: (1, 5), USE_CONSUMABLE: (0, 5), PACK_CHOOSE: (0, 5)}
# Rewards (lab #38, Stage 0): the win, plus a potential of the run's position kept at a loss (if zeroed,
# every loss returns the same and nothing is learned) - W_BLIND a blind beaten, on the high-water mark of position, so
# an ante sent back (Hieroglyph, Petroglyph) never pays twice, and W_SCORE for the share of the blind's target scored.
# Time is counted by blinds (B's form): a transition that ends a blind or the run is discounted by --gamma-blind, every
# other by 1, so a long shop costs nothing by itself (guarded by the shop cap and the free-move rules).
BLIND_REWARD = 1 / 24
W_BLIND = 0.04
GAMMA_BLIND = 0.98  # --gamma-blind's default
W_SCORE = 0.02
WIN_REWARD = 1.0
SHOP_CAP = 60  # moves in one shop (its packs included) after which only leaving is offered
# Two values (lab #38, S's ruling 1, B's form): column 0 the win-only return, column 1 the depth return (the
# potential and the small costs). The advantage is A_win + beta x A_depth, normalised; beta starts at 1 and steps
# down as the evaluator's win rate rises (`next_beta`).
N_VALUES = 2
WIN, DEPTH = 0, 1
REFUSED_COST = 0.01
FREE_COST = 0.0002
MAX_MOVES = 3000  # a run still going after this many moves is cut short
FREE_STREAK = 16  # reorder moves in a row before reordering is put aside until another move
# The job's numbers for make watch (RunBook): "now" is the latest NOW_RUNS runs; the training's progress is kept a
# block of BLOCK_RUNS runs at a time, and beyond MAX_BLOCKS blocks the oldest merge in pairs.
NOW_RUNS = 1000
BLOCK_RUNS = 1000
MAX_BLOCKS = 400
BLOCK_FIELDS = ("end_runs", "end_seconds", "runs", "wins", "ante", "moves", "refused", "jokers", "packs", "rerolls",
                "money", "cut")
CUT = "Too many moves"  # what ends a run cut short (the engine's tally::CUT)


def shown(path) -> str:
    """A path (or comma-separated paths) as reports show it: the home folder as ~ (reports may be committed)."""
    s, home = str(path), str(Path.home())
    if "," in s:
        return ",".join(shown(p.strip()) for p in s.split(","))
    return "~" + s[len(home):] if s == home or s.startswith(home + "/") else s


# The hand-written strategy rules (Rust `learner::RULES` and the play masks below): on unless BM_RULES=0, which an
# evaluation sets to measure what the rules are worth. Off, the learner gets plain candidates and makes those choices.
RULES = os.environ.get("BM_RULES", "1").strip() != "0"


def engine():
    from balatro_meta import _engine

    if not RULES:
        if not hasattr(_engine, "set_rules"):
            raise SystemExit("BM_RULES=0 needs the engine built with the rules switch: run make build")
        if _engine.rules_on():
            _engine.set_rules(False)
            print("The hand-written strategy rules are OFF (BM_RULES=0).", flush=True)
    return _engine


def layout() -> dict[str, tuple[int, int, int]]:
    """The screen encoding's parts: name -> (start, slots, width)."""
    return {name: (start, slots, width) for name, start, slots, width in engine().OBS_LAYOUT}


# ---------------------------------------------------------------------------------------------- moves <-> parts
def to_parts(kinds: np.ndarray, args: np.ndarray) -> dict[str, np.ndarray]:
    """Moves (kind, argument) as the network's parts: the slot in its group, where to move it, and the cards."""
    kinds = kinds.astype(np.int64)
    args = args.astype(np.uint64)
    n = len(kinds)
    slot = np.full(n, -1, np.int64)
    to = np.full(n, -1, np.int64)
    low = (args & np.uint64(0xFF)).astype(np.int64)
    high = ((args >> np.uint64(8)) & np.uint64(0xFF)).astype(np.int64)
    has_slot = np.isin(kinds, list(SLOT_GROUP)) & (kinds != PLAY) & (kinds != DISCARD)
    slot[has_slot] = low[has_slot]
    # A play's or a discard's argument is its cards: as parts it is the free pick (a recorded move names no
    # candidate).
    slot[kinds == PLAY] = FREE_SLOT
    slot[kinds == DISCARD] = D_FREE
    has_to = np.isin(kinds, HAS_TO)
    to[has_to] = high[has_to]
    bits = np.where(np.isin(kinds, (PLAY, DISCARD)), args,
                    np.where(np.isin(kinds, (USE_CONSUMABLE, PACK_CHOOSE)), args >> np.uint64(8), np.uint64(0)))
    cards = ((bits[:, None] >> np.arange(MAX_HAND, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(bool)
    return {"kind": kinds, "slot": slot, "to": to, "cards": cards}


def to_moves(kind: np.ndarray, slot: np.ndarray, to: np.ndarray, cards: np.ndarray) -> np.ndarray:
    """The engine's argument for each move from its parts (`cards` may be bool (N, MAX_HAND) or pre-packed bitmasks)."""
    kind = kind.astype(np.int64)
    bits = (
        cards.astype(np.uint64)
        if cards.ndim == 1
        else (cards.astype(np.uint64) << np.arange(MAX_HAND, dtype=np.uint64)[None, :]).sum(1).astype(np.uint64)
    )
    s = np.maximum(slot, 0).astype(np.uint64)
    t = np.maximum(to, 0).astype(np.uint64)
    arg = np.zeros(len(kind), np.uint64)
    arg = np.where(np.isin(kind, (PLAY, DISCARD)), bits, arg)
    arg = np.where(np.isin(kind, HAS_TO), s | (t << np.uint64(8)), arg)
    arg = np.where(np.isin(kind, (SELL_JOKER, BUY, BUY_AND_USE, REDEEM_VOUCHER, OPEN_BOOSTER, SELL_CONSUMABLE)), s, arg)
    arg = np.where(np.isin(kind, (USE_CONSUMABLE, PACK_CHOOSE)), s | (bits << np.uint64(8)), arg)
    return arg


# ---------------------------------------------------------------------------------------------- the network
# The CUDA allocator in segments that grow (B approved, lab #38): the PC's allocator held 11.3 GB against 6.8 GB in use
# (fragmentation), so the memory check halved the micro-batch. Set before torch starts CUDA; a value already in the
# environment wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def need_torch():
    try:
        import torch
    except ImportError:
        raise SystemExit("PyTorch is missing: run `make setup-gpu` first.") from None
    return torch


HAND_EXTRA = 3


def hand_features(torch, raw):
    """What each card in hand makes with the others, from the cards on screen: how many share its rank, how many its
    suit, and the most ranks of a five-rank stretch (a straight's) it sits in (ace high or low). (B, slots, 3)"""
    ranks = raw[..., 1:14].float()  # 2..A
    suits = raw[..., 14:18].float()
    per_rank = ranks.sum(1)
    per_suit = suits.sum(1)
    same_rank = (ranks * per_rank[:, None, :]).sum(-1)
    same_suit = (suits * per_suit[:, None, :]).sum(-1)
    present = (per_rank > 0).float()
    ext = torch.cat([present[:, 12:13], present], 1)  # the ace low, then 2..A
    windows = ext.unfold(1, 5, 1).sum(-1)  # (B, 10): ext[w..w+4]
    best = torch.stack([windows[:, max(0, q - 4):min(9, q) + 1].max(1).values for q in range(14)], 1)
    at = torch.cat([best[:, 1:14]], 1)  # rank i (2..A) sits at ext index i + 1
    stretch = (ranks * at[:, None, :]).sum(-1)
    stretch = torch.maximum(stretch, ranks[..., 12] * best[:, 0:1])  # an ace in A-2-3-4-5
    return torch.stack([same_rank / 4, same_suit / 8, stretch / 5], -1)


def build_model(torch, d: int = 128, layers: int = 4, heads: int = 4, ff: int = 384, discards: bool = True,
                effects: bool = True, full_actions: bool = False, no_move_card: bool = False,
                stage_head: bool = False, arch: str = "v1", priv_dim: int = 0):
    nn = torch.nn
    lay = layout()
    e = engine()
    if (e.PLAY_CANDS, e.CAND_CARDS, getattr(e, "DISCARD_CANDS", None), getattr(e, "DCAND_CARDS", None)) != (
            PLAY_CANDS, CAND_CARDS, DISCARD_CANDS, DCAND_CARDS):
        raise SystemExit("the engine's play or discard candidates differ from this script's: rebuild (make build)")
    if arch == "v2":
        from balatro_meta.policy_v2 import build_model_v2
        return build_model_v2(
            torch,
            lay=lay,
            engine_mod=e,
            hand_features_fn=hand_features,
            groups=GROUPS,
            slot_group=SLOT_GROUP,
            n_kinds=N_KINDS,
            n_values=N_VALUES,
            max_hand=MAX_HAND,
            n_joker_tokens=N_JOKER_TOKENS,
            hand_extra=HAND_EXTRA,
            never=NEVER,
            never_full=NEVER_FULL,
            move_card=MOVE_CARD,
            use_consumable=USE_CONSUMABLE,
            pack_choose=PACK_CHOOSE,
            play_kind=PLAY,
            discard_kind=DISCARD,
            free_slot=FREE_SLOT,
            d_free=D_FREE,
            d=d,
            layers=layers,
            heads=heads,
            ff=ff,
            discards=discards,
            effects=effects,
            full_actions=full_actions,
            no_move_card=no_move_card,
            stage_head=stage_head,
        )
    has_eff_keys = all(hasattr(e, k) for k in ("JOKER_KEYS", "CONSUMABLE_KEYS", "VOUCHER_KEYS"))
    use_effects = bool(effects and has_eff_keys)

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = {"d": d, "layers": layers, "heads": heads, "ff": ff, "discards": discards,
                        "effects": use_effects, "full_actions": bool(full_actions),
                        "no_move_card": bool(no_move_card), "stage_head": bool(stage_head)}
            self.priv_dim = int(priv_dim)
            if self.priv_dim > 0:
                self.cfg["priv_dim"] = self.priv_dim
            # With discards off (S, lab #38: smoke-2's recipe on the layout-4 code, `--no-discard-cands`), the discard
            # candidates' tokens are never present: a discard picks its cards with the card head, as before them.
            self.discards = discards
            self.effects = use_effects
            self.full_actions = bool(full_actions)
            self.no_move_card = bool(no_move_card)
            self.has_stage_head = bool(stage_head)
            self.lay = lay
            self.proj = nn.ModuleDict({g: nn.Linear(lay[g][2] + (HAND_EXTRA if g == "hand" else 0), d)
                                       for g in GROUPS})
            self.glob = nn.Linear(sum(lay[p][1] * lay[p][2] for p in GLOBAL_PARTS), d)
            self.group_emb = nn.Embedding(len(GROUPS) + 1, d)
            self.slot_emb = nn.Embedding(MAX_HAND, d)
            self.joker_emb = nn.Embedding(N_JOKER_TOKENS + 1, d)
            if use_effects:
                from balatro_meta.item_effects import build_effect_tables
                tabs = build_effect_tables(list(e.JOKER_KEYS), list(e.CONSUMABLE_KEYS), list(e.VOUCHER_KEYS))
                self.register_buffer("joker_eff", torch.from_numpy(tabs["joker"]), persistent=False)
                self.register_buffer("cons_eff", torch.from_numpy(tabs["consumable"]), persistent=False)
                self.register_buffer("vouch_eff", torch.from_numpy(tabs["voucher"]), persistent=False)
                self.eff_joker = nn.Linear(tabs["joker"].shape[1], d, bias=False)
                self.eff_cons = nn.Linear(tabs["consumable"].shape[1], d, bias=False)
                self.eff_vouch = nn.Linear(tabs["voucher"].shape[1], d, bias=False)
                self.shop_prev_proj = nn.Linear(2, d, bias=False)
                for layer_eff in (self.eff_joker, self.eff_cons, self.eff_vouch, self.shop_prev_proj):
                    nn.init.zeros_(layer_eff.weight)
            self.norm_in = nn.LayerNorm(d)
            layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, batch_first=True, norm_first=True,
                                               activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm_out = nn.LayerNorm(d)
            if self.priv_dim > 0:
                # Asymmetric PPO training-only privileged residual (zero-initialized for bit-identical warm-start).
                self.priv_mlp = nn.Sequential(nn.Linear(self.priv_dim, d), nn.GELU(), nn.Linear(d, d))
                nn.init.zeros_(self.priv_mlp[-1].weight)
                nn.init.zeros_(self.priv_mlp[-1].bias)
            self.kind_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_KINDS))
            # Two values (lab #38, S's ruling 1): the win-only return and the depth (the potential's) return, each in
            # units of its own running spread (`Spread`).
            self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_VALUES))
            # Its last layer starts at zero (B, lab #38): an untrained head's random output was about 60 times the
            # real signal in the advantage, and the spread's rescaling kept it there.
            nn.init.zeros_(self.value_head[-1].weight)
            nn.init.zeros_(self.value_head[-1].bias)
            if self.has_stage_head:
                # 25-way ending-stage auxiliary head (blinds 0..23 + 24 win) for sharp early-ante representation.
                self.stage_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 25))
            self.kind_emb = nn.Embedding(N_KINDS, d)
            self.q_slot, self.k_slot = nn.Linear(d, d), nn.Linear(d, d)
            self.q_to, self.k_to = nn.Linear(d, d), nn.Linear(d, d)
            self.card_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
            # Token positions of each group in the sequence (the global token is 0).
            spans, at = {}, 1
            for g in GROUPS:
                spans[g] = (at, at + lay[g][1])
                at += lay[g][1]
            self.spans, self.n_tokens = spans, at
            # The input's length: a screen-only input (the teacher's recorded moves, written before the learner's
            # block existed) is padded with zeros for that block (lab #38).
            self.n_in = max(s + k * w for s, k, w in lay.values())
            group_of = torch.zeros(N_KINDS, at, dtype=torch.bool)
            for k, g in SLOT_GROUP.items():
                a, b = spans[g]
                group_of[k, a:b] = True
            self.register_buffer("group_of", group_of, persistent=False)
            allowed = torch.ones(N_KINDS, dtype=torch.bool)
            self.register_buffer("allowed", allowed, persistent=False)
            self._refresh_allowed()

        def _refresh_allowed(self) -> None:
            self.allowed.fill_(True)
            self.allowed[list(NEVER_FULL if self.full_actions else NEVER)] = False
            if self.no_move_card:
                self.allowed[MOVE_CARD] = False

        def set_full_actions(self, on: bool) -> None:
            self.full_actions = bool(on)
            self.cfg["full_actions"] = self.full_actions
            self._refresh_allowed()

        def set_no_move_card(self, on: bool) -> None:
            self.no_move_card = bool(on)
            self.cfg["no_move_card"] = self.no_move_card
            self._refresh_allowed()

        def encode(self, x, priv=None):
            """Tokens (B, T, d), their presence (B, T) and the global token's output (B, d)."""
            B = x.shape[0]
            if x.shape[1] < self.n_in:
                x = torch.nn.functional.pad(x, (0, self.n_in - x.shape[1]))
            sq = torch.sign(x) * torch.log1p(torch.abs(x))  # big numbers (targets, chips) squashed
            toks, present = [], []
            gl = torch.cat([sq[:, s:s + n * w] for s, n, w in (self.lay[p] for p in GLOBAL_PARTS)], 1)
            toks.append((self.glob(gl) + self.group_emb.weight[len(GROUPS)])[:, None, :])
            present.append(torch.ones(B, 1, dtype=torch.bool, device=x.device))
            prev5 = None
            in_shop = None
            in_pack = None
            if self.effects and "learner" in self.lay:
                ls, _, lw = self.lay["learner"]
                gs = self.lay["global"][0]
                if lw >= 24 and x.shape[1] >= ls + 24:
                    prev5 = x[:, ls + 14:ls + 24].reshape(B, 5, 2).float()
                    in_shop = x[:, gs + 3] > 0.5
                    in_pack = x[:, gs + 5] > 0.5
            for gi, g in enumerate(GROUPS):
                s, n, w = self.lay[g]
                raw = x[:, s:s + n * w].reshape(B, n, w)
                feats = sq[:, s:s + n * w].reshape(B, n, w)
                if g == "hand":
                    # The computed hand features first, so the screen's own columns are last and can grow at the end
                    # (an input switched on later: `load_widened`).
                    feats = torch.cat([hand_features(torch, raw), feats], -1)
                t = self.proj[g](feats) + self.group_emb.weight[gi] + self.slot_emb.weight[:n][None]
                if g == "jokers":
                    j_ids = self._joker_ids(raw[..., 1], raw[..., 0] > 0)
                    t = t + self.joker_emb(j_ids)
                    if self.effects:
                        t = t + self.eff_joker(self.joker_eff[j_ids])
                    p = raw[..., 0] > 0
                elif g in ("shop_row", "pack"):
                    is_joker = raw[..., 0] > 0
                    j_ids = self._joker_ids(raw[..., 4], is_joker)
                    t = t + self.joker_emb(j_ids)
                    if self.effects:
                        t = t + self.eff_joker(self.joker_eff[j_ids])
                        if prev5 is not None:
                            ph_ok = in_shop if g == "shop_row" else in_pack
                            t = t + self.shop_prev_proj(prev5[:, :n]) * (is_joker & ph_ok[:, None]).unsqueeze(-1)
                        jw = self.lay["jokers"][2]
                        nc = self.cons_eff.shape[0]
                        c_oh = raw[..., 3 + jw:3 + jw + nc].float() * (raw[..., 1:2] > 0)
                        t = t + self.eff_cons(c_oh @ self.cons_eff)
                    p = raw[..., 0:3].sum(-1) > 0
                else:
                    if self.effects and g == "consumables":
                        nc = self.cons_eff.shape[0]
                        c_oh = raw[..., 1:1 + nc].float() * (raw[..., 0:1] > 0)
                        t = t + self.eff_cons(c_oh @ self.cons_eff)
                    elif self.effects and g == "shop_vouchers":
                        nv = self.vouch_eff.shape[0]
                        v_oh = raw[..., 1:1 + nv].float() * (raw[..., 0:1] > 0)
                        t = t + self.eff_vouch(v_oh @ self.vouch_eff)
                    p = raw[..., 0] > 0
                if g == "dcands" and not self.discards:
                    p = torch.zeros_like(p)
                toks.append(t)
                present.append(p)
            t = self.norm_in(torch.cat(toks, 1))
            present = torch.cat(present, 1)
            h = self.norm_out(self.enc(t, src_key_padding_mask=~present))
            cls = h[:, 0]
            if priv is not None and self.priv_dim > 0:
                cls = cls + self.priv_mlp(priv.to(dtype=cls.dtype))
            return h, present, cls

        @staticmethod
        def _joker_ids(scalar, has):
            ids = torch.round(scalar.float() * N_JOKER_TOKENS).long().clamp(0, N_JOKER_TOKENS - 1)
            return torch.where(has, ids, torch.full_like(ids, N_JOKER_TOKENS))

        def kind_logits(self, cls, legal):
            logits = self.kind_head(cls).float()
            ok = legal & self.allowed[None]
            # A run with no kind left (it shouldn't happen) may still pick from what the game allows.
            ok = torch.where(ok.any(1, keepdim=True), ok, legal)
            return logits.masked_fill(~ok, -1e9)

        def slot_logits(self, h, present, cls, kind):
            q = self.q_slot(cls + self.kind_emb(kind))
            logits = torch.einsum("bd,btd->bt", q, self.k_slot(h)).float() / math.sqrt(q.shape[-1])
            ok = self.group_of[kind] & present
            return logits.masked_fill(~ok, -1e9), ok

        def to_logits(self, h, present, cls, kind, slot_tok):
            src = h[torch.arange(h.shape[0], device=h.device), slot_tok]
            q = self.q_to(cls + self.kind_emb(kind) + src)
            logits = torch.einsum("bd,btd->bt", q, self.k_to(h)).float() / math.sqrt(q.shape[-1])
            ok = self.group_of[kind] & present
            ok[torch.arange(h.shape[0], device=h.device), slot_tok] = False
            return logits.masked_fill(~ok, -1e9), ok

        def card_logits(self, h, present, cls, kind, slot_tok, forced):
            a, b = self.spans["hand"]
            with_slot = (kind == USE_CONSUMABLE) | (kind == PACK_CHOOSE)
            src = h[torch.arange(h.shape[0], device=h.device), slot_tok] * with_slot[:, None]
            q = (cls + self.kind_emb(kind) + src)[:, None, :].expand(-1, b - a, -1)
            logits = self.card_head(torch.cat([h[:, a:b], q], -1)).squeeze(-1).float()
            here = present[:, a:b]
            logits = torch.where(forced & here, torch.full_like(logits, 30.0), logits)
            return logits.masked_fill(~here, -1e9), here

        def value(self, cls):
            """(B, N_VALUES): the win and depth values, each in units of its running spread."""
            return self.value_head(cls).float()

        def stage_logits(self, cls):
            """(B, 25): auxiliary ending-stage logits when `stage_head=True`."""
            return self.stage_head(cls).float() if self.has_stage_head else None

    return Policy()


# ---------------------------------------------------------------------------------------------- distributions
def cat_logp(torch, logits, idx):
    lp = torch.log_softmax(logits, -1)
    return lp.gather(1, idx.clamp(min=0)[:, None]).squeeze(1)


def cat_entropy(torch, logits):
    lp = torch.log_softmax(logits, -1)
    return -(lp.exp() * lp).sum(-1)


def count_dist(torch, p, top: int):
    """P(number picked = 0..top, and more) for independent picks with probabilities p (B, n)."""
    B, n = p.shape
    c = torch.zeros(B, top + 2, device=p.device, dtype=p.dtype)
    c[:, 0] = 1.0
    for i in range(n):
        pi = p[:, i:i + 1]
        shifted = torch.cat([torch.zeros_like(c[:, :1]), c[:, :-1]], 1)
        new = c * (1 - pi) + shifted * pi
        new[:, -1] = new[:, -1] + c[:, -1] * pi[:, 0]
        c = new
    return c


def log_count_dist(torch, lp1, lp0, here, top: int):
    """log P(number picked = 0..top, and more) in float64 log-space (finite sentinel avoids -inf autograd NaNs)."""
    B, n = lp1.shape
    neg = -1e30
    d = torch.full((B, top + 2), neg, dtype=torch.float64, device=lp1.device)
    d[:, 0] = 0.0
    lp1_64 = torch.where(here, lp1.double(), torch.zeros_like(lp1, dtype=torch.float64))
    lp0_64 = torch.where(here, lp0.double(), torch.zeros_like(lp0, dtype=torch.float64))
    for i in range(n):
        h = here[:, i:i + 1]
        a, b = lp1_64[:, i:i + 1], lp0_64[:, i:i + 1]
        stay = d + b
        mid = torch.logaddexp(stay[:, 1:top + 1], d[:, :top] + a)
        overflow = torch.logaddexp(d[:, top:top + 1], d[:, top + 1:top + 2]) + a
        tail = torch.logaddexp(stay[:, top + 1:top + 2], overflow)
        nd = torch.cat([stay[:, :1], mid, tail], dim=1)
        d = torch.where(h, nd, d)
    return d


def cards_logp(torch, logits, here, cards, lo, hi):
    """log P(these cards) for independent picks conditioned on picking between lo and hi of them (per row)."""
    l = torch.where(here, logits.float(), torch.zeros_like(logits, dtype=torch.float32))
    lp1 = -torch.nn.functional.softplus(-l)
    lp0 = -torch.nn.functional.softplus(l)
    picked = cards & here
    base = torch.where(picked, lp1, torch.where(here, lp0, torch.zeros_like(l))).double().sum(1)
    log_dist = log_count_dist(torch, lp1, lp0, here, 5)
    ks = torch.arange(7, device=l.device)[None, :]
    valid = (ks >= lo[:, None]) & (ks <= hi[:, None])
    log_z = torch.logsumexp(log_dist.masked_fill(~valid, -1e30), dim=1)
    possible = log_z > -1e20
    return torch.where(possible, base - log_z, torch.zeros_like(base)).float()


def cards_entropy(torch, logits, here):
    """Mean per-present-card Bernoulli entropy (bounded by ln 2), preventing an artificial entropy bonus for
    abandoning play/discard candidates onto the free-pick path."""
    l = torch.where(here, logits.float(), torch.zeros_like(logits, dtype=torch.float32))
    p = torch.sigmoid(l)
    lp1 = -torch.nn.functional.softplus(-l)
    lp0 = -torch.nn.functional.softplus(l)
    h = -(p * lp1 + (1 - p) * lp0)
    return (h * here).sum(1) / here.sum(1).clamp(min=1).float()


def conditioned_picks(torch, logits, here, lo, hi, gen=None):
    """Independent picks with log-odds `logits` (B, n) on present cards `here`, conditioned on picking between lo
    and hi of them, drawn exactly in float64 log-space so arbitrarily large logits never underflow or saturate."""
    B, n = logits.shape
    l = logits.float()
    lp1 = torch.where(here, -torch.nn.functional.softplus(-l).double(), torch.full((B, n), float("-inf"), dtype=torch.float64, device=l.device))
    lp0 = torch.where(here, -torch.nn.functional.softplus(l).double(), torch.zeros((B, n), dtype=torch.float64, device=l.device))
    K = 7  # Balatro selections always satisfy hi <= 5 -> fixed static shape, zero GPU sync
    suffix = torch.full((B, n + 1, K), float("-inf"), dtype=torch.float64, device=l.device)
    suffix[:, n, 0] = 0.0
    for i in range(n - 1, -1, -1):
        nxt = suffix[:, i + 1]
        a, b = lp1[:, i:i + 1], lp0[:, i:i + 1]
        cur = nxt + b
        cur[:, 1:K - 1] = torch.logaddexp(cur[:, 1:K - 1], nxt[:, :K - 2] + a)
        overflow = torch.logaddexp(nxt[:, K - 2], nxt[:, K - 1]) + a[:, 0]
        cur[:, K - 1] = torch.logaddexp(cur[:, K - 1], overflow)
        suffix[:, i] = torch.where(here[:, i:i + 1], cur, nxt)
    ks = torch.arange(K - 1, device=l.device)[None, :]

    def log_fits(rest, count):
        total = count[:, None] + ks
        valid = (total >= lo[:, None]) & (total <= hi[:, None])
        return torch.logsumexp(rest[:, :K - 1].masked_fill(~valid, float("-inf")), dim=1)

    count = torch.zeros(B, dtype=torch.long, device=l.device)
    pick = torch.zeros(B, n, dtype=torch.bool, device=l.device)
    u = torch.rand(B, n, device=l.device, generator=gen, dtype=torch.float64)
    for i in range(n):
        rest = suffix[:, i + 1]
        lyes = lp1[:, i] + log_fits(rest, count + 1)
        lno = lp0[:, i] + log_fits(rest, count)
        yes_fin, no_fin = torch.isfinite(lyes), torch.isfinite(lno)
        diff = torch.where(yes_fin & no_fin, lyes - lno, torch.zeros_like(lyes))
        pyes = torch.where(yes_fin & no_fin, torch.sigmoid(diff),
                           torch.where(yes_fin, torch.ones_like(lyes), torch.zeros_like(lyes)))
        take = (u[:, i] < pyes) & here[:, i]
        pick[:, i] = take
        count = count + take.long()
    return pick, torch.isfinite(log_fits(suffix[:, 0], torch.zeros_like(count)))


def sample_cards(torch, logits, here, lo, hi, greedy: bool, gen=None):
    """Picks between lo and hi of the present cards (100% branchless, zero GPU syncs)."""
    l = logits.float()
    if l.shape[1] == 0:
        return torch.zeros_like(here)
    if greedy:
        pick = (l > 0.0) & here
    else:
        got, _ = conditioned_picks(torch, l, here, lo, hi, gen)
        pick = got & here
    # Rows outside the range (greedy, or a row no pick could fit): the likeliest cards by raw logit fill or trim them.
    n = pick.sum(1)
    score = torch.where(here, l, torch.full_like(l, float("-inf")))
    order = torch.argsort(score, 1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(l.shape[1], device=l.device)[None].expand_as(order))
    need_more = n < lo
    pick = torch.where(need_more[:, None], (rank < lo[:, None]) & here, pick)
    too_many = pick.sum(1) > hi
    sel_order = torch.argsort(torch.where(pick, l, torch.full_like(l, float("-inf"))), 1, descending=True)
    sel_rank = torch.empty_like(sel_order)
    sel_rank.scatter_(1, sel_order, torch.arange(l.shape[1], device=l.device)[None].expand_as(sel_order))
    return torch.where(too_many[:, None], pick & (sel_rank < hi[:, None]), pick)


class Parts:
    """What one batch of positions and moves need from the network: log-probabilities, entropy, value."""

    def __init__(self, torch, model, value_detached: bool = False):
        # value_detached: the value head learns on the network's features without changing them, so learning the
        # value can't change how it plays (PPO; with them shared, a value going wrong drags the play down with it).
        self.t, self.m, self.value_detached = torch, model, value_detached
        e = engine()
        limits = getattr(e, "CONSUMABLE_SEL_LIMITS", None)
        self._sel_lo = torch.tensor([a for a, _ in limits], dtype=torch.long) if limits else None
        self._sel_hi = torch.tensor([b for _, b in limits], dtype=torch.long) if limits else None
        ckeys = list(getattr(e, "CONSUMABLE_KEYS", ()))
        jkeys = list(getattr(e, "JOKER_KEYS", ()))
        self._n_cons = len(ckeys)
        self._c_aura = ckeys.index("c_aura") if "c_aura" in ckeys else -1
        self._c_fool = ckeys.index("c_fool") if "c_fool" in ckeys else -1
        self._j_credit_card = (2 + jkeys.index("j_credit_card")) if "j_credit_card" in jkeys else -1
        self._j_invisible = (2 + jkeys.index("j_invisible")) if "j_invisible" in jkeys else -1
        self._j_obelisk = (2 + jkeys.index("j_obelisk")) if "j_obelisk" in jkeys else -1
        self._j_ride_the_bus = (2 + jkeys.index("j_ride_the_bus")) if "j_ride_the_bus" in jkeys else -1
        self._j_pareidolia = (2 + jkeys.index("j_pareidolia")) if "j_pareidolia" in jkeys else -1
        # Precomputed per-kind lookup tables (replaces 40+ per-step CUDA kernel loops with O(1) indexing).
        span_start = [0] * N_KINDS
        has_slot_kind = [False] * N_KINDS
        for k, g in SLOT_GROUP.items():
            span_start[k] = self.m.spans[g][0]
            has_slot_kind[k] = True
        has_to_kind = [k in HAS_TO for k in range(N_KINDS)]
        self._span_start_cpu = torch.tensor(span_start, dtype=torch.long)
        self._has_slot_cpu = torch.tensor(has_slot_kind, dtype=torch.bool)
        self._has_to_cpu = torch.tensor(has_to_kind, dtype=torch.bool)
        self._dev_tables: dict[str, tuple] = {}
        self._cards_logp = cards_logp
        self._cards_entropy = cards_entropy
        if ckeys:
            def _mask(names):
                s = set(names)
                return torch.tensor([k in s for k in ckeys], dtype=torch.bool)
            self._c_need_joker_no_ed = _mask(("c_wheel_of_fortune", "c_ectoplasm", "c_hex"))
            self._c_ankh = _mask(("c_ankh",))
            self._c_need_cons_room = _mask(("c_emperor", "c_high_priestess"))
            self._c_need_joker_room = _mask(("c_judgement", "c_soul", "c_wraith"))
            self._c_need_hand2 = _mask(("c_familiar", "c_grim", "c_incantation", "c_immolate", "c_sigil", "c_ouija"))
            self._c_seal_spec = _mask(("c_talisman", "c_deja_vu", "c_trance", "c_medium"))
            suit_map = {
                "c_world": SCHEMA.CARD_SUIT_START + 0,
                "c_sun": SCHEMA.CARD_SUIT_START + 1,
                "c_moon": SCHEMA.CARD_SUIT_START + 2,
                "c_star": SCHEMA.CARD_SUIT_START + 3,
            }
            enh_map = {
                "c_heirophant": SCHEMA.CARD_ENH_START + 1,
                "c_empress": SCHEMA.CARD_ENH_START + 2,
                "c_lovers": SCHEMA.CARD_ENH_START + 3,
                "c_justice": SCHEMA.CARD_ENH_START + 4,
                "c_chariot": SCHEMA.CARD_ENH_START + 5,
                "c_tower": SCHEMA.CARD_ENH_START + 6,
                "c_devil": SCHEMA.CARD_ENH_START + 7,
                "c_magician": SCHEMA.CARD_ENH_START + 8,
            }
            self._c_suit_col = torch.tensor([suit_map.get(k, -1) for k in ckeys], dtype=torch.long)
            self._c_enh_col = torch.tensor([enh_map.get(k, -1) for k in ckeys], dtype=torch.long)
        else:
            self._c_need_joker_no_ed = self._c_ankh = self._c_need_cons_room = None
            self._c_need_joker_room = self._c_need_hand2 = None
            self._c_seal_spec = self._c_suit_col = self._c_enh_col = None

    def _sync_tables(self, dev):
        if self._sel_lo is not None and self._sel_lo.device != dev:
            self._sel_lo = self._sel_lo.to(dev)
            self._sel_hi = self._sel_hi.to(dev)
        if self._c_need_joker_no_ed is not None and self._c_need_joker_no_ed.device != dev:
            self._c_need_joker_no_ed = self._c_need_joker_no_ed.to(dev)
            self._c_ankh = self._c_ankh.to(dev)
            self._c_need_cons_room = self._c_need_cons_room.to(dev)
            self._c_need_joker_room = self._c_need_joker_room.to(dev)
            self._c_need_hand2 = self._c_need_hand2.to(dev)
            self._c_seal_spec = self._c_seal_spec.to(dev)
            self._c_suit_col = self._c_suit_col.to(dev)
            self._c_enh_col = self._c_enh_col.to(dev)

    def _consumable_usable(self, x, c_oh, present_c, from_slots: bool):
        """(B, S) bool mask of consumables usable right now with some legal hand selection, derived purely from x."""
        torch = self.t
        dev = x.device
        self._sync_tables(dev)
        B = x.shape[0]
        is_c = present_c & (c_oh.max(-1).values > 0.5)
        if not self._n_cons or self._sel_lo is None:
            return is_c
        gs, _, gw = self.m.lay["global"]
        g = x[:, gs:gs + gw]
        in_round = g[:, 1] > 0.5
        in_pack = g[:, 5] > 0.5
        j_slots = torch.round(g[:, 13] * 5.0).long()
        c_slots = torch.round(g[:, 14] * 2.0).long()
        n_jokers = torch.round(g[:, 17] * 5.0).long()
        pbs, _, pbw = self.m.lay["pack_booster"]
        pb = x[:, pbs:pbs + pbw]
        hand_pack = (pb[:, 0] > 0.5) & ((pb[:, 1] > 0.5) | (pb[:, 5] > 0.5))
        hand_phase = in_round | (in_pack & hand_pack)
        hs, hn, hw = self.m.lay["hand"]
        hand = x[:, hs:hs + hn * hw].reshape(B, hn, hw)
        h_pres = hand[:, :, 0] > 0.5
        n_hand = h_pres.sum(1)
        has_edless_hand = (h_pres & (hand[:, :, 27] > 0.5)).any(1)
        js, jn, jw = self.m.lay["jokers"]
        jokers = x[:, js:js + jn * jw].reshape(B, jn, jw)
        j_pres = jokers[:, :, 0] > 0.5
        has_edless_joker = (j_pres & (jokers[:, :, 2] > 0.5)).any(1)
        cs, cn, cw = self.m.lay["consumables"]
        n_cons = (x[:, cs:cs + cn * cw].reshape(B, cn, cw)[:, :, 0] > 0.5).sum(1)
        cons_room = torch.ones(B, dtype=torch.bool, device=dev) if from_slots else (n_cons < c_slots)
        joker_room = n_jokers < j_slots
        ts, _, tw = self.m.lay["tail"]
        tail = x[:, ts:ts + tw]
        last_oh = tail[:, 8:8 + self._n_cons]
        has_fool_last = last_oh.max(1).values > 0.5
        if self._c_fool >= 0:
            has_fool_last = has_fool_last & (last_oh[:, self._c_fool] <= 0.5)

        c_id = c_oh.argmax(-1)
        ok = torch.ones_like(is_c)
        sel_lo = self._sel_lo[c_id]
        ok = torch.where(sel_lo > 0, hand_phase[:, None] & (n_hand[:, None] >= sel_lo), ok)
        if self._c_aura >= 0:
            ok = torch.where(c_id == self._c_aura, hand_phase[:, None] & has_edless_hand[:, None], ok)
        ok = torch.where(self._c_need_hand2[c_id], hand_phase[:, None] & (n_hand[:, None] >= 2), ok)
        ok = torch.where(self._c_need_joker_no_ed[c_id], has_edless_joker[:, None], ok)
        ok = torch.where(self._c_ankh[c_id], ((n_jokers >= 1) & (j_slots > 1) & joker_room)[:, None], ok)
        ok = torch.where(self._c_need_cons_room[c_id], cons_room[:, None], ok)
        if self._c_fool >= 0:
            ok = torch.where(c_id == self._c_fool, (cons_room & has_fool_last)[:, None], ok)
        ok = torch.where(self._c_need_joker_room[c_id], joker_room[:, None], ok)
        return is_c & ok

    def _spendable(self, x):
        torch = self.t
        B = x.shape[0]
        gs, _, _ = self.m.lay["global"]
        # Round to integer dollars so float32 (act) and float16 buf_x (evaluate) agree bit-for-bit on exact boundaries
        # like $5, $10, $20 where float16(10/25)*25 = 9.99756.
        money = torch.round(x[:, gs + 9].float() * 25.0)
        if self._j_credit_card >= 0:
            js, jn, jw = self.m.lay["jokers"]
            jk = x[:, js:js + jn * jw].reshape(B, jn, jw)
            j_ids = self.m._joker_ids(jk[:, :, 1], jk[:, :, 0] > 0.5)
            has_cc = ((jk[:, :, 0] > 0.5) & (j_ids == self._j_credit_card)).any(1)
            return money + torch.where(has_cc, torch.full_like(money, 20.0), torch.zeros_like(money))
        return money

    def _tables(self, device):
        key = str(device)
        t = self._dev_tables.get(key)
        if t is None:
            t = (
                self._span_start_cpu.to(device),
                self._has_slot_cpu.to(device),
                self._has_to_cpu.to(device),
            )
            self._dev_tables[key] = t
        return t

    def _swap_joker_info(self, x):
        """Returns `(can_free_slot, max_after_spend)` matching Rust `can_swap_buy_joker`/`can_swap_pack_joker`."""
        torch = self.t
        B = x.shape[0]
        gs, _, _ = self.m.lay["global"]
        js, jn, jw = self.m.lay["jokers"]
        jk = x[:, js:js + jn * jw].reshape(B, jn, jw)
        present = jk[:, :, SCHEMA.JOKER_PRESENT] > 0.5
        not_eternal = jk[:, :, SCHEMA.JOKER_ETERNAL] <= 0.5
        not_neg = jk[:, :, SCHEMA.JOKER_EDITION_NEG] <= 0.5
        j_ids = self.m._joker_ids(jk[:, :, SCHEMA.JOKER_ID_SCALAR], present)
        not_invis = (j_ids != self._j_invisible) if self._j_invisible >= 0 else torch.ones_like(present)
        swappable = present & not_eternal & not_neg & not_invis
        has_swappable = swappable.any(1)
        money = torch.round(x[:, gs + SCHEMA.GLOBAL_MONEY_DIV25].float() * 25.0)
        sell_val = torch.round(jk[:, :, SCHEMA.JOKER_SELL_DIV5].float() * 5.0)
        if self._j_credit_card >= 0:
            is_cc = present & (j_ids == self._j_credit_card)
            n_cc = is_cc.sum(1, keepdim=True)
            has_other_cc = (n_cc - is_cc.long()) > 0
            after_spend = money[:, None] + sell_val + torch.where(
                has_other_cc, torch.full_like(sell_val, 20.0), torch.zeros_like(sell_val)
            )
        else:
            after_spend = money[:, None] + sell_val
        max_after_spend = torch.where(
            swappable, after_spend, torch.full_like(after_spend, -1e9)
        ).max(1).values
        j_len = torch.round(x[:, gs + SCHEMA.GLOBAL_JOKER_LEN_DIV5].float() * 5.0).long()
        j_cap = torch.round(x[:, gs + SCHEMA.GLOBAL_JOKER_SLOTS_DIV5].float() * 5.0).long()
        can_free_slot = (j_len == j_cap) & has_swappable
        return can_free_slot, max_after_spend

    def refine_slot_logits(self, x, kind, sl, sok):
        """Mask structurally illegal slots purely from x (100% branchless, zero GPU syncs)."""
        torch = self.t
        B = x.shape[0]
        ok = sok.clone()
        gs, _, _ = self.m.lay["global"]
        js, jn, jw = self.m.lay["jokers"]
        jokers = x[:, js:js + jn * jw].reshape(B, jn, jw)
        cs_c, cn_c, cw_c = self.m.lay["consumables"]
        c_rows = x[:, cs_c:cs_c + cn_c * cw_c].reshape(B, cn_c, cw_c)
        spendable = self._spendable(x)
        joker_room = (
            torch.round(x[:, gs + SCHEMA.GLOBAL_JOKER_LEN_DIV5].float() * 5.0).long()
            < torch.round(x[:, gs + SCHEMA.GLOBAL_JOKER_SLOTS_DIV5].float() * 5.0).long()
        )
        n_cons = (c_rows[:, :, 0] > 0.5).sum(1)
        cons_room = n_cons < torch.round(x[:, gs + SCHEMA.GLOBAL_CONS_SLOTS_DIV2].float() * 2.0).long()
        can_free_slot, max_after_spend = self._swap_joker_info(x)

        # 1. SellJoker: eternal jokers cannot be sold.
        a, b = self.m.spans["jokers"]
        sellable = (jokers[:, :, SCHEMA.JOKER_PRESENT] > 0.5) & (jokers[:, :, SCHEMA.JOKER_ETERNAL] <= 0.5)
        ok[:, a:b] = torch.where((kind == SELL_JOKER)[:, None], ok[:, a:b] & sellable, ok[:, a:b])

        # 2. UseConsumable / 3. Buy / 4. BuyAndUse / 7. PackChoose (only when consumable schema present)
        if self._n_cons:
            a, b = self.m.spans["consumables"]
            usable_c = self._consumable_usable(
                x, c_rows[:, :, 1:1 + self._n_cons], c_rows[:, :, 0] > 0.5, from_slots=True
            )
            ok[:, a:b] = torch.where((kind == USE_CONSUMABLE)[:, None], ok[:, a:b] & usable_c, ok[:, a:b])

            a, b = self.m.spans["shop_row"]
            ss, sn, sw = self.m.lay["shop_row"]
            sr = x[:, ss:ss + sn * sw].reshape(B, sn, sw)
            cost_sr = torch.round(sr[:, :, sw - 1].float() * 5.0)
            afford_sr = (cost_sr <= 0.0) | (cost_sr <= spendable[:, None])
            j_fits = (sr[:, :, SCHEMA.ITEM_JOKER_NEG] > 0.5) | joker_room[:, None]
            j_swap = (~j_fits) & can_free_slot[:, None] & ((cost_sr <= 0.0) | (cost_sr <= max_after_spend[:, None]))
            j_ok = (sr[:, :, SCHEMA.ITEM_IS_JOKER] > 0.5) & ((j_fits & afford_sr) | j_swap)
            c_ok = (
                (sr[:, :, SCHEMA.ITEM_IS_CONS] > 0.5)
                & afford_sr
                & ((sr[:, :, SCHEMA.ITEM_JOKER_OFFSET + jw + self._n_cons] > 0.5) | cons_room[:, None])
            )
            card_ok = (sr[:, :, SCHEMA.ITEM_IS_CARD] > 0.5) & afford_sr
            ok[:, a:b] = torch.where((kind == BUY)[:, None], ok[:, a:b] & (j_ok | c_ok | card_ok), ok[:, a:b])

            sr_c_oh = sr[:, :, SCHEMA.ITEM_JOKER_OFFSET + jw:SCHEMA.ITEM_JOKER_OFFSET + jw + self._n_cons]
            usable_bau = self._consumable_usable(x, sr_c_oh, sr[:, :, SCHEMA.ITEM_IS_CONS] > 0.5, from_slots=False)
            ok[:, a:b] = torch.where((kind == BUY_AND_USE)[:, None], ok[:, a:b] & usable_bau & afford_sr, ok[:, a:b])

            a, b = self.m.spans["pack"]
            ps, pn, pw = self.m.lay["pack"]
            pk = x[:, ps:ps + pn * pw].reshape(B, pn, pw)
            pk_j_ok = (pk[:, :, SCHEMA.ITEM_IS_JOKER] > 0.5) & (
                (pk[:, :, SCHEMA.ITEM_JOKER_NEG] > 0.5) | joker_room[:, None] | can_free_slot[:, None]
            )
            pk_c_ok = self._consumable_usable(
                x, pk[:, :, SCHEMA.ITEM_JOKER_OFFSET + jw:SCHEMA.ITEM_JOKER_OFFSET + jw + self._n_cons],
                pk[:, :, SCHEMA.ITEM_IS_CONS] > 0.5, from_slots=False,
            )
            pk_card_ok = pk[:, :, SCHEMA.ITEM_IS_CARD] > 0.5
            ok[:, a:b] = torch.where((kind == PACK_CHOOSE)[:, None], ok[:, a:b] & (pk_j_ok | pk_c_ok | pk_card_ok), ok[:, a:b])

        # 5. OpenBooster: affordable boosters.
        a, b = self.m.spans["boosters"]
        bs, bn, bw = self.m.lay["boosters"]
        bo = x[:, bs:bs + bn * bw].reshape(B, bn, bw)
        cost_bo = torch.round(bo[:, :, bw - 1].float() * 5.0)
        afford_bo = (bo[:, :, 0] > 0.5) & ((cost_bo <= 0.0) | (cost_bo <= spendable[:, None]))
        ok[:, a:b] = torch.where((kind == OPEN_BOOSTER)[:, None], ok[:, a:b] & afford_bo, ok[:, a:b])

        # 6. RedeemVoucher: affordable vouchers.
        a, b = self.m.spans["shop_vouchers"]
        vs, vn, vw = self.m.lay["shop_vouchers"]
        vo = x[:, vs:vs + vn * vw].reshape(B, vn, vw)
        cost_vo = torch.round(vo[:, :, vw - 1].float() * 10.0)
        afford_vo = (vo[:, :, 0] > 0.5) & (cost_vo <= spendable[:, None])
        ok[:, a:b] = torch.where((kind == REDEEM_VOUCHER)[:, None], ok[:, a:b] & afford_vo, ok[:, a:b])

        # 8. Play: mask boss-disallowed 0-chip candidates, plus Free Play on Eye/Mouth or active scaled Obelisk
        #    / Ride the Bus (so Free Play cannot bypass play_candidates anti-reset guards) when legal candidates exist.
        if "cands" in self.m.spans:
            a, b = self.m.spans["cands"]
            cs, cn, cw = self.m.lay["cands"]
            if x.shape[1] >= cs + cn * cw:
                cd = x[:, cs:cs + cn * cw].reshape(B, cn, cw)
                is_cand = (cd[:, :, SCHEMA.CAND_PRESENT] > 0.5) & (cd[:, :, SCHEMA.CAND_IS_FREE] <= 0.5)
                not_allowed = is_cand & (cd[:, :, SCHEMA.CAND_NOT_ALLOWED] > 0.5)
                has_good = (is_cand & ~not_allowed).any(1)
                boss_active = x[:, gs + SCHEMA.GLOBAL_BOSS_DISABLED] <= 0.5
                eye_or_mouth = boss_active & (
                    (x[:, gs + SCHEMA.GLOBAL_BOSS_EYE] > 0.5) | (x[:, gs + SCHEMA.GLOBAL_BOSS_MOUTH] > 0.5)
                )
                j_pres = jokers[:, :, SCHEMA.JOKER_PRESENT] > 0.5
                j_active = j_pres & (jokers[:, :, SCHEMA.JOKER_DEBUFFED] <= 0.5)
                j_ids = self.m._joker_ids(jokers[:, :, SCHEMA.JOKER_ID_SCALAR], j_pres)
                ob_scaled = (
                    (j_active & (j_ids == self._j_obelisk) & (jokers[:, :, SCHEMA.JOKER_XMULT_SLOG] > 0.78)).any(1)
                    if self._j_obelisk >= 0
                    else torch.zeros(B, dtype=torch.bool, device=x.device)
                )
                has_par = (
                    (j_active & (j_ids == self._j_pareidolia)).any(1)
                    if self._j_pareidolia >= 0
                    else torch.zeros(B, dtype=torch.bool, device=x.device)
                )
                rtb_active = (
                    (j_active & (j_ids == self._j_ride_the_bus)).any(1) & (~has_par)
                    if self._j_ride_the_bus >= 0
                    else torch.zeros(B, dtype=torch.bool, device=x.device)
                )
                hs_h, hn_h, hw_h = self.m.lay["hand"]
                hand_h = x[:, hs_h:hs_h + hn_h * hw_h].reshape(B, hn_h, hw_h)
                blue_in_hand = (hand_h[:, :, 0] > 0.5) & (hand_h[:, :, SCHEMA.CARD_BLUE_SEAL] > 0.5)
                s0_clears = (cd[:, 0, SCHEMA.CAND_PRESENT] > 0.5) & (cd[:, 0, SCHEMA.CAND_CLEARS] > 0.5)
                s0_keeps_blue = ((cd[:, 0, CAND_CARDS:CAND_CARDS + hn_h] > 0.5) & blue_in_hand).any(1).logical_not()
                blue_clear_safe = blue_in_hand.any(1) & s0_clears & s0_keeps_blue
                block_free = (eye_or_mouth | ob_scaled | rtb_active | blue_clear_safe) if RULES else eye_or_mouth
                is_free = cd[:, :, SCHEMA.CAND_IS_FREE] > 0.5
                drop = (not_allowed | (is_free & block_free[:, None])) & has_good[:, None]
                ok[:, a:b] = torch.where((kind == PLAY)[:, None], ok[:, a:b] & ~drop, ok[:, a:b])

        # Safety fallback: never produce an all-masked row if an edge case or synthetic input has no match.
        ok = torch.where(ok.any(1, keepdim=True), ok, sok)
        return sl.masked_fill(~ok, -1e9), ok

    def refine_card_logits(self, x, kind, slot, cl, here):
        """Branchless, zero-GPU-sync card-target hygiene for Consumables:
        - Aura: mask out cards that already carry an edition (strictly illegal).
        - Seal Spectrals (Talisman/Deja Vu/Trance/Medium): avoid overwriting existing Seals.
        - Suit-changer Tarots (Star/Moon/Sun/World): avoid no-op targets already of that suit (or Stone).
        - Enhancement Tarots: avoid no-op targets already carrying the exact same enhancement.
        Always preserves Cerulean Bell's forced card on soft hygiene filters."""
        torch = self.t
        if self._c_aura < 0 or not self._n_cons or self._c_seal_spec is None:
            return cl, here
        self._sync_tables(x.device)
        B = x.shape[0]
        ar = torch.arange(B, device=x.device)
        cs, cn, cw = self.m.lay["consumables"]
        c_row = x[:, cs:cs + cn * cw].reshape(B, cn, cw)[ar, slot.clamp(0, cn - 1)]
        c_oh = c_row[:, 1:1 + self._n_cons]
        c_valid = (kind == USE_CONSUMABLE) & (slot >= 0) & (c_row[:, 0] > 0.5) & (c_oh.max(1).values > 0.5)
        ps, pn, pw = self.m.lay["pack"]
        jw = self.m.lay["jokers"][2]
        p_row = x[:, ps:ps + pn * pw].reshape(B, pn, pw)[ar, slot.clamp(0, pn - 1)]
        p_oh = p_row[:, 3 + jw:3 + jw + self._n_cons]
        p_valid = (kind == PACK_CHOOSE) & (slot >= 0) & (p_row[:, 1] > 0.5) & (p_oh.max(1).values > 0.5)
        is_cons = c_valid | p_valid
        c_id = torch.where(c_valid, c_oh.argmax(1), p_oh.argmax(1))

        hs, hn, hw = self.m.lay["hand"]
        hand = x[:, hs:hs + hn * hw].reshape(B, hn, hw)
        forced = hand[:, :, SCHEMA.CARD_FORCED] > 0.5
        new_here = here

        is_aura = is_cons & (c_id == self._c_aura)
        edless = new_here & (hand[:, :, SCHEMA.CARD_NO_EDITION] > 0.5)
        new_here = torch.where(is_aura[:, None] & edless.any(1, keepdim=True), edless, new_here)

        if RULES:  # soft hygiene (no-op targets); Aura's edition rule above is a legality rule and stays
            is_seal = is_cons & self._c_seal_spec[c_id]
            sealless = new_here & ((hand[:, :, SCHEMA.CARD_NO_SEAL] > 0.5) | forced)
            new_here = torch.where(is_seal[:, None] & sealless.any(1, keepdim=True), sealless, new_here)

            suit_col = self._c_suit_col[c_id]
            is_suit = is_cons & (suit_col >= 0)
            same_suit = hand.gather(2, suit_col.clamp(min=0)[:, None, None].expand(B, hn, 1)).squeeze(2) > 0.5
            is_stone = hand[:, :, SCHEMA.CARD_ENH_START + 6] > 0.5
            diff_suit = new_here & (((~same_suit) & (~is_stone)) | forced)
            new_here = torch.where(is_suit[:, None] & diff_suit.any(1, keepdim=True), diff_suit, new_here)

            enh_col = self._c_enh_col[c_id]
            is_enh = is_cons & (enh_col >= 0)
            same_enh = hand.gather(2, enh_col.clamp(min=0)[:, None, None].expand(B, hn, 1)).squeeze(2) > 0.5
            diff_enh = new_here & ((~same_enh) | forced)
            new_here = torch.where(is_enh[:, None] & diff_enh.any(1, keepdim=True), diff_enh, new_here)

        return cl.masked_fill(~new_here, -1e9), new_here

    def lo_hi(self, kind, x=None, slot=None):
        torch = self.t
        lo = torch.zeros_like(kind)
        hi = torch.zeros_like(kind)
        for k in (PLAY, DISCARD):
            a, b = CARD_RANGE[k]
            lo = torch.where(kind == k, torch.full_like(kind, a), lo)
            hi = torch.where(kind == k, torch.full_like(kind, b), hi)
        if x is not None:
            # Active The Psychic requires playing 5 cards (0 chips otherwise); enforce lo=5 when hand has >=5 cards.
            gs, _, _ = self.m.lay["global"]
            psychic = (x[:, gs + SCHEMA.GLOBAL_BOSS_PSYCHIC] > 0.5) & (x[:, gs + SCHEMA.GLOBAL_BOSS_DISABLED] <= 0.5)
            hand_len = torch.round(x[:, gs + SCHEMA.GLOBAL_HAND_LEN_DIV8].float() * 8.0).long()
            force_five = (kind == PLAY) & psychic & (hand_len >= 5)
            lo = torch.where(force_five, torch.full_like(lo, 5), lo)
        if x is not None and slot is not None and self._sel_lo is not None:
            dev = kind.device
            if self._sel_lo.device != dev:
                self._sel_lo = self._sel_lo.to(dev)
                self._sel_hi = self._sel_hi.to(dev)
            n_cons = len(self._sel_lo)
            B = x.shape[0]
            ar = torch.arange(B, device=dev)
            # Held consumables: col 0 = present, cols 1..1+N_CONSUMABLES = one-hot kind.
            cs, cn, cw = self.m.lay["consumables"]
            c_rows = x[:, cs:cs + cn * cw].reshape(B, cn, cw)
            c_row = c_rows[ar, slot.clamp(0, cn - 1)]
            c_oh = c_row[:, 1:1 + n_cons]
            c_ok = (c_row[:, 0] > 0.5) & (c_oh.max(1).values > 0.5)
            c_id = c_oh.argmax(1)
            is_use = (kind == USE_CONSUMABLE) & (slot >= 0)
            lo = torch.where(is_use & c_ok, self._sel_lo[c_id], lo)
            hi = torch.where(is_use & c_ok, self._sel_hi[c_id], hi)
            # Open pack cards: col 1 = is_consumable, cols 3+JOKER_FEATURES..+N_CONSUMABLES = one-hot kind.
            ps, pn, pw = self.m.lay["pack"]
            jw = self.m.lay["jokers"][2]
            p_rows = x[:, ps:ps + pn * pw].reshape(B, pn, pw)
            p_row = p_rows[ar, slot.clamp(0, pn - 1)]
            p_oh = p_row[:, 3 + jw:3 + jw + n_cons]
            p_ok = (p_row[:, 1] > 0.5) & (p_oh.max(1).values > 0.5)
            p_id = p_oh.argmax(1)
            is_pack = (kind == PACK_CHOOSE) & (slot >= 0)
            lo = torch.where(is_pack & p_ok, self._sel_lo[p_id], lo)
            hi = torch.where(is_pack & p_ok, self._sel_hi[p_id], hi)
        else:
            for k in (USE_CONSUMABLE, PACK_CHOOSE):
                a, b = CARD_RANGE[k]
                lo = torch.where(kind == k, torch.full_like(kind, a), lo)
                hi = torch.where(kind == k, torch.full_like(kind, b), hi)
        return lo, hi

    def slot_token(self, kind, slot):
        span_start, _, _ = self._tables(kind.device)
        return self.t.where(slot >= 0, span_start[kind] + slot.clamp(min=0), 0)

    def forced(self, x):
        s, n, w = self.m.lay["hand"]
        return x[:, s:s + n * w].reshape(x.shape[0], n, w)[..., 39] > 0

    def is_candidate(self, kind, slot):
        """Plays and discards that name a candidate (slot below the free pick's): their cards are the candidate's,
        never picked."""
        return (((kind == PLAY) & (slot < FREE_SLOT)) | ((kind == DISCARD) & (slot < D_FREE))) & (slot >= 0)

    def _group_cards(self, x, slot, group, col):
        torch = self.t
        s, n, w = self.m.lay[group]
        if x.shape[1] < s + n * w:
            return torch.zeros(x.shape[0], MAX_HAND, dtype=torch.bool, device=x.device)
        rows = x[:, s:s + n * w].reshape(x.shape[0], n, w)
        tok = rows[torch.arange(x.shape[0], device=x.device), slot.clamp(0, n - 1)]
        return tok[:, col:col + MAX_HAND] > 0.5

    def candidate_cards(self, x, kind, slot):
        """The hand positions candidate `slot` plays or throws (B, MAX_HAND), read from its token's card columns."""
        play = self._group_cards(x, slot, "cands", CAND_CARDS)
        throw = self._group_cards(x, slot, "dcands", DCAND_CARDS)
        return self.t.where((kind == DISCARD)[:, None], throw, play)

    def refine_legal(self, x, legal):
        """Branchless, zero-GPU-sync hygiene: never spend $10 on RerollBoss when fair-copy boss_clear >= 0.85."""
        torch = self.t
        if RULES and "learner" in self.m.lay:
            ls, _, lw = self.m.lay["learner"]
            col = SCHEMA.LEARNER_BOSS_CLEAR
            if lw > col and x.shape[1] > ls + col:
                drop_rb = (x[:, ls + col] >= 0.85) & legal[:, SELECT_BLIND]
                rb_col = legal[:, REROLL_BOSS] & ~drop_rb
                legal = torch.cat([legal[:, :REROLL_BOSS], rb_col[:, None], legal[:, REROLL_BOSS + 1:]], dim=1)
        return legal

    def flat_legal_mask(self, x, legal, present):
        """Branchless, zero-GPU-sync `(B, N_FLAT)` legal mask for PolicyV2 flat `(kind, slot)` actions."""
        torch, m = self.t, self.m
        B = x.shape[0]
        ok_k = legal & m.allowed[None]
        ok_k = torch.where(ok_k.any(1, keepdim=True), ok_k, legal)
        non_slot_ok = ok_k[:, m.non_slot_kinds]
        slot_base = ok_k[:, m.flat_slot_kinds] & present[:, m.flat_slot_toks]
        flat_ok = torch.cat([non_slot_ok, slot_base], dim=1)
        base_ok = flat_ok.clone()

        gs, _, _ = m.lay["global"]
        js, jn, jw = m.lay["jokers"]
        jokers = x[:, js:js + jn * jw].reshape(B, jn, jw)
        j_pres = jokers[:, :, SCHEMA.JOKER_PRESENT] > 0.5
        n_jokers = j_pres.sum(1)
        hs_h, hn_h, hw_h = m.lay["hand"]
        hand_h = x[:, hs_h:hs_h + hn_h * hw_h].reshape(B, hn_h, hw_h)
        h_pres = hand_h[:, :, 0] > 0.5
        n_hand = h_pres.sum(1)
        cs_c, cn_c, cw_c = m.lay["consumables"]
        c_rows = x[:, cs_c:cs_c + cn_c * cw_c].reshape(B, cn_c, cw_c)
        spendable = self._spendable(x)
        joker_room = (
            torch.round(x[:, gs + SCHEMA.GLOBAL_JOKER_LEN_DIV5].float() * 5.0).long()
            < torch.round(x[:, gs + SCHEMA.GLOBAL_JOKER_SLOTS_DIV5].float() * 5.0).long()
        )
        n_cons = (c_rows[:, :, 0] > 0.5).sum(1)
        cons_room = n_cons < torch.round(x[:, gs + SCHEMA.GLOBAL_CONS_SLOTS_DIV2].float() * 2.0).long()
        can_free_slot, max_after_spend = self._swap_joker_info(x)

        # 1. SellJoker / MoveJoker / MoveCard
        a, b = m.flat_kind_span[SELL_JOKER]
        sellable = j_pres & (jokers[:, :, SCHEMA.JOKER_ETERNAL] <= 0.5)
        flat_ok[:, a:b] = flat_ok[:, a:b] & sellable

        a, b = m.flat_kind_span[MOVE_JOKER]
        flat_ok[:, a:b] = flat_ok[:, a:b] & j_pres & (n_jokers >= 2)[:, None]

        a, b = m.flat_kind_span[MOVE_CARD]
        flat_ok[:, a:b] = flat_ok[:, a:b] & h_pres & (n_hand >= 2)[:, None]

        # 2. Consumables / Shop Row / Pack
        if self._n_cons:
            a, b = m.flat_kind_span[USE_CONSUMABLE]
            usable_c = self._consumable_usable(
                x, c_rows[:, :, 1:1 + self._n_cons], c_rows[:, :, 0] > 0.5, from_slots=True
            )
            flat_ok[:, a:b] = flat_ok[:, a:b] & usable_c

            ss, sn, sw = m.lay["shop_row"]
            sr = x[:, ss:ss + sn * sw].reshape(B, sn, sw)
            cost_sr = torch.round(sr[:, :, sw - 1].float() * 5.0)
            afford_sr = (cost_sr <= 0.0) | (cost_sr <= spendable[:, None])
            j_fits = (sr[:, :, SCHEMA.ITEM_JOKER_NEG] > 0.5) | joker_room[:, None]
            j_swap = (~j_fits) & can_free_slot[:, None] & ((cost_sr <= 0.0) | (cost_sr <= max_after_spend[:, None]))
            j_ok = (sr[:, :, SCHEMA.ITEM_IS_JOKER] > 0.5) & ((j_fits & afford_sr) | j_swap)
            c_ok = (
                (sr[:, :, SCHEMA.ITEM_IS_CONS] > 0.5)
                & afford_sr
                & ((sr[:, :, SCHEMA.ITEM_JOKER_OFFSET + jw + self._n_cons] > 0.5) | cons_room[:, None])
            )
            card_ok = (sr[:, :, SCHEMA.ITEM_IS_CARD] > 0.5) & afford_sr
            a, b = m.flat_kind_span[BUY]
            flat_ok[:, a:b] = flat_ok[:, a:b] & (j_ok | c_ok | card_ok)

            sr_c_oh = sr[:, :, SCHEMA.ITEM_JOKER_OFFSET + jw:SCHEMA.ITEM_JOKER_OFFSET + jw + self._n_cons]
            usable_bau = self._consumable_usable(x, sr_c_oh, sr[:, :, SCHEMA.ITEM_IS_CONS] > 0.5, from_slots=False)
            a, b = m.flat_kind_span[BUY_AND_USE]
            flat_ok[:, a:b] = flat_ok[:, a:b] & usable_bau & afford_sr

            ps, pn, pw = m.lay["pack"]
            pk = x[:, ps:ps + pn * pw].reshape(B, pn, pw)
            pk_j_ok = (pk[:, :, SCHEMA.ITEM_IS_JOKER] > 0.5) & (
                (pk[:, :, SCHEMA.ITEM_JOKER_NEG] > 0.5) | joker_room[:, None] | can_free_slot[:, None]
            )
            pk_c_ok = self._consumable_usable(
                x, pk[:, :, SCHEMA.ITEM_JOKER_OFFSET + jw:SCHEMA.ITEM_JOKER_OFFSET + jw + self._n_cons],
                pk[:, :, SCHEMA.ITEM_IS_CONS] > 0.5, from_slots=False,
            )
            pk_card_ok = pk[:, :, SCHEMA.ITEM_IS_CARD] > 0.5
            a, b = m.flat_kind_span[PACK_CHOOSE]
            flat_ok[:, a:b] = flat_ok[:, a:b] & (pk_j_ok | pk_c_ok | pk_card_ok)

        # 3. Boosters & Vouchers
        bs, bn, bw = m.lay["boosters"]
        bo = x[:, bs:bs + bn * bw].reshape(B, bn, bw)
        cost_bo = torch.round(bo[:, :, bw - 1].float() * 5.0)
        afford_bo = (bo[:, :, 0] > 0.5) & ((cost_bo <= 0.0) | (cost_bo <= spendable[:, None]))
        a, b = m.flat_kind_span[OPEN_BOOSTER]
        flat_ok[:, a:b] = flat_ok[:, a:b] & afford_bo

        vs, vn, vw = m.lay["shop_vouchers"]
        vo = x[:, vs:vs + vn * vw].reshape(B, vn, vw)
        cost_vo = torch.round(vo[:, :, vw - 1].float() * 10.0)
        afford_vo = (vo[:, :, 0] > 0.5) & (cost_vo <= spendable[:, None])
        a, b = m.flat_kind_span[REDEEM_VOUCHER]
        flat_ok[:, a:b] = flat_ok[:, a:b] & afford_vo

        # 4. Play candidate guards (identical to refine_slot_logits)
        if "cands" in m.spans:
            cs, cn, cw = m.lay["cands"]
            if x.shape[1] >= cs + cn * cw:
                cd = x[:, cs:cs + cn * cw].reshape(B, cn, cw)
                is_cand = (cd[:, :, SCHEMA.CAND_PRESENT] > 0.5) & (cd[:, :, SCHEMA.CAND_IS_FREE] <= 0.5)
                not_allowed = is_cand & (cd[:, :, SCHEMA.CAND_NOT_ALLOWED] > 0.5)
                has_good = (is_cand & ~not_allowed).any(1)
                boss_active = x[:, gs + SCHEMA.GLOBAL_BOSS_DISABLED] <= 0.5
                eye_or_mouth = boss_active & (
                    (x[:, gs + SCHEMA.GLOBAL_BOSS_EYE] > 0.5) | (x[:, gs + SCHEMA.GLOBAL_BOSS_MOUTH] > 0.5)
                )
                j_active = j_pres & (jokers[:, :, SCHEMA.JOKER_DEBUFFED] <= 0.5)
                j_ids = m._joker_ids(jokers[:, :, SCHEMA.JOKER_ID_SCALAR], j_pres)
                ob_scaled = (
                    (j_active & (j_ids == self._j_obelisk) & (jokers[:, :, SCHEMA.JOKER_XMULT_SLOG] > 0.78)).any(1)
                    if self._j_obelisk >= 0
                    else torch.zeros(B, dtype=torch.bool, device=x.device)
                )
                has_par = (
                    (j_active & (j_ids == self._j_pareidolia)).any(1)
                    if self._j_pareidolia >= 0
                    else torch.zeros(B, dtype=torch.bool, device=x.device)
                )
                rtb_active = (
                    (j_active & (j_ids == self._j_ride_the_bus)).any(1) & (~has_par)
                    if self._j_ride_the_bus >= 0
                    else torch.zeros(B, dtype=torch.bool, device=x.device)
                )
                blue_in_hand = h_pres & (hand_h[:, :, SCHEMA.CARD_BLUE_SEAL] > 0.5)
                s0_clears = (cd[:, 0, SCHEMA.CAND_PRESENT] > 0.5) & (cd[:, 0, SCHEMA.CAND_CLEARS] > 0.5)
                s0_keeps_blue = ((cd[:, 0, CAND_CARDS:CAND_CARDS + hn_h] > 0.5) & blue_in_hand).any(1).logical_not()
                blue_clear_safe = blue_in_hand.any(1) & s0_clears & s0_keeps_blue
                block_free = (eye_or_mouth | ob_scaled | rtb_active | blue_clear_safe) if RULES else eye_or_mouth
                is_free = cd[:, :, SCHEMA.CAND_IS_FREE] > 0.5
                drop = (not_allowed | (is_free & block_free[:, None])) & has_good[:, None]
                a, b = m.flat_kind_span[PLAY]
                flat_ok[:, a:b] = flat_ok[:, a:b] & ~drop

        # Safety fallback: never produce an all-masked row (100% branchless, zero GPU syncs).
        flat_ok = torch.where(flat_ok.any(1, keepdim=True), flat_ok, base_ok)
        any_non_slot = torch.zeros_like(flat_ok)
        any_non_slot[:, :m.n_non_slot] = legal[:, m.non_slot_kinds]
        flat_ok = torch.where(flat_ok.any(1, keepdim=True), flat_ok, any_non_slot)
        any_first = torch.zeros_like(flat_ok)
        any_first[:, 0] = True
        flat_ok = torch.where(flat_ok.any(1, keepdim=True), flat_ok, any_first)
        return flat_ok

    def evaluate(self, x, legal, kind, slot, to, cards):
        """log pi(move), entropy and value for given moves (as parts)."""
        torch, m = self.t, self.m
        _, has_slot_t, has_to_t = self._tables(x.device)
        legal = self.refine_legal(x, legal)
        h, present, cls = m.encode(x)
        floor_lp = -4.199705  # ln(0.015)
        if getattr(m, "is_flat", False):
            flat_ok = self.flat_legal_mask(x, legal, present)
            fl = m.flat_logits(h, cls, flat_ok)
            flat_idx = m.ks_to_flat[kind, (slot + 1).clamp(0, MAX_HAND)]
            logp = cat_logp(torch, fl, flat_idx)
            ent = cat_entropy(torch, fl)
            has_slot = has_slot_t[kind] & (slot >= 0)
            slot_tok = self.slot_token(kind, slot)
            lp_f = torch.log_softmax(fl, dim=-1)
            mf = flat_ok.float()
            nf = mf.sum(-1)
            def_f = torch.relu(floor_lp - lp_f).masked_fill(~flat_ok, 0.0)
            self.last_uni_ce = torch.where(nf > 1.5, def_f.sum(-1) / nf.clamp_min(1.0), torch.zeros_like(nf))
        else:
            kl = m.kind_logits(cls, legal)
            logp = cat_logp(torch, kl, kind)
            ent = cat_entropy(torch, kl)
            sl, sok = m.slot_logits(h, present, cls, kind)
            sl, sok = self.refine_slot_logits(x, kind, sl, sok)
            has_slot = has_slot_t[kind] & sok.any(1)
            slot_tok = self.slot_token(kind, slot)
            logp = logp + torch.where(has_slot, cat_logp(torch, sl, slot_tok), 0.0)
            ent = ent + torch.where(has_slot, cat_entropy(torch, sl), 0.0)
            # Branchless clamped probability-floor penalty (used when --shop-uni-coef > 0):
            # zero gradient once a legal action reaches >= 1.5%, non-vanishing lift ONLY on collapsed < 1.5% actions.
            lp_k_all = torch.log_softmax(kl, dim=-1)
            mk = legal.float()
            nk = mk.sum(-1)
            def_k = torch.relu(floor_lp - lp_k_all).masked_fill(~legal, 0.0)
            uni_k = torch.where(nk > 1.5, def_k.sum(-1) / nk.clamp_min(1.0), torch.zeros_like(nk))
            lp_s_all = torch.log_softmax(sl, dim=-1)
            ms = sok.float()
            ns = ms.sum(-1)
            def_s = torch.relu(floor_lp - lp_s_all).masked_fill(~sok, 0.0)
            uni_s = torch.where(has_slot & (ns > 1.5), def_s.sum(-1) / ns.clamp_min(1.0), torch.zeros_like(ns))
            self.last_uni_ce = uni_k + uni_s
        tl, tok = m.to_logits(h, present, cls, kind, slot_tok)
        has_to = has_to_t[kind] & tok.any(1)
        to_tok = self.slot_token(kind, to)
        logp = logp + torch.where(has_to, cat_logp(torch, tl, to_tok), 0.0)
        ent = ent + torch.where(has_to, cat_entropy(torch, tl), 0.0)
        lo, hi = self.lo_hi(kind, x, slot)
        has_cards = (hi > 0) & ~(self.is_candidate(kind, slot) & has_slot)
        cl, here = m.card_logits(h, present, cls, kind, slot_tok, self.forced(x) & has_cards[:, None])
        cl, here = self.refine_card_logits(x, kind, slot, cl, here)
        has_cards = has_cards & here.any(1)
        logp = logp + torch.where(has_cards, self._cards_logp(torch, cl, here, cards, lo, hi), 0.0)
        ent = ent + torch.where(has_cards, self._cards_entropy(torch, cl, here), 0.0)
        self.last_cls = cls
        return logp, ent, m.value(cls.detach() if self.value_detached else cls)

    def act(self, x, legal, greedy: bool = False, skip_value: bool = False):
        """Moves for a batch of positions (as parts), with their log-probabilities and the value."""
        torch, m = self.t, self.m
        span_start, has_slot_t, has_to_t = self._tables(x.device)
        legal = self.refine_legal(x, legal)
        h, present, cls = m.encode(x)
        if getattr(m, "is_flat", False):
            flat_ok = self.flat_legal_mask(x, legal, present)
            fl = m.flat_logits(h, cls, flat_ok)
            flat_idx = fl.argmax(1) if greedy else torch.distributions.Categorical(logits=fl).sample()
            kind = m.flat_kind[flat_idx]
            slot = m.flat_slot[flat_idx]
            has_slot = m.flat_is_slot[flat_idx]
            slot_tok = self.slot_token(kind, slot)
            logp = cat_logp(torch, fl, flat_idx)
        else:
            kl = m.kind_logits(cls, legal)
            kind = kl.argmax(1) if greedy else torch.distributions.Categorical(logits=kl).sample()
            sl, sok = m.slot_logits(h, present, cls, kind)
            sl, sok = self.refine_slot_logits(x, kind, sl, sok)
            has_slot = has_slot_t[kind] & sok.any(1)
            st = sl.argmax(1) if greedy else torch.distributions.Categorical(logits=sl).sample()
            st = torch.where(has_slot, st, 0)
            slot = torch.where(has_slot, st - span_start[kind], -1)
            slot_tok = self.slot_token(kind, slot)
            logp = cat_logp(torch, kl, kind)
            logp = logp + torch.where(has_slot, cat_logp(torch, sl, slot_tok), 0.0)
        tl, tok = m.to_logits(h, present, cls, kind, slot_tok)
        has_to = has_to_t[kind] & tok.any(1)
        tt = tl.argmax(1) if greedy else torch.distributions.Categorical(logits=tl).sample()
        to = torch.where(has_to, tt - span_start[kind], -1)
        lo, hi = self.lo_hi(kind, x, slot)
        cand = self.is_candidate(kind, slot) & has_slot
        has_cards = (hi > 0) & ~cand
        cl, here = m.card_logits(h, present, cls, kind, slot_tok, self.forced(x) & has_cards[:, None])
        cl, here = self.refine_card_logits(x, kind, slot, cl, here)
        has_cards = has_cards & here.any(1)
        cards = sample_cards(torch, cl, here & has_cards[:, None], lo, hi, greedy) & has_cards[:, None]
        cards = torch.where(cand[:, None], self.candidate_cards(x, kind, slot), cards)
        to_tok = self.slot_token(kind, to)
        logp = logp + torch.where(has_to, cat_logp(torch, tl, to_tok), 0.0)
        logp = logp + torch.where(has_cards, self._cards_logp(torch, cl, here, cards, lo, hi), 0.0)
        v = None if skip_value else m.value(cls)
        return kind, slot, to, cards, logp, v


# ---------------------------------------------------------------------------------------------- saving
# The network's input layout's version (B, lab #38): 2 from 46680c3, the hand's computed features first in each hand
# token. A checkpoint of an older version would load with its hand inputs scrambled, so it is refused.
LAYOUT_VERSION = 4  # 3: lab #38's play candidates ("cands"); 4: the discard candidates ("dcands"; each moved the
# global token's group embedding)


def replace_file(tmp: Path, path: Path) -> None:
    """A Windows reader can briefly block an atomic rename on a WSL mount."""
    for delay in (0.02, 0.05, 0.1, 0.2, 0.4):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(tmp, path)  # A persistent failure must surface for checkpoints and final reports.


def save(torch, path: Path, model, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"cfg": model.cfg, "model": model.state_dict(), "layout": dict(model.lay),
                "layout_version": LAYOUT_VERSION, **(extra or {})}, tmp)
    replace_file(tmp, path)


def load_model(torch, path: Path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    upgraded = ck.get("layout_version") == 3 and LAYOUT_VERSION == 4
    if upgraded:
        # A layout-3 checkpoint (smoke-2's, before the discard candidates) loads with them hidden: it plays as it
        # did (lab #38; `upgrade_v3`).
        ck["cfg"] = {**ck["cfg"], "discards": False}
    elif ck.get("layout_version") != LAYOUT_VERSION:
        raise SystemExit(f"{path}: input layout version {ck.get('layout_version')}, this code reads {LAYOUT_VERSION} "
                         "(the inputs moved: v2 the hand's features, v3 the play candidates, v4 the discard "
                         "candidates): it would load with its "
                         "inputs scrambled; train afresh")
    cfg = dict(ck["cfg"])
    cfg.setdefault("effects", False)  # older checkpoints trained without fixed item-effect projections
    cfg.setdefault("full_actions", False)  # older checkpoints masked BuyAndUse and RerollBoss
    cfg.setdefault("no_move_card", False)  # older checkpoints allowed MoveCard
    cfg.setdefault("stage_head", False)  # older checkpoints had no 25-way ending-stage aux head
    cfg.setdefault("arch", "v1")  # v1: legacy CLS + factored kind/slot; v2: 5-global + QK-Norm/SwiGLU + flat pointer
    model = build_model(torch, **cfg).to(device)
    if upgraded:
        upgrade_v3(torch, ck, model)
    check_growth(ck.get("layout", {}), dict(model.lay))
    load_widened(torch, model, ck["model"])
    return model, ck


def upgrade_v3(torch, ck: dict, model) -> None:
    """Layout 3 to 4 (lab #38: smoke-2's checkpoints on the code with discard candidates), in place. Layout 4 adds
    the "dcands" group: a projection of its own (new weights, never used while the discard candidates are hidden)
    and a row of the group embedding at dcands' place, which moves the global token's row one on. So the saved
    group embedding gets a zero row there; the optimiser's state is moved to the new places of the same parameters
    by name, with the same row inserted in Adam's moments. With the discard tokens hidden (never present) the
    network computes what it computed (`scripts/preflight.py`'s `upgrade` check replays a checkpoint's evaluation
    seed by seed)."""
    gi = GROUPS.index("dcands")

    def grow(w):
        return torch.cat([w[:gi], torch.zeros_like(w[:1]), w[gi:]], 0)

    ck["model"] = dict(ck["model"])
    ck["model"]["group_emb.weight"] = grow(ck["model"]["group_emb.weight"])
    own = model.state_dict()
    for k in own:
        if k.startswith("proj.dcands."):
            ck["model"][k] = own[k].clone()  # the new projection keeps its fresh start
    lay = dict(ck.get("layout") or {})
    lay["dcands"] = tuple(model.lay["dcands"])
    ck["layout"] = lay
    if "opt" in ck:
        new_names = [n for n, _ in model.named_parameters()]
        old_names = [n for n in new_names if not n.startswith("proj.dcands.")]
        opt = ck["opt"]
        state = {}
        for i, st in opt["state"].items():
            name = old_names[int(i)]
            st = dict(st)
            if name == "group_emb.weight":
                st = {k: grow(v) if torch.is_tensor(v) and v.dim() == 2 else v for k, v in st.items()}
            state[new_names.index(name)] = st
        shapes = dict((n, tuple(q.shape)) for n, q in model.named_parameters())
        for i, st in state.items():
            for k, v in st.items():
                if torch.is_tensor(v) and v.dim() > 0 and tuple(v.shape) != shapes[new_names[i]]:
                    raise ValueError(f"upgrade_v3: {new_names[i]}'s {k} is {tuple(v.shape)}, the parameter "
                                     f"{shapes[new_names[i]]}")  # B's nit: two swapped parameters would show here
        groups = [dict(g, params=list(range(len(new_names)))) for g in opt["param_groups"]]
        if len(groups) != 1:
            raise ValueError("upgrade_v3: one parameter group expected")
        ck["opt"] = {"state": state, "param_groups": groups}
    ck["layout_version"] = LAYOUT_VERSION
    ck["upgraded_from"] = 3


def check_growth(saved: dict, now: dict) -> None:
    """The layouts a widened load may join (B, lab #38): every saved part still there with as many slots; a part's
    width may grow (at its end), but in the global token only its last part may (the parts are joined end to end
    there, so a growth anywhere else lands mid-input); no part may be new unless it comes last."""
    for name, (_, n, w) in saved.items():
        if name not in now:
            raise ValueError(f"layout: part {name!r} is gone")
        _, n2, w2 = now[name]
        if n2 != n or w2 < w:
            raise ValueError(f"layout: part {name!r} changed from {n} x {w} to {n2} x {w2}")
        if w2 > w and name in GLOBAL_PARTS and name != GLOBAL_PARTS[-1]:
            raise ValueError(f"layout: {name!r} grew inside the global token (only {GLOBAL_PARTS[-1]!r} may)")
    new = [p for p in now if p not in saved]
    if saved and any(p in GLOBAL_PARTS[:-1] or p in GROUPS for p in new):
        raise ValueError(f"layout: new parts {new} not at the end")


def load_widened(torch, model, saved: dict) -> list[str]:
    """Load saved weights into a model whose inputs may since have grown (B, lab #38: an input switched on later
    loads into a checkpoint without a restart). A weight whose shape grew keeps its saved values in the leading
    rows and columns, the rest zero: a new input column then changes nothing until its weights move, and a new
    output row starts at 0. This is right only for growth at the END of each projection's input: in the global token
    only the last part (the learner block) may grow; a token may grow at the end of its own columns (its computed
    features come first). `check_growth` refuses any other change. Returns the names widened."""
    own = model.state_dict()
    widened = []
    for k, w in saved.items():
        if k in own and own[k].shape != w.shape:
            if own[k].dim() != w.dim() or any(n < o for n, o in zip(own[k].shape, w.shape)):
                raise ValueError(f"{k}: saved {tuple(w.shape)} can't widen to {tuple(own[k].shape)}")
            new = torch.zeros_like(own[k])
            new[tuple(slice(0, n) for n in w.shape)] = w
            saved = {**saved, k: new}
            widened.append(k)
    # Zero-initialized residual projections added in newer code (e.g. per-token shop_prev_proj)
    # load seamlessly into older checkpoints with bit-identical initial outputs.
    for k in ("shop_prev_proj.weight", "priv_mlp.0.weight", "priv_mlp.0.bias", "priv_mlp.2.weight", "priv_mlp.2.bias"):
        if k in own and k not in saved:
            saved = {**saved, k: own[k].clone()}
            widened.append(k)
    model.load_state_dict(saved)
    return widened


def device_of(torch, cpu: bool):
    return torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")


# bf16 on the GPU only when asked (--bf16): bf16 rounding can flip near-tied choices between acting and
# learning (blowing up PPO ratios), so from Stage 0 (lab #38) the network runs in float32 with TF32 matrix products.
BF16 = {"on": False}


def autocast(torch, device):
    if device.type == "cuda" and BF16["on"]:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    import contextlib

    return contextlib.nullcontext()


def fast_float32(torch, a) -> None:
    """float32 with TF32 matrix products (the default), or bf16 autocast with --bf16."""
    BF16["on"] = bool(getattr(a, "bf16", False))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    replace_file(tmp, path)


# ---------------------------------------------------------------------------------------------- imitation
def load_moves(folder: Path | str, max_runs: int | None):
    import train_value as tv

    raw = str(folder)
    folders = [Path(p.strip()).expanduser() for p in raw.split(",") if p.strip()]
    for f in folders:
        if not (f / "manifest.json").exists():
            raise SystemExit(f"{f} has no finished recording of the teacher's moves: run make teacher-moves first.")
    data = tv.load_data(folders, max_runs)
    if data.manifest.get("input") not in ("screen", "policy"):
        raise SystemExit(f"{folders[0]} is not a recording of moves (baseline --record-moves or --record-policy).")
    mov_parts = []
    for k, f in enumerate(folders):
        n_k = int((data.source == k).sum())
        chunks = sorted(p.name[: -len("-ptr.npy")] for p in f.glob("chunk-*-ptr.npy"))
        m_k = np.concatenate([np.load(f / f"{c}-mov.npy") for c in chunks])[:n_k]
        mov_parts.append(m_k)
    mov = np.concatenate(mov_parts, axis=0) if len(mov_parts) > 1 else mov_parts[0]
    assert len(mov) == data.rows, f"moves ({len(mov)}) != rows ({data.rows})"
    return data, mov


def match_candidate_slots(torch, model, x, kind, slot, cards):
    """Map PLAY/DISCARD free-pick targets onto matching candidate slots (0..PLAY_CANDS-1 / 0..DISCARD_CANDS-1)
    whenever `x` carries candidate tokens whose card bitmask matches `cards` exactly."""
    out = slot
    for k_id, group, n_cands, col, free_s in (
        (PLAY, "cands", PLAY_CANDS, CAND_CARDS, FREE_SLOT),
        (DISCARD, "dcands", DISCARD_CANDS, DCAND_CARDS, D_FREE),
    ):
        if k_id == DISCARD and not getattr(model, "discards", True):
            continue
        s, n, w = model.lay[group]
        if x.shape[1] < s + n * w:
            continue
        is_k = (kind == k_id) & (out == free_s)
        if not bool(is_k.any().item()):
            continue
        rows = x[:, s:s + n * w].reshape(x.shape[0], n, w)[:, :n_cands]
        present = rows[..., 0] > 0.5
        cand_cards = rows[..., col:col + MAX_HAND] > 0.5
        eq = present & (cand_cards == cards[:, None, :]).all(-1)
        any_eq = eq.any(1)
        best_c = eq.long().argmax(1)
        out = torch.where(is_k & any_eq, best_c, out)
    return out


def returns(lab: np.ndarray, gamma: float) -> np.ndarray:
    """What each recorded position went on to earn in its run (the PPO rewards: blinds beaten, the win)."""
    from train_value import END_STAGE, RUN, STAGE, WON

    g = np.zeros(len(lab), np.float32)
    run, stage = lab[:, RUN], lab[:, STAGE]
    nxt = 0.0
    for i in range(len(lab) - 1, -1, -1):
        last = i == len(lab) - 1 or run[i + 1] != run[i]
        if last:
            r = (lab[i, END_STAGE] - stage[i]) * BLIND_REWARD + lab[i, WON] * WIN_REWARD
            nxt = r
        else:
            nxt = (stage[i + 1] - stage[i]) * BLIND_REWARD + gamma * nxt
        g[i] = nxt
    return g


def imitate(a) -> dict:
    torch = need_torch()
    fast_float32(torch, a)
    import train_value as tv

    t0 = time.time()
    torch.manual_seed(a.seed)
    device = device_of(torch, a.cpu)
    data, mov = load_moves(a.data, a.max_runs)
    keep = ~np.isin(mov[:, 0], NEVER)
    if data.manifest.get("input") == "policy":
        # Env(auto=True) always auto-steps CashOut; drop it from imitation so 100% of capacity goes to real decisions.
        keep &= mov[:, 0] != CASH_OUT
    part = tv.split(data.lab[:, tv.RUN])
    train_rows = np.flatnonzero(keep & (part == 0))
    judge_rows = np.flatnonzero(keep & (part != 0))
    if not len(train_rows) or not len(judge_rows):
        raise SystemExit("Too few runs to keep some apart.")
    parts = to_parts(mov[:, 0], mov[:, 1])
    legal = ((mov[:, 2:3] >> np.arange(N_KINDS)[None, :]) & 1).astype(bool)
    won_np = data.lab[:, tv.WON].astype(np.float32)
    depth_np = (np.maximum(data.lab[:, tv.END_STAGE] - data.lab[:, tv.STAGE], 0.0) * W_BLIND).astype(np.float32)
    # Keep large sparse datasets in CPU RAM so VRAM stays dedicated to model weights and activations.
    sparse_bytes = data.idx.nbytes + data.val.nbytes + data.ptr.nbytes
    if device.type == "cuda" and sparse_bytes > 1_500_000_000:
        b = tv.Batches(torch, data, torch.device("cpu"))
        b.device = device
    else:
        b = tv.Batches(torch, data, device)
    store_dev = b.store
    T = lambda v: torch.from_numpy(v).to(store_dev)
    kind_t, slot_t, to_t = T(parts["kind"]), T(parts["slot"]), T(parts["to"])
    cards_t, legal_t = T(parts["cards"]), T(legal)
    won_t, depth_t = T(won_np), T(depth_np)
    discards = not getattr(a, "no_discard_cands", False)
    effects = not getattr(a, "no_effects", False)
    model = build_model(torch, a.width, a.layers, a.heads, a.width * 3,
                        discards=discards, effects=effects).to(device)
    pp = Parts(torch, model)
    micro = a.micro if getattr(a, "micro", 0) and a.micro < a.batch else a.batch
    win_weight = float(getattr(a, "win_weight", 1.0))
    if getattr(a, "compile", False) and device.type == "cuda":
        t_c = time.time()
        sample_x = b.x(torch.from_numpy(train_rows[:micro]).to(store_dev))
        how = compile_encode(torch, model, device, sample_x, micro)
        print(f"The network: {how} ({time.time() - t_c:.0f} s).", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    per_epoch = max(1, math.ceil(len(train_rows) / a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * per_epoch, pct_start=0.05)
    gen = torch.Generator().manual_seed(a.seed)
    tr = torch.from_numpy(train_rows).to(store_dev)
    ju = torch.from_numpy(judge_rows[:a.judge_rows]).to(store_dev)
    print(f"Imitating {len(train_rows):,} teacher moves ({len(judge_rows):,} kept apart, input={data.manifest.get('input')}) "
          f"on {device}; {sum(p.numel() for p in model.parameters()):,} weights "
          f"(batch={a.batch}, micro={micro}, win_w={win_weight:.2f}).", flush=True)

    def judge():
        model.eval()
        tot = n = right = right_kind = 0.0
        play_n = play_c = disc_n = disc_c = 0.0
        with torch.no_grad():
            for k in range(0, len(ju), micro):
                rows = ju[k:k + micro]
                x = b.x(rows)
                leg = legal_t[rows].to(device)
                ki = kind_t[rows].to(device)
                si = slot_t[rows].to(device)
                ti = to_t[rows].to(device)
                ci = cards_t[rows].to(device)
                si_m = match_candidate_slots(torch, model, x, ki, si, ci)
                play_n += float((ki == PLAY).sum())
                play_c += float(((ki == PLAY) & (si_m < FREE_SLOT)).sum())
                disc_n += float((ki == DISCARD).sum())
                disc_c += float(((ki == DISCARD) & (si_m < D_FREE)).sum())
                with autocast(torch, device):
                    lp, _, _ = pp.evaluate(x, leg, ki, si_m, ti, ci)
                    kind, slot, to, cards, _, _ = pp.act(x, leg, greedy=True)
                same = (kind == ki) & (slot == si_m) & (to == ti) & (cards == ci).all(1)
                tot += float(-lp.sum())
                n += len(rows)
                right += float(same.sum())
                right_kind += float((kind == ki).sum())
        model.train()
        pm = play_c / max(play_n, 1.0)
        dm = disc_c / max(disc_n, 1.0)
        return tot / max(n, 1), right / max(n, 1), right_kind / max(n, 1), pm, dm

    history = []
    best = (math.inf, None)
    step = 0
    total_steps = a.epochs * per_epoch
    im_dir = Path(a.out).with_suffix("")
    im_log = im_dir / "imitate_log.jsonl"
    im_dir.mkdir(parents=True, exist_ok=True)
    with open(im_log, "w") as fh:
        fh.write(json.dumps({
            "event": "meta", "total_steps": total_steps, "total_epochs": a.epochs,
            "weights": sum(p.numel() for p in model.parameters()),
            "train_moves": len(train_rows), "judge_moves": len(judge_rows),
            "batch": a.batch, "micro": micro, "win_weight": win_weight,
        }) + "\n")
    for epoch in range(a.epochs):
        t_ep = time.time()
        perm = tr[torch.randperm(len(tr), generator=gen).to(store_dev)]
        run_loss = seen = 0.0
        for k in range(0, len(perm), a.batch):
            batch_rows = perm[k:k + a.batch]
            opt.zero_grad(set_to_none=True)
            b_loss = 0.0
            bn = len(batch_rows)
            for c in range(0, bn, micro):
                rows = batch_rows[c:c + micro]
                w_chunk = len(rows) / bn
                x = b.x(rows)
                leg = legal_t[rows].to(device)
                ki = kind_t[rows].to(device)
                si = slot_t[rows].to(device)
                ti = to_t[rows].to(device)
                ci = cards_t[rows].to(device)
                si_m = match_candidate_slots(torch, model, x, ki, si, ci)
                wt = won_t[rows].to(device)
                dt = depth_t[rows].to(device)
                with autocast(torch, device):
                    lp, _, v = pp.evaluate(x, leg, ki, si_m, ti, ci)
                # (A teacher move the network can't express, say a slot it doesn't see, would swamp the batch: capped.)
                if win_weight != 1.0:
                    row_w = torch.where(wt > 0.5, torch.full_like(wt, win_weight), torch.ones_like(wt))
                    p_loss = (-lp.clamp(min=-30) * row_w).sum() / row_w.sum().clamp(min=1.0)
                else:
                    p_loss = -lp.clamp(min=-30).mean()
                v_loss = ((v[:, WIN] - wt) ** 2 + (v[:, DEPTH] - dt) ** 2).mean()
                loss = p_loss + a.value_coef * v_loss
                (loss * w_chunk).backward()
                b_loss += float(loss.detach()) * w_chunk
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run_loss += b_loss * bn
            seen += bn
            if step % a.report_every == 0:
                rate = seen / max(time.time() - t_ep, 1e-6)
                avg_l = run_loss / seen
                print(f"  ep {epoch + 1} step {step}/{total_steps}: loss {avg_l:.4f} "
                      f"({rate:,.0f} moves/s)", flush=True)
                with open(im_log, "a") as fh:
                    fh.write(json.dumps({
                        "event": "step", "epoch": epoch + 1, "step": step, "total_steps": total_steps,
                        "loss": round(avg_l, 5), "moves_per_s": round(rate, 1),
                    }) + "\n")
        jl, acc, kacc, pm, dm = judge()
        ep_row = {"epoch": epoch + 1, "train_loss": round(run_loss / max(seen, 1), 5),
                  "judge_nll": round(jl, 5), "same_move": round(acc, 4), "same_kind": round(kacc, 4),
                  "play_cand_match": round(pm, 4), "discard_cand_match": round(dm, 4)}
        history.append(ep_row)
        with open(im_log, "a") as fh:
            fh.write(json.dumps({"event": "epoch", **ep_row, "seconds": round(time.time() - t_ep, 1)}) + "\n")
        print(f"epoch {epoch + 1}: judged -log p {jl:.4f}, same move {acc:.1%} (kind {kacc:.1%}), "
              f"cand match play={pm:.1%}/disc={dm:.1%} ({time.time() - t_ep:.0f}s)", flush=True)
        if jl < best[0]:
            best = (jl, {k2: v2.detach().clone() for k2, v2 in model.state_dict().items()})
    model.load_state_dict(best[1])
    save(torch, Path(a.out), model, {"kind": "imitate", "data": str(a.data)})
    report = {"kind": "imitate", "data": shown(a.data), "moves": int(keep.sum()), "train_moves": len(train_rows),
              "judge_moves": len(judge_rows), "weights": sum(p.numel() for p in model.parameters()),
              "cfg": model.cfg, "history": history, "device": str(device), "seconds": round(time.time() - t0, 1),
              "model": str(a.out)}
    if a.report:
        write_json(Path(a.report), report)
    return report


# ---------------------------------------------------------------------------------------------- playing
def stake_label(stakes):
    names = ("White", "Red", "Green", "Black", "Blue", "Purple", "Orange", "Gold")
    return " / ".join(names[s - 1] for s in stakes) + " Stake"


class Watch:
    """Live numbers and runs to replay for make watch (the baseline job's files and names)."""

    def __init__(self, folder: Path | None, bot: str, target: int | None = None, threads: int = 0,
                 stakes=(1,)):
        self.dir = folder
        self.stakes = stakes
        self.progress_locked = False
        self.bot, self.target, self.threads = bot, target, threads
        self.history: list = []
        self.last = 0.0
        if folder:
            (folder / "samples").mkdir(parents=True, exist_ok=True)
            for p in (folder / "samples").glob("typical-*.json"):
                p.unlink()

    def sample(self, seed: str, moves: list, won: bool, ante: int, stage: int) -> None:
        if not self.dir:
            return
        result = "won the run" if won else f"lost at ante {ante}"
        body = {"seed": seed, "bot": self.bot, "source": "train", "pick": "typical", "run": 0,
                "label": f"a run by the {self.bot}", "result": result, "won": won, "ante": 9 if won else ante,
                "stage": stage, "closeness": 1.0 if won else 0.0, "best_hand": 0, "moves": moves}
        ms = int(time.time() * 1000)
        write_json(self.dir / "samples" / f"typical-{ms:015d}.json", body)
        files = sorted((self.dir / "samples").glob("typical-*.json"))
        for p in files[:-40]:
            p.unlink(missing_ok=True)

    def report(self, stats: dict, done: bool = False, extra=None) -> None:
        """Write progress.json (at most once a second unless done); `extra` is a dict or a function making one."""
        if not self.dir or (time.time() - self.last < 1.0 and not done):
            return
        self.last = time.time()
        if callable(extra):
            extra = extra()
        body = progress_body(stats, self.bot, self.target, self.threads, done, self.history, extra, self.stakes)
        try:
            write_json(self.dir / "progress.json", body)
            self.progress_locked = False
        except PermissionError:
            if not self.progress_locked:
                print("Could not refresh progress.json. Continuing without this viewer update.",
                      file=sys.stderr, flush=True)
            self.progress_locked = True


def progress_body(stats: dict, bot: str, target, threads: int, done: bool, history: list, extra=None,
                  stakes=(1,)) -> dict:
    runs, wins = stats["runs"], stats["wins"]
    ante_hist = stats["ante_hist"]
    lo, hi = wilson(wins, runs)
    mean = sum((i + 1) * n for i, n in enumerate(ante_hist)) / max(runs, 1)
    body = {"kind": "baseline", "bot": bot, "deck": "Red Deck", "stake": stake_label(stakes), "done": done,
            "updated": time.time(), "elapsed": stats["elapsed"], "threads": threads, "target": target or runs,
            "runs": runs, "rate": stats["rate"], "moves": stats["moves"], "wins": wins,
            "win_rate": wins / max(runs, 1), "win_ci": [lo, hi], "mean_ante": mean, "ante_hist": ante_hist,
            "per_run": {"moves": stats["moves"] / max(runs, 1)}, "history": history}
    return {**body, **(extra or {})}


def ended_stage(blinds: int, ante: int) -> int:
    """The blind a lost run ended at (0 to 23): blinds beaten, or the ante's first blind if more were skipped."""
    a = min(max(ante, 1), 8)
    return int(min(max(blinds, (a - 1) * 3), a * 3 - 1))


def evaluation_stage(end: dict, blinds: int) -> int:
    """Use the actual lost blind even when earlier blinds were skipped."""
    if end["won"]:
        return 24
    if end["lost_to"] in (CUT, "unknown", ""):
        return ended_stage(blinds, end["ante"])
    slot = {"Small Blind": 0, "Big Blind": 1}.get(end["lost_to"], 2)
    return (min(max(end["ante"], 1), 8) - 1) * 3 + slot


class Guard:
    """Keeps a run from going round in circles: a kind of move the game just refused is put aside until a move
    goes through, and so is reordering after FREE_STREAK reorders in a row. (The network sees the narrower list
    of kinds, so what it learns matches what it could choose.)"""

    def __init__(self, n: int, skips: bool = True, shop_cap: int = 0, full_actions: bool = False,
                 no_move_card: bool = False):
        self.free = np.zeros(n, np.int64)
        self.blocked = np.zeros((n, N_KINDS), bool)
        self.allowed = np.ones(N_KINDS, bool)
        self.allowed[list(NEVER_FULL if full_actions else NEVER)] = False
        if no_move_card:
            self.allowed[MOVE_CARD] = False
        # Stage 0 (lab #38): blind skips off (a skip's tag is a reward the learner could farm), and a cap on moves in
        # one shop, its packs included, after which only leaving is offered (with time counted by blinds, a shop's moves
        # are otherwise free).
        self.skips = skips
        self.shop_cap = shop_cap
        self.full_actions = bool(full_actions)
        self.no_move_card = bool(no_move_card)
        self.shop_moves = np.zeros(n, np.int64)

    @staticmethod
    def in_shop(legal: np.ndarray) -> np.ndarray:
        """Shop and pack states (where leaving the shop or skipping a pack is a move)."""
        return legal[:, LEAVE_SHOP] | legal[:, PACK_SKIP]

    def mask(self, legal: np.ndarray) -> np.ndarray:
        out = legal & ~self.blocked
        out[self.free >= FREE_STREAK] &= ~np.isin(np.arange(N_KINDS), FREE)
        if self.no_move_card:
            out[:, MOVE_CARD] = False
        if not self.skips:
            out[:, SKIP_BLIND] &= ~legal[:, SELECT_BLIND]
        if self.shop_cap:
            capped = (self.shop_moves >= self.shop_cap) & self.in_shop(legal)
            if capped.any():
                leave = np.zeros(N_KINDS, bool)
                leave[[LEAVE_SHOP, PACK_SKIP]] = True
                out[capped] &= leave
        none_left = ~(out & self.allowed).any(1)
        out[none_left] = legal[none_left]
        return out

    def after(self, kinds: np.ndarray, refused: np.ndarray, ended: np.ndarray) -> None:
        rows = np.flatnonzero(refused)
        self.blocked[rows, kinds[rows]] = True
        went = ~refused
        self.blocked[went] = False
        self.free = np.where(went, np.where(np.isin(kinds, FREE), self.free + 1, 0), self.free)
        self.free[ended] = 0
        self.blocked[ended] = False

    def count_shop(self, legal: np.ndarray, ended: np.ndarray) -> None:
        """After a move from a state with these legal kinds: count it if it was made in a shop or pack."""
        self.shop_moves = np.where(self.in_shop(legal) & ~ended, self.shop_moves + 1, 0)


def depth_potential(high_pos, depth_power: float = 1.0):
    """High-water-mark blind potential: linear `W_BLIND * pos` at depth_power=1.0, or normalized convex
    `W_BLIND * 24 * (pos / 24)^p` for `depth_power > 1.0` (pays more for Ante 6-8 400k scaling blinds)."""
    if abs(float(depth_power) - 1.0) < 1e-9:
        return W_BLIND * high_pos
    frac = np.maximum(0.0, np.asarray(high_pos, dtype=np.float64) / 24.0)
    return (W_BLIND * 24.0) * (frac ** float(depth_power))


def shaped(high, phi, position, progress, cleared, done, won, gamma_blind: float, depth_power: float = 1.0):
    """One step's reward under the potential (lab #38): the win, plus g * Phi(after) - Phi(before), where Phi is
    `depth_potential(high_water_mark, depth_power)` plus `W_SCORE` x the round's progress, kept at the run's end,
    and g is `gamma_blind` on a transition that ends a blind or the run, 1 on every other. Returns (reward, g,
    the high-water mark after, Phi after); the caller zeroes the last two for runs that ended."""
    high_now = np.maximum(high, position)
    phi_now = depth_potential(high_now, depth_power) + W_SCORE * progress
    g = np.where(cleared | done, gamma_blind, 1.0)
    return won * WIN_REWARD + g * phi_now - phi, g, high_now, phi_now


class Spread:
    """Each value head's running spread (the root mean square of its returns, an average that forgets slowly), so
    each head learns targets of about unit size however small the returns are (S, lab #38: at the start the value
    loss read 0.0000). When a spread changes, the head's last layer is rescaled so its outputs in returns stay as
    they were (PopArt's step, without a mean)."""

    def __init__(self, n: int = N_VALUES, decay: float = 0.99, floor: tuple = (0.05, 0.005),
                 state: dict | None = None):
        # Each head's floor near its reward's own scale (B, lab #38): with the win head at a tiny floor until the
        # first win, a won run's normalised target was about 300 and its loss took the policy's step.
        self.decay, self.floors = decay, tuple(floor)
        st = state if isinstance(state, dict) else {}
        self.ms = list(st.get("ms", [0.0] * n))
        self.batches = int(st.get("batches", 0))

    def sigma(self) -> list[float]:
        # The average corrected for its start at zero (as Adam's), so the first batches are read at their own size.
        corr = 1.0 - self.decay ** self.batches if self.batches else 1.0
        return [max(math.sqrt(m / corr), self.floors[h]) if self.batches else 1.0 for h, m in enumerate(self.ms)]

    def update(self, torch, model, returns) -> None:
        """Fold this batch's returns (T, N, N_VALUES) in, and keep the heads' outputs in returns unchanged."""
        old = self.sigma()
        for h in range(len(self.ms)):
            self.ms[h] = self.decay * self.ms[h] + (1 - self.decay) * float((returns[..., h] ** 2).mean())
        self.batches += 1
        new = self.sigma()
        last = model.value_head[-1]
        with torch.no_grad():
            for h in range(len(new)):
                last.weight[h] *= old[h] / new[h]
                last.bias[h] *= old[h] / new[h]

    def state(self) -> dict:
        return {"ms": list(self.ms), "batches": self.batches}


def next_beta(beta: float, prev: dict | None, ev: dict) -> tuple[float, str]:
    """The depth head's weight after an evaluation (B's rule, lab #38): 1 while the win rate is under 20%, falling to
    0 at 100%; it only steps down, and a step is undone when the win rate fell from the previous evaluation by
    more than 2 paired standard errors (same seeds, run by run)."""
    win = ev["win_rate"]
    target = 1.0 if win < 0.2 else max(0.0, (1.0 - win) / 0.8)
    # An undone step is held until the win rate passes its level at that step by 2 SE (B: no oscillation).
    hold = (prev or {}).get("hold")
    if hold and win < hold["win"] + 2 * hold["se"]:
        ev["hold"] = hold
        return beta, ""
    if prev and prev.get("run_stages") and ev.get("run_stages"):
        a, b = prev["run_stages"], ev["run_stages"]
        n = min(len(a), len(b))
        lost = sum(1 for i in range(n) if a[i] == "Y" and b[i] != "Y")
        gained = sum(1 for i in range(n) if b[i] == "Y" and a[i] != "Y")
        d = (gained - lost) / max(n, 1)
        se = math.sqrt(max((gained + lost) / max(n, 1) - d * d, 0.0) / max(n, 1))
        if se > 0 and d < -2 * se and prev.get("beta_before") is not None:
            ev["hold"] = {"win": prev["win_rate"], "se": se}
            return prev["beta_before"], f"win rate fell {d:+.2%} (paired SE {se:.2%}): beta back to {prev['beta_before']}"
    return min(beta, target), ""


def new_stats() -> dict:
    return {"runs": 0, "wins": 0, "moves": 0, "ante_hist": [0] * 9, "elapsed": 0.0, "rate": 0.0}


def new_totals() -> dict:
    return {"runs": 0, "wins": 0, "ante_hist": [0] * 9, "moves": 0, "refused": 0, "rerolls": 0, "skips": 0,
            "packs": 0, "vouchers": 0, "blinds_beaten": 0, "money": 0, "jokers": 0, "lost_to": {}, "bought": {},
            "held": {}, "held_won": {}, "hands": [0] * 12}


RICH_KEYS = ("money_earned", "money_spent", "planets_used", "tarots_used", "spectrals_used", "jokers_sold",
             "eternals_bought", "perishables_bought", "rentals_bought", "deck_size", "enhanced_cards",
             "edition_cards", "seal_cards", "hand_levels_gained", "max_hand_level")
END_KEYS = ("won", "ante", "lost_to", "money", "held", "bought", "moves", "refused", "rerolls", "skips", "packs",
            "vouchers", "blinds_beaten", "hands", "bosses", "shops", "order", *RICH_KEYS)
INTEREST_CAP_MONEY = 25  # money that earns the most interest without vouchers ($1 per $5, up to $5)
START_MONEY_BASE = 4  # standard Red/White deck starting bankroll for spend_ratio denominator


def _add_cohort(bucket: dict, won: bool, end: dict, has_rich: bool) -> None:
    bucket["runs"] = bucket.get("runs", 0) + 1
    bucket["wins"] = bucket.get("wins", 0) + int(won)
    bucket["money"] = bucket.get("money", 0) + int(end["money"])
    if won:
        bucket["money_wins"] = bucket.get("money_wins", 0) + int(end["money"])
    if has_rich:
        bucket["rich_runs"] = bucket.get("rich_runs", 0) + 1
        for k in ("money_earned", "money_spent", "tarots_used", "planets_used", "enhanced_cards", "deck_size",
                  "hand_levels_gained"):
            bucket[k] = bucket.get(k, 0) + int(end.get(k, 0))


def _cohort_summary(bucket: dict, total_runs: int) -> dict | None:
    n = bucket.get("runs", 0)
    if not n:
        return None
    w = bucket.get("wins", 0)
    out = {
        "runs": n,
        "share": round(n / max(total_runs, 1), 4),
        "win_rate": round(w / n, 4),
        "money_at_end": round(bucket.get("money", 0) / n, 1),
        "wins_money_at_end": round(bucket.get("money_wins", 0) / w, 1) if w else None,
    }
    rn = bucket.get("rich_runs", 0)
    if rn:
        earned = bucket.get("money_earned", 0)
        spent = bucket.get("money_spent", 0)
        out.update({
            "money_earned": round(earned / rn, 1),
            "money_spent": round(spent / rn, 1),
            "spend_ratio": round(spent / max(earned + START_MONEY_BASE * rn, 1), 4),
            "tarots_used": round(bucket.get("tarots_used", 0) / rn, 2),
            "planets_used": round(bucket.get("planets_used", 0) / rn, 2),
            "enhanced_cards": round(bucket.get("enhanced_cards", 0) / rn, 2),
            "deck_size": round(bucket.get("deck_size", 0) / rn, 2),
            "hand_levels_gained": round(bucket.get("hand_levels_gained", 0) / rn, 2),
        })
    return out


def add_end(t: dict, end: dict) -> None:
    """Count one finished run (the engine's VecEnv.take_endings / cut_run) into totals."""
    won = bool(end["won"])
    t["runs"] += 1
    t["wins"] += int(won)
    t["ante_hist"][min(max(int(end["ante"]), 1), 9) - 1] += 1
    for k in ("moves", "refused", "rerolls", "skips", "packs", "vouchers", "blinds_beaten", "money"):
        t[k] += int(end[k])
    t["jokers"] += len(end["bought"])
    has_rich = "deck_size" in end
    if has_rich:
        t["rich_runs"] = t.get("rich_runs", 0) + 1
        for k in RICH_KEYS:
            t[k] = t.get(k, 0) + int(end.get(k, 0))
    if not won:
        t["lost_to"][end["lost_to"]] = t["lost_to"].get(end["lost_to"], 0) + 1
    for j in end["bought"]:
        t["bought"][j] = t["bought"].get(j, 0) + 1
    for j in end["held"]:
        t["held"][j] = t["held"].get(j, 0) + 1
        if won:
            t["held_won"][j] = t["held_won"].get(j, 0) + 1
    t["hands"] = [a + int(b) for a, b in zip(t["hands"], end["hands"], strict=False)]
    # Lab #38's readouts (totals saved before them start these afresh): bosses faced, the economy at each shop by
    # ante ([shops, money as they opened, money as they were left, rerolls, left with the interest cap's money]),
    # and B's hand-order gap ([hands checked, another order scored more, it would have beaten the blind]).
    faced = t.setdefault("bosses_faced", {})
    for b in end.get("bosses", ()):
        faced[b] = faced.get(b, 0) + 1
    eco = t.setdefault("economy", [[0] * 5 for _ in range(8)])
    for ante, opened, left, rerolls in end.get("shops", ()):
        row = eco[min(max(int(ante), 1), 8) - 1]
        row[0] += 1
        row[1] += int(opened)
        row[2] += int(left)
        row[3] += int(rerolls)
        row[4] += int(left >= INTEREST_CAP_MONEY)
    order = t.setdefault("order", [0, 0, 0])
    for i, x in enumerate(end.get("order", (0, 0, 0))):
        order[i] += int(x)
    # Cohort tracking: separate Hallucination (free-tarot outlier) and Bull/Bootstraps (cash-hoarding outlier) runs.
    held_set = set(end["held"])
    bought_set = set(end["bought"])
    cohorts = t.setdefault("cohorts", {})
    has_halluc = "Hallucination" in held_set or "Hallucination" in bought_set
    _add_cohort(cohorts.setdefault("hallucination" if has_halluc else "excl_hallucination", {}), won, end, has_rich)
    is_hoarder = "Bull" in held_set or "Bootstraps" in held_set
    _add_cohort(cohorts.setdefault("hoarders" if is_hoarder else "excl_hoarders", {}), won, end, has_rich)
    if won:
        if is_hoarder:
            t["wins_bull_bs"] = t.get("wins_bull_bs", 0) + 1
            t["money_wins_bull_bs"] = t.get("money_wins_bull_bs", 0) + int(end["money"])
        else:
            t["wins_other"] = t.get("wins_other", 0) + 1
            t["money_wins_other"] = t.get("money_wins_other", 0) + int(end["money"])


def breakdown(t: dict, hand_names) -> dict:
    """What make watch shows of a job's runs, with examples/baseline.rs's field names."""
    runs, wins = t["runs"], t["wins"]
    per = max(runs, 1)
    lo, hi = wilson(wins, runs)

    def table(counts: dict, of: int) -> list:
        rows = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
        return [[k, n, round(n / max(of, 1), 6)] for k, n in rows]

    per_run = {"moves": t["moves"] / per, "jokers_bought": t["jokers"] / per, "rerolls": t["rerolls"] / per,
               "skips": t["skips"] / per, "packs": t["packs"] / per, "vouchers": t["vouchers"] / per,
               "money_at_end": t["money"] / per, "refused": t["refused"] / per}
    rn = t.get("rich_runs", 0)
    if rn:
        for k in RICH_KEYS:
            per_run[k] = t.get(k, 0) / rn
        earned = t.get("money_earned", 0)
        spent = t.get("money_spent", 0)
        per_run["spend_ratio"] = spent / max(earned + START_MONEY_BASE * rn, 1)

    return {"runs": runs, "wins": wins, "win_rate": wins / per, "win_ci": [lo, hi],
            "mean_ante": sum((i + 1) * n for i, n in enumerate(t["ante_hist"])) / per, "ante_hist": list(t["ante_hist"]),
            # Cash-outs count the blinds beaten; a win's last blind has none (B), so wins are added.
            "blinds_beaten_per_run": (t["blinds_beaten"] + t["wins"]) / per,
            "lost_to": [[k, n] for k, n in sorted(t["lost_to"].items(), key=lambda kv: (-kv[1], kv[0]))[:12]],
            "hands_played": [[hand_names[i], n] for i, n in enumerate(t["hands"]) if n],
            "jokers_bought": table(t["bought"], runs), "jokers_held_at_end": table(t["held"], runs),
            "jokers_in_wins": table(t["held_won"], wins),
            "per_run": per_run,
            **readouts(t)}


def readouts(t: dict) -> dict:
    """Lab #38's readouts: each boss faced, lost to and its loss share against all bosses' (B's rule: the boss
    columns only if effect bosses kill more than their appearances explain); the economy at each shop by ante; B's
    hand-order gap (measured by `eval`)."""
    faced = t.get("bosses_faced") or {}
    lost = {k: v for k, v in (t.get("lost_to") or {}).items() if k in faced}
    all_faced, all_lost = sum(faced.values()), sum(lost.values())
    bosses = sorted(([k, n, lost.get(k, 0), round(lost.get(k, 0) / n, 4)] for k, n in faced.items()),
                    key=lambda r: (-r[3], r[0]))
    eco = [{"ante": i + 1, "shops": r[0], "money_open": round(r[1] / r[0], 2), "money_left": round(r[2] / r[0], 2),
            "rerolls": round(r[3] / r[0], 2), "left_with_25": round(r[4] / r[0], 4)}
           for i, r in enumerate(t.get("economy") or []) if r[0]]
    o = t.get("order") or [0, 0, 0]
    out = {"bosses": {"faced": all_faced, "lost": all_lost, "loss_rate": round(all_lost / max(all_faced, 1), 4),
                      "by_boss": bosses},
           "economy": eco}
    if o[0]:
        out["hand_order"] = {"hands": o[0], "another_order_scores_more": round(o[1] / o[0], 4),
                             "it_would_have_won": round(o[2] / o[0], 4)}
    w_bb = t.get("wins_bull_bs", 0)
    w_ot = t.get("wins_other", 0)
    if w_bb + w_ot > 0:
        out["strategy_health"] = {
            "bull_bootstraps_win_share": round(w_bb / (w_bb + w_ot), 4),
            "money_wins_bull_bs": round(t.get("money_wins_bull_bs", 0) / w_bb, 1) if w_bb else None,
            "money_wins_other": round(t.get("money_wins_other", 0) / w_ot, 1) if w_ot else None,
        }
    raw_cohorts = t.get("cohorts") or {}
    if raw_cohorts:
        runs = t.get("runs", 0)
        cohorts = {}
        for name in ("excl_hallucination", "hallucination", "excl_hoarders", "hoarders"):
            s = _cohort_summary(raw_cohorts.get(name) or {}, runs)
            if s is not None:
                cohorts[name] = s
        if cohorts:
            out["cohorts"] = cohorts
    return out


class RunBook:
    """The job's numbers from every finished run, for make watch: over all runs, over the latest NOW_RUNS ("now"),
    and block by block (BLOCK_FIELDS), so the viewer can show the network changing as it trains. Its state goes in
    the PPO checkpoint, so a resumed run carries on counting."""

    def __init__(self, hand_names, state: dict | None = None, block_runs: int = BLOCK_RUNS,
                 now_runs: int = NOW_RUNS) -> None:
        s = state or {}
        self.hand_names = list(hand_names)
        self.total = s.get("total") or new_totals()
        self.recent = collections.deque(s.get("recent") or [], maxlen=now_runs)
        self.block_runs = int(s.get("block_runs") or block_runs)
        self.blocks = [list(b) for b in s.get("blocks") or []]
        self.block = s.get("block") or dict.fromkeys(BLOCK_FIELDS[2:], 0)
        self.telemetry = TelemetryBook.from_state(s.get("telemetry"))

    def add(self, end: dict, seconds: float) -> None:
        self.telemetry.add(end)
        end = {k: end[k] for k in END_KEYS if k in end}  # the readouts' keys may be missing (older engines)
        add_end(self.total, end)
        self.recent.append(end)
        b = self.block
        for k, x in (("runs", 1), ("wins", int(end["won"])), ("ante", int(end["ante"])), ("moves", end["moves"]),
                     ("refused", end["refused"]), ("jokers", len(end["bought"])), ("packs", end["packs"]),
                     ("rerolls", end["rerolls"]), ("money", end["money"]), ("cut", int(end["lost_to"] == CUT))):
            b[k] += int(x)
        if b["runs"] >= self.block_runs:
            self.blocks.append([self.total["runs"], round(seconds, 1), *(b[k] for k in BLOCK_FIELDS[2:])])
            self.block = dict.fromkeys(BLOCK_FIELDS[2:], 0)
            if len(self.blocks) > MAX_BLOCKS:
                self.blocks = merge_blocks(self.blocks)
                self.block_runs *= 2

    def fields(self) -> dict:
        """progress.json's breakdown of the runs (what ends them, jokers, hands, an average run), the same for the
        latest runs under "now", and the blocks."""
        now = new_totals()
        for e in self.recent:
            add_end(now, e)
        out = breakdown(self.total, self.hand_names)
        for k in ("runs", "wins", "win_rate", "win_ci", "mean_ante", "ante_hist"):
            del out[k]  # the job's own counters say these
        return {**out, "now": {**breakdown(now, self.hand_names), "label": f"last {len(self.recent):,} runs"},
                "block_fields": list(BLOCK_FIELDS), "block_runs": self.block_runs, "blocks": self.blocks}

    def state(self) -> dict:
        return {"total": self.total, "recent": list(self.recent), "block_runs": self.block_runs,
                "blocks": self.blocks, "block": self.block, "telemetry": self.telemetry.state()}


def merge_blocks(blocks: list) -> list:
    """Pairs of blocks as one (ending where the second ends); an odd last block stays as it is."""
    out = []
    for i in range(0, len(blocks) - 1, 2):
        a, b = blocks[i], blocks[i + 1]
        out.append([b[0], b[1], *(x + y for x, y in zip(a[2:], b[2:], strict=True))])
    if len(blocks) % 2:
        out.append(blocks[-1])
    return out


# The evaluator (lab #38, B's rules): EVAL_RUNS fresh seeds from EVAL_BASE, played with the likeliest moves at every
# --eval-every updates; the exam's seeds (jobs.EXAM_SEED) report a gate once and choose nothing. Training never plays
# either set: its engine is told to pass over them (`VecEnv.reject_seeds`).
EVAL_BASE = 9001
EVAL_RUNS = 10_000
EXAM_BASE = 5003


def eval_seeds(e, base: int, runs: int) -> list[str]:
    return [e.run_seed(base, i) for i in range(runs)]


def survival(ante_hist: list[int]) -> list[float]:
    """The share of runs still alive after each ante 1 to 8 (a win is alive after all of them)."""
    n = max(sum(ante_hist), 1)
    return [round(sum(ante_hist[k:]) / n, 4) for k in range(1, 9)]


def play_seeds(torch, pp, device, e, seeds: list[str], n_envs: int, threads: int, skips: bool, shop_cap: int,
               greedy: bool = True, watch=None, block_runs: int = 0,
               engine_rounds: bool = False, measure_order: bool = False,
               intervene=None, stake: int = 1, full_actions: bool | None = None,
               no_move_card: bool | None = None, last_hand=None) -> tuple[dict, list[str], RunBook]:
    """Play each of `seeds` once with the network (likeliest moves unless `greedy` is False), under training's own
    rules; returns (stats, each seed's ending stage letter, the RunBook). With `engine_rounds` the teacher plays the
    rounds and the network everything else (S, lab #38: the exchange evaluation, how much of the wall is play)."""
    from balatro_meta.env import VecEnv

    fa = bool(getattr(pp.m, "full_actions", False) if full_actions is None else full_actions)
    nmc = bool(getattr(pp.m, "no_move_card", False) if no_move_card is None else no_move_card)
    runs = len(seeds)
    n = min(n_envs, runs)
    env = VecEnv(n, seed=0, stake=stake, threads=threads, auto=True, skips=skips, full_actions=fa)
    env.discard_candidates(getattr(pp.m, "discards", True))  # not worked out for a network that hides them
    if measure_order:
        env.measure_order(True)  # B's hand-order gap (lab #38): the eval subcommand's, costly
    queue = list(range(runs))
    slot_run = [-1] * n
    for i in range(n):
        r = queue.pop(0)
        env.set_seed(i, seeds[r])
        slot_run[i] = r
    stages = ["?"] * runs
    moves = [0] * n
    blinds = [0] * n
    stats = new_stats()
    book = RunBook(e.HAND_NAMES, block_runs=block_runs or BLOCK_RUNS)
    stats["refusal_examples"] = []
    guard = Guard(n, skips=skips, shop_cap=shop_cap, full_actions=fa, no_move_card=nmc)
    t0 = time.time()
    finished = 0
    while finished < runs:
        observations = env.observe()
        x = torch.from_numpy(observations).to(device)
        legal_np = guard.mask(env.legal_kinds())
        legal = torch.from_numpy(legal_np).to(device)
        with torch.no_grad(), autocast(torch, device):
            kind, slot, to, cards, _, _ = pp.act(x, legal, greedy=greedy)
        kind_np = kind.cpu().numpy()
        args = to_moves(kind_np, slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy())
        if engine_rounds:
            ek, ea, in_round = env.round_moves()
            kind_np = np.where(in_round, ek, kind_np)
            args = np.where(in_round, ea, args).astype(np.uint64)
        if intervene is not None:
            # A test's hand on the moves (S's spend test, lab #38): it may replace some before they are played.
            kind_np, args = intervene(env, kind_np, args, legal_np, slot_run)
        if last_hand is not None:
            last_hand.check(env, observations, kind_np, args, slot_run)
        _, done, won, refused, ante = env.step(kind_np, args)
        cleared = env.cleared
        endings = dict(env.take_endings()) if done.any() else {}
        ended = done.copy()
        for i in range(n):
            if slot_run[i] < 0:
                continue
            moves[i] += 1
            if refused[i] and len(stats["refusal_examples"]) < 32:
                stats["refusal_examples"].append(dict(
                    index=slot_run[i], move=moves[i], kind=int(kind_np[i]), arg=int(args[i]), ante=int(ante[i])))
            blinds[i] += int(cleared[i])
            cut = moves[i] >= MAX_MOVES
            if done[i] or cut:
                end = endings[i] if done[i] else env.cut_run(i)
                book.add(end, time.time() - t0)
                r = slot_run[i]
                stage = evaluation_stage(end, blinds[i])
                stages[r] = chr(65 + stage)
                stats["runs"] += 1
                stats["wins"] += int(won[i])
                stats["moves"] += moves[i]
                stats["ante_hist"][8 if won[i] else min(max(int(ante[i]), 1), 8) - 1] += 1
                finished += 1
                moves[i], blinds[i] = 0, 0
                ended[i] = True
                if queue:
                    r2 = queue.pop(0)
                    env.set_seed(i, seeds[r2])
                    slot_run[i] = r2
                else:
                    slot_run[i] = -1
        guard.after(kind_np, refused, ended)
        guard.count_shop(legal_np, ended)
        stats["elapsed"] = time.time() - t0
        stats["rate"] = stats["runs"] / max(stats["elapsed"], 1e-9)
        if watch is not None:
            watch.report(stats, extra=book.fields)
    return stats, stages, book


def eval_policy(a) -> dict:
    """Play seeds with the network's likeliest moves: the baseline job's (--seed), the evaluator's (--evaluator,
    EVAL_RUNS from EVAL_BASE) or the exam's (--exam, from EXAM_BASE: the gate, reported once)."""
    torch = need_torch()
    fast_float32(torch, a)
    e = engine()
    device = device_of(torch, a.cpu)
    model, _ = load_model(torch, Path(a.model), device)
    model.eval()
    pp = Parts(torch, model)
    base = EXAM_BASE if a.exam else EVAL_BASE if a.evaluator else a.seed
    seeds = eval_seeds(e, base, a.runs)
    stake = int(getattr(a, "stake", 1))
    watch = Watch(Path(os.environ["BM_WATCH_DIR"]) if os.environ.get("BM_WATCH_DIR") else None,
                  "network", a.runs, a.threads, (stake,))
    fa = bool(getattr(a, "full_actions", False) or getattr(model, "full_actions", False))
    if fa and not getattr(model, "full_actions", False):
        model.set_full_actions(True)
    nmc = bool(getattr(a, "no_move_card", False) or getattr(model, "no_move_card", False))
    if nmc and not getattr(model, "no_move_card", False):
        model.set_no_move_card(True)
    last_hand = None
    if getattr(a, "last_hand_from", None) is not None:
        from balatro_meta.last_hand import LastHand

        last_hand = LastHand(layout(), a.last_hand_from)
    round_from = getattr(a, "round_search_from", None)
    if round_from is not None:
        from balatro_meta.round_search import RoundSearch

        if last_hand is not None or a.sample or a.engine_rounds:
            raise ValueError("round search requires a greedy policy without another intervention")

        def continue_round(obs, legal):
            if nmc:
                legal[:, MOVE_CARD] = False
            with torch.no_grad(), autocast(torch, device):
                k, s, t, cards, _, _ = pp.act(torch.from_numpy(obs).to(device),
                                             torch.from_numpy(legal).to(device), greedy=True)
            kind = k.cpu().numpy()
            return kind, to_moves(kind, s.cpu().numpy(), t.cpu().numpy(), cards.cpu().numpy())

        last_hand = RoundSearch(layout(), round_from, continue_round)
    stats, stages, book = play_seeds(torch, pp, device, e, seeds, a.envs, a.threads, getattr(a, "skips", False),
                                     getattr(a, "shop_cap", SHOP_CAP), greedy=not a.sample, watch=watch,
                                     block_runs=a.block_runs, engine_rounds=a.engine_rounds,
                                     measure_order=not a.no_order, stake=stake, full_actions=fa,
                                     no_move_card=nmc, last_hand=last_hand)
    runs, wins = stats["runs"], stats["wins"]
    lo, hi = wilson(wins, runs)
    mean = sum((i + 1) * k for i, k in enumerate(stats["ante_hist"])) / max(runs, 1)
    fields = book.fields()
    report = progress_body(stats, "network", a.runs, a.threads, True, [], {
        "model": shown(a.model), "seed_base": base, "greedy": not a.sample, "run_stages": "".join(stages),
        "eval_stake": stake, "envs": a.envs, "rules": RULES, "skips": getattr(a, "skips", False),
        "shop_cap": getattr(a, "shop_cap", SHOP_CAP), "stage_encoding": "lost_blind_v2",
        "model_sha256": hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),
        "engine_sha256": hashlib.sha256(Path(e.__file__).read_bytes()).hexdigest(),
        "seed_sha256": hashlib.sha256("\n".join(seeds).encode()).hexdigest(),
        "full_actions": fa, "no_move_card": nmc, "device": device.type, "bf16": BF16["on"],
        "refused_moves": book.total["refused"], "exam": bool(a.exam), "engine_rounds": bool(a.engine_rounds),
        "refusal_examples": stats["refusal_examples"],
        **fields}, stakes=(stake,))
    report.update({"win_ci": [lo, hi], "mean_ante": mean, "survival": survival(stats["ante_hist"])})
    if last_hand is not None:
        report["round_search" if round_from is not None else "last_hand"] = last_hand.summary(stages)
    watch.report(stats, done=True, extra=fields)
    if a.out:
        out_p = Path(a.out)
        write_json(out_p, report)
        if book.telemetry.jokers or book.telemetry.stacks:
            write_json(out_p.with_name(out_p.stem + "-telemetry.json"), book.telemetry.summarize(min_offered=5))
    print(f"{runs:,} runs: {wins:,} won ({wins / max(runs, 1):.2%}, 95% range {lo:.2%} to {hi:.2%}), "
          f"mean final ante {mean:.2f}; alive after each ante {survival(stats['ante_hist'])}", flush=True)
    return report


def explain(a) -> dict:
    """Each value head's explained variance for a checkpoint (S, lab #38), on fresh play under training's rules:
    `--envs` runs played `--steps` moves by the network (sampled, as training plays), each head's lambda-return
    worked out as training does, and 1 - Var(return - value) / Var(return), over the positions whose run ends inside
    the window (B: `--lam 1.0 --envs 64 --steps 4096` for Monte Carlo returns)."""
    torch = need_torch()
    fast_float32(torch, a)
    from balatro_meta.env import VecEnv

    e = engine()
    device = device_of(torch, a.cpu)
    model, ck = load_model(torch, Path(a.model), device)
    model.eval()
    pp = Parts(torch, model)
    st = ck.get("state", {})
    known = bool(st.get("spread"))
    sig = np.array(Spread(state=st["spread"]).sigma() if known else [1.0] * N_VALUES)
    N, T = a.envs, a.steps
    env = VecEnv(N, seed=a.seed * 7_919 + 13, threads=a.threads, auto=True, skips=False)
    env.discard_candidates(model.discards)
    env.reject_seeds(eval_seeds(e, EVAL_BASE, EVAL_RUNS) + eval_seeds(e, EXAM_BASE, EVAL_RUNS))
    guard = Guard(N, skips=False, shop_cap=SHOP_CAP)
    high, phi = np.zeros(N, np.int64), np.zeros(N)
    vals = np.zeros((T + 1, N, N_VALUES))
    rews = np.zeros((T, N, N_VALUES))
    gam = np.ones((T, N))
    dones = np.zeros((T, N))
    for t in range(T + 1):
        x = torch.from_numpy(env.observe().copy()).to(device)
        legal_np = guard.mask(env.legal_kinds())
        with torch.no_grad(), autocast(torch, device):
            kind, slot, to, cards, _, v = pp.act(x, torch.from_numpy(legal_np).to(device))
        vals[t] = v.float().cpu().numpy() * sig
        if t == T:
            break
        k = kind.cpu().numpy()
        _, done, won, refused, _ = env.step(k, to_moves(k, slot.cpu().numpy(), to.cpu().numpy(), cards.cpu().numpy()))
        r, g, high_now, phi_now = shaped(high, phi, env.position, env.progress, env.cleared, done, won, GAMMA_BLIND)
        rews[t, :, WIN] = won * WIN_REWARD
        rews[t, :, DEPTH] = r - won * WIN_REWARD - refused * REFUSED_COST - np.isin(k, FREE) * FREE_COST
        gam[t], dones[t] = g, done
        high, phi = np.where(done, 0, high_now), np.where(done, 0.0, phi_now)
        guard.after(k, refused, done)
        guard.count_shop(legal_np, done)
    adv = np.zeros((N, N_VALUES))
    rets = np.zeros((T, N, N_VALUES))
    for t in range(T - 1, -1, -1):
        nonterm = (1.0 - dones[t])[:, None]
        delta = rews[t] + gam[t][:, None] * vals[t + 1] * nonterm - vals[t]
        adv = delta + gam[t][:, None] * a.lam * nonterm * adv
        rets[t] = adv + vals[t]
    # B's ruling 3 (lab #38): a position whose run is cut by the window's end has the head's own value at t = T in
    # its "return", which flatters the head. Scored by default: only positions whose run ends inside the window
    # (with --lam 1.0 their returns are Monte Carlo); the all-positions figure is kept beside it.
    ended = np.zeros((T, N), dtype=bool)
    running = np.zeros(N, dtype=bool)
    for t in range(T - 1, -1, -1):
        running |= dones[t] > 0
        ended[t] = running
    out = {"model": str(a.model), "envs": N, "steps": T, "lam": a.lam, "spread_known": known,
           "positions": int(T * N), "positions_scored": int(ended.sum()),
           "positions_scored_share": round(float(ended.mean()), 4)}
    for h, name in ((WIN, "win"), (DEPTH, "depth")):
        Ra, Va = rets[..., h].ravel(), vals[:T, :, h].ravel()
        out[f"explained_{name}_all"] = (float(1 - (Ra - Va).var() / Ra.var())
                                       if Ra.var() > 1e-12 and known else None)
        R, V = rets[..., h][ended], vals[:T, :, h][ended]
        var = R.var()
        # With the spread unknown (a checkpoint kept without it) the values' units are lost: the explained variance
        # at the best scale, the square of their correlation, is the most the head could explain.
        out[f"explained_{name}"] = float(1 - (R - V).var() / var) if var > 1e-12 and known else None
        out[f"explained_{name}_best_scale"] = (float(np.corrcoef(R, V)[0, 1] ** 2)
                                              if var > 1e-12 and V.var() > 1e-12 else None)
        out[f"return_sd_{name}"] = float(np.sqrt(var))
    print(json.dumps(out), flush=True)
    if a.out:
        write_json(Path(a.out), out)
    return out


def choose_moves(torch, pp, critic, x, legal, device, critic_bf16: bool = False, greedy: bool = False, priv=None):
    """The network's moves for positions `x` (and the critic's value, with a separate critic), left on the GPU:
    ((kind, slot, to, cards, logp, v), packed), `packed` holding (kind, slot, to, card bits) for one copy to the CPU.
    Nothing here waits for the GPU, so a second call can be queued behind the first."""
    with torch.no_grad():
        with autocast(torch, device):
            kind, slot, to, cards, logp, v = pp.act(x, legal, greedy=greedy, skip_value=(critic is not None))
        if critic is not None:
            with ppo_mod.critic_autocast(torch, device, critic_bf16, autocast):
                _, _, c_cls = critic.encode(x, priv=priv) if priv is not None else critic.encode(x)
                v = critic.value(c_cls).float()
    shifts = torch.arange(MAX_HAND, dtype=torch.int64, device=x.device)[None, :]
    card_bits = (cards.to(torch.int64) << shifts).sum(1)
    return (kind, slot, to, cards, logp, v), torch.stack((kind, slot, to, card_bits), 1)


def act_and_step(torch, pp, critic, env, x, legal, device, critic_bf16: bool = False, split: int = 0,
                 greedy: bool = False, priv=None, round_solver_hands: int = 0, ovr_out: np.ndarray | None = None):
    """Choose every game's move and play it. With `split` (0 < split < n) the work is overlapped: the first half's
    moves (games `:split`) are chosen and copied back, the second half's are queued on the GPU, and the first half
    is played on the CPU (`env.step_range`, which lets go of Python's lock) while the GPU works on the second; then
    the second half is played. Same positions in, same moves out, same games: only the order of the work
    changes. Returns ((kind, slot, to, cards, logp, v) on the device for all n, kind_np, args, done, won, refused,
    ante)."""
    n = x.shape[0]
    if ovr_out is not None:
        ovr_out.fill(False)
    if round_solver_hands > 0:
        split = 0
    if split and not hasattr(getattr(env, "_env", None), "step_range"):
        split = 0  # an engine built before step_range: play in one piece
    if split <= 0 or split >= n:
        parts, packed = choose_moves(torch, pp, critic, x, legal, device, critic_bf16, greedy, priv=priv)
        k = packed.cpu().numpy()
        args = to_moves(k[:, 0], k[:, 1], k[:, 2], k[:, 3])
        if round_solver_hands > 0:
            rows = [int(i) for i in range(n) if k[i, 0] in (PLAY, DISCARD)]
            if rows:
                solved = env._env.solve_rounds_fast(
                    rows, [int(k[i, 0]) for i in rows], [int(args[i]) for i in rows], round_solver_hands
                )
                chg_i, chg_k, chg_a = [], [], []
                for idx_r, (verdict, nk, na, _b, _a) in zip(rows, solved, strict=True):
                    if verdict == 3:
                        k[idx_r, 0] = nk
                        args[idx_r] = np.uint64(na)
                        chg_i.append(idx_r)
                        chg_k.append(nk)
                        chg_a.append(na)
                if chg_i:
                    if ovr_out is not None:
                        ovr_out[chg_i] = True
                    tp_chg = to_parts(np.asarray(chg_k, dtype=np.int64), np.asarray(chg_a, dtype=np.uint64))
                    idx_t = torch.tensor(chg_i, dtype=torch.long, device=device)
                    kind_t, slot_t, to_t, cards_t, logp_t, v_t = parts
                    kind_t = kind_t.clone()
                    slot_t = slot_t.clone()
                    to_t = to_t.clone()
                    cards_t = cards_t.clone()
                    kind_t[idx_t] = torch.from_numpy(tp_chg["kind"]).to(device)
                    slot_t[idx_t] = torch.from_numpy(tp_chg["slot"]).to(device)
                    to_t[idx_t] = torch.from_numpy(tp_chg["to"]).to(device)
                    cards_t[idx_t] = torch.from_numpy(tp_chg["cards"]).to(device)
                    parts = (kind_t, slot_t, to_t, cards_t, logp_t, v_t)
        _, done, won, refused, ante = env.step(k[:, 0], args)
        return parts, k[:, 0], args, done, won, refused, ante
    priv_a = priv[:split] if priv is not None else None
    priv_b = priv[split:] if priv is not None else None
    pa, ka_t = choose_moves(torch, pp, critic, x[:split], legal[:split], device, critic_bf16, greedy, priv=priv_a)
    # The copy back goes before the second half is queued: the GPU runs its work in order, so a copy queued after
    # the second half would wait for it too.
    ka = ka_t.cpu().numpy()
    pb, kb_t = choose_moves(torch, pp, critic, x[split:], legal[split:], device, critic_bf16, greedy, priv=priv_b)
    args_a = to_moves(ka[:, 0], ka[:, 1], ka[:, 2], ka[:, 3])
    _, da, wa, ra, aa = env.step_range(0, split, ka[:, 0], args_a)
    kb = kb_t.cpu().numpy()
    args_b = to_moves(kb[:, 0], kb[:, 1], kb[:, 2], kb[:, 3])
    _, db, wb, rb, ab = env.step_range(split, n, kb[:, 0], args_b)
    parts = tuple(torch.cat((p, q), 0) for p, q in zip(pa, pb))
    return (parts, np.concatenate((ka[:, 0], kb[:, 0])), np.concatenate((args_a, args_b)),
            np.concatenate((da, db)), np.concatenate((wa, wb)), np.concatenate((ra, rb)), np.concatenate((aa, ab)))


# Zero-sync PPO gradient accumulation, GAE, and schedules live in `balatro_meta.ppo_step` (strictly typed).
OUTLIER_KINDS = SCHEMA.OUTLIER_KINDS
gae = ppo_mod.gae
outlier_masks = ppo_mod.outlier_masks
scheduled_snapshot_prob = ppo_mod.scheduled_snapshot_prob
scheduled_lr = ppo_mod.scheduled_lr
scheduled_ent_coef = ppo_mod.scheduled_ent_coef
parse_stakes = ppo_mod.parse_stakes


def ppo_grads(torch, pp, batch, mb, micro: int, device, clip: float, value_coef: float, ent_coef: float,
              warm: bool, shop_ent_mult: float = 1.0, dual_clip: float = 0.0, stage_coef: float = 0.0,
              critic=None, critic_bf16: bool = False, shop_uni_coef: float = 0.0,
              fovr=None, solver_bc_coef: float = 0.0) -> dict:
    return ppo_mod.ppo_grads(
        torch, pp, batch, mb, micro, device, clip, value_coef, ent_coef,
        warm, shop_ent_mult, dual_clip, stage_coef, critic=critic, autocast_fn=autocast,
        critic_bf16=critic_bf16, shop_uni_coef=shop_uni_coef, fovr=fovr, solver_bc_coef=solver_bc_coef,
    )


def free_pick_shares(k, sl) -> dict:
    """The share of the batch's plays and of its discards made by free pick, not by candidate (S, lab #38)."""
    play, disc = k == PLAY, k == DISCARD
    pf = play & ~((sl >= 0) & (sl < FREE_SLOT))
    df = disc & ~((sl >= 0) & (sl < D_FREE))
    n_p, n_d = int(play.sum()), int(disc.sum())
    return {"free_play_share": round(int(pf.sum()) / n_p, 4) if n_p else None,
            "free_discard_share": round(int(df.sum()) / n_d, 4) if n_d else None}


def rate_share_stop(history: list, window: int, line: float) -> float | None:
    """S's early stop (lab #38, smoke-5): the mean rate share over the last `window` updates, when it is under
    `line` (the run is then stopped and reported); None otherwise."""
    if line <= 0 or len(history) < window:
        return None
    m = sum(history[-window:]) / window
    return m if m < line else None


def cap_gpu_memory(torch, device, fraction: float) -> int:
    """The cap on the GPU's memory (B, lab #38) for `device`, which may name no index ("cuda": the current GPU;
    `set_per_process_memory_fraction` takes only an index). Returns the index capped."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_per_process_memory_fraction(fraction, index)
    return index


def whole_batch_kl(torch, pp, batch, n: int, micro: int, device) -> float:
    """The mean of (r - 1) - ln r over the whole batch before any step, without gradients (act = learn, B)."""
    fx, fl, fk, fs, ft, fc, flp, *_ = batch
    total = 0.0
    with torch.no_grad():
        for c in range(0, n, micro):
            sub = slice(c, min(c + micro, n))
            with autocast(torch, device):
                lp, _, _ = pp.evaluate(fx[sub].float(), fl[sub], fk[sub], fs[sub], ft[sub], fc[sub])
            lr = (lp.float() - flp[sub]).clamp(-20.0, 20.0)
            total += float(((torch.exp(lr) - 1) - lr).sum())
    return total / max(n, 1)


def evaluation_reference(report, stake, seeds):
    """Accept only an ordinary greedy control, in exactly the same evaluation seed order."""
    from compare_runs import stages

    if (report.get("eval_stake") != stake or report.get("deck") != "Red Deck"
            or report.get("seed_base") != EVAL_BASE or len(stages(report)) != len(seeds)
            or report.get("seed_sha256") != hashlib.sha256("\n".join(seeds).encode()).hexdigest()
            or not report.get("greedy") or report.get("engine_rounds") or report.get("last_hand")
            or report.get("round_search")):
        raise ValueError("evaluation reference must match deck, stake, seeds and greedy evaluation mode")
    return report


def evaluation_regression(reference, ev, previous, drop_pp):
    """Stop on two consecutive paired regressions. Training results never enter the test."""
    from compare_runs import compare

    result = compare(reference, ev)
    delta = 100 * result["win_rate_diff"]
    bad = delta <= -drop_pp and result["win_rate_diff_ci"][1] < 0 and result["p_value"] < 0.05
    key = hashlib.sha256(reference["run_stages"].encode()).hexdigest()
    prior = (previous or {}).get("evaluation_guard", {})
    ev["evaluation_guard"] = {"reference": key, "drop_pp": drop_pp, "delta_pp": delta,
                              "lost": result["only_a_won"], "gained": result["only_b_won"], "bad": bad}
    return (bad and prior.get("bad", False) and prior.get("reference") == key
            and prior.get("drop_pp") == drop_pp and previous["updates"] < ev["updates"]
            and previous["eval_stake"] == ev["eval_stake"])


def judge_progress(best: dict | None, win: float, ante: float, runs: int, judge_runs: int, drop: float) -> str:
    """What the latest `runs` runs say about the training: "best" (a new best win rate: keep this network),
    "collapse" (play has fallen far below the best: final ante `drop` lower, or under half its win rate), or "".
    Nothing is judged on fewer than `judge_runs` runs."""
    if runs < judge_runs:
        return ""
    if best is None or win > best["win"]:
        return "best"
    if ante < best["ante"] - drop or (best["win"] >= 0.05 and win < 0.5 * best["win"]):
        return "collapse"
    return ""


def compile_encode(torch, model, device, x, micro: int, use_bf16: bool = False) -> str:
    """Has PyTorch compile the network's main part (`encode`: the objects into tokens and the transformer), which
    fuses its many small steps into fewer GPU kernels. It is tried first on real positions, as training uses it
    (learning on `micro` positions; playing on all of `x` without gradients); if compiling or those first calls fail
    (a missing compiler or header on this machine, say), `encode` stays plain PyTorch. Says which."""
    eager = model.encode
    was = model.training
    pdim = int(getattr(model, "priv_dim", 0))
    try:
        fn = torch.compile(eager, dynamic=False)
        model.train()
        with ppo_mod.critic_autocast(torch, device, use_bf16, autocast):
            if pdim > 0:
                p_sub = torch.zeros(x[:micro].shape[0], pdim, device=device, dtype=torch.float32)
                h, _, cls = fn(x[:micro], priv=p_sub)
            else:
                h, _, cls = fn(x[:micro])
            (h.float().mean() + cls.float().mean()).backward()
        model.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad(), ppo_mod.critic_autocast(torch, device, use_bf16, autocast):
            if pdim > 0:
                p_all = torch.zeros(x.shape[0], pdim, device=device, dtype=torch.float32)
                fn(x, priv=p_all)
            else:
                fn(x)
    except Exception as exc:  # noqa: BLE001 - any failure: train as before
        model.encode = eager
        model.zero_grad(set_to_none=True)
        model.train(was)
        first = (str(exc).strip().splitlines() or [""])[0][:200]
        return f"not compiled ({type(exc).__name__}: {first}); training without it"
    model.encode = fn
    model.train(was)
    return "compiled (bf16)" if (use_bf16 and device.type == "cuda") else "compiled"


def compile_parts(torch, pp: Parts, device, x, micro: int) -> str:
    """Compile branchless `cards_logp`, `cards_entropy`, slot/flat legal masking, and `refine_card_logits`."""
    is_flat = bool(getattr(pp.m, "is_flat", False))
    eager_lp, eager_ent = pp._cards_logp, pp._cards_entropy
    eager_rsl, eager_rcl = pp.refine_slot_logits, pp.refine_card_logits
    eager_flm = pp.flat_legal_mask
    pp._sync_tables(device)
    pp._tables(device)
    try:
        fn_lp = torch.compile(lambda l, h, c, lo, hi: eager_lp(torch, l, h, c, lo, hi), dynamic=False)
        fn_ent = torch.compile(lambda l, h: eager_ent(torch, l, h), dynamic=False)
        fn_rcl = torch.compile(eager_rcl, dynamic=False)
        fn_rsl = None if is_flat else torch.compile(eager_rsl, dynamic=False)
        fn_flm = torch.compile(eager_flm, dynamic=False) if is_flat else None
        for bsz in {micro, int(x.shape[0])}:
            xb = x[:bsz]
            l = torch.zeros(bsz, MAX_HAND, device=device, requires_grad=True)
            h = torch.ones(bsz, MAX_HAND, dtype=torch.bool, device=device)
            c = torch.zeros(bsz, MAX_HAND, dtype=torch.bool, device=device)
            c[:, 0] = True
            lo = torch.ones(bsz, dtype=torch.long, device=device)
            hi = torch.full((bsz,), 5, dtype=torch.long, device=device)
            lp_c = fn_lp(l, h, c, lo, hi)
            ent_c = fn_ent(l, h)
            with torch.no_grad():
                lp_e = eager_lp(torch, l, h, c, lo, hi)
                if float((lp_c.detach() - lp_e).abs().max().item()) > 1e-4:
                    raise RuntimeError("compiled cards_logp diverged from eager")
                kd = torch.full((bsz,), PLAY, dtype=torch.long, device=device)
                if is_flat:
                    leg_in = torch.ones(bsz, N_KINDS, dtype=torch.bool, device=device)
                    pres_in = torch.ones(bsz, pp.m.n_tokens, dtype=torch.bool, device=device)
                    fl_c = fn_flm(xb, leg_in, pres_in)
                    fl_e = eager_flm(xb, leg_in, pres_in)
                    if not torch.equal(fl_c, fl_e):
                        raise RuntimeError("compiled flat_legal_mask diverged from eager")
                else:
                    sl_in = torch.zeros(bsz, pp.m.n_tokens, device=device)
                    sok_in = torch.ones(bsz, pp.m.n_tokens, dtype=torch.bool, device=device)
                    sl_c, sok_c = fn_rsl(xb, kd, sl_in, sok_in)
                    sl_e, sok_e = eager_rsl(xb, kd, sl_in, sok_in)
                    if not torch.equal(sok_c, sok_e) or float((sl_c - sl_e).abs().max().item()) > 1e-4:
                        raise RuntimeError("compiled refine_slot_logits diverged from eager")
                slot0 = torch.zeros(bsz, dtype=torch.long, device=device)
                cl_c, hr_c = fn_rcl(xb, kd, slot0, l.detach(), h)
                cl_e, hr_e = eager_rcl(xb, kd, slot0, l.detach(), h)
                if not torch.equal(hr_c, hr_e) or float((cl_c - cl_e).abs().max().item()) > 1e-4:
                    raise RuntimeError("compiled refine_card_logits diverged from eager")
            (lp_c.mean() + ent_c.mean()).backward()
        pp._cards_logp = lambda _t, l, h, c, lo, hi: fn_lp(l, h, c, lo, hi)
        pp._cards_entropy = lambda _t, l, h: fn_ent(l, h)
        if is_flat:
            pp.flat_legal_mask = fn_flm
        else:
            pp.refine_slot_logits = fn_rsl
        pp.refine_card_logits = fn_rcl
    except Exception as exc:  # noqa: BLE001
        pp._cards_logp, pp._cards_entropy = eager_lp, eager_ent
        pp.refine_slot_logits, pp.refine_card_logits = eager_rsl, eager_rcl
        pp.flat_legal_mask = eager_flm
        first = (str(exc).strip().splitlines() or [""])[0][:200]
        return f"parts not compiled ({type(exc).__name__}: {first})"
    return "parts compiled"


def value_only(model) -> None:
    """Keep only the value head's (and optional stage head's) gradients: the optimizer leaves everything else alone."""
    keep = {id(q) for q in model.value_head.parameters()}
    if getattr(model, "has_stage_head", False):
        keep |= {id(q) for q in model.stage_head.parameters()}
    for q in model.parameters():
        if id(q) not in keep:
            q.grad = None


def ppo(a) -> dict:
    torch = need_torch()
    fast_float32(torch, a)
    from balatro_meta.env import VecEnv

    e = engine()
    device = device_of(torch, a.cpu)
    if device.type == "cuda" and a.mem_fraction > 0:
        # B, lab #38: a cap under the card's memory, so going past it is an out-of-memory error (which halves the
        # micro-batch) instead of WSL's silent spill into system memory.
        cap_gpu_memory(torch, device, a.mem_fraction)
    folder = Path(a.dir)
    latest = folder / "latest.pt"
    best_path = folder / "best.pt"
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)  # the network's start and its sampling repeat for a seed (preflight's resume check)
    init_ck = None
    if latest.exists():
        model, ck = load_model(torch, latest, device)
        state = ck["state"]
        resume_grace_until = int(state["updates"]) + 2  # fresh VecEnvs finish short losses before full 8-ante wins
        print(f"Resuming from {latest}: {state['updates']} updates, {state['stats']['runs']:,} runs.", flush=True)
        if a.no_discard_cands and model.discards:
            print("Warning: --no-discard-cands is ignored on a resume; the checkpoint shows the discard candidates.",
                  flush=True)
        if ck.get("upgraded_from") == 3:
            print("A layout-3 checkpoint, loaded with the discard candidates hidden (it plays as it did).", flush=True)
        if state.get("micro") and state["micro"] < a.micro:
            a.micro = state["micro"]  # a micro-batch halved for memory stays halved
    else:
        init_state = {}
        if a.init:
            model, init_ck = load_model(torch, Path(a.init), device)
            init_state = init_ck.get("state") or {}
            print(f"Starting from {a.init}.", flush=True)
            if a.no_discard_cands != (not model.discards):
                print(f"Warning: --init's network {'hides' if not model.discards else 'shows'} the discard "
                      "candidates; --no-discard-cands does not change that.", flush=True)
        else:
            arch = str(getattr(a, "arch", "v1"))
            ff_a = int(a.width * 8 // 3) if arch == "v2" else a.width * 3
            model = build_model(torch, a.width, a.layers, a.heads, ff_a,
                                discards=not a.no_discard_cands, effects=not a.no_effects,
                                full_actions=bool(getattr(a, "full_actions", False)),
                                no_move_card=bool(getattr(a, "no_move_card", False)),
                                arch=arch).to(device)
            print("Starting from scratch." + (" Discard candidates hidden." if a.no_discard_cands else "")
                  + (" Item effects off." if a.no_effects else "")
                  + (" Full actions (BuyAndUse + RerollBoss) enabled." if getattr(a, "full_actions", False) else "")
                  + (" MoveCard masked." if getattr(a, "no_move_card", False) else ""),
                  flush=True)
        ck = None
        resume_grace_until = 0
        state = {"updates": 0, "steps": 0, "seconds": 0.0, "stats": new_stats(), "history": [], "recent": [],
                 "book": None}
        if "spread" in init_state:
            state["spread"] = init_state["spread"]
        if getattr(a, "init_beta", None) is not None:
            state["beta"] = float(a.init_beta)
        elif "beta" in init_state:
            state["beta"] = init_state["beta"]
        if getattr(a, "boost_skip_bias", 0.0) != 0.0 and hasattr(model, "kind_head"):
            with torch.no_grad():
                model.kind_head[-1].bias[SKIP_BLIND] += float(a.boost_skip_bias)
            print(f"Boosted kind_head bias[SkipBlind] by {a.boost_skip_bias:+.2f} at init for on-policy skip exploration.", flush=True)
        if getattr(a, "boost_bau_bias", 0.0) != 0.0 and hasattr(model, "kind_head"):
            with torch.no_grad():
                model.kind_head[-1].bias[BUY_AND_USE] += float(a.boost_bau_bias)
            print(f"Boosted kind_head bias[BuyAndUse] by {a.boost_bau_bias:+.2f} at init for on-policy BuyAndUse exploration.", flush=True)
    if getattr(a, "full_actions", False) and not getattr(model, "full_actions", False):
        model.set_full_actions(True)
        print("Unlocked full actions (BuyAndUse + RerollBoss) on loaded checkpoint.", flush=True)
    if getattr(a, "no_move_card", False) and not getattr(model, "no_move_card", False):
        model.set_no_move_card(True)
        print("Masked MoveCard on loaded checkpoint (eliminates free-reorder entropy farming).", flush=True)
    elif getattr(a, "allow_move_card", False) and getattr(model, "no_move_card", False):
        model.set_no_move_card(False)
        print("Unlocked MoveCard on loaded checkpoint (enables Death card positioning and hand scoring order).", flush=True)
    full_actions = bool(getattr(model, "full_actions", False))
    no_move_card = bool(getattr(model, "no_move_card", False))
    stakes = parse_stakes(getattr(a, "stake", 1), getattr(a, "stakes", None))
    eval_stake = stakes[-1]
    reference = None
    if getattr(a, "eval_reference", None):
        if a.eval_every <= 0 or not 0 < a.eval_drop_pp <= 100:
            raise ValueError("an evaluation reference requires periodic evaluations and a positive drop in points")
        reference = evaluation_reference(json.loads(Path(a.eval_reference).read_text()), eval_stake,
                                         eval_seeds(e, EVAL_BASE, a.eval_runs))
    torch.manual_seed(a.seed * 1_000_003 + state["updates"])  # a resumed run samples the same from the same checkpoint
    proj_lr_mult = float(getattr(a, "proj_lr_mult", 1.0))
    if abs(proj_lr_mult - 1.0) > 1e-6:
        proj_p, base_p = [], []
        for pname, param in model.named_parameters():
            (proj_p if "shop_prev_proj" in pname else base_p).append(param)
        if proj_p:
            opt = torch.optim.Adam(
                [{"params": base_p, "lr": a.lr, "lr_mult": 1.0},
                 {"params": proj_p, "lr": a.lr * proj_lr_mult, "lr_mult": proj_lr_mult}],
                eps=1e-5,
            )
            print(f"Param-group LR boost: shop_prev_proj at {proj_lr_mult:.1f}x actor LR.", flush=True)
        else:
            opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
    if ck and "opt" in ck:
        if len(ck["opt"].get("param_groups", ())) == len(opt.param_groups):
            opt.load_state_dict(ck["opt"])
        else:
            print("Skipping saved optimizer state (param_group count changed).", flush=True)
    critic = None
    critic_opt = None
    use_sep_critic = bool(getattr(a, "separate_critic", False) or (ck and "critic" in ck))
    use_priv_critic = bool(
        use_sep_critic and (
            getattr(a, "priv_critic", False)
            or (ck and int((ck.get("critic_cfg") or {}).get("priv_dim", 0)) > 0)
        )
    )
    priv_dim = int(getattr(e, "PRIV_OBS_LEN", 128)) if use_priv_critic else 0
    if use_sep_critic:
        c_arch = str(model.cfg.get("arch", "v1"))
        c_w = int(getattr(a, "critic_width", 256))
        init_ccfg = (init_ck.get("critic_cfg") or {}) if init_ck else {}
        init_c_match = bool(
            init_ck and "critic" in init_ck
            and c_arch == init_ccfg.get("arch", "v1")
            and c_w == init_ccfg.get("d")
            and int(getattr(a, "critic_layers", 4)) == init_ccfg.get("layers")
        )
        ccfg = dict(ck["critic_cfg"]) if (ck and "critic_cfg" in ck) else {
            "arch": c_arch,
            "d": c_w,
            "layers": int(getattr(a, "critic_layers", 4)),
            "heads": int(init_ccfg.get("heads", getattr(a, "critic_heads", 4))) if init_c_match else int(getattr(a, "critic_heads", 4)),
            "ff": int(init_ccfg["ff"]) if (init_c_match and "ff" in init_ccfg) else (int(c_w * 8 // 3) if c_arch == "v2" else c_w * 3),
            "discards": model.discards,
            "effects": model.effects,
            "full_actions": full_actions,
            "no_move_card": no_move_card,
            "stage_head": True,
        }
        ccfg.setdefault("arch", "v1")
        if use_priv_critic:
            ccfg["priv_dim"] = priv_dim
        critic = build_model(torch, **ccfg).to(device)
        if ck and "critic" in ck:
            load_widened(torch, critic, ck["critic"])
        elif init_c_match:
            load_widened(torch, critic, init_ck["critic"])
            print("Initialized separate critic from --init checkpoint's critic weights.", flush=True)
        elif (getattr(a, "critic_init_actor", False)
              and ccfg["arch"] == model.cfg.get("arch", "v1")
              and ccfg["d"] == model.cfg["d"]
              and ccfg["layers"] == model.cfg["layers"]):
            critic.load_state_dict(model.state_dict(), strict=False)
            print("Initialized separate critic backbone from Actor weights (strict=False).", flush=True)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=float(getattr(a, "critic_lr", 1.5e-4)), eps=1e-5)
        if ck and "critic_opt" in ck:
            critic_opt.load_state_dict(ck["critic_opt"])
        priv_tag = f", priv_dim={priv_dim} (Asymmetric PPO: Actor stays 100% fair-play)" if use_priv_critic else ""
        print(f"Separate critic: w={ccfg['d']}, L={ccfg['layers']}, H={ccfg['heads']}, stage_head=True{priv_tag} "
              f"({sum(p.numel() for p in critic.parameters()):,} weights, lr={getattr(a, 'critic_lr', 1.5e-4):.1e}).",
              flush=True)
    pp = Parts(torch, model, value_detached=True)
    N, T = a.envs, a.steps
    # The learner's engine (lab #38): the engine makes the moves with no decision in them and refuses a null move.
    env = VecEnv(N, seed=a.seed * 1_000_003 + state["updates"], stake=stakes[0], threads=a.threads,
                 auto=True, skips=a.skips, full_actions=full_actions)
    if len(stakes) > 1:
        env.set_stakes(stakes)
        print(f"Multi-stake training across stakes {stakes} (evaluator on stake {eval_stake}).", flush=True)
    elif eval_stake != 1:
        print(f"Training and evaluating at stake {eval_stake}.", flush=True)
    env.discard_candidates(model.discards)  # smoke-4 hides them: the engine skips the work
    snap_active = a.snapshot_prob > 0 or (a.snapshot_prob_end is not None and a.snapshot_prob_end > 0)
    cur_snap_prob = scheduled_snapshot_prob(a.snapshot_prob, a.snapshot_prob_end, state["updates"], a.max_updates)
    if snap_active:
        env.set_snapshots(cur_snap_prob, a.snapshot_min_ante, a.snapshot_max_ante)
        anneal = "" if a.snapshot_prob_end is None else f" -> {a.snapshot_prob_end:.2f}"
        print(f"Snapshot restarts: prob={a.snapshot_prob:.2f}{anneal} (now {cur_snap_prob:.2f}), "
              f"antes {a.snapshot_min_ante}-{a.snapshot_max_ante} "
              "(hidden state fair-copied; excluded from fresh stats).", flush=True)
    # Training never plays a seed the evaluator or the exam plays (B, lab #38): the engine passes over them.
    held_out = eval_seeds(e, EVAL_BASE, max(a.eval_runs, EVAL_RUNS)) + eval_seeds(e, EXAM_BASE, EVAL_RUNS)
    if a.reserve_base is not None:
        held_out.extend(eval_seeds(e, a.reserve_base, a.reserve_runs))
    env.reject_seeds(held_out)
    held_set = set(held_out)
    critic_bf16 = bool(getattr(a, "critic_bf16", False)) and critic is not None and device.type == "cuda"
    if critic_bf16:
        print("Disjoint critic BF16 autocast enabled (Actor stays FP32/TF32).", flush=True)
    if a.compile:
        t0 = time.time()
        sample_obs = torch.from_numpy(env.observe().copy()).to(device)
        how = compile_encode(torch, model, device, sample_obs, min(a.micro, a.minibatch))
        how_p = compile_parts(torch, pp, device, sample_obs, min(a.micro, a.minibatch))
        print(f"The network: {how}, {how_p} ({time.time() - t0:.0f} s).", flush=True)
        if critic is not None:
            t0c = time.time()
            how_c = compile_encode(torch, critic, device, sample_obs, min(a.micro, a.minibatch), use_bf16=critic_bf16)
            print(f"The critic: {how_c} ({time.time() - t0c:.0f} s).", flush=True)
    lay = layout()
    obs_len = e.OBS_LEN
    buf_x = torch.zeros(T, N, obs_len, dtype=torch.float16, device=device)
    buf_legal = torch.zeros(T, N, N_KINDS, dtype=torch.bool, device=device)
    buf_kind = torch.zeros(T, N, dtype=torch.long, device=device)
    buf_slot = torch.zeros_like(buf_kind)
    buf_to = torch.zeros_like(buf_kind)
    buf_cards = torch.zeros(T, N, MAX_HAND, dtype=torch.bool, device=device)
    buf_logp = torch.zeros(T, N, device=device)
    buf_v = torch.zeros(T, N, N_VALUES, device=device)  # the heads' values, each in units of its spread
    buf_priv = torch.zeros(T, N, priv_dim, dtype=torch.float16, device=device) if use_priv_critic else None
    # Small scalar rollout buffers live in CPU NumPy during play and upload ONCE after T steps (avoids ~10k tiny H2D ops).
    buf_r_np = np.zeros((T, N, N_VALUES), dtype=np.float32)
    buf_done_np = np.zeros((T, N), dtype=np.float32)
    buf_gamma_np = np.ones((T, N), dtype=np.float32)
    buf_shop_np = np.zeros((T, N), dtype=np.bool_)
    buf_stage_np = np.full((T, N), -1, dtype=np.int8)
    rs_rollout = int(getattr(a, "round_solver_rollout", 0))
    buf_ovr_np = np.zeros((T, N), dtype=np.bool_) if rs_rollout > 0 else None
    ovr_step_np = np.zeros(N, dtype=np.bool_) if rs_rollout > 0 else None
    if rs_rollout > 0:
        print(f"Round-Solver-Assisted PPO enabled: max_hands={rs_rollout}, solver_bc_coef={float(getattr(a, 'solver_bc_coef', 0.15))}", flush=True)
    overlap = bool(getattr(a, "overlap", False)) and N >= 2
    if overlap and not hasattr(env._env, "step_range"):
        overlap = False
        print("Overlapped play is off: this engine was built before step_range (run make build).", flush=True)
    if overlap:
        print("Overlapped play: the GPU chooses half the games' moves while the CPU steps the other half.", flush=True)
    del lay
    moves = np.zeros(N, np.int64)
    blinds = np.zeros(N, np.int64)
    ep_start = np.zeros(N, np.int64)
    rec: dict[int, tuple[str, list]] = {}
    watch = Watch(Path(os.environ["BM_WATCH_DIR"]) if os.environ.get("BM_WATCH_DIR") else None,
                  "network (PPO)", None, a.threads, stakes)
    watch.history = state.get("history", [])
    stats = state["stats"]
    recent: list = state.get("recent", [])
    recent_by_stake: dict[str, list] = state.get("recent_by_stake", {})
    stats_by_stake: dict[str, list] = state.get("stats_by_stake", {})
    env_stakes = [int(stakes[j % len(stakes)]) for j in range(N)]
    book = RunBook(e.HAND_NAMES, state.get("book"), block_runs=a.block_runs)
    stop = {"now": False}

    def on_signal(*_):
        stop["now"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    t_start = time.time()
    seconds0 = state["seconds"]
    last_save = time.time()
    trunc = 0

    def finish(i: int, won: bool, ante: int) -> None:
        stage = 24 if won else ended_stage(int(blinds[i]), ante)
        final = 9 if won else min(max(ante, 1), 8)
        stats["runs"] += 1
        stats["wins"] += int(won)
        stats["moves"] += int(moves[i])
        stats["ante_hist"][final - 1] += 1
        recent.append((int(won), final))
        if len(recent) > 10000:
            del recent[:-5000]
        if len(stakes) > 1:
            sk = str(env_stakes[i])
            sb = stats_by_stake.setdefault(sk, [0, 0])
            sb[0] += int(won)
            sb[1] += 1
            rb = recent_by_stake.setdefault(sk, [])
            rb.append((int(won), final))
            if len(rb) > 800:
                del rb[:-400]
        if i in rec:
            seed, mv = rec.pop(i)
            watch.sample(seed, mv, won, final, stage)

    def save_all() -> None:
        state["seconds"] = seconds0 + time.time() - t_start
        state["stats"], state["recent"], state["history"] = stats, recent[-5000:], watch.history
        if recent_by_stake:
            state["recent_by_stake"] = {k: v[-400:] for k, v in recent_by_stake.items()}
            state["stats_by_stake"] = stats_by_stake
        state["book"] = book.state()
        extra = {"opt": opt.state_dict(), "state": state}
        if critic is not None:
            extra["critic"] = critic.state_dict()
            extra["critic_cfg"] = dict(critic.cfg)
            extra["critic_opt"] = critic_opt.state_dict()
        save(torch, latest, model, extra)

    guard = Guard(N, skips=a.skips, shop_cap=a.shop_cap, full_actions=full_actions, no_move_card=no_move_card)
    spread = Spread(state=state.get("spread"))
    value_params = list(model.value_head.parameters())
    value_ids = {id(q) for q in value_params}
    policy_params = [q for q in model.parameters() if id(q) not in value_ids]
    state.setdefault("beta", 1.0 if getattr(a, "init_beta", None) is None else float(a.init_beta))
    last_eval = state.get("last_eval")
    # The potential: each run's high-water mark of position and its last potential (lab #38).
    high = np.zeros(N, np.int64)
    phi = np.zeros(N, np.float64)
    last_losses: dict = {}

    def live() -> dict:
        """progress.json's numbers: the runs broken down (RunBook), and the latest 2,000 runs as the headline."""
        last = recent[-2000:]
        won = sum(w for w, _ in last)
        mean = sum(an for _, an in last) / max(len(last), 1)
        lo, hi = wilson(won, len(last))
        return {**book.fields(), "updates": state["updates"], "steps": state["steps"], "recent_runs": len(last),
                "recent_win_rate": won / max(len(last), 1), "recent_mean_ante": mean, "losses": last_losses,
                "win_rate": won / max(len(last), 1), "win_ci": [lo, hi], "mean_ante": mean}

    x_np = env.observe()
    priv_np = env.priv_observe() if use_priv_critic else None
    first = True
    while not stop["now"]:
        if seconds0 + time.time() - t_start >= a.hours * 3600:
            break
        if a.max_updates is not None and state["updates"] >= a.max_updates:
            break
        if snap_active:
            next_prob = scheduled_snapshot_prob(a.snapshot_prob, a.snapshot_prob_end, state["updates"], a.max_updates)
            if abs(next_prob - cur_snap_prob) > 1e-6:
                cur_snap_prob = next_prob
                env.set_snapshots(cur_snap_prob, a.snapshot_min_ante, a.snapshot_max_ante)
        model.eval()
        if critic is not None:
            critic.eval()
        buf_stage_np.fill(-1)
        ep_start.fill(0)
        t_play = time.time()
        for t in range(T):
            if stop["now"]:
                break
            x = torch.from_numpy(x_np).to(device)
            priv = torch.from_numpy(priv_np).to(device) if use_priv_critic else None
            legal_np = guard.mask(env.legal_kinds())
            legal = torch.from_numpy(legal_np).to(device)
            was_snap = env.is_snapshot() if snap_active else np.zeros(N, dtype=bool)
            # --overlap: the GPU chooses the second half's moves while the CPU steps the first half (same moves,
            # same games; only the order of the work changes).
            (kind, slot, to, cards, logp, v), kind_np, args, done, won, refused, ante = act_and_step(
                torch, pp, critic, env, x, legal, device, critic_bf16, split=(N // 2 if overlap else 0),
                greedy=bool(getattr(a, "greedy_play", False)), priv=priv,
                round_solver_hands=rs_rollout, ovr_out=ovr_step_np)
            cleared = env.cleared
            moves += 1
            blinds += cleared
            # The potential after the move (before a finished run is replaced): the high-water mark of position,
            # and the round's progress. Discounted by blinds: --gamma-blind on a transition that ends a blind or the
            # run, 1 on every other.
            depth_power = float(getattr(a, "depth_power", 1.0))
            r, g, high_now, phi_now = shaped(high, phi, env.position, env.progress, cleared, done, won,
                                             a.gamma_blind, depth_power=depth_power)
            r_win = won * WIN_REWARD
            r_depth = r - r_win - refused * REFUSED_COST - np.isin(kind_np, FREE) * FREE_COST
            cut = (moves >= MAX_MOVES) & ~done
            if cut.any():
                # A run cut short isn't lost: its last transition is bootstrapped with the value of where it stood
                # (B, lab #38: a cut valued at 0 is the time-limit-as-terminal error).
                after = torch.from_numpy(env.observe().copy()).to(device)
                after_priv = torch.from_numpy(env.priv_observe().copy()).to(device) if use_priv_critic else None
                idx = np.flatnonzero(cut)
                with torch.no_grad(), ppo_mod.critic_autocast(torch, device, critic_bf16, autocast):
                    v_mod = critic if critic is not None else model
                    _, _, cls_cut = (
                        v_mod.encode(after[idx], priv=after_priv[idx])
                        if after_priv is not None
                        else v_mod.encode(after[idx])
                    )
                    v_cut = v_mod.value(cls_cut).float().cpu().numpy() * np.array(spread.sigma())
                r_win = r_win.astype(np.float64)
                r_win[idx] += g[idx] * v_cut[:, WIN]
                r_depth[idx] += g[idx] * v_cut[:, DEPTH]
            ended = done | cut
            if ended.any() and snap_active:
                now_snap = env.is_snapshot()
                pos_now = env.positions_now().astype(np.int64)
                reset_high = np.where(now_snap, pos_now, 0)
                reset_phi = np.where(now_snap, depth_potential(pos_now, depth_power), 0.0)
                high = np.where(ended, reset_high, high_now)
                phi = np.where(ended, reset_phi, phi_now)
            else:
                high = np.where(ended, 0, high_now)
                phi = np.where(ended, 0.0, phi_now)
            seconds = seconds0 + time.time() - t_start
            if done.any():
                for idx_e, end in env.take_endings():
                    if not was_snap[idx_e]:
                        book.add(end, seconds)
            cut_logs = {}
            for i in np.flatnonzero(cut):
                if not was_snap[i]:
                    book.add(env.cut_run(int(i)), seconds)
                else:
                    env.cut_run(int(i))
                if int(i) in rec:
                    cut_logs[int(i)] = env.run_moves(int(i))
                seed_next = e.run_seed(a.seed + 7919, trunc)
                while seed_next in held_set:
                    trunc += 1
                    seed_next = e.run_seed(a.seed + 7919, trunc)
                env.set_seed(int(i), seed_next)
                trunc += 1
            guard.after(kind_np, refused, ended)
            guard.count_shop(legal_np, ended)
            # A saved run keeps every move it made, the engine's own among them (Env's log), so it replays.
            for i in list(rec):
                if ended[i]:
                    log = cut_logs.get(i) if cut[i] else env.ended_moves(i)
                    rec[i] = (rec[i][0], [[int(k), int(v)] for k, v in log])
            for i in np.flatnonzero(ended):
                if not cut[i]:
                    estage = 24 if won[i] else ended_stage(int(blinds[i]), int(ante[i]))
                    buf_stage_np[int(ep_start[i]):t + 1, int(i)] = estage
                ep_start[i] = t + 1
                if not was_snap[i]:
                    finish(int(i), bool(won[i]), int(ante[i]))
                moves[i], blinds[i] = 0, 0
            if ended.any() and watch.dir and len(rec) < 4:
                now_snap_rec = env.is_snapshot() if snap_active else np.zeros(N, dtype=bool)
                fresh = [int(i) for i in np.flatnonzero(ended) if not now_snap_rec[i] and rng.random() < 0.02]
                if fresh:
                    seeds = env.seeds()
                    for i in fresh:
                        rec[i] = (seeds[i], [])
            buf_x[t] = x.half()
            if buf_priv is not None:
                buf_priv[t] = priv.half()
            buf_legal[t] = legal
            buf_kind[t], buf_slot[t], buf_to[t], buf_cards[t] = kind, slot, to, cards
            buf_logp[t], buf_v[t] = logp.float(), v.float()
            buf_r_np[t, :, 0] = r_win
            buf_r_np[t, :, 1] = r_depth
            buf_done_np[t] = ended
            buf_gamma_np[t] = g
            buf_shop_np[t] = Guard.in_shop(legal_np)
            if buf_ovr_np is not None and ovr_step_np is not None:
                buf_ovr_np[t] = ovr_step_np
            x_np = env.observe()
            if use_priv_critic:
                priv_np = env.priv_observe()
            if ended.any():
                stats["elapsed"] = seconds
                stats["rate"] = stats["runs"] / max(seconds, 1e-9)
                watch.report(stats, extra=live)  # at most once a second
        if stop["now"]:
            break  # a part-played batch isn't learned from; the runs start afresh on the next start
        # Upload compact scalar rollout buffers in one batch instead of ~10k tiny per-step H2D copies.
        buf_r = torch.from_numpy(buf_r_np).to(device)
        buf_done = torch.from_numpy(buf_done_np).to(device)
        buf_gamma = torch.from_numpy(buf_gamma_np).to(device)
        buf_shop = torch.from_numpy(buf_shop_np).to(device)
        buf_stage = torch.from_numpy(buf_stage_np).to(device)
        buf_ovr = torch.from_numpy(buf_ovr_np).to(device) if buf_ovr_np is not None else None
        # Advantages (GAE) from the value of where the runs are now.
        with torch.no_grad(), ppo_mod.critic_autocast(torch, device, critic_bf16, autocast):
            v_mod = critic if critic is not None else model
            last_x = torch.from_numpy(x_np).to(device)
            if use_priv_critic:
                last_priv = torch.from_numpy(priv_np).to(device)
                _, _, last_cls = v_mod.encode(last_x, priv=last_priv)
            else:
                _, _, last_cls = v_mod.encode(last_x)
            last_v = v_mod.value(last_cls).float()
        # Each head's GAE in returns (its values times its spread), discounted by each transition's own discount.
        sig = torch.tensor(spread.sigma(), device=device)
        vals = buf_v * sig
        last_v = last_v * sig
        adv2 = gae(torch, buf_r, vals, last_v, buf_done, buf_gamma, a.lam)
        ret2 = adv2 + vals
        # Each head's explained variance on this batch (S, lab #38): 1 - Var(return - value) / Var(return).
        explained = [round(float(1.0 - (ret2[..., h] - vals[..., h]).var() / ret2[..., h].var()), 4)
                     if float(ret2[..., h].var()) > 1e-12 else float("nan") for h in range(N_VALUES)]  # nan: no spread
        # The play's advantage: the win head's plus beta times the depth head's (normalised below).
        adv = adv2[..., WIN] + state["beta"] * adv2[..., DEPTH]
        # The spreads take in this batch's returns; the value targets are in the new units.
        spread.update(torch, critic if critic is not None else model, ret2)
        state["spread"] = spread.state()
        ret = ret2 / torch.tensor(spread.sigma(), device=device)
        # The update.
        t_learn = time.time()
        gpu_play = None
        if device.type == "cuda":
            # What playing held (B, lab #38), then a clean slate, so the minibatch check sees learning only.
            gpu_play = torch.cuda.max_memory_reserved(device) / 2 ** 30
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        if critic is not None:
            critic.train()
        flat = lambda z: z.reshape(T * N, *z.shape[2:])
        fx, fl, fk, fs, ft, fc = (flat(buf_x), flat(buf_legal), flat(buf_kind), flat(buf_slot), flat(buf_to),
                                  flat(buf_cards))
        fsh = flat(buf_shop)
        fstage = flat(buf_stage)
        fovr = flat(buf_ovr) if buf_ovr is not None else None
        fpriv = flat(buf_priv) if buf_priv is not None else None
        flp, fadv, fret = flat(buf_logp), flat(adv), ret.reshape(T * N, N_VALUES)
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8)
        losses = {"policy": 0.0, "value": 0.0, "entropy": 0.0, "clip": 0.0, "kl": 0.0, "kl_brake": 0.0,
                  "entropy_shop": 0.0, "entropy_round": 0.0}
        nb = 0
        # A small steady learning rate (lab #38), halved at each fall back to the best network; --lr-end adds smooth
        # cosine decay across --max-updates, while --lr-fall restores the legacy wall-clock fall to a tenth.
        done_frac = min(1.0, (seconds0 + time.time() - t_start) / max(a.hours * 3600, 1.0))
        base_step_lr = scheduled_lr(a.lr, getattr(a, "lr_end", None), state["updates"], a.max_updates)
        cur_ent_coef = scheduled_ent_coef(a.ent_coef, getattr(a, "ent_coef_end", None), state["updates"], a.max_updates)
        for group in opt.param_groups:
            group["lr"] = (
                base_step_lr * float(group.get("lr_mult", 1.0)) * state.get("lr_scale", 1.0)
                * (1.0 - 0.9 * done_frac if a.lr_fall else 1.0)
            )
        # The first updates from a copied network train its value head only, on the network's own runs: how it
        # plays stays exactly the copy until the value can judge its moves.
        warm = state["updates"] < state.setdefault("warm_until", a.value_warmup if a.init else 0)
        # With --separate-critic, Actor NEVER gets value gradients; with --joint-value, shared backbone does after warmup.
        pp.value_detached = True if (critic is not None or warm or not getattr(a, "joint_value", False)) else False
        batch = (fx, fl, fk, fs, ft, fc, flp, fadv, fret, fsh, fstage, fpriv) if fpriv is not None else (
            fx, fl, fk, fs, ft, fc, flp, fadv, fret, fsh, fstage
        )
        braked = False
        brake_at = None
        breaches = 0
        first_kl = None
        # The brake (S's default, lab #38, after the smoke run threw most batches away on 171 of 300 updates): a
        # breach lowers the rate for the rest of the pass, x --brake-factor each time down to --brake-floor of the
        # update's rate, and the batch is always learned from in full. `--brake stop` is the old brake (the rest of the
        # batch thrown away). rate_share: the mean of the rate used over the pass's steps, as a share of the update's.
        base_lr = [g["lr"] for g in opt.param_groups]
        scale = 1.0
        scale_sum = 0.0
        kl_max = 0.0
        outliers = [0.0, 0.0]
        by_kind = dict.fromkeys(OUTLIER_KINDS, 0)
        breaches_clamped = 0
        first_kl_full = None
        if getattr(a, "check_full_kl", False) and not warm and (state["updates"] + 1) % 10 == 0:
            first_kl_full = whole_batch_kl(torch, pp, batch, T * N, a.micro, device)
        for _ in range(a.epochs):
            perm = torch.randperm(T * N, device=device)
            for k in range(0, T * N, a.minibatch):
                opt.zero_grad(set_to_none=True)
                if critic_opt is not None:
                    critic_opt.zero_grad(set_to_none=True)
                # Out of GPU memory (lab #38: the candidates' tokens add to every step, and a run started unattended
                # must not crash on it): the micro-batch halves and the minibatch is tried again. The micro-batch
                # only splits the gradient's sum, so the step is the same.
                while True:
                    try:
                        got = ppo_grads(torch, pp, batch, perm[k:k + a.minibatch], a.micro, device, a.clip,
                                        a.value_coef, cur_ent_coef, warm, a.shop_ent_mult, a.dual_clip,
                                        float(getattr(a, "stage_coef", 0.0)), critic=critic, critic_bf16=critic_bf16,
                                        shop_uni_coef=float(getattr(a, "shop_uni_coef", 0.0)),
                                        fovr=fovr, solver_bc_coef=float(getattr(a, "solver_bc_coef", 0.15)))
                        if device.type == "cuda" and a.micro > 256:
                            # Clear of the card's memory (lab #38): what the allocator holds is checked after every
                            # minibatch, and past 85% of the card the micro-batch halves at once. Past the card WSL
                            # spills into system memory and every step crawls, with no error to catch.
                            held = torch.cuda.max_memory_reserved(device)
                            card = torch.cuda.get_device_properties(device).total_memory
                            if held > 0.85 * card:
                                a.micro //= 2
                                state["micro"] = a.micro
                                torch.cuda.empty_cache()
                                torch.cuda.reset_peak_memory_stats(device)
                                print(f"GPU memory held {held / 2 ** 30:.1f} of {card / 2 ** 30:.1f} GB: the "
                                      f"micro-batch is now {a.micro}.", flush=True)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if a.micro <= 64:
                            raise
                        opt.zero_grad(set_to_none=True)
                        if critic_opt is not None:
                            critic_opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        if device.type == "cuda":
                            torch.cuda.reset_peak_memory_stats(device)  # B: the failed attempt's peak doesn't count
                        a.micro //= 2
                        state["micro"] = a.micro
                        print(f"Out of GPU memory: the micro-batch is now {a.micro}.", flush=True)
                if first_kl is None:
                    # Before any step the play hasn't moved, so this is about 0 unless acting and learning disagree
                    # (B, lab #38: precision, a stale input).
                    first_kl = got["kl"]
                kl_max = max(kl_max, got["kl"])  # B's nit: a pass that breaches over and over shows here
                kl_read = got["kl"] if a.brake_kl == "raw" else got["kl_brake"]
                outliers[0] += got["outliers_shop"]
                outliers[1] += got["outliers_round"]
                for name in OUTLIER_KINDS:
                    by_kind[name] += int(got[name])
                if not warm and a.target_kl and got["kl_brake"] > 1.5 * a.target_kl:
                    breaches_clamped += 1  # counted whichever reading drives the brake (B: S's drift question)
                if not warm and a.target_kl and kl_read > 1.5 * a.target_kl:
                    breaches += 1
                    if not braked:
                        braked, brake_at = True, nb
                    if a.brake == "stop":
                        # The old brake: this update has already moved the play as far as one update should.
                        opt.zero_grad(set_to_none=True)
                        break
                    scale = max(scale * a.brake_factor, a.brake_floor)
                    for g, lr0 in zip(opt.param_groups, base_lr, strict=True):
                        g["lr"] = lr0 * scale
                scale_sum += scale
                if critic is not None:
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), a.max_grad)
                    critic_opt.step()
                    if not warm:
                        torch.nn.utils.clip_grad_norm_(policy_params, a.max_grad)
                        opt.step()
                else:
                    if warm:
                        value_only(model)
                    # The value head's gradient is clipped apart from the policy's (B, lab #38), so a spike in the value
                    # loss (the first wins) can't shrink the policy's step.
                    torch.nn.utils.clip_grad_norm_(policy_params, a.max_grad)
                    torch.nn.utils.clip_grad_norm_(value_params, a.max_grad)
                    opt.step()
                for key in losses:
                    losses[key] += got[key]
                nb += 1
            if braked and a.brake == "stop":
                break
        for g, lr0 in zip(opt.param_groups, base_lr, strict=True):
            g["lr"] = lr0
        state["updates"] += 1
        state["braked"] = state.get("braked", 0) + int(braked)
        # B's rate rule (lab #38), applied once at update --lr-rule-at: no brake and under 3% clipped over the
        # updates so far doubles the rate; the brake on more than a quarter of them halves it.
        state.setdefault("early", []).append([int(braked), losses["clip"] / max(nb, 1)])
        if a.lr_rule_at and state["updates"] == a.lr_rule_at and "lr_rule" not in state:
            early = state["early"][-a.lr_rule_at:]
            brakes = sum(b for b, _ in early)
            clip_mean = sum(c for _, c in early) / max(len(early), 1)
            factor = 2.0 if brakes == 0 and clip_mean < 0.03 else 0.5 if brakes > len(early) / 4 else 1.0
            state["lr_scale"] = state.get("lr_scale", 1.0) * factor
            state["lr_rule"] = {"brakes": brakes, "clip": round(clip_mean, 4), "factor": factor}
            print(f"B's rate rule at update {state['updates']}: {brakes} brakes, clipped {clip_mean:.3f} on average: "
                  f"rate x{factor}", flush=True)
        gpu_peak = gpu_reserved = None
        if device.type == "cuda":
            # The GPU's memory each update (B, lab #38): past the card's memory, WSL's driver backs it with system
            # memory instead of failing, and learning crawls (preflight on 5aec9ed: 12.7 of 12.0 GB, 1,434 moves a
            # second). The cap (--mem-fraction) makes that an out-of-memory error, which halves the micro-batch;
            # and a peak over 90% of the card halves it before the next update.
            gpu_peak = torch.cuda.max_memory_allocated(device) / 2 ** 30
            gpu_reserved = torch.cuda.max_memory_reserved(device) / 2 ** 30
            total = torch.cuda.get_device_properties(device).total_memory / 2 ** 30
            torch.cuda.reset_peak_memory_stats(device)
            if gpu_peak > 0.9 * total and a.micro > 256:
                a.micro //= 2
                state["micro"] = a.micro
                print(f"GPU memory peak {gpu_peak:.1f} of {total:.1f} GB: the micro-batch is now {a.micro}.",
                      flush=True)
        if first:
            # How long an update takes, and how close it came to the GPU's memory.
            first = False
            mem = ""
            if gpu_peak is not None:
                mem = f"; GPU memory peak {gpu_peak:.1f} of {total:.1f} GB"
                if gpu_peak >= total:
                    mem += " (past the card's memory: spilled into system memory)"
            print(f"update {state['updates']} took {time.time() - t_play:.0f} s: playing {t_learn - t_play:.0f} s, "
                  f"learning {time.time() - t_learn:.0f} s{mem}", flush=True)
        state["steps"] += T * N
        el_s = seconds0 + time.time() - t_start
        stats["elapsed"] = el_s
        stats["rate"] = stats["runs"] / max(el_s, 1e-9)
        last = recent[-2000:]
        win_recent = sum(w for w, _ in last) / max(len(last), 1)
        ante_recent = sum(an for _, an in last) / max(len(last), 1)
        if not watch.history or el_s - watch.history[-1][0] >= 60:
            watch.history.append([round(el_s, 1), stats["runs"], round(ante_recent, 4), round(win_recent, 5)])
        last_losses = {k: round(v / max(nb, 1), 5) for k, v in losses.items()}
        last_losses["first_kl"] = round(first_kl or 0.0, 6)
        last_losses["explained_win"], last_losses["explained_depth"] = explained
        # Where the update's time went (lab #38: CPU or GPU decides what hardware helps).
        play_s, learn_s = t_learn - t_play, time.time() - t_learn
        last_losses["play_s"], last_losses["learn_s"] = round(play_s, 1), round(learn_s, 1)
        state.setdefault("timing", []).append([round(play_s, 2), round(learn_s, 2)])
        state["timing"] = state["timing"][-50:]
        # The training's log on disk, every update (S, lab #38: the smoke run left none): the brake and the share of
        # the batch learned from, the time, the losses and each head's explained variance.
        per_pass = -(-(T * N) // a.minibatch)
        row = {"update": state["updates"], "steps": state["steps"], "seconds": round(seconds0 + time.time() - t_start, 1),
               "braked": braked, "brake_at": brake_at, "breaches": breaches, "minibatches": nb,
               "learned_share": round(nb / max(per_pass * a.epochs, 1), 4),
               "rate_share": round(scale_sum / max(nb, 1), 4),
               "micro": a.micro, "gpu_peak_gb": None if gpu_peak is None else round(gpu_peak, 2),
               "gpu_reserved_gb": None if gpu_reserved is None else round(gpu_reserved, 2),
               "gpu_play_gb": None if gpu_play is None else round(gpu_play, 2),
               "kl_max": round(kl_max, 5), "brake_kl": a.brake_kl, "dual_clip": a.dual_clip,
               "breaches_clamped": breaches_clamped,
               "outliers_shop": int(outliers[0]), "outliers_round": int(outliers[1]), **by_kind,
               **free_pick_shares(fk, fs),
               "first_kl_full": None if first_kl_full is None else round(first_kl_full, 7),
               "lr": round(opt.param_groups[0]["lr"], 8), "ent_coef": round(cur_ent_coef, 6), "beta": state["beta"],
               "snapshot_prob": round(cur_snap_prob, 4) if snap_active else 0.0,
               "spreads": [round(x, 5) for x in spread.sigma()], **last_losses,
               "recent_win_rate": round(sum(w for w, _ in recent[-2000:]) / max(len(recent[-2000:]), 1), 5),
               "recent_mean_ante": round(sum(an for _, an in recent[-2000:]) / max(len(recent[-2000:]), 1), 4)}
        if len(stakes) > 1 and recent_by_stake:
            swr = {}
            for sk in sorted(recent_by_stake, key=int):
                rb = recent_by_stake[sk][-400:]
                sb = stats_by_stake.get(sk, [0, 0])
                swr[sk] = {
                    "win_rate": round(sum(w for w, _ in rb) / max(len(rb), 1), 5),
                    "runs": len(rb),
                    "total_win_rate": round(sb[0] / max(sb[1], 1), 5),
                    "total_runs": int(sb[1]),
                }
            row["stake_win_rate"] = swr
        folder.mkdir(parents=True, exist_ok=True)
        # No NaN in the log (B): JSON has none, so a NaN (an explained variance with no wins yet) is written as null.
        row = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.items()}
        with open(folder / "train_log.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        if a.report:
            log_copy = Path(a.report).with_name(Path(a.report).stem + "-log.jsonl")
            log_copy.parent.mkdir(parents=True, exist_ok=True)
            with open(log_copy, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        hist = state.setdefault("rate_hist", [])
        hist.append(row["rate_share"])
        del hist[:-max(a.stop_window, 1)]
        low = rate_share_stop(hist, a.stop_window, a.stop_rate_share)
        if low is not None:
            # S's early stop (lab #38): a brake held down this long is a broken run; smoke-4 spent 300 updates at
            # its floor to say what update 300 already said. Saved and reported as usual, then stopped.
            print(f"Stopped: the mean rate share over the last {a.stop_window} updates is {low:.2f}, under "
                  f"{a.stop_rate_share} (S's early stop).", flush=True)
            state["stopped_by_rate"] = {"update": state["updates"], "mean_rate_share": round(low, 4)}
            stop["now"] = True
        if a.eval_every and state["updates"] % a.eval_every == 0:
            # The evaluator: the evaluator's seeds with the likeliest moves, the checkpoint kept beside its numbers.
            model.eval()
            t_ev = time.time()
            ev_stats, ev_stages, ev_book = play_seeds(torch, pp, device, e, eval_seeds(e, EVAL_BASE, a.eval_runs),
                                                      a.eval_envs, a.threads, a.skips, a.shop_cap,
                                                      stake=eval_stake, full_actions=full_actions,
                                                      no_move_card=no_move_card)
            lo_e, hi_e = wilson(ev_stats["wins"], ev_stats["runs"])
            ev_f = ev_book.fields()
            ev_pr = ev_f.get("per_run") or {}
            ev_sh = ev_f.get("strategy_health") or {}
            ev_co = ev_f.get("cohorts") or {}
            ev = {"updates": state["updates"], "steps": state["steps"], "runs": ev_stats["runs"],
                  "eval_stake": eval_stake, "seed_base": EVAL_BASE, "stage_encoding": "lost_blind_v2",
                  "refused_moves": ev_book.total["refused"], "refusal_examples": ev_stats["refusal_examples"],
                  "rules": RULES, "skips": a.skips, "full_actions": full_actions, "no_move_card": no_move_card,
                  "win_rate": ev_stats["wins"] / max(ev_stats["runs"], 1), "win_ci": [lo_e, hi_e],
                  "mean_ante": sum((i + 1) * k for i, k in enumerate(ev_stats["ante_hist"])) / max(ev_stats["runs"], 1),
                  "survival": survival(ev_stats["ante_hist"]), "run_stages": "".join(ev_stages),
                  "vouchers_per_run": round(ev_pr.get("vouchers", 0.0), 3),
                  "packs_per_run": round(ev_pr.get("packs", 0.0), 3),
                  "rerolls_per_run": round(ev_pr.get("rerolls", 0.0), 3),
                  "money_at_end_per_run": round(ev_pr.get("money_at_end", 0.0), 1),
                  "bull_bootstraps_win_share": ev_sh.get("bull_bootstraps_win_share"),
                  "seconds": round(time.time() - t_ev, 1), "explained": explained}
            if "deck_size" in ev_pr:
                ev.update({
                    "money_earned_per_run": round(ev_pr["money_earned"], 1),
                    "money_spent_per_run": round(ev_pr["money_spent"], 1),
                    "spend_ratio": round(ev_pr.get("spend_ratio", 0.0), 4),
                    "planets_per_run": round(ev_pr["planets_used"], 2),
                    "tarots_per_run": round(ev_pr["tarots_used"], 2),
                    "spectrals_per_run": round(ev_pr["spectrals_used"], 2),
                    "hand_levels_gained_per_run": round(ev_pr["hand_levels_gained"], 2),
                    "max_hand_level_per_run": round(ev_pr["max_hand_level"], 2),
                    "deck_size_per_run": round(ev_pr["deck_size"], 2),
                    "enhanced_cards_per_run": round(ev_pr["enhanced_cards"], 2),
                    "edition_cards_per_run": round(ev_pr["edition_cards"], 2),
                    "seal_cards_per_run": round(ev_pr["seal_cards"], 2),
                    "jokers_sold_per_run": round(ev_pr["jokers_sold"], 2),
                    "eternals_bought_per_run": round(ev_pr["eternals_bought"], 2),
                    "perishables_bought_per_run": round(ev_pr["perishables_bought"], 2),
                    "rentals_bought_per_run": round(ev_pr["rentals_bought"], 2),
                })
            if ev_co:
                ev["cohorts"] = ev_co
            # The depth head's weight steps down as the win rate rises (B's rule; undone after a 2 SE fall).
            ev["beta_before"] = state["beta"]
            if reference is not None:
                if evaluation_regression(reference, ev, last_eval, a.eval_drop_pp):
                    print(f"Stopping after two paired regressions on stake {eval_stake}.", flush=True)
                    state["stopped_by_evaluation"] = state["updates"]
                    stop["now"] = True
                print(f"Paired evaluation vs reference: {ev['evaluation_guard']['delta_pp']:+.2f} pp.", flush=True)
            state["beta"], why = next_beta(state["beta"], last_eval, ev)
            ev["beta"] = state["beta"]
            if why:
                print(why, flush=True)
            last_eval = ev
            state["last_eval"] = ev
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / "evals.jsonl", "a") as fh:
                fh.write(json.dumps(ev) + "\n")
            if ev_book.telemetry.jokers or ev_book.telemetry.stacks:
                write_json(folder / f"telemetry-u{state['updates']:06d}.json",
                           ev_book.telemetry.summarize(min_offered=10))
            if book.telemetry.jokers or book.telemetry.stacks:
                write_json(folder / "telemetry-train.json", book.telemetry.summarize(min_offered=20))
            ev_extra = {"eval": ev, "state": {"spread": spread.state(), "beta": state["beta"]}}
            if critic is not None:
                ev_extra["critic"] = critic.state_dict()
                ev_extra["critic_cfg"] = dict(critic.cfg)
            save(torch, folder / f"eval-{state['updates']:06d}.pt", model, ev_extra)
            rich_s = ""
            if "money_spent_per_run" in ev:
                ex_h = (ev.get("cohorts") or {}).get("excl_hallucination") or {}
                t_s = f", tarots {ex_h['tarots_used']:.1f} (excl. Halluc)" if "tarots_used" in ex_h else f", tarots {ev['tarots_per_run']:.1f}"
                rich_s = (f", spent ${ev['money_spent_per_run']:.0f}/${ev['money_earned_per_run']:.0f} "
                          f"({ev['spend_ratio']:.0%}), hand lvl {ev['max_hand_level_per_run']:.1f} "
                          f"(+{ev['hand_levels_gained_per_run']:.1f}), deck {ev['deck_size_per_run']:.1f} "
                          f"(enh {ev['enhanced_cards_per_run']:.1f}, seals {ev['seal_cards_per_run']:.1f}){t_s}")
            print(f"eval at update {state['updates']} ({state['steps']:,} moves): won {ev['win_rate']:.2%} "
                  f"({lo_e:.2%} to {hi_e:.2%}) of {ev['runs']:,}, mean final ante {ev['mean_ante']:.2f}, "
                  f"vouchers {ev['vouchers_per_run']:.2f}, packs {ev['packs_per_run']:.2f}, "
                  f"rerolls {ev['rerolls_per_run']:.2f}{rich_s}, alive after "
                  f"each ante {ev['survival']} ({ev['seconds']:.0f} s)", flush=True)
            state.setdefault("evals", []).append({k: v for k, v in ev.items() if k != "run_stages"})
            if stop["now"]:
                break  # preserve this checkpoint before any mixed-stake rollback
        # Keep the best network so far; if play collapses, go back to it and learn more slowly.
        # Skip judging for 2 updates after resuming while fresh VecEnvs complete their first full-length wins.
        judged = recent[-a.judge_runs:]
        verdict = ("" if state["updates"] <= resume_grace_until
                   else judge_progress(state.get("best"), sum(w for w, _ in judged) / max(len(judged), 1),
                                       sum(an for _, an in judged) / max(len(judged), 1), len(judged), a.judge_runs,
                                       a.rollback_drop))
        if verdict == "best":
            state["best"] = {"win": sum(w for w, _ in judged) / len(judged),
                             "ante": sum(an for _, an in judged) / len(judged), "update": state["updates"],
                             "runs": stats["runs"]}
            best_extra = {"best": state["best"], "spread": spread.state()}
            if critic is not None:
                best_extra["critic"] = critic.state_dict()
                best_extra["critic_cfg"] = dict(critic.cfg)
            save(torch, best_path, model, best_extra)
        elif verdict == "collapse":
            b = state["best"]
            state["rollbacks"] = state.get("rollbacks", 0) + 1
            state["lr_scale"] = state.get("lr_scale", 1.0) * 0.5
            print(f"Play collapsed at update {state['updates']}: won {win_recent:.2%} of its last {len(last):,} runs, "
                  f"final ante {ante_recent:.2f} (best {b['win']:.2%} and {b['ante']:.2f} at update {b['update']}). "
                  f"Back to that network; learning rate now x{state['lr_scale']:g}.", flush=True)
            best_ck = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(best_ck["model"])
            if critic is not None and "critic" in best_ck:
                critic.load_state_dict(best_ck["critic"])
                critic_opt = torch.optim.Adam(critic.parameters(), lr=float(getattr(a, "critic_lr", 1.5e-4)), eps=1e-5)
            if "spread" in best_ck:
                spread = Spread(state=best_ck["spread"])
                state["spread"] = spread.state()
            opt = torch.optim.Adam(model.parameters(), lr=a.lr * state["lr_scale"], eps=1e-5)
            recent.clear()
            if state["rollbacks"] > a.max_rollbacks:
                print(f"It collapsed {state['rollbacks']} times; stopping here, with its best network kept.", flush=True)
                watch.report(stats, extra=live)
                break
        watch.report(stats, extra=live)
        if state["updates"] % a.print_every == 0:
            b = state.get("best")
            print(f"update {state['updates']}{' (value only)' if warm else ''}: {stats['runs']:,} runs, last "
                  f"{len(last):,}: won {win_recent:.2%}, mean final ante {ante_recent:.2f}; policy "
                  f"{losses['policy'] / max(nb, 1):.4f}, value {losses['value'] / max(nb, 1):.4f}, entropy "
                  f"{losses['entropy'] / max(nb, 1):.3f}, kl {losses['kl'] / max(nb, 1):.4f} (first {first_kl or 0.0:.5f}), "
                  f"clipped {losses['clip'] / max(nb, 1):.3f}, entropy shop/round "
                  f"{losses['entropy_shop'] / max(nb, 1):.3f}/{losses['entropy_round'] / max(nb, 1):.3f}, "
                  f"beta {state['beta']:.2f}, spreads {', '.join(f'{x:.4f}' for x in spread.sigma())}, explained "
                  f"{explained[WIN]:.2f}/{explained[DEPTH]:.2f}, "
                  f"play/learn {sum(t[0] for t in state['timing'][-a.print_every:]) / max(len(state['timing'][-a.print_every:]), 1):.0f}/"
                  f"{sum(t[1] for t in state['timing'][-a.print_every:]) / max(len(state['timing'][-a.print_every:]), 1):.0f} s, "
                  f"{T * N / max(sum(sum(t) for t in state['timing'][-a.print_every:]) / max(len(state['timing'][-a.print_every:]), 1), 1e-9):,.0f} moves/s, braked "
                  f"{state['braked']} so far" + (f"; best {b['win']:.2%} (update {b['update']})" if b else ""),
                  flush=True)
        if time.time() - last_save >= a.save_minutes * 60:
            save_all()
            last_save = time.time()
    save_all()
    if not best_path.exists():
        save(torch, best_path, model, {"best": None})
    last = recent[-2000:]
    win_recent = sum(w for w, _ in last) / max(len(last), 1)
    lo, hi = wilson(sum(w for w, _ in last), len(last))
    fields = book.fields()
    watch.report(stats, done=True, extra={**fields, "updates": state["updates"], "steps": state["steps"],
                                          "recent_runs": len(last), "win_rate": win_recent, "win_ci": [lo, hi],
                                          "mean_ante": sum(an for _, an in last) / max(len(last), 1)})
    report = {"kind": "ppo", "updates": state["updates"], "steps": state["steps"], "runs": stats["runs"],
              "stakes": stakes, "eval_stake": eval_stake, "stopped_by_evaluation": state.get("stopped_by_evaluation"),
              "seconds": round(seconds0 + time.time() - t_start, 1), "recent_runs": len(last),
              "recent_win_rate": sum(w for w, _ in last) / max(len(last), 1),
              "recent_mean_ante": sum(an for _, an in last) / max(len(last), 1), "history": watch.history,
              "device": str(device), "envs": N, "steps_per_update": T, "model": str(latest), "best_model": str(best_path),
              "best": state.get("best"), "rollbacks": state.get("rollbacks", 0), "evals": state.get("evals", []),
              "beta": state.get("beta"), "lr_rule": state.get("lr_rule"), "braked": state.get("braked", 0), **fields}
    if a.report:
        write_json(Path(a.report), report)
    if stop["now"] and seconds0 + time.time() - t_start < a.hours * 3600:
        print("Stopped; rerun to carry on from the last checkpoint.", flush=True)
        sys.exit(130)
    print(f"Done: {state['updates']} updates, {stats['runs']:,} runs.", flush=True)
    return report


# ---------------------------------------------------------------------------------------------- command line
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    net = argparse.ArgumentParser(add_help=False)
    net.add_argument("--width", type=int, default=192)
    net.add_argument("--layers", type=int, default=4)
    net.add_argument("--heads", type=int, default=4)
    net.add_argument("--arch", choices=("v1", "v2"), default="v1")
    net.add_argument("--cpu", action="store_true")
    net.add_argument("--seed", type=int, default=1)
    net.add_argument("--threads", type=int, default=0)
    net.add_argument("--bf16", action="store_true", help="bf16 autocast on the GPU (Stage 0's default is float32/TF32)")
    i = sub.add_parser("imitate", parents=[net])
    i.add_argument("--data", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--report")
    i.add_argument("--epochs", type=int, default=4)
    i.add_argument("--batch", type=int, default=1024)
    i.add_argument("--micro", type=int, default=0,
                   help="micro-batch chunk size for gradient accumulation (0: full --batch)")
    i.add_argument("--lr", type=float, default=5e-4)
    i.add_argument("--value-coef", type=float, default=0.5)
    i.add_argument("--gamma", type=float, default=0.999)
    i.add_argument("--win-weight", type=float, default=1.0,
                   help="policy loss weight multiplier for winning runs (default 1.0)")
    i.add_argument("--compile", action="store_true", help="torch.compile the encoder for faster GPU imitation")
    i.add_argument("--no-discard-cands", action="store_true")
    i.add_argument("--no-effects", action="store_true")
    i.add_argument("--max-runs", type=int)
    i.add_argument("--judge-rows", type=int, default=100_000)
    i.add_argument("--report-every", type=int, default=500)
    p = sub.add_parser("ppo", parents=[net])
    p.add_argument("--dir", required=True, help="checkpoints (latest.pt); a rerun resumes from it")
    p.add_argument("--init", help="start from this network (imitation) when there is no checkpoint")
    p.add_argument("--report")
    p.add_argument("--hours", type=float, default=8.0)
    p.add_argument("--max-updates", type=int, help="stop after this many updates in all (tests)")
    # Stage 0's recipe (lab #38): big batches used once (4,096 games x 128 moves, one pass).
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument("--micro", type=int, default=1024,
                   help="positions per forward/backward chunk; the step is the same at any size (only the gradient's "
                        "sum splits). 1,024 since lab #38: at 2,048 the discard candidates' tokens took the PC's 12 GB "
                        "card past its memory")
    p.add_argument("--no-compile", dest="compile", action="store_false",
                   help="don't have PyTorch compile the network (it falls back by itself if compiling fails)")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lr-end", type=float, default=None,
                   help="optional final LR for half-cosine annealing across --max-updates (None: constant)")
    p.add_argument("--lr-fall", action="store_true", help="the old schedule: the rate falls to a tenth over the run")
    p.add_argument("--gamma-blind", type=float, default=0.98,
                   help="the discount of a transition that ends a blind or the run (every other: 1)")
    p.add_argument("--depth-power", type=float, default=1.0,
                   help="exponent on normalized blind depth potential (pos/24)^p; >1 weights late antes higher")
    # 0.99 a move (lab #38, A's default pending B): about 100 moves, an ante, where 0.95 reached a single blind.
    p.add_argument("--lam", type=float, default=0.99)
    p.add_argument("--skips", action="store_true", help="offer blind skips (off from Stage 0, lab #38)")
    # Off by default: on the PC (gold-test-v1, 11 Dec) it made playing slower, 230 s an update against 180 s, the
    # two half-size GPU calls costing more than the overlap saved. Same games either way (scripts/check_overlap.py).
    p.add_argument("--overlap", action=argparse.BooleanOptionalAction, default=False,
                   help="overlap play: the GPU chooses half the games' moves while the CPU steps the other half")
    p.add_argument("--full-actions", action="store_true",
                   help="unlock BuyAndUse and RerollBoss in addition to Stage-0 actions")
    p.add_argument("--no-move-card", action="store_true",
                   help="mask MoveCard (hand reordering) to prevent free-action entropy farming")
    p.add_argument("--allow-move-card", action="store_true",
                   help="unlock MoveCard on a checkpoint saved with --no-move-card (enables Death & card ordering)")
    p.add_argument("--stake", type=int, default=1, help="stake to train/eval on (1 White .. 8 Gold, default 1)")
    p.add_argument("--stakes", type=str, default=None,
                   help="comma-separated stakes for multi-stake curriculum (e.g. 1,3,5,8; evaluator uses last)")
    p.add_argument("--shop-cap", type=int, default=SHOP_CAP, help="moves in one shop before only leaving is offered")
    p.add_argument("--shop-ent-mult", type=float, default=3.0, help="entropy's weight on shop and pack decisions")
    p.add_argument("--shop-uni-coef", type=float, default=0.0,
                   help="KL-to-Uniform shop exploration coefficient (non-vanishing gradient on collapsed legal shop actions)")
    p.add_argument("--proj-lr-mult", type=float, default=1.0,
                   help="LR multiplier for new shop_prev_proj parameters on the Actor")
    p.add_argument("--lr-rule-at", type=int, default=50, help="the update B's rate rule is applied at (0: never)")
    p.add_argument("--eval-every", type=int, default=100,
                   help="updates between evaluations on the evaluator's seeds (0: never)")
    p.add_argument("--eval-runs", type=int, default=EVAL_RUNS)
    p.add_argument("--reserve-base", type=int, help="also exclude this evaluation seed base from PPO")
    p.add_argument("--reserve-runs", type=int, default=50000, help="number of additional seeds to exclude")
    p.add_argument("--eval-reference", help="greedy eval JSON for a paired early stop on the evaluation stake")
    p.add_argument("--eval-drop-pp", type=float, default=1.0,
                   help="stop after two consecutive paired losses at least this many percentage points "
                        "below --eval-reference, each with its 95%% interval below zero and exact p < 0.05")
    p.add_argument("--eval-envs", type=int, default=2048)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.003)
    p.add_argument("--ent-coef-end", type=float, default=None,
                   help="optional final entropy coefficient linearly annealed across --max-updates (None: constant)")
    p.add_argument("--max-grad", type=float, default=0.5)
    p.add_argument("--save-minutes", type=float, default=10.0)
    p.add_argument("--value-warmup", type=int, default=20, help="updates that train only the value, from --init")
    p.add_argument("--joint-value", action="store_true",
                   help="backpropagate value-head gradients into the transformer backbone after value warmup")
    p.add_argument("--separate-critic", action="store_true",
                   help="use a disjoint Critic Transformer (zero value-gradient interference with Actor)")
    p.add_argument("--priv-critic", action="store_true",
                   help="Asymmetric PPO: feed hidden run state (deck order, face-down, voucher, future bosses) to the training Critic only; Actor stays 100%% fair-play")
    p.add_argument("--greedy-play", action="store_true",
                   help="collect PPO/critic rollouts using greedy actions (for training an exact V^{pi_greedy} search critic)")
    p.add_argument("--round-solver-rollout", type=int, default=0,
                   help="assist PPO rollouts with fast fair-play round_solver for hands_left <= N (0=off)")
    p.add_argument("--solver-bc-coef", type=float, default=0.15,
                   help="auxiliary supervised BC loss weight on round_solver-overridden rollout steps")
    p.add_argument("--critic-width", type=int, default=256)
    p.add_argument("--critic-layers", type=int, default=4)
    p.add_argument("--critic-heads", type=int, default=4)
    p.add_argument("--critic-lr", type=float, default=1.5e-4)
    p.add_argument("--critic-init-actor", action="store_true",
                   help="warm-start separate critic backbone from Actor weights when widths/layers match")
    p.add_argument("--critic-bf16", action="store_true",
                   help="run separate critic forward/backward in BF16 on CUDA (Actor stays FP32/TF32)")
    p.add_argument("--stage-coef", type=float, default=0.15,
                   help="weight on online 25-stage ending auxiliary cross-entropy when model has stage_head")
    p.add_argument("--init-beta", type=float, default=None,
                   help="initial depth-head weight beta (overrides --init checkpoint beta; default: inherit or 1.0)")
    p.add_argument("--boost-skip-bias", type=float, default=0.0,
                   help="one-time init-only logit bias nudge on SkipBlind for on-policy tag-skip exploration")
    p.add_argument("--boost-bau-bias", type=float, default=0.0,
                   help="one-time init-only logit bias nudge on BuyAndUse for on-policy exploration")
    p.add_argument("--judge-runs", type=int, default=2000, help="runs the best network and collapses are judged on")
    p.add_argument("--rollback-drop", type=float, default=1.0,
                   help="a fall in final ante below the best that counts as a collapse (back to the best network)")
    p.add_argument("--max-rollbacks", type=int, default=6, help="collapses after which the run stops")
    p.add_argument("--target-kl", type=float, default=0.02,
                   help="the brake's line: a minibatch whose play has moved 1.5 x this far from the play it learns from "
                        "is a breach (0: no brake)")
    p.add_argument("--mem-fraction", type=float, default=0.0,
                   help="cap on the share of the GPU's memory (B, lab #38: past it, an out-of-memory error halves the "
                        "micro-batch, where WSL would spill into system memory and crawl); 0: no cap (the default: on "
                        "the PC a cap at 0.92 made the allocator free and refill its cache near the cap, over 20 min "
                        "an update; the micro-batch's own check below keeps clear of the card's memory)")
    p.add_argument("--no-discard-cands", action="store_true",
                   help="hide the discard candidates (smoke-2's recipe on the layout-4 code; kept in the checkpoint)")
    p.add_argument("--no-effects", action="store_true",
                   help="disable fixed item-effect feature projections for jokers, consumables and vouchers")
    p.add_argument("--snapshot-prob", type=float, default=0.0,
                   help="share of finished runs restarted from fair-copied ante-start snapshots (0: off)")
    p.add_argument("--snapshot-prob-end", type=float, default=None,
                   help="optional final snapshot probability linearly annealed across --max-updates (None: constant)")
    p.add_argument("--snapshot-min-ante", type=int, default=3, help="lowest ante captured for snapshot restarts")
    p.add_argument("--snapshot-max-ante", type=int, default=7, help="highest ante captured for snapshot restarts")
    p.add_argument("--brake", choices=("rate", "stop"), default="rate",
                   help="rate (S's default, lab #38): a breach lowers the rate for the rest of the pass and the batch "
                        "is learned from in full; stop: the old brake, the rest of the batch thrown away")
    p.add_argument("--brake-factor", type=float, default=0.5, help="the rate's fall at each breach (--brake rate)")
    p.add_argument("--stop-rate-share", type=float, default=0.5,
                   help="S's early stop (lab #38): stop when the mean rate share over --stop-window updates falls "
                        "under this (0: never)")
    p.add_argument("--stop-window", type=int, default=20)
    p.add_argument("--brake-kl", choices=("clamped", "raw"), default="clamped",
                   help="what the brake reads (B, lab #38): clamped, the KL with each sample's log-ratio held to +-1 "
                        "(one outlier can't trip it); raw, as smoke-2 ran (the log keeps the raw kl either way)")
    p.add_argument("--dual-clip", type=float, default=3.0,
                   help="bound a negative advantage's objective at this times A (B, lab #38; 0: off, as smoke-2 ran)")
    p.add_argument("--brake-floor", type=float, default=0.125,
                   help="the lowest share of the update's rate the brake goes down to")
    p.add_argument("--print-every", type=int, default=5)
    p.add_argument("--block-runs", type=int, default=BLOCK_RUNS, help="runs per point of the training's progress")
    v = sub.add_parser("eval", parents=[net])
    v.add_argument("--model", required=True)
    v.add_argument("--runs", type=int, default=EVAL_RUNS)
    v.add_argument("--evaluator", action="store_true", help="the evaluator's seeds (EVAL_BASE), as training's evals")
    v.add_argument("--exam", action="store_true", help="the exam's seeds (EXAM_BASE): a gate, reported once")
    v.add_argument("--engine-rounds", action="store_true",
                   help="the teacher plays the rounds, the network the rest (the exchange evaluation)")
    v.add_argument("--last-hand-from", type=int, choices=range(1, 9),
                   help="recheck final plays on fair copies from this ante (off by default)")
    v.add_argument("--round-search-from", type=int, choices=range(1, 9),
                   help="compare last-two-hand plays and discards by simulated clears from this ante")
    v.add_argument("--envs", type=int, default=1024)
    v.add_argument("--out")
    v.add_argument("--sample", action="store_true", help="sample moves instead of taking the likeliest")
    v.add_argument("--skips", action="store_true", help="allow blind skips during evaluation")
    v.add_argument("--full-actions", action="store_true", help="unlock BuyAndUse and RerollBoss during evaluation")
    v.add_argument("--no-move-card", action="store_true", help="mask MoveCard during evaluation")
    v.add_argument("--stake", type=int, choices=range(1, 9), default=1,
                   help="stake to evaluate on (1 White .. 8 Gold, default 1)")
    v.add_argument("--no-order", action="store_true",
                   help="skip B's hand-order gap (each hand's joker orders scored: the slowest readout)")
    v.add_argument("--block-runs", type=int, default=BLOCK_RUNS, help="runs per block in the live numbers")
    x = sub.add_parser("explain", parents=[net])
    x.add_argument("--model", required=True)
    x.add_argument("--envs", type=int, default=256)
    x.add_argument("--steps", type=int, default=512)
    x.add_argument("--lam", type=float, default=0.99)
    x.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "explain":
        explain(a)
        return
    if a.cmd == "imitate":
        imitate(a)
    elif a.cmd == "ppo":
        ppo(a)
    else:
        eval_policy(a)


if __name__ == "__main__":
    main()
