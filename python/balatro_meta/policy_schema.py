"""Strictly typed observation schema, discriminated unions, and PPO step types.

Eliminates hardcoded magic column offsets (`gs + 40`, `sr[:, :, 3 + 6]`, etc.) and untyped
dict/tuple soup across `train_policy.py`, `ppo_step.py`, and search tools.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

# ---------------------------------------------------------------------------- Global feature offsets (observe.rs)
GLOBAL_MONEY_DIV25: int = 9
GLOBAL_HANDS_LEFT_DIV4: int = 10
GLOBAL_JOKER_SLOTS_DIV5: int = 13
GLOBAL_CONS_SLOTS_DIV2: int = 14
GLOBAL_HAND_LEN_DIV8: int = 16
GLOBAL_JOKER_LEN_DIV5: int = 17
GLOBAL_BOSS_EYE: int = 26
GLOBAL_BOSS_MOUTH: int = 35
GLOBAL_BOSS_PSYCHIC: int = 40
GLOBAL_BOSS_DISABLED: int = 53

# env::observe_run reserves column 0, then learner::write_capacity writes
# ln power, next margin, next clear, boss margin, boss clear.
LEARNER_BOSS_CLEAR: int = 5

# ---------------------------------------------------------------------------- Per-token feature offsets
JOKER_PRESENT: int = 0
JOKER_ID_SCALAR: int = 1
JOKER_EDITION_NEG: int = 6  # 2 + Edition::Negative(4)
JOKER_ETERNAL: int = 7
JOKER_PERISHABLE: int = 8
JOKER_RENTAL: int = 9
JOKER_DEBUFFED: int = 10
JOKER_SELL_DIV5: int = 11
JOKER_XMULT_SLOG: int = 14

ITEM_IS_JOKER: int = 0
ITEM_IS_CONS: int = 1
ITEM_IS_CARD: int = 2
ITEM_JOKER_OFFSET: int = 3
ITEM_JOKER_NEG: int = ITEM_JOKER_OFFSET + JOKER_EDITION_NEG  # 9

CARD_SUIT_START: int = 14  # Spades=0, Hearts=1, Clubs=2, Diamonds=3
CARD_ENH_START: int = 18  # None=0, Bonus=1, Mult=2, Wild=3, Glass=4, Steel=5, Stone=6, Gold=7, Lucky=8
CARD_NO_EDITION: int = 27
CARD_NO_SEAL: int = 32
CARD_BLUE_SEAL: int = 35
CARD_FORCED: int = 39
CAND_PRESENT: int = 0
CAND_CLEARS: int = 15
CAND_NOT_ALLOWED: int = 21
CAND_IS_FREE: int = 23

# ---------------------------------------------------------------------------- Move kinds & outlier buckets
PLAY: int = 6
DISCARD: int = 7
MOVE_CARD: int = 8
MOVE_JOKER: int = 9
FREE_KINDS: tuple[int, int] = (MOVE_CARD, MOVE_JOKER)
FREE_PLAY_SLOT: int = 8
FREE_DISCARD_SLOT: int = 8

OUTLIER_KINDS: tuple[str, ...] = (
    "outliers_play_candidate",
    "outliers_play_free",
    "outliers_discard_candidate",
    "outliers_discard_free",
    "outliers_other",
)


# ---------------------------------------------------------------------------- Discriminated Unions
@dataclass(frozen=True, slots=True)
class SharedCritic:
    mode: Literal["shared"] = "shared"
    detached: bool = True


@dataclass(frozen=True, slots=True)
class DisjointCritic:
    model: Any
    bf16: bool = False
    mode: Literal["disjoint"] = "disjoint"


CriticSpec = SharedCritic | DisjointCritic


@dataclass(frozen=True, slots=True)
class RateBrake:
    factor: float = 0.5
    floor: float = 0.1
    mode: Literal["rate"] = "rate"


@dataclass(frozen=True, slots=True)
class StopBrake:
    mode: Literal["stop"] = "stop"


BrakeSpec = RateBrake | StopBrake


@dataclass(frozen=True, slots=True)
class PpoStepConfig:
    clip: float
    value_coef: float
    ent_coef: float
    warm: bool
    shop_ent_mult: float = 1.0
    dual_clip: float = 0.0
    stage_coef: float = 0.0
    shop_uni_coef: float = 0.0
    solver_bc_coef: float = 0.0
