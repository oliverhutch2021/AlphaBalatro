"""Zero-overhead native RunEnd telemetry aggregator for Jokers, Vouchers, Scaling Stacks, and Consumables.

Runs natively inside `RunBook` during every 10,000-run eval and 120,000-run training cycle so we
get statistically solid buy rates, win rates, and scaling-joker utilization (`mean/win stack`,
`rounds_held`, `delta/round`) with zero extra GPU compute.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class OfferStat:
    offered: int = 0
    bought: int = 0
    bought_wins: int = 0

    def to_dict(self) -> dict[str, int]:
        return {"offered": self.offered, "bought": self.bought, "bought_wins": self.bought_wins}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> OfferStat:
        return cls(
            offered=int(d.get("offered", 0)),
            bought=int(d.get("bought", 0)),
            bought_wins=int(d.get("bought_wins", 0)),
        )


@dataclass(slots=True)
class StackStat:
    held: int = 0
    wins: int = 0
    rounds_sum: int = 0
    chips_sum: float = 0.0
    mult_sum: float = 0.0
    x_mult_sum: float = 0.0
    win_chips_sum: float = 0.0
    win_mult_sum: float = 0.0
    win_x_mult_sum: float = 0.0

    def add(self, won: bool, chips: float, mult: float, x_mult: float, rounds: int) -> None:
        self.held += 1
        self.rounds_sum += rounds
        self.chips_sum += chips
        self.mult_sum += mult
        self.x_mult_sum += x_mult
        if won:
            self.wins += 1
            self.win_chips_sum += chips
            self.win_mult_sum += mult
            self.win_x_mult_sum += x_mult

    def to_dict(self) -> dict[str, Any]:
        return {
            "held": self.held,
            "wins": self.wins,
            "rounds_sum": self.rounds_sum,
            "chips_sum": round(self.chips_sum, 3),
            "mult_sum": round(self.mult_sum, 3),
            "x_mult_sum": round(self.x_mult_sum, 3),
            "win_chips_sum": round(self.win_chips_sum, 3),
            "win_mult_sum": round(self.win_mult_sum, 3),
            "win_x_mult_sum": round(self.win_x_mult_sum, 3),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StackStat:
        return cls(
            held=int(d.get("held", 0)),
            wins=int(d.get("wins", 0)),
            rounds_sum=int(d.get("rounds_sum", 0)),
            chips_sum=float(d.get("chips_sum", 0.0)),
            mult_sum=float(d.get("mult_sum", 0.0)),
            x_mult_sum=float(d.get("x_mult_sum", 0.0)),
            win_chips_sum=float(d.get("win_chips_sum", 0.0)),
            win_mult_sum=float(d.get("win_mult_sum", 0.0)),
            win_x_mult_sum=float(d.get("win_x_mult_sum", 0.0)),
        )


PACK_KIND_NAMES: tuple[str, ...] = ("Arcana", "Celestial", "Standard", "Buffoon", "Spectral")
SEAL_STAT_NAMES: tuple[str, ...] = (
    "blue_held_clear",
    "blue_played_clear",
    "purple_discarded",
    "purple_played_with_discards",
    "red_played",
    "red_discarded",
    "gold_played",
    "gold_discarded",
)
JOKER_DIAG_NAMES: tuple[str, ...] = (
    "luchador_sold_on_boss",
    "luchador_died_on_boss",
    "mystic_summit_died_with_discards",
    "obelisk_resets",
    "ride_the_bus_resets",
    "invisible_sold_ready",
    "invisible_died_ready",
    "vagabond_plays_over_4",
)


@dataclass(slots=True)
class ConsumableStat:
    used: int = 0
    used_wins: int = 0
    sold: int = 0
    unused_at_loss: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "used": self.used,
            "used_wins": self.used_wins,
            "sold": self.sold,
            "unused_at_loss": self.unused_at_loss,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ConsumableStat:
        return cls(
            used=int(d.get("used", 0)),
            used_wins=int(d.get("used_wins", 0)),
            sold=int(d.get("sold", 0)),
            unused_at_loss=int(d.get("unused_at_loss", 0)),
        )


@dataclass(slots=True)
class TelemetryBook:
    runs: int = 0
    wins: int = 0
    consumables_sold: int = 0
    consumables_used_in_pack: int = 0
    jokers: dict[str, OfferStat] = field(default_factory=dict)
    vouchers: dict[str, OfferStat] = field(default_factory=dict)
    stacks: dict[str, StackStat] = field(default_factory=dict)
    consumables: dict[str, ConsumableStat] = field(default_factory=dict)
    tags: dict[str, OfferStat] = field(default_factory=dict)
    packs_opened: list[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])
    packs_skipped_no_rc: list[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])
    packs_skipped_rc: list[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])
    seals: list[int] = field(default_factory=lambda: [0] * 8)
    joker_diag: list[int] = field(default_factory=lambda: [0] * 8)

    @staticmethod
    def _record_offers(
        table: dict[str, OfferStat],
        offered: Any,
        bought: Any,
        won: bool,
    ) -> None:
        for name in offered or ():
            st = table.get(name)
            if st is None:
                st = OfferStat()
                table[name] = st
            st.offered += 1
        for name in set(bought or ()):
            st = table.get(name)
            if st is None:
                st = OfferStat()
                table[name] = st
            st.bought += 1
            if won:
                st.bought_wins += 1

    @staticmethod
    def _record_consumables(
        table: dict[str, ConsumableStat],
        used: Any,
        sold: Any,
        unused: Any,
        won: bool,
    ) -> None:
        for name in used or ():
            st = table.get(name)
            if st is None:
                st = ConsumableStat()
                table[name] = st
            st.used += 1
            if won:
                st.used_wins += 1
        for name in sold or ():
            st = table.get(name)
            if st is None:
                st = ConsumableStat()
                table[name] = st
            st.sold += 1
        for name in unused or ():
            st = table.get(name)
            if st is None:
                st = ConsumableStat()
                table[name] = st
            st.unused_at_loss += 1

    @staticmethod
    def _record_tags(table: dict[str, OfferStat], offered: Any, skipped: Any, won: bool) -> None:
        for name, n in offered or ():
            st = table.get(name)
            if st is None:
                st = OfferStat()
                table[name] = st
            st.offered += int(n)
        for name, n in skipped or ():
            st = table.get(name)
            if st is None:
                st = OfferStat()
                table[name] = st
            st.bought += int(n)
            if won:
                st.bought_wins += int(n)

    @staticmethod
    def _accum_vec(dst: list[int], src: Any) -> None:
        if not src:
            return
        for i, val in enumerate(src):
            if i < len(dst):
                dst[i] += int(val)

    def add(self, end: dict[str, Any]) -> None:
        won = bool(end.get("won", False))
        self.runs += 1
        self.wins += int(won)
        self.consumables_sold += int(end.get("consumables_sold", 0))
        self.consumables_used_in_pack += int(end.get("consumables_used_in_pack", 0))
        self._record_offers(self.jokers, end.get("jokers_offered"), end.get("bought"), won)
        self._record_offers(self.vouchers, end.get("vouchers_offered"), end.get("vouchers_bought"), won)
        self._record_consumables(
            self.consumables,
            end.get("consumables_used"),
            end.get("consumables_sold_kinds"),
            end.get("unused_consumables"),
            won,
        )
        self._record_tags(self.tags, end.get("tags_offered"), end.get("tags_skipped"), won)
        self._accum_vec(self.packs_opened, end.get("packs_opened_by_kind"))
        self._accum_vec(self.packs_skipped_no_rc, end.get("packs_skipped_no_red_card"))
        self._accum_vec(self.packs_skipped_rc, end.get("packs_skipped_red_card"))
        self._accum_vec(self.seals, end.get("seals"))
        self._accum_vec(self.joker_diag, end.get("joker_diag"))
        for name, ch, mu, xm, rounds in end.get("held_stacks") or ():
            ss = self.stacks.get(name)
            if ss is None:
                ss = StackStat()
                self.stacks[name] = ss
            ss.add(won, float(ch), float(mu), float(xm), int(rounds))

    def state(self) -> dict[str, Any]:
        return {
            "runs": self.runs,
            "wins": self.wins,
            "consumables_sold": self.consumables_sold,
            "consumables_used_in_pack": self.consumables_used_in_pack,
            "jokers": {k: v.to_dict() for k, v in self.jokers.items()},
            "vouchers": {k: v.to_dict() for k, v in self.vouchers.items()},
            "stacks": {k: v.to_dict() for k, v in self.stacks.items()},
            "consumables": {k: v.to_dict() for k, v in self.consumables.items()},
            "tags": {k: v.to_dict() for k, v in self.tags.items()},
            "packs_opened": list(self.packs_opened),
            "packs_skipped_no_rc": list(self.packs_skipped_no_rc),
            "packs_skipped_rc": list(self.packs_skipped_rc),
            "seals": list(self.seals),
            "joker_diag": list(self.joker_diag),
        }

    @classmethod
    def from_state(cls, d: dict[str, Any] | None) -> TelemetryBook:
        if not d:
            return cls()
        return cls(
            runs=int(d.get("runs", 0)),
            wins=int(d.get("wins", 0)),
            consumables_sold=int(d.get("consumables_sold", 0)),
            consumables_used_in_pack=int(d.get("consumables_used_in_pack", 0)),
            jokers={k: OfferStat.from_dict(v) for k, v in (d.get("jokers") or {}).items()},
            vouchers={k: OfferStat.from_dict(v) for k, v in (d.get("vouchers") or {}).items()},
            stacks={k: StackStat.from_dict(v) for k, v in (d.get("stacks") or {}).items()},
            consumables={k: ConsumableStat.from_dict(v) for k, v in (d.get("consumables") or {}).items()},
            tags={k: OfferStat.from_dict(v) for k, v in (d.get("tags") or {}).items()},
            packs_opened=[int(x) for x in d.get("packs_opened", [0] * 5)],
            packs_skipped_no_rc=[int(x) for x in d.get("packs_skipped_no_rc", [0] * 5)],
            packs_skipped_rc=[int(x) for x in d.get("packs_skipped_rc", [0] * 5)],
            seals=[int(x) for x in d.get("seals", [0] * 8)],
            joker_diag=[int(x) for x in d.get("joker_diag", [0] * 8)],
        )

    def summarize(self, min_offered: int = 10) -> dict[str, Any]:
        """Structured bug/outlier diagnostic report across all Jokers, Vouchers, and Scaling Stacks."""
        r = max(self.runs, 1)
        jokers_out: dict[str, dict[str, Any]] = {}
        for name, st in sorted(self.jokers.items(), key=lambda kv: (-kv[1].offered, kv[0])):
            if st.offered < min_offered and st.bought < min_offered:
                continue
            jokers_out[name] = {
                "offered": st.offered,
                "bought": st.bought,
                "buy_rate": round(st.bought / max(st.offered, 1), 4),
                "win_rate": round(st.bought_wins / max(st.bought, 1), 4) if st.bought else 0.0,
            }

        vouchers_out: dict[str, dict[str, Any]] = {}
        for name, st in sorted(self.vouchers.items(), key=lambda kv: (-kv[1].offered, kv[0])):
            if st.offered < min_offered and st.bought < min_offered:
                continue
            vouchers_out[name] = {
                "offered": st.offered,
                "bought": st.bought,
                "buy_rate": round(st.bought / max(st.offered, 1), 4),
                "win_rate": round(st.bought_wins / max(st.bought, 1), 4) if st.bought else 0.0,
            }

        scaling_out: dict[str, dict[str, Any]] = {}
        for name, ss in sorted(self.stacks.items(), key=lambda kv: (-kv[1].held, kv[0])):
            if ss.held < min_offered:
                continue
            mean_r = ss.rounds_sum / ss.held
            mean_ch = ss.chips_sum / ss.held
            mean_mu = ss.mult_sum / ss.held
            mean_xm = ss.x_mult_sum / ss.held
            # Keep jokers that actually carry dynamic chips/mult/x_mult state
            if mean_ch < 0.5 and mean_mu < 0.5 and abs(mean_xm - 1.0) < 0.02:
                continue
            denom_r = max(mean_r, 1.0)
            scaling_out[name] = {
                "held": ss.held,
                "win_rate": round(ss.wins / ss.held, 4),
                "mean_rounds": round(mean_r, 2),
                "mean_chips": round(mean_ch, 1),
                "mean_mult": round(mean_mu, 2),
                "mean_x_mult": round(mean_xm, 3),
                "chips_per_round": round(mean_ch / denom_r, 2),
                "mult_per_round": round(mean_mu / denom_r, 2),
                "x_mult_gain_per_round": round(max(0.0, mean_xm - 1.0) / denom_r, 3),
                "win_mean_chips": round(ss.win_chips_sum / ss.wins, 1) if ss.wins else 0.0,
                "win_mean_mult": round(ss.win_mult_sum / ss.wins, 2) if ss.wins else 0.0,
                "win_mean_x_mult": round(ss.win_x_mult_sum / ss.wins, 3) if ss.wins else 0.0,
            }

        consumables_out: dict[str, dict[str, Any]] = {}
        for name, st in sorted(self.consumables.items(), key=lambda kv: (-(kv[1].used + kv[1].sold), kv[0])):
            consumables_out[name] = {
                "used": st.used,
                "win_rate": round(st.used_wins / max(st.used, 1), 4) if st.used else 0.0,
                "sold": st.sold,
                "unused_at_loss": st.unused_at_loss,
            }

        tags_out: dict[str, dict[str, Any]] = {}
        for name, st in sorted(self.tags.items(), key=lambda kv: (-kv[1].offered, kv[0])):
            tags_out[name] = {
                "offered": st.offered,
                "skipped": st.bought,
                "skip_rate": round(st.bought / max(st.offered, 1), 4),
                "win_rate": round(st.bought_wins / max(st.bought, 1), 4) if st.bought else 0.0,
            }

        packs_out = {
            name: {
                "opened": self.packs_opened[i],
                "skipped_no_red_card": self.packs_skipped_no_rc[i],
                "skipped_red_card": self.packs_skipped_rc[i],
            }
            for i, name in enumerate(PACK_KIND_NAMES)
        }
        seals_out = {name: self.seals[i] for i, name in enumerate(SEAL_STAT_NAMES)}
        diag_out = {name: self.joker_diag[i] for i, name in enumerate(JOKER_DIAG_NAMES)}

        return {
            "runs": self.runs,
            "win_rate": round(self.wins / r, 5),
            "consumables_sold_per_run": round(self.consumables_sold / r, 3),
            "consumables_used_in_pack_per_run": round(self.consumables_used_in_pack / r, 3),
            "jokers": jokers_out,
            "vouchers": vouchers_out,
            "scaling_jokers": scaling_out,
            "consumables": consumables_out,
            "packs": packs_out,
            "tags": tags_out,
            "seals": seals_out,
            "joker_diag": diag_out,
        }
