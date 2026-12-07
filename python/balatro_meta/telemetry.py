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


@dataclass(slots=True)
class TelemetryBook:
    runs: int = 0
    wins: int = 0
    consumables_sold: int = 0
    consumables_used_in_pack: int = 0
    jokers: dict[str, OfferStat] = field(default_factory=dict)
    vouchers: dict[str, OfferStat] = field(default_factory=dict)
    stacks: dict[str, StackStat] = field(default_factory=dict)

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

    def add(self, end: dict[str, Any]) -> None:
        won = bool(end.get("won", False))
        self.runs += 1
        self.wins += int(won)
        self.consumables_sold += int(end.get("consumables_sold", 0))
        self.consumables_used_in_pack += int(end.get("consumables_used_in_pack", 0))
        self._record_offers(self.jokers, end.get("jokers_offered"), end.get("bought"), won)
        self._record_offers(self.vouchers, end.get("vouchers_offered"), end.get("vouchers_bought"), won)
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

        return {
            "runs": self.runs,
            "win_rate": round(self.wins / r, 5),
            "consumables_sold_per_run": round(self.consumables_sold / r, 3),
            "consumables_used_in_pack_per_run": round(self.consumables_used_in_pack / r, 3),
            "jokers": jokers_out,
            "vouchers": vouchers_out,
            "scaling_jokers": scaling_out,
        }
