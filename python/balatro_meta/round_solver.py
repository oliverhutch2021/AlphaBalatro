"""The end of each round, searched wide on fair copies (`bm_core::round_solver`)."""
from __future__ import annotations

from collections import Counter

import numpy as np

from balatro_meta import policy_schema as schema

VERDICTS = ("outside", "sure", "kept", "changed")


class RoundSolver:
    """Replace a play or discard with at most `max_hands` hands left when another beats the blind more often."""

    def __init__(self, max_hands: int = 2):
        self.max_hands = max_hands
        self.counts: Counter = Counter()
        self.changed: set[int] = set()
        self.gain = 0.0

    def check(self, env, observations, kinds, args, slot_run) -> None:
        """`train_policy.play_seeds`'s hook: row i is env i."""
        self.check_subset(env, range(len(kinds)), kinds, args, slot_run)

    def check_subset(self, env, env_indices, kinds, args, slot_run) -> None:
        """Row j is env `env_indices[j]`; `kinds` and `args` are changed in place."""
        rows = [j for j, i in enumerate(env_indices)
                if slot_run[i] >= 0 and kinds[j] in (schema.PLAY, schema.DISCARD)]
        if not rows:
            return
        envs = [int(env_indices[j]) for j in rows]
        solved = env._env.solve_rounds(envs, [int(kinds[j]) for j in rows], [int(args[j]) for j in rows],
                                       self.max_hands)
        for j, i, (verdict, kind, arg, before, after) in zip(rows, envs, solved, strict=True):
            self.counts[VERDICTS[verdict]] += 1
            if VERDICTS[verdict] != "changed":
                continue
            self.counts[f"{schema_name(int(kinds[j]))}->{schema_name(kind)}"] += 1
            kinds[j] = kind
            args[j] = np.uint64(arg)
            self.gain += after - before
            self.changed.add(int(slot_run[i]))

    def summary(self, stages=None) -> dict:
        out = {"max_hands": self.max_hands, "counts": dict(self.counts), "blinds_gained": round(self.gain, 2),
               "games_changed": len(self.changed)}
        if stages is not None:
            out["changed_indices"] = sorted(self.changed)
        return out


def schema_name(kind: int) -> str:
    return {schema.PLAY: "play", schema.DISCARD: "discard"}.get(kind, str(kind))
