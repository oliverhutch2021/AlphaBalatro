"""Selective play and discard search with the frozen policy finishing each blind."""
import hashlib
from collections import Counter

import numpy as np

from balatro_meta import policy_schema as schema
from balatro_meta.env import MOVE_KINDS
from balatro_meta.last_hand import better


def candidates(row, layout, original):
    moves = [original]
    for kind, group, offset in ((schema.PLAY, "cands", 24), (schema.DISCARD, "dcands", 16)):
        start, count, width = layout[group]
        for token in row[start:start + count * width].reshape(count, width)[:-1]:
            if not token[0]:
                continue
            mask = sum(1 << int(j) for j in np.flatnonzero(token[offset:]))
            if 1 <= mask.bit_count() <= 5 and (kind, mask) not in moves:
                moves.append((kind, mask))
    return moves


class RoundSearch:
    def __init__(self, layout, min_ante, choose):
        self.layout = layout
        self.min_ante = min_ante
        self.choose = choose
        self.counts = Counter()
        self.changed = set()

    def clears(self, env, i, choices, salts, width):
        n = len(choices) * len(salts)
        pool = env.fork_fair([i] * n, [k for k, _ in choices for _ in salts],
                             [a for _, a in choices for _ in salts], list(salts) * len(choices))
        done, won, phase, refused = (np.zeros(n, np.uint8) for _ in range(4))
        ante, pos, cleared = (np.zeros(n, np.int32) for _ in range(3))
        self.counts["copies"] += n
        for step in range(13):
            pool.status_into(done, won, phase, ante, pos, cleared, refused)
            active = np.flatnonzero((done == 0) & (cleared == 0) & (refused == 0)).tolist()
            if not active or step == 12:
                break
            observations = np.empty((len(active), width), np.float32)
            legal = np.empty((len(active), len(MOVE_KINDS)), np.uint8)
            pool.obs_into_active(active, observations)
            pool.legal_kinds_into_active(active, legal)
            kinds, args = self.choose(observations, legal.astype(bool))
            pool.step_active(active, kinds, args)
        # A refused or unresolved branch is never evidence against its action.
        valid = (refused == 0) & ((done != 0) | (cleared != 0))
        self.counts["invalid"] += int((~valid).sum())
        return (cleared > 0).reshape(len(choices), -1), valid.reshape(len(choices), -1).all(axis=1)

    def check(self, env, observations, kinds, args, slot_run):
        g = self.layout["global"][0]
        eligible = ((observations[:, g + 1] > 0.5) & (observations[:, g + 6] * 8 >= self.min_ante)
                    & (observations[:, g + schema.GLOBAL_HANDS_LEFT_DIV4] <= 0.5)
                    & ((kinds == schema.DISCARD) | ((kinds == schema.PLAY) &
                       ((observations[:, g + 10] == 0.5) | (observations[:, g + 11] > 0)))))
        for j in np.flatnonzero(eligible):
            i = int(j)
            if slot_run[i] < 0:
                continue
            row = observations[i]
            original = int(kinds[i]), int(args[i])
            moves = [m for m in candidates(row, self.layout, original)
                     if m[0] != schema.DISCARD or row[g + 11] > 0]
            if len(moves) < 2:
                continue
            salt = int.from_bytes(hashlib.blake2b(row, digest_size=8, person=b"round").digest(), "little") >> 1
            screen = range(salt, salt + 6)
            self.counts["eligible"] += 1
            base, ok = self.clears(env, i, [original], screen, row.size)
            if not ok[0] or base.all():
                continue
            self.counts["searched"] += 1
            alternatives, ok = self.clears(env, i, moves[1:], screen, row.size)
            scores = np.where(ok, alternatives.sum(axis=1), -1)
            if scores.max() <= base.sum():
                continue
            challenger = moves[int(scores.argmax()) + 1]
            self.counts["retested"] += 1
            pair, ok = self.clears(env, i, [original, challenger], range(salt + 6, salt + 38), row.size)
            if ok.all() and better(pair[0], pair[1]):
                kinds[i], args[i] = challenger
                self.changed.add(slot_run[i])
                self.counts["overrides"] += 1
                self.counts["to_discard" if challenger[0] == schema.DISCARD else "to_play"] += 1

    def summary(self, stages):
        return {"min_ante": self.min_ante, "screen": 6, "confirmation": 32, **self.counts,
                "games_changed": len(self.changed), "changed_indices": sorted(self.changed),
                "wins_after_change": sum(stages[i] == "Y" for i in self.changed)}
