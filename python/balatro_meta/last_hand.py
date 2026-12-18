"""An optional last-hand check. All moves are scored on fair copies before acting."""
from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter
from functools import lru_cache

import numpy as np

from balatro_meta import policy_schema as schema


@lru_cache(maxsize=64)
def play_masks(n: int, forced: int) -> tuple[int, ...]:
    return tuple(mask for k in range(1, min(5, n) + 1)
                 for cards in itertools.combinations(range(n), k)
                 if (mask := sum(1 << i for i in cards)) & forced == forced)


def better(base: np.ndarray, alternate: np.ndarray) -> bool:
    """One-sided paired sign test on fresh deals for one preselected challenger."""
    gains = int((alternate & ~base).sum())
    losses = int((base & ~alternate).sum())
    n = gains + losses
    return sum(math.comb(n, i) for i in range(gains, n + 1)) * 20 <= 2**n


def score_plays(env, index, masks, salts):
    """Score the immediate clear, never the policy value after a random draw."""
    scores = np.zeros((len(masks), len(salts)), dtype=bool)
    valid = np.ones(len(masks), dtype=bool)
    chunk = max(1, 512 // len(salts))
    for offset in range(0, len(masks), chunk):
        batch = masks[offset:offset + chunk]
        n = len(batch) * len(salts)
        pool = env.fork_fair([index] * n, [schema.PLAY] * n,
                             [m for m in batch for _ in salts], list(salts) * len(batch))
        done, won, phase, refused = (np.empty(n, np.uint8) for _ in range(4))
        ante, pos, cleared = (np.empty(n, np.int32) for _ in range(3))
        pool.status_into(done, won, phase, ante, pos, cleared, refused)
        shape = len(batch), len(salts)
        scores[offset:offset + len(batch)] = (cleared > 0).reshape(shape)
        valid[offset:offset + len(batch)] = ~refused.reshape(shape).any(axis=1)
    return scores, valid


class LastHand:
    """Only reconsider a committed PLAY. Leave discards and consumable choices to the policy."""

    def __init__(self, layout, min_ante):
        self.min_ante = min_ante
        self.gs = layout["global"][0]
        self.hs, self.slots, self.width = layout["hand"]
        self.counts = Counter()
        self.changed = set()

    def check(self, env, observations, kinds, args, slot_run):
        gs = self.gs
        eligible = ((kinds == schema.PLAY) & (observations[:, gs + 1] > 0.5)
                    & (observations[:, gs + schema.GLOBAL_HANDS_LEFT_DIV4] == 0.25)
                    & (observations[:, gs + 6] * 8 >= self.min_ante))
        for i in np.flatnonzero(eligible):
            if slot_run[i] < 0:
                continue
            row = observations[i]
            n = round(float(row[gs + schema.GLOBAL_HAND_LEN_DIV8]) * 8)
            self.counts["eligible"] += 1
            if not 1 <= n <= min(10, self.slots):
                self.counts["outside_hand_limit"] += 1
                continue
            forced = sum(1 << j for j in range(n)
                         if row[self.hs + j * self.width + schema.CARD_FORCED] > 0.5)
            masks = play_masks(n, forced)
            original = int(args[i])
            if original not in masks:
                self.counts["invalid_original"] += 1
                continue
            # Same visible position, same worlds. Independent of batch order, game seed and draw order.
            salt = int.from_bytes(hashlib.blake2b(row, digest_size=8, person=b"last-hand").digest(), "little")
            salt &= (1 << 63) - 1
            screen = range(salt, salt + 4)
            base, legal = score_plays(env, int(i), [original], screen)
            if not legal[0]:
                self.counts["refused_original"] += 1
                continue
            if base.all() or len(masks) == 1:
                continue
            self.counts["searched"] += 1
            alts = [m for m in masks if m != original]
            scores, valid = score_plays(env, int(i), alts, screen)
            self.counts["refused_alternatives"] += int((~valid).sum())
            counts = np.where(valid, scores.sum(axis=1), -1)
            best = int(counts.argmax())
            if counts[best] <= base.sum():
                continue
            self.counts["retested"] += 1
            pair, legal = score_plays(env, int(i), [original, alts[best]], range(salt + 4, salt + 36))
            if legal.all() and better(pair[0], pair[1]):
                args[i] = alts[best]
                self.counts["overrides"] += 1
                self.changed.add(slot_run[i])

    def summary(self, stages):
        return {"min_ante": self.min_ante, "screen": 4, "confirmation": 32, **self.counts,
                "games_changed": len(self.changed), "wins_after_change": sum(stages[i] == "Y" for i in self.changed),
                "changed_indices": sorted(self.changed)}
