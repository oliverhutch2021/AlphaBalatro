"""Many Balatro runs stepped at once, for training and baselines.

    env = VecEnv(4096, seed=1)
    obs = env.observe()                 # float32 (n, OBS_LEN): only what the screen shows
    kinds, args = env.random_moves()    # or the bot's moves
    reward, done, won, refused, ante = env.step(kinds, args)

A move is a kind (see MOVE_KINDS) and an argument: a bitmask of hand
positions for play and discard; `from | to << 8` to move a hand card or
joker; a slot index to sell, buy, redeem or open; `index | hand mask << 8`
to use a consumable or take a pack card. Runs restart on a fresh seed
when they end (lost, or won by beating ante 8); `done` marks that step.
"""
from __future__ import annotations

import numpy as np

from balatro_meta import _engine

OBS_LEN: int = _engine.OBS_LEN
PRIV_OBS_LEN: int = getattr(_engine, "PRIV_OBS_LEN", 128)
MOVE_KINDS = (
    "select_blind",
    "skip_blind",
    "cash_out",
    "leave_shop",
    "sort_rank",
    "sort_suit",
    "play",
    "discard",
    "move_card",
    "move_joker",
    "sell_joker",
    "reroll",
    "buy",
    "buy_and_use",
    "redeem_voucher",
    "open_booster",
    "sell_consumable",
    "use_consumable",
    "pack_choose",
    "pack_skip",
    "reroll_boss",
)
assert len(MOVE_KINDS) == _engine.N_MOVE_KINDS


class VecEnv:
    def __init__(self, n: int, seed: int = 0, stake: int = 1, threads: int = 0, auto: bool = False,
                 skips: bool = True, full_actions: bool = False) -> None:
        """`auto` (lab #38): the engine makes the moves with no decision in them (cash-out, the jokers' order, the only
        kind left) and refuses a move that changes nothing; `skips`: whether blind skips are offered;
        `full_actions`: unlock `BuyAndUse` and `RerollBoss`."""
        self.n = n
        try:
            self._env = _engine.VecEnv(n, seed, stake, threads, auto, skips, full_actions)
        except TypeError:
            if full_actions:
                raise RuntimeError("installed balatro_meta._engine predates full_actions: rebuild (make build)") from None
            self._env = _engine.VecEnv(n, seed, stake, threads, auto, skips)
        self._obs = np.zeros((n, OBS_LEN), np.float32)
        self._priv = np.zeros((n, PRIV_OBS_LEN), np.float32)
        self._legal = np.zeros((n, len(MOVE_KINDS)), np.uint8)
        self._reward = np.zeros(n, np.float32)
        self._done = np.zeros(n, np.uint8)
        self._won = np.zeros(n, np.uint8)
        self._refused = np.zeros(n, np.uint8)
        self._ante = np.zeros(n, np.int32)
        self._cleared = np.zeros(n, np.uint8)
        self._hand = np.zeros(n, np.int32)
        self.cleared = np.zeros(n, bool)  # whether each run's last move beat a blind
        self._position = np.zeros(n, np.int32)
        self._progress = np.zeros(n, np.float32)
        # After each step: blinds beaten so far (24 at a win; before a finished run is replaced) and, in a round, the
        # share of the blind's target scored (lab #38: the learner's potential).
        self.position = np.zeros(n, np.int32)
        self.progress = np.zeros(n, np.float32)

    def observe(self) -> np.ndarray:
        """The bot's input for every run (a view reused by the next call)."""
        self._env.obs_into(self._obs)
        return self._obs

    def priv_observe(self) -> np.ndarray:
        """Training-only privileged critic input (never pass to any actor or eval policy)."""
        self._env.priv_obs_into(self._priv)
        return self._priv

    def legal_kinds(self) -> np.ndarray:
        """bool (n, len(MOVE_KINDS)): which kinds of move each run allows now."""
        self._env.legal_kinds_into(self._legal)
        return self._legal.astype(bool)

    def hand_len(self) -> np.ndarray:
        self._env.hand_len_into(self._hand)
        return self._hand.copy()

    def random_moves(self) -> tuple[np.ndarray, np.ndarray]:
        kinds = np.zeros(self.n, np.int64)
        args = np.zeros(self.n, np.uint64)
        self._env.random_moves_into(kinds, args)
        return kinds, args

    def step(self, kinds: np.ndarray, args: np.ndarray):
        kinds = np.ascontiguousarray(kinds, dtype=np.int64)
        args = np.ascontiguousarray(args, dtype=np.uint64)
        self._env.step(kinds, args, self._reward, self._done, self._won, self._refused, self._ante, self._cleared,
                       self._position, self._progress)
        self.cleared = self._cleared.astype(bool)
        self.position = self._position.copy()
        self.progress = self._progress.copy()
        return (
            self._reward.copy(),
            self._done.astype(bool),
            self._won.astype(bool),
            self._refused.astype(bool),
            self._ante.copy(),
        )

    def step_range(self, lo: int, hi: int, kinds: np.ndarray, args: np.ndarray):
        """Step envs `lo..hi` only, exactly as `step` steps them; `kinds`/`args` hold `hi - lo` moves. Stepping
        `0..h` then `h..n` equals one `step` (the trainer steps one half while the GPU chooses the other half's
        moves). Returns (reward, done, won, refused, ante) for `lo..hi`; `cleared`, `position` and `progress` are
        updated for those envs."""
        kinds = np.ascontiguousarray(kinds, dtype=np.int64)
        args = np.ascontiguousarray(args, dtype=np.uint64)
        self._env.step_range(int(lo), int(hi), kinds, args, self._reward[lo:hi], self._done[lo:hi],
                             self._won[lo:hi], self._refused[lo:hi], self._ante[lo:hi], self._cleared[lo:hi],
                             self._position[lo:hi], self._progress[lo:hi])
        self.cleared = self._cleared.astype(bool)
        self.position = self._position.copy()
        self.progress = self._progress.copy()
        return (
            self._reward[lo:hi].copy(),
            self._done[lo:hi].astype(bool),
            self._won[lo:hi].astype(bool),
            self._refused[lo:hi].astype(bool),
            self._ante[lo:hi].copy(),
        )

    def round_moves(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The teacher's move for each run now in a round: (kinds, args, in_round)."""
        kinds = np.zeros(self.n, np.int64)
        args = np.zeros(self.n, np.uint64)
        mask = np.zeros(self.n, np.uint8)
        self._env.round_moves_into(kinds, args, mask)
        return kinds, args, mask.astype(bool)

    def shop_moves(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The teacher's move for each run NOT in a round (shop/pack/blinds): (kinds, args, in_shop)."""
        kinds = np.zeros(self.n, np.int64)
        args = np.zeros(self.n, np.uint64)
        mask = np.zeros(self.n, np.uint8)
        self._env.shop_moves_into(kinds, args, mask)
        return kinds, args, mask.astype(bool)

    def run_moves(self, i: int) -> list[tuple[int, int]]:
        """Run i's moves so far, the engine's own among them: it replays from its seed."""
        return self._env.run_moves(i)

    def ended_moves(self, i: int) -> list[tuple[int, int]]:
        """The moves of run i's last finished run."""
        return self._env.ended_moves(i)

    def reject_seeds(self, seeds: list[str]) -> None:
        """Never start a new run on these seeds (lab #38: the evaluator's and the exam's)."""
        self._env.reject_seeds(list(seeds))

    def shop(self) -> np.ndarray:
        """Each run's shop now (n x 4): in a shop (1/0), money, the reroll's price, the first voucher's price (-1)."""
        out = np.empty((self.n, 4), dtype=np.float64)
        self._env.shop_into(out)
        return out

    def discard_candidates(self, on: bool = True) -> None:
        """Work out the discard candidates (lab #38); off for a network that hides them, saving the engine's time."""
        self._env.discard_candidates(bool(on))

    def set_snapshots(self, prob: float, min_ante: int = 3, max_ante: int = 7, cap: int = 2048) -> None:
        """Enable ante-start snapshot restarts with fair-copy hidden-state resampling."""
        self._env.set_snapshots(float(prob), int(min_ante), int(max_ante), int(cap))

    def set_stakes(self, stakes: list[int] | tuple[int, ...]) -> None:
        """Assign stakes (1 White .. 8 Gold) round-robin across envs for multi-stake curriculum training."""
        self._env.set_stakes([int(s) for s in stakes])

    def is_snapshot(self) -> np.ndarray:
        """bool (n,): whether each env's current episode started from a mid-run snapshot."""
        out = np.zeros(self.n, np.uint8)
        self._env.is_snapshot_into(out)
        return out.astype(bool)

    def positions_now(self) -> np.ndarray:
        """int32 (n,): current run position of each env (used to seed potential on snapshot starts)."""
        out = np.zeros(self.n, np.int32)
        self._env.positions_now_into(out)
        return out

    def measure_order(self, on: bool = True) -> None:
        """B's hand-order gap (lab #38): count, before each hand played, whether another joker order would have scored
        more (each ending's "order": hands, shorter, would have won). The evaluator's: costly."""
        self._env.measure_order(bool(on))

    def take_endings(self) -> list[tuple[int, dict]]:
        """The runs that ended since the last call, as (index, how it ended): see the engine's VecEnv.take_endings
        (won, ante, lost_to, money, held and bought jokers, move counts, hands played, best_hand)."""
        return self._env.take_endings()

    def cut_run(self, i: int) -> dict:
        """Run `i` cut short (counted as lost to "Too many moves"); start it again with set_seed."""
        return self._env.cut_run(i)

    def set_seed(self, i: int, seed: str) -> None:
        """Start run `i` again on this seed."""
        self._env.set_seed(i, seed)

    def seeds(self) -> list[str]:
        """Each run's seed now."""
        return self._env.seeds()

    def screen(self, i: int) -> dict:
        """What run `i` shows on screen (for viewers and debugging)."""
        return self._env.screen(i)

    def phases(self) -> np.ndarray:
        """uint8 (n,): 0 BlindSelect, 1 Round, 2 RoundEval, 3 Shop, 4 Pack, 5 GameOver."""
        out = np.zeros(self.n, np.uint8)
        self._env.phases_into(out)
        return out

    def antes(self) -> np.ndarray:
        """int32 (n,): current ante of each env."""
        out = np.zeros(self.n, np.int32)
        self._env.antes_into(out)
        return out

    def observe_subset(self, indices: list[int]) -> np.ndarray:
        """float32 (len(indices), OBS_LEN): observations for only `indices`."""
        idx = [int(i) for i in indices]
        out = np.empty((len(idx), OBS_LEN), dtype=np.float32)
        self._env.obs_into_subset(idx, out)
        return out

    def legal_kinds_subset(self, indices: list[int]) -> np.ndarray:
        """bool (len(indices), N_MOVE_KINDS): legal kinds for only `indices`."""
        idx = [int(i) for i in indices]
        out = np.empty((len(idx), len(MOVE_KINDS)), dtype=np.uint8)
        self._env.legal_kinds_into_subset(idx, out)
        return out.astype(bool)

    def step_subset(self, indices: list[int], kinds: np.ndarray, args: np.ndarray):
        """Step only `indices`, leaving all other envs untouched. Returns (done, won, refused, ante, cleared)."""
        idx = [int(i) for i in indices]
        m = len(idx)
        k = np.ascontiguousarray(kinds, dtype=np.int64)
        a = np.ascontiguousarray(args, dtype=np.uint64)
        done = np.zeros(m, np.uint8)
        won = np.zeros(m, np.uint8)
        refused = np.zeros(m, np.uint8)
        ante = np.zeros(m, np.int32)
        cleared = np.zeros(m, np.uint8)
        self._env.step_subset(idx, k, a, done, won, refused, ante, cleared)
        return done.astype(bool), won.astype(bool), refused.astype(bool), ante, cleared.astype(bool)

    def macro_candidates(self, indices: list[int]) -> list[list[tuple[int, int, bool]]]:
        """All legal macro actions `(kind, arg, needs_hand_cards)` for BlindSelect/Shop/Pack envs."""
        return self._env.macro_candidates([int(i) for i in indices])

    def fork_fair(
        self,
        env_indices: list[int],
        kinds: list[int],
        args: list[int],
        salts: list[int],
    ):
        """Fork fair-play copies in parallel, apply each candidate first move, and return a RolloutPool."""
        return self._env.fork_fair(
            [int(i) for i in env_indices],
            [int(k) for k in kinds],
            [int(a) for a in args],
            [int(s) for s in salts],
        )
