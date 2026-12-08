# BalatroMind

**Zero-search neural reinforcement learning for Pure Gold Stake Balatro.**

On a bit-exact Rust simulator of [Balatro](https://www.playbalatro.com/) 1.0.1o — seeing only what the screen shows, never the seed, draw order, or future shops — **BalatroMind** trains a 6-layer, 256-wide screen-object Transformer with a Disjoint Critic and full-head KL-locked Awakening. Playing Pure Gold Stake (Stake 8, Red Deck) in a single forward pass (~13 ms/run, zero lookahead), it climbed from a **0.15%** search-teacher baseline to **16.76%** on 10,000 unseen evaluation seeds and **16.50%** (`1,650 / 10,000`) on an untouched 10,000-seed exam — a **110×** gain over the Gold Stake teacher.

> **Unofficial fan project.** Balatro is made by LocalThunk and published by Playstack. This project is not affiliated with, endorsed by, or connected to either of them, and this repository holds none of the game's code, text, art, or sound. To play, buy the game.

---

## Headline Results (Pure Gold Stake · Stake 8 · Red Deck)

| Milestone | Seed Set | Won | Mean Final Ante | Notes |
| --- | --- | ---: | ---: | --- |
| Search + Value Teacher (Nov) | 2,000 seeds | 0.15% | 3.6 | 3× fair-copy search everywhere; 75.6% on White Stake |
| Neural PPO `u300` | 10,000 `EVAL_BASE` | 7.96% | — | First Pure Gold Stake 6L×256W Transformer |
| `gold-p2` → `boss2` | 10,000 `EVAL_BASE` | 9.96% | — | Disjoint BF16 critic, Ante 4–7 snapshots, boss awareness |
| `pivots` → `fixes` | 10,000 `EVAL_BASE` | 11.29% | — | Full-slot atomic joker swaps + Round 1–3 fixes |
| `v12` → `v13` | 10,000 `EXAM_BASE` | **13.95%** | — | Dynamic Blueprint/Brainstorm order; clears 13% exam gate |
| `v14` | 10,000 `EXAM_BASE` | **14.52%** | — | Clears 14% untouched exam gate |
| `v15 u40` | 10,000 `EVAL_BASE` | 14.83% | 5.14 | Photochad/Glass/Steel card ordering |
| `v17 u40` | 10,000 `EVAL` / `EXAM` | 16.10% / **15.56%** | 5.32 | Round 7/7b fixes + native 150-joker telemetry; clears 15% gate |
| **`v18 u40` (Current Best)** | **10,000 `EVAL` / `EXAM`** | **16.76% / 16.50%** | **5.32** | **Round 8 fixes; clears 16% untouched exam gate (`p = 7.65e-3` vs `v17`)** |
| `v19` (Training Live) | 10,000 `EVAL_BASE` | *in progress* | — | Round 9: card-×Mult & Baseball/copy ordering, Shop sell hygiene, Obelisk/Bus Free-Play masks |

**Ante 1–8 Survival Funnel (`v18 u40` · 10,000 untouched `EXAM_BASE` Gold Stake runs):**

```text
Ante 1: 95.3%  →  Ante 2: 84.7%  →  Ante 3: 72.6%  →  Ante 4: 60.8%
Ante 5: 44.8%  →  Ante 6: 32.1%  →  Ante 7: 25.4%  →  Win (A8): 16.50% (14.53 blinds/run)
```

---

## Core Principles

1. **Bit-Exact Rust Simulator (`crates/bm-core`, `crates/bm-rng`, `crates/bm-py`).**
   All 150 jokers, 52 consumables, 32 vouchers, 24 tags, and 28 boss blinds re-implemented from scratch in Rust, matching Balatro 1.0.1o's LuaJIT RNG streams bit for bit. The same seed deals identical hands, shops, packs, and scores as the real game, verified via 160 unit tests and live move-by-move replays against [BalatroBot](https://github.com/coder/balatrobot).
2. **Strict Fair Play (`observe.rs` + `fair_play` tests).**
   The policy sees only what is visible on screen — never the seed, draw order, face-down card/joker identities, or future shops. Every lookahead copy and Ante 4–7 snapshot restart reshuffles hidden state, enforced by 19 automated `fair_play` regression tests.
3. **Zero-Search Neural PPO + Disjoint Critic (`scripts/train_policy.py`).**
   - **Actor:** 6-layer, 256-wide, 4-head screen-object Transformer (FP32/TF32) with structured item-effect embeddings, compiled branchless card/slot hygiene (`refine_slot_logits` / `refine_card_logits`), and exact `act()`/`evaluate()` parity.
   - **Critic:** Separate 4.9M-weight 6L×256W BF16 value network with PopArt-style running spreads (`win` + `depth` heads) and an auxiliary 25-stage ending head.
   - **KL-Locked Awakening (`scripts/awaken_v2.py`):** Full-head (kind + slot + card) KL-regularized policy nudges (`anchor_KL ≈ 0.005`) to unlock under-explored Gold Stake lines (S-tier vouchers, full-slot swaps, boss rerolls, late-ante cash burn, Tarot retention) without degrading value/policy quality.
4. **Telemetry-Driven Engineering (`tally.rs`, `telemetry.py`).**
   Zero-overhead native Rust telemetry logs every joker (all 150), voucher (32), consumable (52), pack kind (5), skip tag (24), seal (8), and joker diagnostic (8) across both training and 10k-seed evaluations. Every mechanical fix is verified with paired McNemar tests on identical seeds.

---

## What 10,000 Untouched Gold Stake Runs Reveal (`v18 u40` EXAM)

- **Core Gold Stake Hand Distribution (346,796 hands):** Pair (26.4%), Two Pair (20.6%), Straight (19.8%), High Card (9.8%), Full House (9.0%), Flush (8.9%), Three of a Kind (3.4%), Four of a Kind (1.4%).
- **Top Gold Stake Jokers by Win Rate (when bought, `n ≥ 100`):** Cavendish (**50.1%**), Hologram (**41.4%**, present in 37.1% of all wins), Constellation (**40.0%**, 31.5% of wins), Mr. Bones (**36.9%**), Blueprint (**35.9%**), Baseball Card (**35.3%**), Blackboard (**33.3%**), Steel Joker (**30.8%**), Card Sharp (**29.4%**), Obelisk (**29.3%**).
- **Top Gold Stake Vouchers (when bought):** Recyclomancy (**53.5%**), Overstock Plus (**49.8%**), Director's Cut (**49.0%**), Nacho Tong (**45.7%**), Telescope (**44.7%**), Money Tree (**42.8%**).
- **Average Run Economy & Activity:** 9.2 rerolls, 15.9 packs, 1.55 vouchers, 9.1 planets, 11.3 tarots, 85.5% spend ratio, 1.25 Eternals / 2.01 Perishables / 1.04 Rentals bought per run.
- **Deadliest Bosses:** Violet Vessel (**52.9%** kill rate), Crimson Heart (**36.0%**), Amber Acorn (**30.1%**), The Wall (**20.9%**), Verdant Leaf (**19.4%**), The Eye (**17.9%**), The Needle (**15.9%**), The Mouth (**15.7%**).

---

## Earlier Track: White Stake Search + Value Teacher

Before pivoting to Pure Gold Stake end-to-end RL, the project built a fair-copy rollout teacher paired with a 14-network value ensemble (trained via 11 rounds of expert iteration), climbing from **0.07%** to **75.64%** on an unseen 8,000-seed White Stake exam (`61.4%` Red, `29.0%` Green, `16.1%` Black, `11.4%` Blue, `2.9%` Purple, `1.5%` Orange, `0.15%` Gold). That history and interactive replay remain documented on the [project page](docs/index.html).

---

## Repository Layout

- `crates/bm-rng` — Bit-exact LuaJIT RNG, seed hashing, named streams, shuffles, and picks.
- `crates/bm-core` — Complete Balatro 1.0.1o engine (`state.rs`, `scoring.rs`, `jokers.rs`, `blinds.rs`, `shop.rs`, `packs.rs`, `consumables.rs`, `observe.rs`, `env.rs`, `learner.rs`, `planner.rs`, `tally.rs`, `teacher.rs`).
- `crates/bm-py` — PyO3 + Rayon parallel `VecEnv` and `Game` bindings (`python/balatro_meta`).
- `scripts/train_policy.py` — PPO trainer, Disjoint Critic, compiled action masks, and 10k-seed evaluator (`--evaluator` / `--exam`).
- `scripts/awaken_v2.py` — Full-head KL-locked Awakening v2.
- `scripts/watch.py` & `scripts/viewer.py` — Live browser viewer (`http://localhost:8790`) replaying runs and live progress.
- `docs/index.html` — Standalone GitHub Pages project site.
- `rules/` — Balatro 1.0.1o mechanics notes in our own words.

## Quick Start

```bash
bash bootstrap.sh      # Linux / WSL2 with Rust + Python 3.12: installs and builds everything
make test              # Engine unit tests, fair-play tests, RNG fixtures, and Python checks
make watch             # Live browser viewer at http://localhost:8790
```

## Verification Suite

```bash
cargo clippy -p bm-core -p bm-py --all-targets -- -D warnings
cargo test -p bm-core --lib
cargo test -p bm-core --test fair_play
maturin develop --release -m crates/bm-py/Cargo.toml
pytest -q tests/python/test_policy_tools.py
```

---

BalatroMind is an independent, non-commercial fan research project, not affiliated with LocalThunk or Playstack. Our own code and notes are licensed under the MIT License ([LICENSE](LICENSE)), which covers nothing of Balatro's.
