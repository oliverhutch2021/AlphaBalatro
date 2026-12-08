# BalatroMind

**Teaching a fair-play, zero-search neural AI to beat Balatro across all 8 stakes.**

An independent, non-commercial fan research project built on a bit-exact Rust simulator of Balatro `1.0.1o`. BalatroMind sees only what a human player sees on screen — never the seed, draw order, face-down cards, or upcoming shops — and plays a full game in **~13 ms** with zero lookahead.

Explore the interactive project page (`docs/index.html`) for the full **80,000-game 8-Stake Ladder**, **interactive S–F Tier Lists** (Jokers, Tarots, Spectrals, Hand Types, Vouchers), and **move-by-move Replay Theater**.

---

## Headline Results: 80,000 Untouched Games (White → Gold Stake)

One neural network (`v18 u40`, trained purely on **Gold Stake**) evaluated zero-shot on **10,000 untouched `EXAM_BASE` seeds per stake** (Red Deck, greedy play, zero search):

| Stake | Added Handicap | BalatroMind AI (10k) | 95% CI | Mean Ante | Blinds / Run | Earlier Search Bot |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **White** | Base rules | **94.39%** | 93.9–94.8% | 8.72 | 24.03 | 77.1% |
| **Red** | Small Blind gives $0 | **89.49%** | 88.9–90.1% | 8.48 | 23.41 | 61.4% |
| **Green** | Faster score scaling | **73.16%** | 72.3–74.0% | 7.94 | 22.09 | 29.0% |
| **Black** | Eternal jokers | **66.40%** | 65.5–67.3% | 7.74 | 21.55 | 16.1% |
| **Blue** | -1 discard per round | **58.71%** | 57.7–59.7% | 7.29 | 20.17 | 11.4% |
| **Purple** | Steeper score scaling | **34.25%** | 33.3–35.2% | 6.49 | 18.09 | 2.9% |
| **Orange** | Perishable jokers | **25.83%** | 25.0–26.7% | 6.07 | 16.89 | 1.5% |
| **Gold** | Rental jokers ($3/round) | **16.45%** | 15.7–17.2% | 5.32 | 14.53 | 0.15% |

### Did Gold-Only Training Overfit?
**Strong Generalization — Gold Stake made it sharper everywhere.** Trained exclusively on Stake 8 (Gold), BalatroMind wins **94.39%** on White Stake and **16.45%** on Gold Stake (**110×** higher than our earlier search-based teacher on Gold).

---

## S-Tier Highlights (Across 80,000 Games)

- **S-Tier Jokers:** Cavendish, Hologram, Baseball Card, Constellation, Blueprint, Blackboard, Mr. Bones, Bull, Bootstraps, Card Sharp, Flash
- **S-Tier Tarots:** The Hermit, The Wheel of Fortune, Temperance
- **S-Tier Spectrals:** Black Hole, Ectoplasm, Cryptid
- **S-Tier Hand Types:** Pair, Straight
- **S-Tier Vouchers:** Overstock Plus, Nacho Tong, Liquidation, Money Tree

*(See the interactive S–F Tier Lists in `docs/index.html` to filter by individual stake, search, and inspect stake-by-stake win rates.)*

---

## How It Works

1. **Bit-exact Rust Engine (`crates/bm-core`, `crates/bm-rng`)** — All 150 jokers, 52 consumables, 32 vouchers, 24 tags, and 28 boss blinds implemented from scratch in Rust, verified against real-game BalatroBot replays and 160 unit tests.
2. **Strict Fair-Play Wall (`observe.rs`)** — Enforced by 19 automated `fair_play` tests. No hidden deck order, future shops, or RNG streams ever cross into the policy.
3. **Zero-Search Neural Policy (`scripts/train_policy.py`)** — 6-layer, 256-wide screen-object Transformer actor + 4.9M-weight Disjoint BF16 Critic trained end-to-end with dual-clip PPO, fair-copied Ante 4–7 snapshot restarts, and KL-locked Awakening.

## Quick Commands

```bash
make test     # Run Rust unit + fair-play tests
make lint     # Run cargo clippy
```

---

*Balatro belongs to LocalThunk (published by Playstack). BalatroMind is an unofficial fan research project and contains no game code, art, audio, or text.*
