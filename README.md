<p align="center">
  <img src="docs/assets/banner.svg" alt="BalatroMind — Zero-Search Neural AI for Balatro" width="100%">
</p>

<p align="center">
  <strong>Teaching a fair-play, zero-search neural AI to beat Balatro across all 8 stakes.</strong><br>
  <em>80,000 untouched games · ~13 ms per run · 100% original Rust engine + Transformer PPO</em>
</p>

> **Interactive Project Page:** Open [`docs/index.html`](docs/index.html) (or view on GitHub Pages) to click through the **interactive 8-Stake Inspector**, **searchable S–F Tier Lists with Side-by-Side Compare**, and **move-by-move Replay Theater**.

---

## The 80,000-Game Gauntlet (White → Gold Stake)

<p align="center">
  <img src="docs/assets/ladder-chart.svg" alt="BalatroMind 8-Stake Ladder across 80,000 untouched games" width="100%">
</p>

One neural network (`v18 u40`, trained **purely on Gold Stake**) evaluated zero-shot on **10,000 untouched `EXAM_BASE` seeds per stake** (Red Deck, greedy play, zero lookahead):

| Stake | Added Handicap | BalatroMind AI (10k) | 95% CI | Mean Ante | Blinds / Run | Old Search Bot |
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

## AI's S-Tier Picks Across 80,000 Games

<p align="center">
  <img src="docs/assets/s-tier-cards.svg" alt="BalatroMind S-Tier Highlights across 80,000 games" width="100%">
</p>

<details open>
<summary><strong>🃏 Top S-Tier Jokers (Click to collapse)</strong></summary>

| Tier | Joker | Win Rate | Lift vs Avg | Times Bought |
| :---: | :--- | ---: | ---: | ---: |
| **S** | Cavendish | 85.0% | +27.0 pp | 5,301 |
| **S** | Hologram | 77.9% | +20.4 pp | 15,693 |
| **S** | Baseball Card | 77.4% | +19.9 pp | 10,155 |
| **S** | Constellation | 77.1% | +19.6 pp | 15,360 |
| **S** | Blueprint | 75.7% | +18.2 pp | 9,565 |
| **S** | Blackboard | 75.1% | +17.6 pp | 15,675 |
| **S** | Mr. Bones | 74.5% | +17.0 pp | 11,645 |
| **S** | Bull | 73.4% | +15.9 pp | 13,217 |
| **S** | Bootstraps | 73.1% | +15.6 pp | 12,394 |
| **S** | Card Sharp | 71.6% | +14.2 pp | 13,233 |

</details>

<details>
<summary><strong>🔮 Top Tarots</strong></summary>

| Tier | Tarot | Win Rate | Lift vs Avg | Times Used |
| :---: | :--- | ---: | ---: | ---: |
| **S** | The Hermit | 74.6% | +17.3 pp | 208,399 |
| **S** | The Wheel of Fortune | 73.9% | +16.6 pp | 145,530 |
| **S** | Temperance | 73.3% | +16.0 pp | 184,534 |
| **A** | The Fool | 73.2% | +15.9 pp | 120,797 |
| **A** | The Magician | 71.9% | +14.6 pp | 64,172 |
| **A** | The Empress | 71.4% | +14.1 pp | 53,933 |
| **A** | The Hierophant | 71.4% | +14.1 pp | 46,116 |
| **A** | The Emperor | 70.7% | +13.3 pp | 113,062 |

</details>

<details>
<summary><strong>👻 Top Spectrals</strong></summary>

| Tier | Spectral | Win Rate | Lift vs Avg | Times Used |
| :---: | :--- | ---: | ---: | ---: |
| **S** | Black Hole | 78.8% | +21.2 pp | 6,383 |
| **S** | Ectoplasm | 77.2% | +19.8 pp | 11,834 |
| **S** | Cryptid | 77.8% | +20.2 pp | 5,259 |
| **A** | Incantation | 76.0% | +18.6 pp | 10,137 |
| **A** | Immolate | 73.4% | +16.0 pp | 18,672 |
| **A** | Familiar | 72.5% | +15.1 pp | 12,468 |
| **B** | Sigil | 72.6% | +14.7 pp | 2,002 |
| **B** | Grim | 71.0% | +13.5 pp | 7,890 |

</details>

<details>
<summary><strong>♠️ Top Hand Types</strong></summary>

| Tier | Hand Type | Play Share | Planet Win Rate |
| :---: | :--- | ---: | ---: |
| **S** | Pair | 28.4% | Mercury (76.5% WR) |
| **S** | Straight | 20.6% | Saturn (75.5% WR) |
| **A** | Two Pair | 19.4% | Uranus (75.9% WR) |
| **A** | Full House | 9.2% | Earth (77.9% WR) |
| **B** | High Card | 9.6% | Pluto (76.0% WR) |
| **B** | Flush | 7.4% | Jupiter (75.0% WR) |
| **B** | Three of a Kind | 3.2% | Venus (76.9% WR) |
| **C** | Four of a Kind | 1.8% | Mars (77.6% WR) |

</details>

<details>
<summary><strong>🎟️ Top Vouchers</strong></summary>

| Tier | Voucher | Win Rate | Lift vs Avg | Times Bought |
| :---: | :--- | ---: | ---: | ---: |
| **S** | Overstock Plus | 83.9% | +26.1 pp | 3,718 |
| **S** | Nacho Tong | 82.5% | +24.7 pp | 4,180 |
| **S** | Liquidation | 80.6% | +22.9 pp | 4,222 |
| **S** | Money Tree | 84.2% | +26.1 pp | 2,391 |
| **A** | Palette | 80.4% | +22.6 pp | 3,522 |
| **A** | Petroglyph | 80.0% | +22.3 pp | 4,582 |
| **A** | Recyclomancy | 83.8% | +25.6 pp | 2,222 |
| **A** | Grabber | 75.4% | +18.0 pp | 23,767 |

</details>

---

## How It Works

1. **Bit-exact Rust Engine (`crates/bm-core`, `crates/bm-rng`)** — All 150 jokers, 52 consumables, 32 vouchers, 24 tags, and 28 boss blinds implemented from scratch in Rust, verified against real-game replays and 160 unit tests.
2. **Strict Fair-Play Wall (`observe.rs`)** — Enforced by 19 automated `fair_play` tests. No hidden deck order, future shops, or RNG streams ever cross into the policy.
3. **Zero-Search Neural Policy (`scripts/train_policy.py`)** — 6-layer, 256-wide screen-object Transformer actor + 4.9M-weight Disjoint BF16 Critic trained end-to-end with dual-clip PPO, fair-copied Ante 4–7 snapshot restarts, and KL-locked Awakening.

```bash
make test     # Run Rust unit + fair-play tests
make lint     # Run cargo clippy
```

---

*Balatro belongs to LocalThunk (published by Playstack). BalatroMind is an unofficial fan research project and contains no game code, art, audio, or text.*
