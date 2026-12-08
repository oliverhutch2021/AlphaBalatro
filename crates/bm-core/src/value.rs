//! The teacher's value of a position: one number that every decision between rounds tries to raise. It
//! weighs scoring power against the blinds coming up, what the run will gain by itself as it goes on, money
//! and held cards. Nothing in it says what to buy or how to build: buying a joker, using a Tarot on some
//! cards, keeping $25 or opening a pack is worth whatever it does to this number.
//!
//! - **Scoring power is measured, not assumed.** The coming round is played out on fair copies (hidden
//!   cards reshuffled, fresh random streams) with the real engine: the run's own deck, jokers, levels,
//!   enhancements, editions and seals, every hand played and no target, so each sample is what that deal
//!   can score. Synergies, the chips / mult / x-mult balance, deck fixing and hand levels all show up in
//!   the totals. This ante's boss is played out too, with its effect, when it isn't the next blind.
//! - **The blinds ahead.** Each blind left in this ante and the next ante's three is weighed by the chance
//!   of beating it: the sample totals, grown by what the run gains by itself until then, against the
//!   blind's target. So when a blind is at risk, power is worth much more than money.
//! - **Growth** (`flows`): what jokers and cards add each round by themselves, from what they do and the
//!   run they're in: growing jokers' chips, mult and x-mult, levels of the main hand (Burnt Joker, Space
//!   Joker, Blue Seals), money (econ jokers, Gold cards and Seals, interest), Tarots and Spectrals made.
//! - **Money** is scoring power not bought yet: it can only help the blinds after the next shop, so it
//!   counts inside their chances (worth nothing if the run dies first), with less for each dollar the more
//!   is held, plus the interest and income it brings in on the way. Held Tarots and Spectrals count like
//!   money.
//! - **The long run**: scoring power a few antes on, so a joker that grows is worth buying before it is
//!   needed.
//!
//! Every estimate uses the caller's salt for its fair copies, so options compared in one decision see the
//! same deals (common random numbers): their differences are their own, not luck.

use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use crate::blinds::{
    base_amount, blind_target, scaling_for_stake, BlindKind, BlindSlot, SlotState,
};
use crate::bots::preview;
use crate::card::{Enhancement, Rank, Seal, Suit};
use crate::content::ConsumableSet;
use crate::env::{apply, MoveKind};
use crate::hand_levels::base_values;
use crate::joker_data::JokerKind;
use crate::observe::fair_copy;
use crate::planner::{plan_move, quick_best, seen, Plan};
use crate::poker::HandType;
use crate::state::{Phase, Run};

/// Deals played out per estimate (each by two simple players, the better kept).
pub const SAMPLES: usize = 6;
/// Deals for a quick first look (screening options before the full estimate).
pub const QUICK: usize = 2;

/// How many samples back the teacher's decisions, as multiples of the usual: between rounds, deals per full
/// estimate (`value`), deals per quick look (`quick`), and sample contents per pack or reroll judged; in a
/// round, tries per plan on fair copies (`planner`). More is less noisy and slower. The options set them:
/// "steady" twice the usual between rounds (about three times the time), "looks" twice the sample contents
/// only (about 1.3 times), "light" half between rounds (rounded up; twice as fast), "steady-rounds" twice
/// the tries in rounds, "precise" both "looks" and "steady-rounds". Studies and tests can set them for a
/// thread ([`with_scales`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scales {
    pub full: f64,
    pub quick: f64,
    pub looks: f64,
    pub rounds: f64,
}

impl Scales {
    pub const USUAL: Scales = Scales::all(1.0);

    /// Every count between rounds scaled by `x` (rounds as usual).
    pub const fn all(x: f64) -> Scales {
        Scales {
            full: x,
            quick: x,
            looks: x,
            rounds: 1.0,
        }
    }
}

thread_local! {
    static SCALES: std::cell::Cell<Option<Scales>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with these scales on this thread (studies, tests).
pub fn with_scales<T>(s: Scales, f: impl FnOnce() -> T) -> T {
    let before = SCALES.with(|c| c.replace(Some(s)));
    let out = f();
    SCALES.with(|c| c.set(before));
    out
}

pub fn scales() -> Scales {
    use crate::teacher::on;
    if let Some(s) = SCALES.with(|c| c.get()) {
        return s;
    }
    let mut s = if on("steady") {
        Scales::all(2.0)
    } else if on("light") {
        Scales::all(0.5)
    } else {
        Scales::USUAL
    };
    if on("looks") || on("precise") {
        s.looks = s.looks.max(2.0);
    }
    if on("steady-rounds") || on("precise") {
        s.rounds = 2.0;
    }
    // Each scale set outright by a number (`looks-x=3`), over the switches.
    for (name, field) in [
        ("deals-x", &mut s.full),
        ("quick-x", &mut s.quick),
        ("looks-x", &mut s.looks),
        ("tries-x", &mut s.rounds),
    ] {
        if let Some(x) = crate::teacher::param(name) {
            *field = x.max(0.01);
        }
    }
    s
}

/// A usual count scaled (rounded up; at least one).
pub fn scale(n: usize, by: f64) -> usize {
    ((n as f64 * by).ceil() as usize).max(1)
}

/// Deals per full estimate (`value`), and per quick look (`quick`).
pub fn samples() -> usize {
    scale(SAMPLES, scales().full)
}

pub fn quick_samples() -> usize {
    scale(QUICK, scales().quick)
}

/// The formula's numbers that a test can set (`--teacher-options name=value`), with their usual values.
pub const PARAMS: &[(&str, f64)] = &[
    ("sharpness", SHARPNESS),
    ("planner-edge", PLANNER_EDGE),
    ("long-run", LONG_RUN),
    // The long run's two parts scaled apart (1: as "long-run" weighs them): its scoring power and growth some rounds
    // on ("long-power-x"), and its held money's shopping in the shops still to come ("long-money-x"). "long-run"
    // scales both at once, so it cannot tell looking further ahead from counting held money more.
    ("long-power-x", LONG_POWER_X),
    ("long-money-x", LONG_MONEY_X),
    ("long-rounds", LONG_ROUNDS),
    ("buying-power", BUYING_POWER),
    ("money-scale", MONEY_SCALE),
    ("deck-share", DECK_SHARE),
    ("above-cap", ABOVE_CAP),
    ("overstock", OVERSTOCK),
    ("midas", MIDAS),
    // A player's rule ("every run needs chips, mult, x mult and money; x mult becomes necessary by ante 6"): held x
    // mult counts this much more, from none at ante 1 to all of it at ante 6 (`xmult_bonus`). Of the teacher's
    // losses from ante 5 on, 42% had left a shop at antes 4 to 7 with $25 or more and no x mult joker.
    ("xmult-bonus", 0.0),
    // A player's rule ("clip your deck down a lot"): each playing card fewer than the deck started with counts this
    // much more, each one more this much less (`thin_bonus`). The teacher's decks grow (52 to 55 cards by ante 8);
    // the player's shrink (to 46).
    ("thin", 0.0),
    // A player's rule refined: held x mult counts this much more by ante 6 only as far as it fires with the hands
    // the run plays (`xmult_fit_bonus`: The Duo with Pairs, not The Order with them).
    ("xmult-fit", 0.0),
    // With "deck-fix": dollars per point a held card-changing Tarot or Spectral would add to the deck's mean card
    // worth (times 52) used on the cards the build wants (`fix_dollars`).
    ("fix-dollars", FIX_DOLLARS),
    // Recordings only (teacher.rs `explore`): the chance that a shop or pack decision takes another option the
    // value rates nearly as high as the best, and how far below the best it may be (log chance).
    ("explore", 0.0),
    ("explore-within", 0.25),
    // Recordings only (teacher.rs `committed`): the chance that a run commits from ante 3 to one hand type, its
    // Planets taken and bought as the focus's (whole-build exploration).
    ("commit", 0.0),
    // The ensemble's disagreement (learned.rs `chance`): its chance of winning moved by this many standard
    // deviations of its networks' chances, down ("doubt", for playing: an option the networks disagree about is
    // trusted less, so picking the best of many options picks fewer of their mistakes) or up ("hope", for
    // recordings: exploring where they disagree).
    ("doubt", 0.0),
    ("hope", 0.0),
    // With networks that learned how far wins go on (`baseline --endless`): the learned term rates a position by
    // the chance of winning with this many blinds to spare (`learned::margin`; 0: of winning).
    ("margin", 0.0),
    // From ante "late-from", every count behind the teacher's decisions scaled by "late-x" (teacher.rs
    // `teacher_move`; 1: as usual): more care where most runs are lost.
    ("late-x", 1.0),
    ("late-from", 6.0),
    // In a boss blind's round, every count behind the teacher's decisions scaled by "boss-x" (1: as usual).
    ("boss-x", 1.0),
    // With a learned value: the learned term rates a position by the networks' chance of getting this many blinds
    // further, not of winning (`learned::reach_chance`; 0: of winning). For the stakes where wins are too rare to
    // tell positions apart.
    ("reach", 0.0),
    // With a stake correction (`baseline --stake-net`, `learned::StakeMode`): how many times it counts.
    ("stake-scale", 1.0),
    // The scales of `Scales`, as multiples of the usual samples.
    ("deals-x", 1.0),
    ("quick-x", 1.0),
    ("looks-x", 1.0),
    ("tries-x", 1.0),
    // Between rounds (the blind choice, shops, packs), every count scaled by this much more on top of "late-x"
    // (teacher.rs `move_scales`): the budget raised only where it pays (RUNNING step 36).
    ("between-x", 1.0),
    // Options the teacher judges in full after the quick look (teacher.rs).
    ("finalists", 3.0),
    // The adaptive budget: when a decision's two best options are close (a shop's or pack's within "close-gap"
    // in value, a round's two best plans within "close-beats" of the tries in beats), those two are judged again
    // with every count scaled by "close-x" (teacher.rs `choose_against`, planner.rs `plan`; 1: never).
    ("close-x", 1.0),
    ("close-gap", 0.1),
    ("close-beats", 0.1),
    // Option "skips" (teacher.rs `value_blind_move`): the gain a skip must show over playing the blind, the fair
    // copies it is played out on, and the play-outs' counts as a share of the usual.
    ("skip-margin", 0.05),
    ("skip-copies", 4.0),
    ("skip-x", 0.5),
    ("skip-z", 2.5),
    ("skip-loss", 2.0),
    // Option "boss-reroll" (teacher.rs `boss_reroll_gains`): the fair copies a boss reroll is judged on, and the
    // gain in value it must show over keeping the boss.
    ("boss-reroll-copies", 6.0),
    ("boss-reroll-margin", 0.02),
    // ... and a reroll voucher's worth: bosses drawn per tier (this ante's, the later regular antes', the
    // showdown's), and how much the antes after this one count.
    ("boss-reroll-draws", 6.0),
    // E1 (lab #27): the antes after the next counted in the near term too, at their real targets (`blinds_ahead`).
    ("ahead", 0.0),
    // "spend-down=F" (lab #27, a style arm): the money floor a forced reroll keeps (teacher.rs `spend_down`); off unless
    // given.
    ("spend-down", 0.0),
    // League price genes (lab #33, generation 2): the reroll's price, a held Tarot's and Planet's worth, and two family
    // credits: the growth the scaling jokers bring (their chips, mult and x mult per round) and the economy jokers'
    // money per round.
    ("reroll-price-x", 1.0),
    ("tarot-x", 1.0),
    ("planet-x", 1.0),
    ("fam-scaling-x", 1.0),
    ("fam-econ-x", 1.0),
    // "danger-spend=T" (lab #33): the chance of living through the ante under which a shop spends to raise it.
    ("danger-spend", 0.0),
    ("reroll-later-x", 1.0),
    // Schedules by ante (S, lab #33, generation 3): "phase=N" switches a few genes to their late values from the
    // decision's ante N on ("late-long-power-x", "late-above-cap", "late-buying-power", "late-spend-down"; the
    // switches "late-open-packs-all" and "late-no-open-packs-all"); `teacher::param`. Off (0) unless given; a late
    // value not given leaves its gene as it was.
    ("phase", 0.0),
    ("late-long-power-x", LONG_POWER_X),
    ("late-above-cap", ABOVE_CAP),
    ("late-buying-power", BUYING_POWER),
    ("late-spend-down", 0.0),
];

/// A `PARAMS` value as the options set it (for the teacher's own uses).
pub(crate) fn p_param(name: &str, usual: f64) -> f64 {
    p(name, usual)
}

/// A number of the formula: as an option set it, else its usual value.
fn p(name: &str, usual: f64) -> f64 {
    crate::teacher::param(name).unwrap_or(usual)
}

/// How sharply a blind's chance turns with the log margin of a round's total over its target, and the
/// teacher's planner's edge over the simple players here (a log factor): first fitted to the teacher's own
/// rounds (120 shop positions, 6 rounds each: 3.5 and 0.5), then tuned on the PC (with the long run's weight,
/// LONG_RUN): the precise teacher on rounds 1 to 3's networks won 59.85% of the first 2,000 usual seeds with
/// 2.5, 0.3 and 0.35 against 53.4% with 3.5, 0.5 and 0.5 (95% range +4.07 to +8.83 points), and its recording
/// with them won 59.34% of 25,000 fresh seeds.
const SHARPNESS: f64 = 2.5;
const PLANNER_EDGE: f64 = 0.3;
/// Overstock's extra shop slot, as a share more that each dollar buys (Overstock Plus: 0.8 of it again). A player
/// counts it among the strongest vouchers: `make teacher-ideas` tries more.
const OVERSTOCK: f64 = 0.15;
/// Midas Mask, as dollars a round: its Gold cards (face cards turned Gold when scored, $3 each held at the end
/// of a round) add up as the deck turns gold, more than this: `make teacher-ideas` tries more.
const MIDAS: f64 = 1.0;
/// Weight of the long run (log scoring power some rounds on): 0.5 until the PC's tuning (see SHARPNESS), 0.35 until
/// -d6. From -d6 (lab #33) the long run's numbers are the league's a8e3 (generation 1's Better, the reference of
/// generations 2 and 3, which nothing beat): long-run 0.255 (was 0.35), its power part 0.773 and its money part 0.841
/// (were 1), money-scale 36.1 (was 25). `-d5` plays as `long-run=0.35,long-power-x=1,long-money-x=1,money-scale=25`.
const LONG_RUN: f64 = 0.255;
/// The long run's scoring power and growth, and its held money's shopping, scaled apart (-d6: a8e3's).
const LONG_POWER_X: f64 = 0.773;
const LONG_MONEY_X: f64 = 0.841;
/// Rounds the long run looks ahead.
const LONG_ROUNDS: f64 = 9.0;
/// Log scoring power a dollar buys in a shop at ante 1 (falling with the ante: late shops add less to a
/// big score), and the money at which each further dollar is worth half as much.
const BUYING_POWER: f64 = 0.03;
const MONEY_SCALE: f64 = 36.1;
/// Held Tarots and Spectrals, in dollars.
const TAROT: f64 = 3.0;
const SPECTRAL: f64 = 5.0;

/// What playing the coming rounds out showed.
#[derive(Clone, Debug)]
pub struct Outlook {
    /// ln of each sample round's total (every hand played, no target), for the next blind.
    pub next: Vec<f64>,
    /// The same for this ante's boss with its effect, when the boss isn't next (else empty).
    pub boss: Vec<f64>,
    /// Mean chips and mult of the hands played, for the growth arithmetic.
    pub chips: f64,
    pub mult: f64,
    /// The hand type that scored the most points.
    pub main: HandType,
    /// The share of hands played of each type (by `HandType as usize`): what the run's per-hand effects
    /// are weighed by, so no single type switches them on or off.
    pub shares: [f64; 12],
}

/// A fair copy of the run, moved on to the start of its next round (closing a pack, cashing out, leaving
/// the shop, choosing the blind), or None if the run is over. In a round it is that round.
pub fn next_round(run: &Run, salt: u64) -> Option<Run> {
    let mut c = fair_copy(run, salt);
    for _ in 0..12 {
        let step = match c.phase {
            Phase::Round => return Some(c),
            Phase::GameOver => return None,
            Phase::Pack => MoveKind::PackSkip,
            Phase::RoundEval => MoveKind::CashOut,
            Phase::Shop => MoveKind::LeaveShop,
            Phase::BlindSelect => MoveKind::SelectBlind,
        };
        apply(&mut c, step, 0).ok()?;
    }
    None
}

/// One hand played in a sample round: (type, chips, mult, score).
pub type Played = (HandType, f64, f64, f64);

/// The round from `start` played to its end with no target, by one of two simple players: keep the best
/// hand and throw the rest while discards last (`shape` false), or build the most promising shape.
pub fn play_out(start: &Run, shape: bool) -> (f64, Vec<Played>) {
    let mut c = start.clone();
    let mut hands = Vec::new();
    let mut steps = 0;
    // The teacher sets its jokers in scoring order before it plays.
    while let Some(m) = crate::teacher::reorder(&c) {
        if apply(&mut c, m.0, m.1).is_err() || steps > 20 {
            break;
        }
        steps += 1;
    }
    steps = 0;
    while c.phase == Phase::Round && steps < 40 {
        // Verdant Leaf: a joker is sold so the cards count (as the teacher does).
        if let Some(m) = crate::teacher::verdant_sale(&c) {
            if apply(&mut c, m.0, m.1).is_err() {
                break;
            }
            steps += 1;
            continue;
        }
        let best = quick_best(&c);
        let mv = if c.discards_left > 0 {
            let plan = if shape {
                crate::planner::options_for(&c)
                    .first()
                    .copied()
                    .unwrap_or(Plan::Best)
            } else {
                Plan::Best
            };
            plan_move(&c, plan, best)
        } else {
            (MoveKind::Play, best.1)
        };
        if mv.0 == MoveKind::Play {
            let h = preview(&c, mv.1);
            hands.push((h.hand, h.chips, h.mult, h.score));
        }
        if apply(&mut c, mv.0, mv.1).is_err() {
            break;
        }
        steps += 1;
    }
    (c.round_chips, hands)
}

/// Both players on one deal; the better total and its hands. With "final-hand" and a joker that pays on the
/// final hand, a third player keeps its best hand for the last (`play_down`).
fn sample_round(start: &Run) -> (f64, Vec<Played>) {
    let a = play_out(start, false);
    let b = play_out(start, true);
    let mut best = if b.0 > a.0 { b } else { a };
    if crate::teacher::on("final-hand")
        && crate::teacher::final_hand_jokers(start)
        && !crate::teacher::play_down_spoiled(start)
    {
        let c = play_down(start);
        if c.0 > best.0 {
            best = c;
        }
    }
    best
}

/// A round played down to its final hand: the discards dig for the best hand (the cards outside it thrown),
/// then single spare cards (the least worth keeping) are played while more than one hand is left, and the
/// best hand last (Dusk retriggers it, Acrobat triples it). Only the hands that build the run are kept in
/// the hands played (not the single spare cards, which would make High Card look like the run's hand).
fn play_down(start: &Run) -> (f64, Vec<Played>) {
    let mut c = start.clone();
    let mut hands = Vec::new();
    let mut steps = 0;
    while let Some(m) = crate::teacher::reorder(&c) {
        if apply(&mut c, m.0, m.1).is_err() || steps > 20 {
            break;
        }
        steps += 1;
    }
    steps = 0;
    while c.phase == Phase::Round && steps < 40 {
        let best = quick_best(&c);
        let mut mv = if c.discards_left > 0 {
            plan_move(&c, Plan::Best, best)
        } else {
            (MoveKind::Play, best.1)
        };
        let mut spare = false;
        if mv.0 == MoveKind::Play && c.hands_left > 1 {
            let junk = (0..c.hand.len())
                .filter(|&i| best.1 >> i & 1 == 0)
                .min_by(|&x, &y| card_value(&c, c.hand[x]).total_cmp(&card_value(&c, c.hand[y])));
            if let Some(j) = junk {
                mv = (MoveKind::Play, 1u64 << j);
                spare = true;
            }
        }
        if mv.0 == MoveKind::Play && !spare {
            let h = preview(&c, mv.1);
            hands.push((h.hand, h.chips, h.mult, h.score));
        }
        if apply(&mut c, mv.0, mv.1).is_err() {
            break;
        }
        steps += 1;
    }
    (c.round_chips, hands)
}

fn take_target_away(c: &mut Run) {
    if let Some(b) = c.blind.as_mut() {
        b.chips = f64::INFINITY;
    }
}

/// Play the coming round (and this ante's boss, if it isn't next) out on `samples` deals.
pub fn outlook(run: &Run, salt: u64, samples: usize) -> Option<Outlook> {
    let mut next = Vec::with_capacity(samples);
    let mut boss = Vec::new();
    let (mut chips, mut mult, mut n) = (0.0, 0.0, 0.0);
    let mut points = [0.0f64; 12];
    let mut counts = [0.0f64; 12];
    let boss_ahead = run.phase != Phase::Round
        && !matches!(run.slots[BlindSlot::Boss.index()], SlotState::Defeated)
        && !run.slots[..2]
            .iter()
            .all(|s| matches!(s, SlotState::Defeated | SlotState::Skipped));
    for k in 0..samples {
        let mut c = next_round(run, salt.wrapping_add(k as u64 * 0x9E37_79B9))?;
        let mut b = boss_ahead.then(|| {
            let mut b = c.clone();
            b.force_blind(BlindKind::Boss(run.boss));
            b
        });
        take_target_away(&mut c);
        let (total, hands) = sample_round(&c);
        next.push(total.max(1.0).ln());
        for (h, ch, mu, sc) in hands {
            chips += ch;
            mult += mu;
            n += 1.0;
            points[h as usize] += sc;
            counts[h as usize] += 1.0;
        }
        if let Some(b) = b.as_mut() {
            take_target_away(b);
            boss.push(sample_round(b).0.max(1.0).ln());
        }
    }
    let main = HandType::ALL
        .iter()
        .copied()
        .max_by(|a, b| points[*a as usize].total_cmp(&points[*b as usize]))
        .unwrap_or(HandType::Pair);
    let mut shares = [0.0f64; 12];
    if n > 0.0 {
        for (s, c) in shares.iter_mut().zip(counts) {
            *s = c / n;
        }
    } else {
        shares[main as usize] = 1.0;
    }
    Some(Outlook {
        next,
        boss,
        chips: if n > 0.0 { chips / n } else { 10.0 },
        mult: if n > 0.0 { mult / n } else { 2.0 },
        main,
        shares,
    })
}

/// What the run gains by itself per round, from what its jokers and cards do in the run they're in.
#[derive(Clone, Debug, Default)]
pub struct Flows {
    /// Chips added to a hand's chips per round (growing jokers, Hiker's cards).
    pub chips: f64,
    /// Mult added (before the x-mults) per round.
    pub mult: f64,
    /// Each growing x-mult joker: (its x-mult now, change per round).
    pub xmult: Vec<(f64, f64)>,
    /// Levels of the main hand per round.
    pub levels: f64,
    /// Dollars per round (not counting interest and blind rewards).
    pub money: f64,
    /// Tarots and Spectrals made per round.
    pub tarots: f64,
    pub spectrals: f64,
    /// Log scoring power lost per round (jokers destroyed or wearing out).
    pub drain: f64,
    /// Log scoring power the deck gains per round from cards jokers add to it (DNA's copies), measured by
    /// what the deck then deals (`deck_growth`; zero in `flows` itself).
    pub deck: f64,
}

/// The run's per-round flows when it plays `main` (every hand of that type).
pub fn flows(run: &Run, main: HandType) -> Flows {
    let mut shares = [0.0f64; 12];
    shares[main as usize] = 1.0;
    flows_for(run, &shares)
}

/// The run's per-round flows. Rates are rough judgements of what each effect yields per round in a run
/// like this one (its deck, and the share of its hands of each type: `shares`), to be checked against the
/// engine's own runs.
pub fn flows_for(run: &Run, shares: &[f64; 12]) -> Flows {
    use JokerKind::*;
    let deck = run.playing_cards.len().max(1) as f64;
    let count = |pred: &dyn Fn(&crate::card::Card) -> bool| {
        run.playing_cards
            .iter()
            .filter(|&&id| pred(run.card(id)))
            .count() as f64
    };
    let faces = count(&|c| c.rank.is_face()) / deck;
    let enhanced = count(&|c| c.enhancement != Enhancement::None);
    let lucky = count(&|c| c.enhancement == Enhancement::Lucky);
    let glass = count(&|c| c.enhancement == Enhancement::Glass);
    let gold_cards = count(&|c| c.enhancement == Enhancement::Gold);
    let of_rank = |r: Rank| count(&|c| c.rank == r);
    let diamonds = count(&|c| c.suit == Suit::Diamonds) / deck;
    let hands = run.hands_per_round.max(1) as f64;
    let discards = run.discards_per_round.max(0) as f64;
    // Cards scored and thrown per round, and the chance a card is in hand when the round ends.
    let scored = hands * 3.5;
    let thrown = discards * 3.0;
    let held_at_end = (run.hand_size().max(0) as f64 / deck).min(1.0);
    let n_jokers = run.jokers.len() as f64;
    // The share of hands of these types (a per-hand effect pays in proportion).
    let share = |h: &[HandType]| h.iter().map(|&t| shares[t as usize]).sum::<f64>().min(1.0);
    let mut f = Flows::default();
    // Gold Stake's rental jokers cost their rent at every round's end, working or not (`run.rs`): money the shops to
    // come won't have. Bought for $1 they look like a bargain otherwise. Taken off after the economy's credit is
    // scaled ("fam-econ-x" scales what the jokers make, never the rent: B, lab #33).
    let rent =
        run.jokers.iter().filter(|j| j.rental).count() as f64 * crate::run::RENTAL_COST as f64;
    for j in &run.jokers {
        if j.debuffed {
            continue;
        }
        let x = j.x_mult.max(1.0);
        match j.kind {
            // Growing chips and mult.
            GreenJoker => f.mult += hands - 0.5 * discards,
            RideTheBus => f.mult += if faces < 0.12 { 2.0 } else { 0.4 },
            Supernova => f.mult += hands * 0.7,
            SquareJoker => {
                let s = share(&[HandType::TwoPair, HandType::FourOfAKind]);
                f.chips += 4.0 * (s * hands * 0.7 + (1.0 - s))
            }
            Runner => {
                let s = share(&[HandType::Straight, HandType::StraightFlush]);
                f.chips += 15.0 * s * hands * 0.7 + 3.0 * (1.0 - s)
            }
            WeeJoker => f.chips += 8.0 * scored * of_rank(Rank::Two) / deck,
            Hiker => f.chips += 5.0 * scored * 5.0 / deck,
            Castle => f.chips += 3.0 * thrown / 4.0,
            SpareTrousers => {
                let s = share(&[HandType::TwoPair, HandType::FullHouse, HandType::FlushHouse]);
                f.mult += 2.0 * s * hands * 0.7 + 0.5 * (1.0 - s)
            }
            FlashCard => f.mult += 1.0,
            RedCard => f.mult += 0.5,
            FortuneTeller => f.mult += 0.5,
            IceCream => f.chips -= 5.0 * hands,
            Popcorn => f.mult -= 4.0,
            GrosMichel => f.mult -= 15.0 / 6.0,
            // Growing x-mult.
            Constellation => f.xmult.push((x, 0.08)),
            Hologram => f.xmult.push((x, 0.06)),
            // "joker-fixes": Vampire eats the enhancements it grows on, so its growth over the long run can't pass
            // x0.1 per enhanced card there is (it never ran out before).
            Vampire if crate::teacher::on("joker-fixes") => f.xmult.push((
                x,
                (0.1 * (scored * enhanced / deck).min(4.0)).min(0.1 * enhanced / LONG_ROUNDS),
            )),
            Vampire => f.xmult.push((x, 0.1 * (scored * enhanced / deck).min(4.0))),
            LuckyCat => f.xmult.push((x, 0.25 * scored * lucky / deck / 5.0)),
            GlassJoker => f.xmult.push((x, 0.75 * scored * glass / deck / 4.0)),
            Campfire => f.xmult.push((x, 0.05)),
            Obelisk => f.xmult.push((x, 0.1)),
            Madness => {
                f.xmult.push((x, 0.33));
                f.drain += 0.03; // it destroys a random joker at every Small and Big Blind
            }
            Yorick => f.xmult.push((x, thrown / 23.0)),
            Ramen => f.xmult.push((j.x_mult, -0.01 * thrown)),
            // Levels of the main hand.
            BurntJoker => f.levels += 0.7,
            SpaceJoker => f.levels += hands * 0.25 * 0.7,
            // Money.
            GoldenJoker => f.money += 4.0,
            Egg => f.money += 3.0,
            GiftCard => f.money += n_jokers + run.consumables.len() as f64,
            Cloud9 => f.money += of_rank(Rank::Nine),
            Rocket => f.money += j.counter.max(1) as f64,
            DelayedGratification => f.money += discards,
            Satellite => {
                f.money += HandType::ALL
                    .iter()
                    .filter(|&&h| run.hand_levels.get(h).level > 1)
                    .count() as f64
            }
            BusinessCard => f.money += scored * faces,
            ReservedParking => f.money += hands * 3.0 * faces * 0.5,
            FacelessJoker => f.money += 1.0,
            MailInRebate => f.money += 5.0 * thrown / 13.0,
            TradingCard => f.money += 3.0,
            GoldenTicket => f.money += 4.0 * scored * gold_cards / deck,
            RoughGem => f.money += scored * diamonds,
            Matador => f.money += 1.3,
            MidasMask => f.money += p("midas", MIDAS),
            // Cards made.
            Cartomancer => f.tarots += 1.0,
            Perkeo => f.tarots += 1.0,
            Hallucination => f.tarots += 0.3,
            EightBall => f.tarots += scored * of_rank(Rank::Eight) / deck / 4.0,
            Vagabond => f.tarots += 0.2,
            Superposition => {
                f.tarots += 0.5 * share(&[HandType::Straight, HandType::StraightFlush])
            }
            SixthSense => f.spectrals += 0.2,
            Seance => f.spectrals += 0.05,
            _ => {}
        }
    }
    // Cards: Blue Seals held at the end make a Planet for the hand last played; Gold Seals pay when
    // played; Gold cards pay when held at the end; Lucky cards sometimes pay; Purple Seals make a Tarot
    // when thrown.
    let mut blue = 0.0;
    let mut purple = 0.0;
    let mut gold_seal = 0.0;
    for &id in &run.playing_cards {
        match run.card(id).seal {
            Seal::Blue => blue += 1.0,
            Seal::Purple => purple += 1.0,
            Seal::Gold => gold_seal += 1.0,
            _ => {}
        }
    }
    f.levels += blue * held_at_end;
    f.money += 3.0 * gold_seal * scored / deck
        + 3.0 * gold_cards * held_at_end
        + 20.0 / 15.0 * lucky * scored / deck;
    f.tarots += purple * thrown / deck;
    // The family credits (league genes, lab #33): the scaling jokers' growth and the economy's money per round. The
    // growth is net, either sign: a melting joker's decay (Ice Cream, Popcorn, Gros Michel, Ramen) is scaled with it.
    let (scaling, econ) = (p("fam-scaling-x", 1.0), p("fam-econ-x", 1.0));
    if scaling != 1.0 {
        f.chips *= scaling;
        f.mult *= scaling;
        for x in f.xmult.iter_mut() {
            x.1 *= scaling;
        }
    }
    f.money = f.money * econ - rent;
    // "held-cards": with every consumable slot full, what the seals and jokers would make is lost (a Blue Seal's
    // Planet, a Purple Seal's Tarot, Cartomancer's...), so a full slot costs what it blocks.
    if crate::teacher::on("held-cards") && run.consumables.len() as i32 >= run.consumable_slots {
        f.levels -= blue * held_at_end;
        f.tarots = 0.0;
        f.spectrals = 0.0;
    }
    f
}

/// Log growth of a round's score over `rounds` rounds from the flows.
fn growth(f: &Flows, o: &Outlook, run: &Run, rounds: f64) -> f64 {
    if rounds <= 0.0 {
        return 0.0;
    }
    // A level's chips and mult, for the hands the run plays (each type by its share).
    let (mut level_chips, mut level_mult) = (0.0, 0.0);
    for h in HandType::ALL {
        let (_, _, lc, lm) = base_values(h);
        level_chips += o.shares[h as usize] * lc;
        level_mult += o.shares[h as usize] * lm;
    }
    let x_now: f64 = run
        .jokers
        .iter()
        .filter(|j| !j.debuffed && j.x_mult > 1.0)
        .map(|j| j.x_mult)
        .product::<f64>()
        .max(1.0);
    let chips = o.chips.max(1.0);
    let added_mult = (o.mult / x_now).max(1.0);
    let more_chips = (f.chips + f.levels * level_chips) * rounds;
    let more_mult = (f.mult + f.levels * level_mult) * rounds;
    let mut g = ((chips + more_chips).max(1.0) / chips).ln()
        + ((added_mult + more_mult).max(1.0) / added_mult).ln();
    for &(x, rate) in &f.xmult {
        let x = x.max(0.1);
        g += ((x + rate * rounds).max(0.1) / x).ln();
    }
    g + (f.deck - f.drain) * rounds
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// The chance of beating `target`, from sample log totals moved by `shift`.
fn chance(samples: &[f64], shift: f64, target: f64) -> f64 {
    if samples.is_empty() {
        return 0.5;
    }
    let t = target.max(1.0).ln();
    let (sharpness, edge) = (p("sharpness", SHARPNESS), p("planner-edge", PLANNER_EDGE));
    samples
        .iter()
        .map(|&s| sigmoid(sharpness * (s + shift + edge - t)))
        .sum::<f64>()
        / samples.len() as f64
}

/// The blinds ahead: (target chips, rounds from now, weight, this ante's boss).
fn blinds_ahead(run: &Run) -> Vec<(f64, f64, f64, bool)> {
    let scaling = scaling_for_stake(run.cfg.stake);
    let mut out = Vec::new();
    let mut n = 0.0;
    for slot in BlindSlot::ALL {
        if matches!(
            run.slots[slot.index()],
            SlotState::Defeated | SlotState::Skipped
        ) {
            continue;
        }
        let kind = match slot {
            BlindSlot::Small => BlindKind::Small,
            BlindSlot::Big => BlindKind::Big,
            BlindSlot::Boss => BlindKind::Boss(run.boss),
        };
        out.push((
            blind_target(run.ante, scaling, kind, 1.0),
            n,
            1.0,
            slot == BlindSlot::Boss,
        ));
        n += 1.0;
    }
    if run.ante < run.win_ante {
        for mult in [1.0, 1.5, 2.0] {
            out.push((base_amount(run.ante + 1, scaling) * mult, n, 0.7, false));
            n += 1.0;
        }
    }
    // "ahead=K" (E1, lab #27): the three blinds of each of the K antes after the next too, at their real targets, each
    // with the growth and shopping the value projects to that round, weighted 0.7 per ante further off. What it reads
    // is the stake's table of base scores by ante (Small 1, Big 1.5, a boss 2), the same in every run, as for the
    // next ante: never which boss a later ante holds, nor any later shop, pack or card (the user: "giving it any seed
    // info is a no").
    let ahead = p("ahead", 0.0).max(0.0) as i32;
    for d in 2..=ahead + 1 {
        let ante = run.ante + d;
        if ante > run.win_ante {
            break;
        }
        let w = 0.7f64.powi(d);
        for mult in [1.0, 1.5, 2.0] {
            out.push((base_amount(ante, scaling) * mult, n, w, false));
            n += 1.0;
        }
    }
    out
}

/// Shops still to come before the run's last blind (one after each blind but the winning boss).
pub(crate) fn shops_left(run: &Run) -> f64 {
    (rounds_left(run) - 1.0).max(0.0)
}

/// Rounds left in the run (to the winning boss).
fn rounds_left(run: &Run) -> f64 {
    let done = run.slots[..]
        .iter()
        .filter(|s| matches!(s, SlotState::Defeated | SlotState::Skipped))
        .count() as f64;
    ((run.win_ante - run.ante).max(0) as f64 * 3.0 + 3.0 - done).max(1.0)
}

/// Log scoring power a dollar buys now: less late (a shop adds less to a big score), more with vouchers
/// that make shops cheaper or wider.
pub fn buying_power(run: &Run) -> f64 {
    use crate::content::VoucherKind::*;
    let has = |v: crate::content::VoucherKind| run.vouchers[v.index()];
    let mut shops = 1.0;
    for (v, f) in [
        (ClearanceSale, 1.25),
        (Liquidation, 1.3),
        (Overstock, 1.0 + p("overstock", OVERSTOCK)),
        (OverstockPlus, 1.0 + 0.8 * p("overstock", OVERSTOCK)),
        (RerollSurplus, 1.05),
        (RerollGlut, 1.05),
        (Hone, 1.03),
        (GlowUp, 1.03),
        (CrystalBall, 1.03),
        (TarotMerchant, 1.02),
        (TarotTycoon, 1.02),
        (PlanetMerchant, 1.02),
        (PlanetTycoon, 1.02),
        (OmenGlobe, 1.02),
        (MagicTrick, 1.01),
        (Illusion, 1.02),
        (Telescope, 1.03),
    ] {
        if has(v) {
            shops *= f;
        }
    }
    // (Joker slots don't change it: a full row made all money worth a third less, so filling the last slot
    // looked like a loss and selling a joker like a gain. A joker's own power decides that.)
    p("buying-power", BUYING_POWER) * (1.0 - 0.08 * (run.ante.clamp(1, 8) - 1) as f64) * shops
}

/// Scoring power that `dollars` will buy (each further dollar buying less).
fn bought(run: &Run, dollars: f64) -> f64 {
    let scale = p("money-scale", MONEY_SCALE);
    buying_power(run) * scale * (1.0 + dollars.max(0.0) / scale).ln()
}

/// A held tag in dollars: what it will give (a free joker in the next shop, money after the boss...).
/// Tags that act at once (money, levels, packs, jokers) are never held, so they count where they land.
fn tag_dollars(t: crate::tags::TagKind) -> f64 {
    use crate::tags::TagKind::*;
    match t {
        Uncommon => 6.0,
        Rare => 9.0,
        Negative => 12.0,
        Foil => 5.0,
        Holographic => 7.0,
        Polychrome => 10.0,
        Investment => 25.0,
        Voucher => 10.0,
        Coupon => 12.0,
        D6 => 5.0,
        Juggle => 2.0,
        Double => 6.0,
        Boss => 2.0,
        _ => 3.0,
    }
}

/// A held consumable in dollars: what using it later is likely worth. Death and Cryptid always find a
/// strong card to copy, seals are among the strongest things a card can carry, and some cards have a use
/// the jokers pay for (Lovers' wilds with Ancient Joker, Devil's gold with Golden Ticket, Chariot's steel
/// with Steel Joker, Mime or Baron, Magician's lucky cards with Lucky Cat...). Which cards they change, and
/// whether a suit or a rank is worth building, is judged when they are used, by what the deck then deals.
pub fn consumable_dollars(run: &Run, c: &crate::create::Consumable) -> f64 {
    // "tarot-x", "planet-x" (league price genes, lab #33): a held Tarot's or Planet's worth, scaled.
    let x = match c.kind.set() {
        ConsumableSet::Tarot => p("tarot-x", 1.0),
        ConsumableSet::Planet => p("planet-x", 1.0),
        _ => 1.0,
    };
    x * consumable_dollars_unscaled(run, c)
}

fn consumable_dollars_unscaled(run: &Run, c: &crate::create::Consumable) -> f64 {
    // "held-cards": a card held through a round that never used it is worth nothing held (selling it is what it is
    // still good for: the user's "anything to be sold is sold at the next shop").
    if c.kind.set() != ConsumableSet::Planet
        && (crate::teacher::stale_card(c.sort_id) || crate::teacher::useless_card(run, c))
    {
        return 0.0;
    }
    // A card that pays money (Hermit, Temperance...): what the engine pays for it.
    if let Some(d) = money_card_dollars(run, c) {
        return d;
    }
    let flat = flat_dollars(run, c);
    if crate::teacher::on("deck-fix") && fixes_cards(c.kind) {
        return flat.max(fix_dollars(run, c.kind));
    }
    flat
}

/// A held consumable's flat worth in dollars (`consumable_dollars`, before "deck-fix").
fn flat_dollars(run: &Run, c: &crate::create::Consumable) -> f64 {
    use crate::content::ConsumableKind::*;
    let has = |k: JokerKind| run.count_jokers(k) > 0;
    match c.kind {
        Death => 6.0,
        Cryptid => 7.0,
        Lovers if has(JokerKind::AncientJoker) => 5.0,
        Devil if has(JokerKind::GoldenTicket) => 6.0,
        Chariot if has(JokerKind::SteelJoker) || has(JokerKind::Mime) || has(JokerKind::Baron) => {
            6.0
        }
        Magician if has(JokerKind::LuckyCat) => 5.0,
        Justice if has(JokerKind::GlassJoker) => 5.0,
        Tower if has(JokerKind::StoneJoker) => 5.0,
        HangedMan => 4.0,
        DejaVu | Talisman | Trance => 8.0,
        Medium => 6.0,
        _ => match c.kind.set() {
            ConsumableSet::Spectral => SPECTRAL,
            _ => TAROT,
        },
    }
}

/// "deck-fix": a held card-changing Tarot or Spectral priced by what it would do to the deck, used on the cards the
/// build wants, the whole deck's (a player waits for those cards to be in hand together): Death copies the deck's
/// most valuable card over its least valuable, Cryptid adds two copies of the most valuable, The Hanged Man takes
/// the two least valuable away while the deck is large, the enhancements and seals go on the cards they make worth
/// most (`card_worth`, the jokers' wishes included), the suit changes turn the least valuable off-suit cards to
/// the deck's main suit, and Strength lifts cards to its commonest rank. The price: dollars ("fix-dollars") per
/// point the deck's mean card worth gains, times 52. At the usual 0.6, Death copying an Ace over a Two is about the
/// flat $6 a held Death counts for without the option; copying a Lucky Red-sealed Jack with Photograph held, about
/// $40. Smooth where the value's sampled rounds are not: on a player's recorded shop, the sampled value of a deck
/// changed so swung by half a point from one set of deals to the next.
pub(crate) fn fix_dollars(run: &Run, kind: crate::content::ConsumableKind) -> f64 {
    let n = run.playing_cards.len();
    if n < 2 {
        return 0.0;
    }
    let mean = |r: &Run| {
        let m = r.playing_cards.len().max(1) as f64;
        r.playing_cards
            .iter()
            .map(|&id| card_value(r, id))
            .sum::<f64>()
            / m
    };
    let before = mean(run);
    let mut r = run.clone();
    imagine_use(&mut r, kind);
    (p("fix-dollars", FIX_DOLLARS) * 52.0 * (mean(&r) - before)).max(0.0)
}

/// Dollars per point of the deck's mean card worth (times 52) a held card-changing card adds ("deck-fix").
const FIX_DOLLARS: f64 = 0.6;

/// A held card priced by `fix_dollars`.
fn fixes_cards(kind: crate::content::ConsumableKind) -> bool {
    use crate::content::ConsumableKind::*;
    matches!(
        kind,
        Death
            | Cryptid
            | HangedMan
            | Magician
            | Empress
            | Hierophant
            | Lovers
            | Chariot
            | Justice
            | Devil
            | Star
            | Moon
            | Sun
            | World
            | Strength
            | Talisman
            | DejaVu
            | Trance
            | Medium
    )
}

/// The smallest deck The Hanged Man is imagined to clip (a player clips to about 40; the bot's own use stops
/// at 36).
const CLIP_TO: usize = 36;

/// One held card used in thought on the whole deck (see `fix_dollars`).
fn imagine_use(r: &mut Run, kind: crate::content::ConsumableKind) {
    use crate::content::ConsumableKind::*;
    use crate::state::CardId;
    let ids: Vec<CardId> = r.playing_cards.clone();
    if ids.len() < 2 {
        return;
    }
    let worth = |r: &Run, id: CardId| card_value(r, id);
    let by_worth = |r: &Run| {
        let mut v: Vec<(f64, CardId)> = r
            .playing_cards
            .iter()
            .map(|&id| (worth(r, id), id))
            .collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        v
    };
    // The cards a change adds to, the most valuable once changed first (an enhancement or a seal goes on the
    // cards the build plays most: high ranks, the jokers' ranks and suits).
    let gains = |r: &Run, change: &dyn Fn(&mut crate::card::Card) -> bool| {
        let mut v: Vec<(f64, CardId)> = r
            .playing_cards
            .iter()
            .filter_map(|&id| {
                let mut c = r.card(id).clone();
                if !change(&mut c) {
                    return None;
                }
                let after = card_worth(r, &c);
                (after > worth(r, id)).then_some((after, id))
            })
            .collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        v
    };
    let limit = kind.selection_limits().map_or(1, |(_, hi)| hi);
    match kind {
        Death => {
            let v = by_worth(r);
            let (lo, hi) = (v[0], v[v.len() - 1]);
            if hi.0 > lo.0 {
                let keep = r.card(lo.1).clone();
                let mut copy = r.card(hi.1).clone();
                copy.sort_id = keep.sort_id;
                copy.original_suit = keep.original_suit;
                copy.face_down = keep.face_down;
                *r.card_mut(lo.1) = copy;
            }
        }
        Cryptid => {
            let best = by_worth(r)[ids.len() - 1].1;
            let mut made = Vec::new();
            for _ in 0..2 {
                let id = r.copy_playing_card(best);
                r.playing_cards.push(id);
                r.deck.push(id);
                made.push(id);
            }
            r.playing_card_added(&made);
        }
        HangedMan => {
            let n = ids.len().saturating_sub(CLIP_TO).min(limit);
            let gone: Vec<CardId> = by_worth(r).iter().take(n).map(|x| x.1).collect();
            r.destroy_cards(&gone);
        }
        Talisman | DejaVu | Trance | Medium => {
            let Some(seal) = kind.spectral_seal() else {
                return;
            };
            let v = gains(r, &|c| {
                let fresh = c.seal == Seal::None;
                c.seal = seal;
                fresh
            });
            if let Some(&(_, id)) = v.first() {
                r.card_mut(id).seal = seal;
            }
        }
        Star | Moon | Sun | World => {
            let Some(to) = kind.tarot_suit() else {
                return;
            };
            // Towards a suit the jokers pay for (Blackboard's Spades and Clubs, a suit joker's): the cards the change
            // adds most to. A player's view: Blackboard is strong once suit Tarots have fixed the deck.
            let v = gains(r, &|c| {
                let off = c.suit != to && c.enhancement != Enhancement::Wild;
                c.suit = to;
                off
            });
            if !v.is_empty() {
                for &(_, id) in v.iter().take(limit) {
                    r.card_mut(id).suit = to;
                }
                return;
            }
            // Else towards the deck's main suit (a Flush build): its least valuable off-suit cards.
            let mut n = [0usize; 4];
            for &id in &ids {
                n[r.card(id).suit as usize] += 1;
            }
            let main = Suit::ALL
                .iter()
                .copied()
                .max_by_key(|&s| (n[s as usize], s as usize))
                .unwrap_or(to);
            if to != main {
                return;
            }
            let off: Vec<CardId> = by_worth(r)
                .iter()
                .map(|x| x.1)
                .filter(|&id| r.card(id).suit != to && r.card(id).enhancement != Enhancement::Wild)
                .take(limit)
                .collect();
            for id in off {
                r.card_mut(id).suit = to;
            }
        }
        Strength => {
            let mut n = [0usize; 15];
            for &id in &ids {
                n[r.card(id).rank.id() as usize] += 1;
            }
            let main = (2..15).max_by_key(|&k| (n[k], k)).unwrap_or(14);
            let up: Vec<CardId> = by_worth(r)
                .iter()
                .map(|x| x.1)
                .filter(|&id| r.card(id).rank.id() as usize + 1 == main)
                .take(limit)
                .collect();
            for id in up {
                if let Some(rank) = Rank::from_id(main as u8) {
                    r.card_mut(id).rank = rank;
                }
            }
        }
        k => {
            let Some(e) = k.tarot_enhancement() else {
                return;
            };
            let v = gains(r, &|c| {
                let plain = c.enhancement == Enhancement::None;
                c.enhancement = e;
                plain
            });
            for &(_, id) in v.iter().take(limit) {
                r.set_enhancement(id, e);
            }
        }
    }
}

/// Dollars a round adds before the next shop, roughly (a blind's reward and a hand or two left).
const NEXT_ROUND_DOLLARS: i64 = 5;

/// A held card that needs no targets and pays money (Hermit, Temperance...), in dollars: what the engine
/// pays for it used now, or after the next round (when Hermit has more money to double), whichever pays
/// more, a little less for the wait. None for a card that pays nothing (or can't be used now).
fn money_card_dollars(run: &Run, c: &crate::create::Consumable) -> Option<f64> {
    if c.kind.selection_limits().is_some() {
        return None;
    }
    // What a card pays depends on the money and the jokers' sell values (and on little else): remember it.
    let key = {
        let mut h = DefaultHasher::new();
        (
            c.kind as u16,
            c.sort_id,
            run.money,
            run.phase as u8,
            run.interest_cap,
        )
            .hash(&mut h);
        for j in &run.jokers {
            (j.sort_id, j.sell_cost, j.extra_value, j.edition as u8).hash(&mut h);
        }
        run.consumables.len().hash(&mut h);
        h.finish()
    };
    if let Some(v) = MONEY_CARDS.with(|m| m.borrow().get(&key).copied()) {
        return v;
    }
    let v = measure_money_card(run, c);
    MONEY_CARDS.with(|m| {
        let mut m = m.borrow_mut();
        if m.len() > 1024 {
            m.clear();
        }
        m.insert(key, v);
    });
    v
}

fn measure_money_card(run: &Run, c: &crate::create::Consumable) -> Option<f64> {
    use crate::consumables::UseFrom;
    let i = run
        .consumables
        .iter()
        .position(|x| x.sort_id == c.sort_id)?;
    let pays = |money: i64| -> Option<f64> {
        let mut t = run.clone();
        // Fresh streams: the run's own are never looked at.
        t.rng = bm_rng::Streams::new("MONEYCARD");
        t.money = money;
        if !t.can_use_consumable(&t.consumables[i].clone(), &[], UseFrom::Slots) {
            return None;
        }
        apply(&mut t, MoveKind::UseConsumable, i as u64).ok()?;
        Some((t.money - money) as f64)
    };
    let now = pays(run.money)?;
    if now <= 0.0 {
        return None;
    }
    let interest = if run.interest_amount > 0 {
        run.interest_amount * (run.money.max(0) / 5).min(run.interest_cap / 5)
    } else {
        0
    };
    let later = pays(run.money.max(0) + NEXT_ROUND_DOLLARS + interest).unwrap_or(now);
    // Held, the money can't be spent or earn interest yet, and the card takes a slot.
    Some((0.8 * now).max(0.75 * later))
}

/// Money now, with held Tarots, Spectrals and tags counted as dollars.
fn money_now(run: &Run) -> f64 {
    let held: f64 = run
        .consumables
        .iter()
        .map(|c| consumable_dollars(run, c))
        .sum();
    let tags: f64 = run.tags.iter().map(|t| tag_dollars(t.kind)).sum();
    held + tags + cash(run)
}

/// What money held beyond the interest cap counts for, per dollar: it earns nothing while held, so it is
/// worth less kept than spent on what may change the run (a pack, a reroll, a joker).
const ABOVE_CAP: f64 = 0.5;

/// Cash as the value counts it: in full up to the interest cap, each dollar beyond it at `ABOVE_CAP`.
fn cash(run: &Run) -> f64 {
    let m = run.money.max(0) as f64;
    if run.interest_amount <= 0 {
        return m;
    }
    let cap = run.interest_cap.max(0) as f64;
    m.min(cap) + p("above-cap", ABOVE_CAP) * (m - cap).max(0.0)
}

/// Dollars coming in per round beyond what every round pays (blind rewards are the same whatever is
/// decided, so they are left out): interest on what is held, the run's income, cards it makes.
fn income(run: &Run, f: &Flows) -> f64 {
    let interest = if run.interest_amount > 0 {
        (run.interest_amount * (run.money.max(0) / 5).min(run.interest_cap / 5)) as f64
    } else {
        0.0
    };
    interest + f.money + f.tarots * TAROT + f.spectrals * SPECTRAL
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

/// The value of a position between rounds (shop, pack, blind choice, cash-out). Higher is better.
pub fn value(run: &Run, salt: u64) -> f64 {
    value_with(run, salt, samples())
}

/// The value of a position reached after a blind was skipped (teacher.rs `value_blind_move`): the formula on
/// the position as it is (a skipped blind counts as passed, held tags as dollars), and the learned term on a
/// proxy screen with the skipped blinds shown as beaten, the skips uncounted and the held tags gone, since no
/// recording holds a skipped blind or a held tag and the networks would misjudge them. What the run holds, the
/// stage it is at and the money it has are what the networks then judge, which is what the skip changed.
pub fn value_settled(run: &Run, salt: u64) -> f64 {
    if run.won {
        return 1e6;
    }
    let v = formula(run, salt, samples());
    if v <= -1e5 {
        return v;
    }
    let skipped = run.slots.contains(&SlotState::Skipped);
    if !skipped && run.tags.is_empty() && run.skips == 0 {
        return v + crate::learned::term(run).unwrap_or(0.0);
    }
    let mut proxy = run.clone();
    for s in proxy.slots.iter_mut() {
        if *s == SlotState::Skipped {
            *s = SlotState::Defeated;
        }
    }
    proxy.skips = 0;
    proxy.tags.clear();
    v + crate::learned::term(&proxy).unwrap_or(0.0)
}

/// A quicker, rougher value (fewer deals; the same first deals as `value`), for screening options.
pub fn quick(run: &Run, salt: u64) -> f64 {
    value_with(run, salt, quick_samples())
}

/// The value of a position in a round, judged as if the round began again with the same deck, jokers and
/// blind: for decisions whose effect outlasts the round (changing or adding cards, using held cards).
pub fn value_in_round(run: &Run, salt: u64, samples: usize) -> f64 {
    if run.phase != Phase::Round {
        return value_with(run, salt, samples);
    }
    let mut c = run.clone();
    let back: Vec<_> = c
        .hand
        .drain(..)
        .chain(c.play.drain(..))
        .chain(c.discard.drain(..))
        .collect();
    c.deck.extend(back);
    c.round_chips = 0.0;
    for slot in BlindSlot::ALL {
        if c.slots[slot.index()] == SlotState::Current {
            c.slots[slot.index()] = SlotState::Select;
        }
    }
    c.blind = None;
    c.phase = Phase::BlindSelect;
    value_with(&c, salt, samples)
}

pub fn value_with(run: &Run, salt: u64, samples: usize) -> f64 {
    if run.won {
        return 1e6;
    }
    let v = formula(run, salt, samples);
    // The learned value, when a network is loaded: the log of its chance of winning from here, which sees
    // what the formula can't (what wins at ante 8, learned from how runs ended). Outside the formula's
    // cache: the network also reads the shop's and packs' cards, which the formula's key leaves out.
    if v > -1e5 {
        v + crate::learned::term(run).unwrap_or(0.0)
    } else {
        v
    }
}

/// The hand-made part of the quick value alone, without the learned term (the shop audit's split of a cost).
pub(crate) fn quick_formula(run: &Run, salt: u64) -> f64 {
    formula(run, salt, quick_samples())
}

/// The hand-made part of the value (cached).
fn formula(run: &Run, salt: u64, samples: usize) -> f64 {
    let key = (state_key(run) ^ samples as u64, salt);
    if let Some(v) = CACHE.with(|c| c.borrow().get(&key).copied()) {
        return v;
    }
    let v = breakdown_with(run, salt, samples).map_or(-1e6, |b| b.total);
    CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() > 4096 {
            c.clear();
        }
        c.insert(key, v);
    });
    v
}

/// How a position's value is made up (for checking the model and for showing a decision's reasons).
#[derive(Clone, Debug)]
pub struct Breakdown {
    /// Each blind ahead: (target, chance of beating it, weight).
    pub blinds: Vec<(f64, f64, f64)>,
    /// Median sample total for the next blind.
    pub next_total: f64,
    pub main: HandType,
    pub long_run: f64,
    pub money: f64,
    pub assets: f64,
    pub flows: Flows,
    pub total: f64,
}

pub fn breakdown(run: &Run, salt: u64) -> Option<Breakdown> {
    breakdown_with(run, salt, SAMPLES)
}

fn breakdown_with(run: &Run, salt: u64, samples: usize) -> Option<Breakdown> {
    let o = outlook(run, salt, samples)?;
    let deals = DECK_DEALS_PER_SAMPLE * samples as u64;
    let mut f = flows_for(run, &o.shares);
    f.deck = deck_growth(run, salt, deals);
    let money = money_now(run);
    let per_round = income(run, &f);
    let mut blinds = Vec::new();
    let mut v = 0.0;
    // "joker-fixes": jokers whose worth is that a blind's score matters less, which the sample rounds can't see.
    // Mr. Bones survives a blind scored to a quarter of its target, once: the blind where that gains most counts its
    // chance at a quarter of the target. Luchador sold disables a boss: this ante's boss is judged without its effect
    // (on the sample rounds of an ordinary blind), at its own target.
    let fixes = crate::teacher::on("joker-fixes");
    let bones = fixes && run.count_jokers(JokerKind::MrBones) > 0;
    let luchador = fixes && run.count_jokers(JokerKind::Luchador) > 0;
    let mut bones_gain = 0.0f64;
    for (target, n, w, boss) in blinds_ahead(run) {
        let samples = if boss && !o.boss.is_empty() && !luchador {
            &o.boss
        } else {
            &o.next
        };
        // Money helps only once a shop has been passed: every blind after the next.
        let shopping = if n >= 1.0 {
            bought(run, money + per_round * n)
        } else {
            0.0
        };
        // Luchador sold disables the boss, which also halves The Wall's target and divides Violet Vessel's by 3
        // (rules/blinds.md section 11.4; B, #27).
        let target = if luchador && boss {
            match run.boss {
                crate::blinds::Boss::Wall => target / 2.0,
                crate::blinds::Boss::VioletVessel => target / 3.0,
                _ => target,
            }
        } else {
            target
        };
        // "forecast" (S, lab #30): every blind after the next round by the forecast's centre and spread, in place of
        // today's power plus the projection.
        let forecast = (n >= 1.0 && crate::teacher::on("forecast")).then(|| {
            FORECAST
                .get()
                .expect("teacher option \"forecast\" needs baseline --forecast FILE")
        });
        let p_of = |t: f64| {
            forecast
                .and_then(|fc| fc.chance(mean(&o.next), blind_now(run), n as usize, run.ante, t))
                .unwrap_or_else(|| chance(samples, growth(&f, &o, run, n) + shopping, t))
        };
        let p = p_of(target);
        v += w * p.max(1e-6).ln();
        if bones {
            let saved = p_of(0.25 * target);
            bones_gain = bones_gain.max(w * (saved.max(1e-6).ln() - p.max(1e-6).ln()));
        }
        blinds.push((target, p, w));
    }
    let long = p("long-rounds", LONG_ROUNDS).min(rounds_left(run));
    // Money in the long run buys power only in the shops still to come: none once the winning boss is
    // all that's left, so the last shop spends rather than dies rich.
    let spend = (shops_left(run) / long).min(1.0);
    let shopping = spend * bought(run, money + per_round * long);
    let deck_share = p("deck-share", DECK_SHARE);
    let power = (1.0 - deck_share) * mean(&o.next) + deck_share * deck_power(run, salt, deals);
    let long_weight = p("long-run", LONG_RUN);
    let shopping = p("long-money-x", LONG_MONEY_X) * shopping;
    let mut long_run = long_weight
        * (p("long-power-x", LONG_POWER_X) * (power + growth(&f, &o, run, long)) + shopping);
    // "danger-x" (S, lab #33): the long run and its money count only as far as the run is likely to live through this
    // ante's blinds left: a build about to die is paid for what keeps it alive now.
    if crate::teacher::on("danger-x") {
        long_run *= survival_of(run, &blinds);
    }
    let mut sorted = o.next.clone();
    sorted.sort_by(f64::total_cmp);
    Some(Breakdown {
        blinds,
        next_total: sorted[sorted.len() / 2].exp(),
        main: o.main,
        long_run,
        money: long_weight * shopping,
        assets: 0.0,
        total: v
            + bones_gain
            + long_run
            + xmult_bonus(run)
            + xmult_fit_bonus(run, &o.shares)
            + thin_bonus(run),
        flows: f,
    })
}

/// Forecast v0 (S, lab #30): ln power at a later blind = mean[that blind] + rho[rounds on][ante now] * (ln power now -
/// mean[blind now]), spread sigma[rounds on][ante now]. Fitted from the calibration recordings (`--calibrate`), read
/// from S's file (`baseline --forecast FILE`); teacher option "forecast" puts it in place of today's power plus the
/// projection for every blind after the next round.
#[derive(Clone, Debug)]
pub struct Forecast {
    /// By blind, 0 = ante 1's Small ... 23 = ante 8's boss.
    pub mean: Vec<f64>,
    /// [rounds on - 1][ante now - 1], rounds on 1..=9, antes 1..=7.
    pub rho: Vec<Vec<f64>>,
    pub sigma: Vec<Vec<f64>>,
    /// The link from the forecast to a chance (S, lab #30; B checked it): chance = Phi((centre + offset + boss_shift x
    /// [a boss] - ln target) / sqrt(sigma^2 + round_spread^2)). Without a `link` in the file: the raw tail (0, 0, 0).
    pub offset: f64,
    pub round_spread: f64,
    pub boss_shift: f64,
}

static FORECAST: std::sync::OnceLock<Forecast> = std::sync::OnceLock::new();

/// Load the forecast's tables (once, for the whole process).
pub fn load_forecast(text: &str) -> Result<(), String> {
    let f = Forecast::parse(text)?;
    FORECAST
        .set(f)
        .map_err(|_| "the forecast is already loaded".to_string())
}

impl Forecast {
    /// The tables from S's JSON (`mean_power_by_blind`, `rho` and `sigma` by rounds on "1" ... "9"), read without a
    /// JSON library: numbers in brackets after each key.
    pub fn parse(text: &str) -> Result<Forecast, String> {
        fn floats(s: &str) -> Result<Vec<f64>, String> {
            let open = s.find('[').ok_or("no list")?;
            let close = open + s[open..].find(']').ok_or("an open list")?;
            s[open + 1..close]
                .split(',')
                // null where no run reached that far (ante 7 and nine rounds on): no number there.
                .map(|x| match x.trim() {
                    "null" => Ok(f64::NAN),
                    t => t.parse::<f64>().map_err(|e| format!("{t:?}: {e}")),
                })
                .collect()
        }
        fn after<'a>(s: &'a str, key: &str) -> Result<&'a str, String> {
            let k = format!("\"{key}\"");
            s.find(&k)
                .map(|i| &s[i + k.len()..])
                .ok_or(format!("no {key}"))
        }
        fn table(s: &str, key: &str) -> Result<Vec<Vec<f64>>, String> {
            let body = after(s, key)?;
            let end = body.find('}').ok_or(format!("{key}: an open table"))?;
            let body = &body[..end];
            (1..=9)
                .map(|h| floats(after(body, &h.to_string())?))
                .collect()
        }
        fn number(s: &str, key: &str) -> Option<f64> {
            let rest = after(s, key)
                .ok()?
                .trim_start()
                .strip_prefix(':')?
                .trim_start();
            let end = rest
                .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
                .unwrap_or(rest.len());
            rest[..end].parse().ok()
        }
        let link = after(text, "link")
            .ok()
            .map(|l| &l[..l.find('}').unwrap_or(l.len())]);
        let get = |k: &str| link.and_then(|l| number(l, k)).unwrap_or(0.0);
        let f = Forecast {
            mean: floats(after(text, "mean_power_by_blind")?)?,
            rho: table(text, "rho")?,
            sigma: table(text, "sigma")?,
            offset: get("offset"),
            round_spread: get("round_spread"),
            boss_shift: get("boss_shift"),
        };
        if f.mean.len() != 24 || f.rho.iter().chain(&f.sigma).any(|r| r.len() < 7) {
            return Err("the forecast's tables have the wrong shape (24 blinds; 9 x 7)".into());
        }
        Ok(f)
    }

    /// The chance of beating `target` `h` rounds on, from `power` now at blind `now` (0-23) in ante `ante`, through the
    /// link; None past the tables.
    pub fn chance(&self, power: f64, now: usize, h: usize, ante: i32, target: f64) -> Option<f64> {
        let (centre, sigma) = self.at(power, now, h, ante)?;
        let boss = if (now + h) % 3 == 2 {
            self.boss_shift
        } else {
            0.0
        };
        let spread = (sigma * sigma + self.round_spread * self.round_spread).sqrt();
        Some(upper_tail(
            (target.max(1.0).ln() - centre - self.offset - boss) / spread,
        ))
    }

    /// (centre, spread) of ln power `h` rounds on, from `power` now at blind `now` (0-23) in ante `ante`.
    pub fn at(&self, power: f64, now: usize, h: usize, ante: i32) -> Option<(f64, f64)> {
        let later = now + h;
        if h == 0 || later >= self.mean.len() {
            return None;
        }
        let (hi, ai) = (h.min(9) - 1, (ante.clamp(1, 7) - 1) as usize);
        let (rho, sigma) = (self.rho[hi][ai], self.sigma[hi][ai]);
        if !(rho.is_finite() && sigma.is_finite() && self.mean[later].is_finite()) {
            return None;
        }
        Some((
            self.mean[later] + rho * (power - self.mean[now.min(23)]),
            sigma.max(0.05),
        ))
    }
}

/// The normal distribution's upper tail: the chance a draw from N(0, 1) is above `z` (Abramowitz and Stegun 7.1.26).
fn upper_tail(z: f64) -> f64 {
    let x = z.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let erf = 1.0
        - t * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))))
            * (-x * x).exp();
    let below = 0.5 * (1.0 + erf.copysign(z));
    1.0 - below
}

/// The blinds this ante has left (the one being played counts): 3 less those beaten or skipped.
pub fn blinds_left_this_ante(run: &Run) -> usize {
    3 - run.slots[..]
        .iter()
        .filter(|s| matches!(s, SlotState::Defeated | SlotState::Skipped))
        .count()
        .min(3)
}

/// The chance of living through this ante's blinds left, from a breakdown's blinds (this ante's come first).
fn survival_of(run: &Run, blinds: &[(f64, f64, f64)]) -> f64 {
    blinds
        .iter()
        .take(blinds_left_this_ante(run))
        .map(|b| b.1)
        .product()
}

/// The value's own chances for each blind left in this ante, and their product (S, lab #33: did the bot see the danger?).
/// On fair copies, `samples` sample rounds; None when the run is over.
pub fn ante_chances(run: &Run, salt: u64, samples: usize) -> Option<(Vec<f64>, f64)> {
    let b = breakdown_with(run, salt, samples)?;
    let ps: Vec<f64> = b
        .blinds
        .iter()
        .take(blinds_left_this_ante(run))
        .map(|x| x.1)
        .collect();
    let prod = ps.iter().product();
    Some((ps, prod))
}

/// The blind the run plays next, 0 = ante 1's Small ... 23 = ante 8's boss.
fn blind_now(run: &Run) -> usize {
    let done = run.slots[..]
        .iter()
        .filter(|s| matches!(s, SlotState::Defeated | SlotState::Skipped))
        .count();
    ((run.ante.clamp(1, 8) - 1) as usize * 3 + done.min(2)).min(23)
}

/// The calibration record (E1 step 1, S, lab #27 and #30; `baseline --calibrate`): at a round's start, the power the
/// value measures now and the power it projects `rounds` rounds on, split by where the growth is supposed to come
/// from, as one JSON object. A diagnosis and the forecast's dataset, never play: it reads the value's own pieces as
/// `breakdown_with` combines them (`growth`, then `bought` for the money), on fair copies, and changes nothing.
///
/// - `power`: the mean log total of the next round played out with no target (`outlook`'s samples), the measure the
///   later rounds' records repeat when the run gets there; `deck`: `deck_power`, the long run's other half.
/// - `proj[n]` for n = 3, 6, 9: `jokers_chips`, `jokers_mult` (flat chips and mult the jokers add a round),
///   `levels` (hand levels a round, on top of those), `xmult` (each growing x mult joker), `deck` (`deck_growth`),
///   `drain` (negative), `money` (what the money held plus the income to then buys, `bought`), and `total`, their
///   sum: the shift the value adds to `power` for a blind n rounds on.
pub fn calibration(run: &Run, salt: u64, samples: usize) -> Option<String> {
    let o = outlook(run, salt, samples)?;
    let deals = DECK_DEALS_PER_SAMPLE * samples as u64;
    let mut f = flows_for(run, &o.shares);
    f.deck = deck_growth(run, salt, deals);
    let money = money_now(run);
    let per_round = income(run, &f);
    let (mut level_chips, mut level_mult) = (0.0, 0.0);
    for h in HandType::ALL {
        let (_, _, lc, lm) = base_values(h);
        level_chips += o.shares[h as usize] * lc;
        level_mult += o.shares[h as usize] * lm;
    }
    let x_now: f64 = run
        .jokers
        .iter()
        .filter(|j| !j.debuffed && j.x_mult > 1.0)
        .map(|j| j.x_mult)
        .product::<f64>()
        .max(1.0);
    let chips = o.chips.max(1.0);
    let added_mult = (o.mult / x_now).max(1.0);
    let mut proj = Vec::new();
    for n in [3.0f64, 6.0, 9.0] {
        let jc = ((chips + f.chips * n).max(1.0) / chips).ln();
        let lc = ((chips + (f.chips + f.levels * level_chips) * n).max(1.0)
            / (chips + f.chips * n).max(1.0))
        .ln();
        let jm = ((added_mult + f.mult * n).max(1.0) / added_mult).ln();
        let lm = ((added_mult + (f.mult + f.levels * level_mult) * n).max(1.0)
            / (added_mult + f.mult * n).max(1.0))
        .ln();
        let xm: f64 = f
            .xmult
            .iter()
            .map(|&(x, rate)| {
                let x = x.max(0.1);
                ((x + rate * n).max(0.1) / x).ln()
            })
            .sum();
        let deck = f.deck * n;
        let drain = -f.drain * n;
        let shopping = bought(run, money + per_round * n);
        let total = jc + lc + jm + lm + xm + deck + drain + shopping;
        debug_assert!(
            (jc + lc + jm + lm + xm + deck + drain - growth(&f, &o, run, n)).abs() < 1e-6
        );
        proj.push(format!(
            "\"{n}\":{{\"jokers_chips\":{jc:.4},\"jokers_mult\":{jm:.4},\"levels\":{:.4},\"xmult\":{xm:.4},\
             \"deck\":{deck:.4},\"drain\":{drain:.4},\"money\":{shopping:.4},\"total\":{total:.4}}}",
            lc + lm
        ));
    }
    let jokers: Vec<String> = run
        .jokers
        .iter()
        .map(|j| format!("\"{}\"", j.kind.name()))
        .collect();
    let xmult: Vec<String> = f
        .xmult
        .iter()
        .map(|(x, r)| format!("[{x:.3},{r:.4}]"))
        .collect();
    // The deck as counts (B, lab #20: Plan v0's "on target" inputs are derived from these exactly): cards by rank
    // (2 ... Ace) and suit (Spades, Hearts, Clubs, Diamonds), as 52 cells, rank-major; Stone cards, which have
    // neither, apart. With the hand size and the round's hands and discards.
    let mut cells = [0u32; 52];
    let mut stone = 0u32;
    for &id in &run.playing_cards {
        let c = run.card(id);
        if c.enhancement == Enhancement::Stone {
            stone += 1;
        } else {
            let r = (c.rank.id().clamp(2, 14) - 2) as usize;
            cells[r * 4 + c.suit as usize] += 1;
        }
    }
    let cells: Vec<String> = cells.iter().map(u32::to_string).collect();
    let counts = format!(
        "{{\"cells\":[{}],\"stone\":{stone},\"hand_size\":{},\"hands\":{},\"discards\":{}}}",
        cells.join(","),
        run.hand_size(),
        run.hands_per_round,
        run.discards_per_round
    );
    Some(format!(
        "{{\"power\":{:.4},\"deck\":{:.4},\"main\":\"{}\",\"money\":{},\"money_counted\":{money:.2},\
         \"income\":{per_round:.2},\"flows\":{{\"chips\":{:.3},\"mult\":{:.3},\"levels\":{:.4},\"xmult\":[{}],\
         \"money\":{:.3},\"deck\":{:.4},\"drain\":{:.4}}},\"jokers\":[{}],\"cards\":{},\"counts\":{counts},\"proj\":{{{}}}}}",
        mean(&o.next),
        deck_power(run, salt, deals),
        o.main.name(),
        run.money,
        f.chips,
        f.mult,
        f.levels,
        xmult.join(","),
        f.money,
        f.deck,
        f.drain,
        jokers.join(","),
        run.playing_cards.len(),
        proj.join(",")
    ))
}

/// A joker that multiplies the score (x mult), or a Polychrome one (x1.5).
fn gives_xmult(j: &crate::jokers::Joker) -> bool {
    use JokerKind::*;
    !j.debuffed
        && (crate::teacher::multiplies(j.kind)
            || j.edition == crate::card::Edition::Polychrome
            || matches!(
                j.kind,
                Photograph | Baron | AncientJoker | TheIdol | Bloodstone | Triboulet
            ))
}

/// "xmult-bonus": held x mult, counted more as the run goes on (none at ante 1, all of it from ante 6).
fn xmult_bonus(run: &Run) -> f64 {
    let b = p("xmult-bonus", 0.0);
    if b == 0.0 || !run.jokers.iter().any(gives_xmult) {
        return 0.0;
    }
    b * ((run.ante as f64 - 1.0) / 5.0).clamp(0.0, 1.0)
}

/// "xmult-fit": held x mult that fires with the hands the run plays, counted more as the run goes on (none at ante 1,
/// all of it from ante 6): the best held joker's `xmult_fit`, times the number. A player's rule: the x mult has to
/// work with the hand the run is built on (The Duo with Pairs). The plain "xmult-bonus" paid for any x mult, The
/// Order with a run of Pairs included, and lost (57.35% against 59.85% at 1).
fn xmult_fit_bonus(run: &Run, shares: &[f64; 12]) -> f64 {
    let b = p("xmult-fit", 0.0);
    if b == 0.0 {
        return 0.0;
    }
    let fit = run
        .jokers
        .iter()
        .map(|j| xmult_fit(run, j, shares))
        .fold(0.0, f64::max);
    b * fit * ((run.ante as f64 - 1.0) / 5.0).clamp(0.0, 1.0)
}

/// How often a joker's x mult fires with the hands the run plays, roughly, from 0 to 1: a hand-type joker by the
/// share of hands holding its shape (`shares`, from the value's sample rounds), Card Sharp by how much the run
/// keeps to one hand type, the jokers that want certain cards by the deck's share of them, the rest (Cavendish,
/// Hologram, Constellation, Ramen, a Polychrome edition...) always. 0 for a joker without x mult.
pub(crate) fn xmult_fit(run: &Run, j: &crate::jokers::Joker, shares: &[f64; 12]) -> f64 {
    use HandType::*;
    use JokerKind::*;
    if j.debuffed {
        return 0.0;
    }
    if j.edition == crate::card::Edition::Polychrome {
        return 1.0;
    }
    let of = |types: &[HandType]| {
        types
            .iter()
            .map(|&h| shares[h as usize])
            .sum::<f64>()
            .min(1.0)
    };
    let n = run.playing_cards.len().max(1) as f64;
    let frac = |f: &dyn Fn(&crate::card::Card) -> bool| {
        run.playing_cards
            .iter()
            .filter(|&&id| f(run.card(id)))
            .count() as f64
            / n
    };
    let held = (run.hand_size().max(1) as f64).min(8.0);
    match j.kind {
        TheDuo => of(&[
            Pair,
            TwoPair,
            ThreeOfAKind,
            FullHouse,
            FourOfAKind,
            FiveOfAKind,
            FlushHouse,
            FlushFive,
        ]),
        TheTrio => of(&[
            ThreeOfAKind,
            FullHouse,
            FourOfAKind,
            FiveOfAKind,
            FlushHouse,
            FlushFive,
        ]),
        TheFamily => of(&[FourOfAKind, FiveOfAKind, FlushFive]),
        TheOrder => of(&[Straight, StraightFlush]),
        TheTribe => of(&[Flush, StraightFlush, FlushHouse, FlushFive]),
        CardSharp => shares.iter().copied().fold(0.0, f64::max),
        Photograph | Triboulet => (2.0 * frac(&|c| c.rank.is_face())).min(1.0),
        Baron => (held * frac(&|c| c.rank == Rank::King)).min(1.0),
        Blackboard => frac(&|c| matches!(c.suit, Suit::Spades | Suit::Clubs)).powi(4),
        Bloodstone => (2.0 * frac(&|c| c.suit == Suit::Hearts)).min(1.0),
        SeeingDouble | AncientJoker | HitTheRoad => 0.5,
        Acrobat => 0.7,
        TheIdol | FlowerPot => 0.2,
        JokerStencil => {
            if run.jokers.len() < run.joker_slots as usize {
                1.0
            } else {
                0.2
            }
        }
        k if crate::teacher::multiplies(k) => 1.0,
        _ => 0.0,
    }
}

/// "thin": each playing card fewer than the 52 a deck starts with (more: less).
fn thin_bonus(run: &Run) -> f64 {
    let b = p("thin", 0.0);
    if b == 0.0 {
        return 0.0;
    }
    b * (52.0 - run.playing_cards.len() as f64)
}

/// What the held jokers pay for in a playing card (its rank, suit, enhancement), beyond the card's own
/// worth: the build the jokers want. Kings with Baron, Queens with Shoot the Moon, face cards with Smiley
/// Face or Photograph, a suit with its suit joker, Steel cards with Steel Joker or Mime, the Idol's card...
pub fn joker_bonus(run: &Run, c: &crate::card::Card) -> f64 {
    run.jokers
        .iter()
        .filter(|j| !j.debuffed)
        .map(|j| one_joker_bonus(run, j.kind, c))
        .sum()
}

/// What one joker pays for in a playing card (see `joker_bonus`).
pub fn one_joker_bonus(run: &Run, kind: JokerKind, c: &crate::card::Card) -> f64 {
    use JokerKind::*;
    let r = c.rank.id();
    let stone = c.enhancement == Enhancement::Stone;
    let face = !stone && (c.rank.is_face() || run.count_jokers(Pareidolia) > 0);
    let wild = c.enhancement == Enhancement::Wild;
    let sm = run.smeared();
    let suit = |s: Suit| !stone && (c.counts_for_flush(s, sm) || wild);
    let ranked = |want: bool| !stone && want;
    {
        match kind {
            Baron if ranked(r == 13) => 25.0,
            ShootTheMoon if ranked(r == 12) => 15.0,
            Triboulet if ranked(r == 12 || r == 13) => 20.0,
            Scholar if ranked(r == 14) => 15.0,
            WalkieTalkie if ranked(r == 10 || r == 4) => 10.0,
            Fibonacci if ranked(matches!(r, 14 | 2 | 3 | 5 | 8)) => 8.0,
            EvenSteven if ranked(r <= 10 && r.is_multiple_of(2)) => 6.0,
            OddTodd if ranked(r == 14 || (r <= 9 && r % 2 == 1)) => 6.0,
            Hack if ranked((2..=5).contains(&r)) => 10.0,
            WeeJoker if ranked(r == 2) => 10.0,
            EightBall if ranked(r == 8) => 4.0,
            SixthSense if ranked(r == 6) => 4.0,
            Cloud9 if ranked(r == 9) => 4.0,
            Superposition if ranked(r == 14) => 3.0,
            SmileyFace | ScaryFace | Photograph | SockAndBuskin | MidasMask | BusinessCard
            | ReservedParking
                if face =>
            {
                10.0
            }
            RideTheBus if face && run.count_jokers(Pareidolia) == 0 => -15.0,
            GreedyJoker | RoughGem if suit(Suit::Diamonds) => 8.0,
            LustyJoker | Bloodstone if suit(Suit::Hearts) => 8.0,
            WrathfulJoker | Arrowhead if suit(Suit::Spades) => 8.0,
            GluttonousJoker | OnyxAgate if suit(Suit::Clubs) => 8.0,
            Blackboard if suit(Suit::Spades) || suit(Suit::Clubs) => 6.0,
            SeeingDouble if suit(Suit::Clubs) => 4.0,
            AncientJoker if run.ancient_suit.is_some_and(suit) => 8.0,
            TheIdol if !stone && (c.rank, c.suit) == run.idol => 15.0,
            HitTheRoad if ranked(r == 11) => 10.0,
            MailInRebate if ranked(c.rank == run.mail_rank) => 4.0,
            Castle if suit(run.castle_suit) => 3.0,
            StoneJoker if stone => 15.0,
            SteelJoker if c.enhancement == Enhancement::Steel => 15.0,
            Mime if c.enhancement == Enhancement::Steel || c.seal == Seal::Blue => 10.0,
            Mime if c.enhancement == Enhancement::Gold => 8.0,
            GoldenTicket if c.enhancement == Enhancement::Gold => 10.0,
            GlassJoker if c.enhancement == Enhancement::Glass => 10.0,
            LuckyCat if c.enhancement == Enhancement::Lucky => 10.0,
            Vampire | DriversLicense if c.enhancement != Enhancement::None => 5.0,
            _ => 0.0,
        }
    }
}

/// A playing card's worth to this run: its chips, what is on it (enhancement, edition, seal), and what the
/// held jokers pay for in it. Says which cards are worth copying (Death, Cryptid, DNA), improving or
/// keeping, and which worth losing.
pub fn card_value(run: &Run, id: crate::state::CardId) -> f64 {
    card_worth(run, run.card(id))
}

/// `card_value` of a card as given (one changed in thought: what a Tarot would make of it).
pub fn card_worth(run: &Run, c: &crate::card::Card) -> f64 {
    let rank = match c.rank.id() {
        14 => 11.0,
        11..=13 => 10.0,
        r => r as f64,
    };
    // "glass": x mult on the card counted by the times it scores (a retrigger doubles a Glass card's x2 again).
    let glass = crate::teacher::on("glass");
    let triggers = if glass { card_triggers(run, c) } else { 1.0 };
    // "card-tiers" (C8, lab #30): the user's order of the enhancements, Glass, then Lucky (scoring and money, more
    // with Lucky Cat), then Steel and Gold, then Mult and Bonus. A ranking for targets (what Death copies, what a seal
    // goes on, what the digging keeps), not points the value adds.
    if crate::teacher::on("card-tiers") {
        let enh = match c.enhancement {
            Enhancement::Glass if glass => GLASS_PER_TRIGGER * triggers,
            Enhancement::Glass => 35.0,
            Enhancement::Lucky => 28.0 + 6.0 * run.count_jokers(JokerKind::LuckyCat) as f64,
            Enhancement::Steel => 20.0,
            Enhancement::Gold => 18.0,
            Enhancement::Mult => 12.0,
            Enhancement::Bonus | Enhancement::Wild => 10.0,
            Enhancement::Stone => 5.0,
            Enhancement::None => 0.0,
        };
        return rank + enh + card_extras(run, c, triggers);
    }
    let enh = match c.enhancement {
        Enhancement::Glass if glass => GLASS_PER_TRIGGER * triggers,
        Enhancement::Glass => 30.0,
        Enhancement::Steel => 25.0,
        Enhancement::Mult => 15.0,
        Enhancement::Lucky => 12.0,
        Enhancement::Bonus | Enhancement::Wild => 10.0,
        Enhancement::Gold => 8.0,
        Enhancement::Stone => 5.0,
        Enhancement::None => 0.0,
    };
    rank + enh + card_extras(run, c, triggers)
}

/// A card's edition, seal, permanent chips and what the jokers held make of it, for `card_worth`.
fn card_extras(run: &Run, c: &crate::card::Card, triggers: f64) -> f64 {
    use crate::card::Edition;
    let ed = match c.edition {
        Edition::Polychrome => 30.0 * triggers,
        Edition::Holographic => 15.0,
        Edition::Foil => 10.0,
        _ => 0.0,
    };
    // Seals are among the strongest things a card can carry (a retrigger every time it scores, a Planet
    // or a Tarot every round, money): sealed cards are the ones to copy and build a deck around.
    let seal = match c.seal {
        Seal::Red => 40.0,
        Seal::Blue => 30.0,
        Seal::Gold => 20.0,
        Seal::Purple => 15.0,
        Seal::None => 0.0,
    };
    ed + seal + c.perma_bonus as f64 + joker_bonus(run, c)
}

/// "glass": what a Glass card's x2 is worth per time it scores (a Polychrome card's x1.5: 30). A player's view:
/// late in a run Glass is the strongest enhancement, and with any retrigger "a free win".
const GLASS_PER_TRIGGER: f64 = 45.0;

/// The times a card scores when played, roughly: once, again for a Red Seal, Hack's low ranks, Sock and Buskin's
/// face cards and Seltzer, and half again for Hanging Chad (the first card scored) and Dusk (the final hand).
fn card_triggers(run: &Run, c: &crate::card::Card) -> f64 {
    use JokerKind::*;
    if c.enhancement == Enhancement::Stone {
        return 1.0;
    }
    let n = |k: JokerKind| run.count_jokers(k) as f64;
    let face = c.rank.is_face() || n(Pareidolia) > 0.0;
    let mut t = 1.0;
    if c.seal == Seal::Red {
        t += 1.0;
    }
    if (2..=5).contains(&c.rank.id()) {
        t += n(Hack);
    }
    if face {
        t += n(SockAndBuskin);
    }
    t + n(Seltzer) + 0.5 * (2.0 * n(HangingChad) + n(Dusk))
}

/// Hands dealt to measure the deck's power (fewer for a quick look: the first of the same deals), and the
/// throws (discards) each may use to dig for its shape. An estimate on `n` sample rounds deals `4 n` hands.
pub const DECK_DEALS: u64 = DECK_DEALS_PER_SAMPLE * SAMPLES as u64;
pub const DECK_DEALS_QUICK: u64 = DECK_DEALS_PER_SAMPLE * QUICK as u64;
const DECK_DEALS_PER_SAMPLE: u64 = 4;
const DECK_THROWS: i32 = 2;
/// The share of the long run's scoring power taken from the deck's power (the rest from the sample
/// rounds: more deals and every card seen, against whole rounds played with all their hands).
const DECK_SHARE: f64 = 0.5;

/// The deck's power: the mean log score of the best hand in many hands dealt from the whole deck, with
/// the run's jokers, hand levels, enhancements, editions and seals, on a plain blind. Each deal digs a
/// little as a player would (up to two throws towards its most promising shape), and the deals take every
/// place in a round in turn (first hand, later hands, the last), so jokers that pay later in a round
/// count too.
///
/// No hand is favoured: how often the deck deals each hand, what that hand scores at its level, its
/// retriggers and what the jokers pay for in its cards all come out of the deals. A deck of one suit deals
/// flushes; copies of one card deal Flush Houses and Flush Fives (and The Idol pays for each copy); a
/// rank missing breaks every straight through it; Red Seals retrigger; Steel Kings held with Baron
/// multiply; five-card hands give retriggers and per-card jokers more to work on, a lone strong card
/// suits high-card jokers. A few sample rounds see a changed card only now and then; these deals see the
/// deck as built, so building it (Death, Strength, suit changes, seals, cards added or destroyed) counts as
/// soon as it is done, by what it does to the hands dealt.
pub fn deck_power(run: &Run, salt: u64, deals: u64) -> f64 {
    let key = (deck_key(run) ^ deals, salt);
    if let Some(v) = DECK_CACHE.with(|c| c.borrow().get(&key).copied()) {
        return v;
    }
    let v = measure_deck(run, salt, deals);
    DECK_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() > 4096 {
            c.clear();
        }
        c.insert(key, v);
    });
    v
}

/// A well-mixed 64-bit hash of three numbers (a deal's order of the cards).
fn mix(a: u64, b: u64, c: u64) -> u64 {
    let mut z = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ c.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn measure_deck(run: &Run, salt: u64, deals: u64) -> f64 {
    let mut sum = 0.0;
    let n = each_deal(run, salt, deals, false, |score, _| {
        sum += score.max(1.0).ln()
    });
    if n == 0 {
        0.0
    } else {
        sum / n as f64
    }
}

/// The best hand of each of `deals` hands dealt from the whole deck (as `deck_power` deals them): how often
/// the deck deals each hand.
pub fn dealt_hands(run: &Run, salt: u64, deals: u64) -> Vec<(HandType, f64)> {
    let mut out = Vec::new();
    each_deal(run, salt, deals, true, |score, kind| {
        out.push((kind, score))
    });
    out
}

/// Deal `deals` hands from the whole deck on a scratch round and pass each one's best (score, hand type:
/// worked out only when `types`) to `seen`. Returns the number of deals.
fn each_deal(
    run: &Run,
    salt: u64,
    deals: u64,
    types: bool,
    mut seen: impl FnMut(f64, HandType),
) -> u64 {
    use bm_rng::{SeedSampler, Streams};
    let mut c = run.clone();
    // Fresh random streams before anything is scored: the run's own are never looked at.
    c.rng = Streams::new(&SeedSampler::new(salt ^ 0xDEC4).next_seed());
    // The jokers in scoring order, as the teacher sets them before a hand (so where they stand now, set for
    // a shop event or a throw, doesn't count here).
    let order = crate::teacher::joker_order(&c);
    c.jokers = order.iter().map(|&i| run.jokers[i].clone()).collect();
    c.force_blind(BlindKind::Small);
    take_target_away(&mut c);
    c.phase = Phase::Round;
    c.round_chips = 0.0;
    c.discards_used_round = 0;
    c.play.clear();
    c.discard.clear();
    let cards = c.playing_cards.clone();
    for &id in &cards {
        let k = c.card_mut(id);
        k.face_down = false;
        k.forced = false;
    }
    let size = (c.hand_size().max(1) as usize).min(cards.len());
    if size == 0 {
        return 0;
    }
    let hands = c.hands_per_round.max(1);
    let throws = c.discards_per_round.clamp(0, DECK_THROWS);
    let n = deals.max(1);
    for k in 0..n {
        // Each card's place in this deal comes from its own hash, so a deck with one card changed, added
        // or removed deals the same hands except where that card comes in (common random numbers).
        let mut order = cards.clone();
        order.sort_by_cached_key(|&id| mix(salt, k, id as u64));
        c.rng = Streams::new(&SeedSampler::new(mix(salt, k, 0x5EED)).next_seed());
        // The deal's place in a round: hands played before it (Card Sharp, Acrobat on the last).
        let before = (k as i32) % hands;
        c.hands_left = hands - before;
        c.hands_played_round = before;
        for t in HandType::ALL {
            c.hand_levels.get_mut(t).played_this_round = u32::from(before > 0);
        }
        let mut kind = HandType::HighCard;
        let score = deal_best(&mut c, &order, size, throws, types.then_some(&mut kind));
        seen(score, kind);
    }
    n
}

/// The best score from one deal: the hand dealt, then up to `throws` throws towards the most promising
/// shape (the best hand seen along the way counts: a player who digs and misses still holds what it kept).
fn deal_best(
    c: &mut Run,
    order: &[crate::state::CardId],
    size: usize,
    throws: i32,
    mut kind: Option<&mut HandType>,
) -> f64 {
    use crate::planner::throw;
    let mut next = size;
    c.hand = order[..size].to_vec();
    c.deck = order[next..].to_vec();
    c.sort_hand();
    let mut now = quick_best(c);
    let mut best = now.0;
    if let Some(k) = kind.as_deref_mut() {
        *k = preview(c, now.1).hand;
    }
    for _ in 0..throws {
        if next >= order.len() {
            break;
        }
        let hand = seen(c);
        let plan = crate::planner::options_for(c)
            .first()
            .copied()
            .unwrap_or(Plan::Best);
        let keep = match plan {
            Plan::Best => now.1,
            p => p.keep(&hand),
        };
        let formed = match plan {
            Plan::Best => false,
            Plan::Kind(_) => keep.count_ones() >= 4,
            _ => keep.count_ones() >= 5,
        };
        let out = throw(c, &hand, keep);
        if formed || out == 0 {
            break;
        }
        let mut kept: Vec<_> = (0..c.hand.len())
            .filter(|&i| out >> i & 1 == 0)
            .map(|i| c.hand[i])
            .collect();
        let new = (size.saturating_sub(kept.len())).min(order.len() - next);
        kept.extend_from_slice(&order[next..next + new]);
        next += new;
        c.hand = kept;
        c.deck = order[next..].to_vec();
        c.sort_hand();
        now = quick_best(c);
        if now.0 > best {
            best = now.0;
            if let Some(k) = kind.as_deref_mut() {
                *k = preview(c, now.1).hand;
            }
        }
    }
    best
}

/// Share of rounds in which DNA gets its single-card first hand (the round has to allow it).
const DNA_USE: f64 = 0.6;

/// What the jokers that add cards to the deck add per round, in log scoring power: DNA copies a strong card
/// of the first hand (a typical first hand's best card by `card_value`) into the deck every round it is
/// used, worth what the deck then deals with it.
pub fn deck_growth(run: &Run, salt: u64, deals: u64) -> f64 {
    let dna = run
        .jokers
        .iter()
        .filter(|j| j.kind == JokerKind::DNA && !j.debuffed)
        .count();
    if dna == 0 || run.playing_cards.is_empty() {
        return 0.0;
    }
    let mut by_value: Vec<(f64, crate::state::CardId)> = run
        .playing_cards
        .iter()
        .map(|&id| (card_value(run, id), id))
        .collect();
    by_value.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    // The best of a hand of `hand_size` cards sits about this far down the deck.
    let k = by_value.len() / (run.hand_size().max(1) as usize + 1);
    let src = by_value[k.min(by_value.len() - 1)].1;
    let mut c = run.clone();
    let id = c.copy_playing_card(src);
    c.playing_cards.push(id);
    c.deck.push(id);
    let gain = deck_power(&c, salt, deals) - deck_power(run, salt, deals);
    gain.max(0.0) * DNA_USE * dna as f64
}

/// What the cards gained, changed or lost between two positions are worth, by what the deck then deals with
/// the jokers and levels as they were at `start` (DNA's copies, Midas Mask's Gold cards, shattered Glass...).
pub fn deck_change(start: &Run, end: &Run) -> f64 {
    let mut mid = start.clone();
    mid.cards.clone_from(&end.cards);
    mid.playing_cards.clone_from(&end.playing_cards);
    // Hiker's chips on cards already count in `round_gain`.
    for (id, c) in start.cards.iter().enumerate() {
        if let Some(m) = mid.cards.get_mut(id) {
            m.perma_bonus = c.perma_bonus;
        }
    }
    if deck_key(&mid) == deck_key(start) {
        return 0.0;
    }
    const SALT: u64 = 0xDEC4_C4A6;
    deck_power(&mid, SALT, DECK_DEALS) - deck_power(start, SALT, DECK_DEALS)
}

/// A key for everything the deck's power depends on: the cards, the jokers in order, hand levels, hand
/// size and throws, this round's picks (The Idol's card, Ancient Joker's suit...), money for the jokers
/// that count it, held Planets with Observatory.
fn deck_key(run: &Run) -> u64 {
    let mut h = DefaultHasher::new();
    (
        run.hands_per_round,
        run.discards_per_round,
        run.hand_size(),
        run.joker_slots,
        run.ante,
    )
        .hash(&mut h);
    (
        run.idol.0 as u8,
        run.idol.1 as u8,
        run.ancient_suit.map(|s| s as u8),
        run.castle_suit as u8,
        run.mail_rank as u8,
    )
        .hash(&mut h);
    run.vouchers.hash(&mut h);
    // The jokers as a set (they are dealt in scoring order, wherever they stand).
    let mut jokers: Vec<_> = run
        .jokers
        .iter()
        .map(|j| {
            (
                j.sort_id,
                j.kind as u16,
                j.edition as u8,
                j.debuffed,
                j.counter,
                j.sell_cost,
                j.mult.to_bits(),
                j.x_mult.to_bits(),
                j.chips.to_bits(),
            )
        })
        .collect();
    jokers.sort_unstable();
    jokers.hash(&mut h);
    if run.count_jokers(JokerKind::Bull) + run.count_jokers(JokerKind::Bootstraps) > 0 {
        run.money.hash(&mut h);
    }
    if run.vouchers[crate::content::VoucherKind::Observatory.index()] {
        for c in &run.consumables {
            (c.kind as u16).hash(&mut h);
        }
    }
    for &id in &run.playing_cards {
        let c = run.card(id);
        (
            id,
            c.rank as u8,
            c.suit as u8,
            c.enhancement as u8,
            c.edition as u8,
            c.seal as u8,
            c.perma_bonus,
        )
            .hash(&mut h);
    }
    for t in HandType::ALL {
        let i = run.hand_levels.get(t);
        (i.level, i.played).hash(&mut h);
    }
    h.finish()
}

/// What cards and money gained between two positions are worth (Tarots or Spectrals made as the shop
/// closes or the blind starts...), in the value's units.
pub fn holdings_gain(start: &Run, end: &Run) -> f64 {
    let money_scale = p("money-scale", MONEY_SCALE);
    let scale = buying_power(start) * money_scale;
    scale
        * ((1.0 + money_now(end) / money_scale).ln() - (1.0 + money_now(start) / money_scale).ln())
}

/// Weight of growth a round adds (it lasts the rest of the run), against the value's other terms.
const GROWTH_WEIGHT: f64 = 1.0;

/// What a round's play added to the run besides beating the blind, in the value's units (log scoring
/// power): money and cards made (cash-out included, so unused hands, interest and payouts count), jokers
/// grown or worn down, hand levels gained, cards improved. `start` is the position the round was planned
/// from, `end` the same run after the round (cashed out if it was won); `reference` is the chips and mult
/// of a typical hand now, to weigh added chips and mult against.
pub fn round_gain(start: &Run, end: &Run, reference: (f64, f64)) -> f64 {
    let money_scale = p("money-scale", MONEY_SCALE);
    let scale = buying_power(start) * money_scale;
    let money = scale
        * ((1.0 + money_now(end) / money_scale).ln() - (1.0 + money_now(start) / money_scale).ln());
    let x_now: f64 = start
        .jokers
        .iter()
        .filter(|j| j.x_mult > 1.0)
        .map(|j| j.x_mult)
        .product::<f64>()
        .max(1.0);
    let chips = reference.0.max(1.0);
    let added_mult = (reference.1 / x_now).max(1.0);
    let (mut dc, mut dm, mut gx) = (0.0, 0.0, 0.0);
    for j1 in &end.jokers {
        let Some(j0) = start.jokers.iter().find(|j| j.sort_id == j1.sort_id) else {
            continue;
        };
        dc += j1.chips - j0.chips;
        dm += j1.mult - j0.mult;
        if j0.x_mult > 0.0 && j1.x_mult > 0.0 {
            gx += (j1.x_mult / j0.x_mult).ln();
        }
        if j1.kind == JokerKind::Supernova {
            // Its mult is the play count of the hand played.
            let most = HandType::ALL
                .iter()
                .copied()
                .max_by_key(|&h| start.hand_levels.get(h).played)
                .unwrap_or(HandType::Pair);
            dm += (end.hand_levels.get(most).played - start.hand_levels.get(most).played) as f64;
        }
    }
    // Jokers lost (destroyed) count against the round.
    for j0 in &start.jokers {
        if !end.jokers.iter().any(|j| j.sort_id == j0.sort_id) {
            gx -= 0.15;
        }
    }
    // Levels: those of the most played hands count in full, others a little.
    let mut levels = 0.0;
    for h in HandType::ALL {
        let d = (end.hand_levels.get(h).level - start.hand_levels.get(h).level) as f64;
        if d != 0.0 {
            let (_, _, lc, lm) = base_values(h);
            let weight = if start.hand_levels.get(h).played > 0 {
                1.0
            } else {
                0.3
            };
            levels += weight
                * (((chips + d * lc).max(1.0) / chips).ln()
                    + ((added_mult + d * lm).max(1.0) / added_mult).ln());
        }
    }
    // Hiker's chips on cards, spread over the deck.
    let bonus = |r: &Run| -> f64 {
        r.playing_cards
            .iter()
            .map(|&id| r.card(id).perma_bonus as f64)
            .sum::<f64>()
            / r.playing_cards.len().max(1) as f64
    };
    dc += 5.0 * (bonus(end) - bonus(start));
    let growth =
        ((chips + dc).max(1.0) / chips).ln() + ((added_mult + dm).max(1.0) / added_mult).ln() + gx;
    GROWTH_WEIGHT * (growth + levels + deck_change(start, end)) + money
}

thread_local! {
    static CACHE: RefCell<HashMap<(u64, u64), f64>> = RefCell::new(HashMap::new());
    static DECK_CACHE: RefCell<HashMap<(u64, u64), f64>> = RefCell::new(HashMap::new());
    static MONEY_CARDS: RefCell<HashMap<u64, Option<f64>>> = RefCell::new(HashMap::new());
}

/// Forget this thread's remembered estimates (`teacher::new_run`, at the start of each run).
pub(crate) fn clear_caches() {
    CACHE.with(|c| c.borrow_mut().clear());
    DECK_CACHE.with(|c| c.borrow_mut().clear());
    MONEY_CARDS.with(|c| c.borrow_mut().clear());
}

/// How many estimates this thread remembers (tests).
#[cfg(test)]
pub(crate) fn cached() -> usize {
    CACHE.with(|c| c.borrow().len())
        + DECK_CACHE.with(|c| c.borrow().len())
        + MONEY_CARDS.with(|c| c.borrow().len())
}

/// A key for everything `value` depends on (not the shop's or a pack's contents, which it never sees).
fn state_key(run: &Run) -> u64 {
    let mut h = DefaultHasher::new();
    (
        run.phase as u8,
        run.ante,
        run.round,
        run.money,
        run.boss as u8,
    )
        .hash(&mut h);
    run.slots.iter().for_each(|s| (*s as u8).hash(&mut h));
    (
        run.hands_per_round,
        run.discards_per_round,
        run.hand_size(),
        run.joker_slots,
        run.consumable_slots,
        run.interest_cap,
        run.interest_amount,
    )
        .hash(&mut h);
    run.vouchers.hash(&mut h);
    for j in &run.jokers {
        (
            j.kind as u16,
            j.edition as u8,
            j.sort_id,
            j.eternal,
            j.debuffed,
            j.counter,
            j.extra_value,
        )
            .hash(&mut h);
        (j.mult.to_bits(), j.x_mult.to_bits(), j.chips.to_bits()).hash(&mut h);
    }
    for c in &run.consumables {
        (c.kind as u16, c.edition as u8).hash(&mut h);
    }
    for &id in &run.playing_cards {
        let c = run.card(id);
        (
            c.rank as u8,
            c.suit as u8,
            c.enhancement as u8,
            c.edition as u8,
            c.seal as u8,
            c.perma_bonus,
        )
            .hash(&mut h);
    }
    for t in HandType::ALL {
        let i = run.hand_levels.get(t);
        (i.level, i.played).hash(&mut h);
    }
    for t in &run.tags {
        (t.kind as u8).hash(&mut h);
    }
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Run, RunConfig};

    /// -d6 (lab #33): the long run's numbers are a8e3's, and an option still sets each back (`-d5`'s values).
    #[test]
    fn the_long_run_s_numbers_are_a8e3_s_and_options_set_them_back() {
        use crate::teacher::with_options;
        let read = || {
            (
                p("long-run", LONG_RUN),
                p("long-power-x", LONG_POWER_X),
                p("long-money-x", LONG_MONEY_X),
                p("money-scale", MONEY_SCALE),
            )
        };
        with_options(&["light"], || {
            assert_eq!(read(), (0.255, 0.773, 0.841, 36.1))
        });
        let d5 = [
            "light",
            "long-run=0.35",
            "long-power-x=1",
            "long-money-x=1",
            "money-scale=25",
        ];
        with_options(&d5, || assert_eq!(read(), (0.35, 1.0, 1.0, 25.0)));
        let usual = |n: &str| PARAMS.iter().find(|(k, _)| *k == n).map(|(_, v)| *v);
        assert_eq!(usual("long-power-x"), Some(LONG_POWER_X));
        assert_eq!(usual("long-money-x"), Some(LONG_MONEY_X));
    }

    #[test]
    fn the_options_set_how_many_samples_back_a_decision() {
        use crate::teacher::with_options;
        let counts = || {
            (
                samples(),
                quick_samples(),
                scale(3, scales().looks),
                DECK_DEALS_PER_SAMPLE * samples() as u64,
            )
        };
        assert_eq!(counts(), (6, 2, 3, 24), "the usual");
        assert_eq!((DECK_DEALS, DECK_DEALS_QUICK), (24, 8));
        assert_eq!(with_options(&["steady"], counts), (12, 4, 6, 48));
        assert_eq!(with_options(&["looks"], counts), (6, 2, 6, 24));
        assert_eq!(with_options(&["light"], counts), (3, 1, 2, 12));
        assert_eq!(
            with_options(&["looks", "steady-rounds"], counts),
            (6, 2, 6, 24)
        );
        assert_eq!(with_options(&["steady-rounds"], scales).rounds, 2.0);
        let set = with_options(&["precise", "tries-x=4", "deals-x=1.5"], scales);
        assert_eq!(
            (set.full, set.quick, set.looks, set.rounds),
            (1.5, 1.0, 2.0, 4.0)
        );
        let precise = with_options(&["precise"], scales);
        assert_eq!(
            (precise.full, precise.quick, precise.looks, precise.rounds),
            (1.0, 1.0, 2.0, 2.0)
        );
        assert_eq!(scales().rounds, 1.0);
        // A study's scales stand above the options, on its thread only.
        let s = Scales {
            full: 4.0,
            quick: 1.0,
            looks: 0.5,
            rounds: 1.0,
        };
        assert_eq!(
            with_options(&["steady"], || with_scales(s, counts)),
            (24, 2, 2, 96)
        );
        assert_eq!(counts(), (6, 2, 3, 24), "and are gone after it");
    }

    #[test]
    fn the_options_set_the_formulas_numbers() {
        use crate::teacher::with_options;
        let run = first_shop("NUMBERS1");
        let total = |opts: &[&str]| with_options(opts, || breakdown(&run, 9).unwrap().total);
        let usual = total(&[]);
        assert_eq!(
            total(&["sharpness=2.5", "long-run=0.255", "planner-edge=0.3"]),
            usual,
            "the usual numbers (-d6)"
        );
        assert_ne!(
            total(&["sharpness=3.5", "long-run=0.5", "planner-edge=0.5"]),
            usual,
            "the numbers before the tuning"
        );
        assert_ne!(total(&["long-run=0.25"]), usual);
        assert_ne!(total(&["sharpness=2"]), usual);
        assert_ne!(total(&["money-scale=40", "precise"]), usual);
        // The long run's parts apart: at a8e3's values as usual (-d6); the power's part moves the total, and so does
        // the money's (this first shop holds money and has shops to come).
        assert_eq!(
            total(&[
                "long-power-x=0.773",
                "long-money-x=0.841",
                "money-scale=36.1"
            ]),
            usual
        );
        assert_ne!(total(&["long-power-x=1", "long-money-x=1"]), usual);
        assert_ne!(total(&["long-power-x=1.4"]), usual);
        assert_ne!(total(&["long-money-x=1.4"]), usual);
        let part = |opts: &[&str]| with_options(opts, || breakdown(&run, 9).unwrap().money);
        assert!(part(&["long-money-x=2"]) > part(&[]) && part(&["long-power-x=2"]) == part(&[]));
        // The last value given counts.
        assert_eq!(total(&["long-run=0.25", "long-run=0.255"]), usual);
        for bad in ["long-run=x", "long-run=", "nonsense=1", "long-run=inf"] {
            let names = vec![bad.to_string()];
            let err = std::panic::catch_unwind(|| with_options(&[bad], || ()));
            assert!(err.is_err(), "{bad} is refused");
            assert!(crate::teacher::check_options(&names).is_err());
        }
    }

    #[test]
    fn more_samples_add_deals_after_the_usual_ones() {
        // The usual estimate's deals are the first of the steadier one's, so the two agree more than chance.
        let run = first_shop("SAMPLES1");
        let a = outlook(&run, 5, SAMPLES).unwrap();
        let b = outlook(&run, 5, 2 * SAMPLES).unwrap();
        assert_eq!(a.next[..], b.next[..SAMPLES]);
    }

    /// A run at its first shop (the teacher played the first blind).
    #[test]
    fn x_mult_held_and_a_clipped_deck_count_more_with_their_numbers() {
        use crate::teacher::with_options;
        let mut run = first_shop("NUMBERS2");
        let total = |r: &Run, opts: &[&str]| with_options(opts, || breakdown(r, 9).unwrap().total);
        // No x mult held: the bonus changes nothing.
        run.jokers.retain(|j| !gives_xmult(j));
        assert_eq!(total(&run, &["xmult-bonus=1"]), total(&run, &[]));
        // Photograph held at ante 6: all of the bonus; at ante 1, none of it.
        run.add_joker(JokerKind::Photograph);
        run.ante = 6;
        let gain = total(&run, &["xmult-bonus=1"]) - total(&run, &[]);
        assert!((gain - 1.0).abs() < 1e-9, "{gain}");
        run.ante = 1;
        assert_eq!(total(&run, &["xmult-bonus=1"]), total(&run, &[]));
        // Two cards fewer than 52: twice the number.
        let gone: Vec<_> = run.playing_cards.drain(..2).collect();
        run.deck.retain(|id| !gone.contains(id));
        let gain = total(&run, &["thin=0.1"]) - total(&run, &[]);
        assert!((gain - 0.2).abs() < 1e-9, "{gain}");
    }

    #[test]
    fn held_cards_that_change_the_deck_are_priced_by_what_they_would_do_to_it() {
        use crate::card::Edition;
        use crate::content::ConsumableKind as C;
        use crate::teacher::with_options;
        let mut run = first_shop("DECKFIX1");
        run.consumables.clear();
        let price = |r: &Run, kind: C, opts: &[&str]| {
            let mut t = r.clone();
            let i = t.give_consumable(kind);
            let c = t.consumables[i].clone();
            // As written before "held-cards" and "glass" were on by default: off unless asked for.
            let mut o: Vec<&str> = opts.to_vec();
            if !o.contains(&"glass") {
                o.push("no-glass");
            }
            o.push("no-held-cards");
            with_options(&o, || consumable_dollars(&t, &c))
        };
        // Off: the flat prices. On, a plain deck: about the same (never less).
        assert_eq!(price(&run, C::Death, &[]), 6.0);
        let plain = price(&run, C::Death, &["deck-fix"]);
        assert!((6.0..9.0).contains(&plain), "{plain}");
        assert_eq!(
            price(&run, C::Hermit, &["deck-fix"]),
            price(&run, C::Hermit, &[]),
            "not a card-changer"
        );
        // A Lucky, Red-sealed, Polychrome King of Hearts to copy: Death is worth much more.
        let king = *run
            .playing_cards
            .iter()
            .find(|&&id| run.card(id).rank == Rank::King && run.card(id).suit == Suit::Hearts)
            .unwrap();
        run.card_mut(king).enhancement = Enhancement::Lucky;
        run.card_mut(king).seal = Seal::Red;
        run.card_mut(king).edition = Edition::Polychrome;
        let strong = price(&run, C::Death, &["deck-fix"]);
        assert!(strong > 3.0 * plain, "{strong} against {plain}");
        assert!(
            price(&run, C::Cryptid, &["deck-fix"]) > strong,
            "two copies"
        );
        // In thought, Death copies it over the least valuable card, keeping that card's place.
        let worst = *run
            .playing_cards
            .iter()
            .min_by(|&&a, &&b| {
                card_value(&run, a)
                    .total_cmp(&card_value(&run, b))
                    .then(a.cmp(&b))
            })
            .unwrap();
        let mut r = run.clone();
        imagine_use(&mut r, C::Death);
        let c = r.card(worst);
        assert_eq!(
            (c.rank, c.suit, c.enhancement, c.seal, c.edition),
            (
                Rank::King,
                Suit::Hearts,
                Enhancement::Lucky,
                Seal::Red,
                Edition::Polychrome
            )
        );
        assert_eq!(
            c.sort_id,
            run.card(worst).sort_id,
            "the copy keeps its own place"
        );
        // The Hanged Man: the two least valuable cards gone (not below 36), worth more than its flat $4.
        let mut r = run.clone();
        imagine_use(&mut r, C::HangedMan);
        assert_eq!(r.playing_cards.len(), run.playing_cards.len() - 2);
        assert!(!r.playing_cards.contains(&worst));
        assert!(price(&run, C::HangedMan, &["deck-fix"]) > 4.0);
        // The Magician: the two cards worth most once Lucky (the plain Aces); a seal on the best unsealed card.
        let mut r = run.clone();
        imagine_use(&mut r, C::Magician);
        let lucky_aces = r
            .playing_cards
            .iter()
            .filter(|&&id| {
                r.card(id).rank == Rank::Ace && r.card(id).enhancement == Enhancement::Lucky
            })
            .count();
        assert_eq!(lucky_aces, 2);
        // With Blackboard, The Moon turns three Hearts or Diamonds to Clubs even though Clubs aren't the main suit.
        let mut board = run.clone();
        board.add_joker(JokerKind::Blackboard);
        let mut r = board.clone();
        imagine_use(&mut r, C::Moon);
        let clubs = |x: &Run| {
            x.playing_cards
                .iter()
                .filter(|&&id| x.card(id).suit == Suit::Clubs)
                .count()
        };
        assert_eq!(clubs(&r), clubs(&board) + 3);
        assert!(price(&board, C::Moon, &["deck-fix"]) > price(&run, C::Moon, &["deck-fix"]));
        // Glass on a Red-sealed card: worth more with "glass" (its x2 counts twice).
        let mut sealed = run.clone();
        sealed.card_mut(king).enhancement = Enhancement::None;
        assert!(
            price(&sealed, C::Justice, &["deck-fix", "glass"])
                > price(&sealed, C::Justice, &["deck-fix"])
        );
    }

    #[test]
    fn with_glass_a_cards_x_mult_counts_by_the_times_it_scores() {
        use crate::card::{Card, Edition};
        use crate::teacher::with_options;
        let mut run = first_shop("GLASS1");
        run.jokers.clear();
        let worth = |r: &Run, c: &Card, opts: &[&str]| with_options(opts, || card_worth(r, c));
        let mut five = Card::new(0, Suit::Hearts, Rank::Five);
        five.enhancement = Enhancement::Glass;
        // Off: as before. On, scored once: 45 for the x2 (30 off).
        assert_eq!(
            worth(&run, &five, &["no-glass", "no-card-tiers"])
                - worth(
                    &run,
                    &Card::new(0, Suit::Hearts, Rank::Five),
                    &["no-glass", "no-card-tiers"]
                ),
            30.0
        );
        assert_eq!(
            worth(&run, &five, &["glass"]) - worth(&run, &five, &["no-glass", "no-card-tiers"]),
            15.0
        );
        // A Red Seal scores it twice, Hack (2 to 5) a third time: the x2 counts three times.
        five.seal = Seal::Red;
        run.add_joker(JokerKind::Hack);
        let plain_glass = worth(&run, &five, &["no-glass", "no-card-tiers"]);
        assert_eq!(
            worth(&run, &five, &["glass"]) - plain_glass,
            3.0 * 45.0 - 30.0
        );
        // Not on a King (Hack's ranks only), and a Polychrome edition counts by its triggers too.
        let mut king = Card::new(0, Suit::Hearts, Rank::King);
        king.enhancement = Enhancement::Glass;
        king.seal = Seal::Red;
        king.edition = Edition::Polychrome;
        assert_eq!(
            worth(&run, &king, &["glass"]) - worth(&run, &king, &["no-glass", "no-card-tiers"]),
            (2.0 * 45.0 - 30.0) + 30.0
        );
    }

    #[test]
    fn x_mult_counts_by_how_often_it_fires_with_the_hands_the_run_plays() {
        use crate::teacher::with_options;
        let mut run = first_shop("XFIT1");
        run.jokers.clear();
        // A run of Pairs (70%) and Straights (10%), High Card the rest.
        let mut shares = [0.0; 12];
        shares[HandType::Pair as usize] = 0.7;
        shares[HandType::Straight as usize] = 0.1;
        shares[HandType::HighCard as usize] = 0.2;
        let fit = |r: &Run, k: JokerKind| {
            let mut t = r.clone();
            t.add_joker(k);
            xmult_fit(&t, t.jokers.last().unwrap(), &shares)
        };
        assert!((fit(&run, JokerKind::TheDuo) - 0.7).abs() < 1e-9);
        assert!((fit(&run, JokerKind::TheOrder) - 0.1).abs() < 1e-9);
        assert_eq!(fit(&run, JokerKind::TheTribe), 0.0);
        assert!(
            (fit(&run, JokerKind::CardSharp) - 0.7).abs() < 1e-9,
            "as far as the run keeps to one hand"
        );
        assert_eq!(fit(&run, JokerKind::Cavendish), 1.0);
        assert_eq!(fit(&run, JokerKind::Joker), 0.0, "no x mult");
        // The bonus: off unless set; the best held joker's fit, from none at ante 1 to all of it at ante 6.
        run.add_joker(JokerKind::TheOrder);
        run.ante = 6;
        assert_eq!(xmult_fit_bonus(&run, &shares), 0.0);
        let b = |r: &Run| with_options(&["xmult-fit=1"], || xmult_fit_bonus(r, &shares));
        assert!((b(&run) - 0.1).abs() < 1e-9);
        run.add_joker(JokerKind::TheDuo);
        assert!((b(&run) - 0.7).abs() < 1e-9);
        run.ante = 1;
        assert_eq!(b(&run), 0.0);
    }

    fn first_shop(seed: &str) -> Run {
        let mut run = Run::new(RunConfig::new(seed));
        let mut step = 0;
        while run.phase != Phase::Shop && step < 200 {
            let (k, a) = crate::teacher::teacher_move(&run, step);
            apply(&mut run, k, a).unwrap();
            step += 1;
        }
        assert_eq!(run.phase, Phase::Shop);
        run
    }

    #[test]
    fn a_good_joker_is_worth_more_than_its_price_early() {
        let run = first_shop("VALUE1");
        let base = value(&run, 7);
        let mut with = run.clone();
        with.add_joker(JokerKind::Joker); // +4 mult
        let mut strong = run;
        strong.add_joker(JokerKind::Cavendish);
        let (v1, v2) = (value(&with, 7), value(&strong, 7));
        assert!(v1 > base, "+4 mult is worth something: {base} -> {v1}");
        assert!(v2 > v1, "X3 is worth more than +4 mult: {v1} vs {v2}");
        let mut poorer = with.clone();
        poorer.money -= 4;
        assert!(value(&poorer, 7) > base, "early, +4 mult is worth $4");
    }

    #[test]
    fn money_counts_more_at_an_interest_step() {
        let run = first_shop("VALUE2");
        let at = |m: i64| {
            let mut r = run.clone();
            r.money = m;
            value(&r, 3)
        };
        assert!(at(20) > at(19) && at(25) > at(24));
        assert!(
            at(25) - at(24) > at(24) - at(23),
            "the $25 step pays $1 a round more"
        );
        assert!(
            at(30) - at(25) < 0.75 * (at(25) - at(20)),
            "money beyond the interest cap earns nothing held"
        );
    }

    #[test]
    fn levels_of_the_hand_played_count() {
        let run = first_shop("VALUE3");
        let o = outlook(&run, 5, SAMPLES).unwrap();
        let base = value(&run, 5);
        let mut lv = run;
        lv.hand_levels.level_up(o.main, 3);
        assert!(value(&lv, 5) > base, "three levels of {:?}", o.main);
    }

    #[test]
    fn the_deck_is_measured_by_the_hands_it_deals() {
        // Measured as written, before five-kind, glass and the round fixes' digging by worth were on by default.
        crate::teacher::with_options(
            &["no-five-kind", "no-glass", "no-round-fixes"],
            the_deck_is_measured_by_the_hands_it_deals_off,
        );
    }

    /// Forecast v0's tables read from S's JSON, and the chance they give.
    #[test]
    fn the_forecast_reads_its_tables_and_widens_nothing_it_was_not_given() {
        let row = |x: f64| format!("[{}]", vec![format!("{x}"); 7].join(", "));
        let tab = |x: f64| {
            let r: Vec<String> = (1..=9).map(|h| format!("\"{h}\": {}", row(x))).collect();
            format!("{{{}}}", r.join(", "))
        };
        let mean: Vec<String> = (0..24)
            .map(|b| format!("{}", 7.0 + 0.5 * b as f64))
            .collect();
        let text = format!(
            "{{\"what\": \"t\", \"mean_power_by_blind\": [{}], \"spread_by_blind\": [1], \"rho\": {}, \"sigma\": {}}}",
            mean.join(", "),
            tab(0.5),
            tab(0.4)
        );
        let f = Forecast::parse(&text).unwrap();
        // A run 1.0 above the mean at blind 3, three rounds on: 7.0 + 0.5 * 6 + 0.5 * 1.0 = 10.5, spread 0.4.
        let (c, s) = f.at(7.0 + 0.5 * 3.0 + 1.0, 3, 3, 2).unwrap();
        assert!((c - 10.5).abs() < 1e-9 && (s - 0.4).abs() < 1e-9);
        assert!(f.at(9.0, 22, 3, 8).is_none(), "past ante 8's boss");
        assert!((upper_tail(0.0) - 0.5).abs() < 1e-6 && (upper_tail(1.96) - 0.025).abs() < 1e-3);
        assert!(Forecast::parse("{}").is_err());
        assert_eq!(
            (f.offset, f.round_spread, f.boss_shift),
            (0.0, 0.0, 0.0),
            "no link: the raw tail"
        );
        // S's link: offset 0.45, round spread 0.45, boss shift -0.1. Blind 5 is a boss (ante 2's).
        let linked = Forecast::parse(&text.replacen(
            "{",
            "{\"link\": {\"what\": \"x\", \"offset\": 0.45, \"round_spread\": 0.45, \"boss_shift\": -0.1}, ",
            1,
        ))
        .unwrap();
        assert_eq!(
            (linked.offset, linked.round_spread, linked.boss_shift),
            (0.45, 0.45, -0.1)
        );
        let (c, s) = linked.at(9.5, 3, 2, 2).unwrap();
        let want = upper_tail((10.0f64.exp().ln() - c - 0.45 + 0.1) / (s * s + 0.45 * 0.45).sqrt());
        assert!((linked.chance(9.5, 3, 2, 2, 10.0f64.exp()).unwrap() - want).abs() < 1e-12);
        // S's own file, when it is at hand (the PC's copy staged into the cloud): it parses, with its link.
        if let Ok(real) =
            std::fs::read_to_string(std::env::var("FORECAST_TABLES").unwrap_or_default())
        {
            let f = Forecast::parse(&real).unwrap();
            eprintln!(
                "S's file: offset {} round spread {} boss shift {}",
                f.offset, f.round_spread, f.boss_shift
            );
            assert!(f.round_spread > 0.0);
        }
    }

    /// The league's price genes (lab #33): a held Tarot's and Planet's worth and the build's growth and money per round
    /// scale with them; at 1 nothing changes.
    #[test]
    fn the_price_genes_scale_what_they_name() {
        use crate::content::ConsumableKind as C;
        use crate::teacher::with_options;
        let mut run = first_shop("GENES1");
        let tarot = run.make_consumable(C::Strength);
        let planet = run.make_consumable(C::Mercury);
        let base = (
            consumable_dollars(&run, &tarot),
            consumable_dollars(&run, &planet),
        );
        let x = with_options(&["tarot-x=2", "planet-x=0.5"], || {
            (
                consumable_dollars(&run, &tarot),
                consumable_dollars(&run, &planet),
            )
        });
        assert!(
            (x.0 - 2.0 * base.0).abs() < 1e-9 && (x.1 - 0.5 * base.1).abs() < 1e-9,
            "{base:?} {x:?}"
        );
        run.add_joker(JokerKind::GreenJoker);
        run.add_joker(JokerKind::GoldenJoker);
        let shares = [1.0 / 12.0; 12];
        let f1 = flows_for(&run, &shares);
        let f2 = with_options(&["fam-scaling-x=2", "fam-econ-x=0"], || {
            flows_for(&run, &shares)
        });
        assert!(
            f1.mult > 0.0 && (f2.mult - 2.0 * f1.mult).abs() < 1e-9,
            "Green Joker's growth doubled"
        );
        assert!(
            f1.money > 0.0 && f2.money == 0.0,
            "Golden Joker's money off"
        );
        // A rental's rent is never scaled (B, lab #33): with the economy's credit off it still costs its rent.
        run.jokers.last_mut().unwrap().rental = true;
        let rent = crate::run::RENTAL_COST as f64;
        let f3 = flows_for(&run, &shares);
        let f4 = with_options(&["fam-econ-x=0"], || flows_for(&run, &shares));
        let f5 = with_options(&["fam-econ-x=2"], || flows_for(&run, &shares));
        assert!(
            (f3.money - (f1.money - rent)).abs() < 1e-9,
            "{} {}",
            f3.money,
            f1.money
        );
        assert!(
            (f4.money + rent).abs() < 1e-9 && (f5.money - (2.0 * f1.money - rent)).abs() < 1e-9
        );
    }

    /// C8 (lab #30): the user's tiers ("card-tiers", off by default from -d6) rank Lucky above Mult and Steel, Glass at
    /// the top; the old table, the default again from -d6, had Mult over Lucky.
    #[test]
    fn the_enhancements_rank_in_the_users_order() {
        use crate::card::Enhancement as E;
        let run = first_shop("VALUE5");
        let id = run.playing_cards[0];
        let worth = |e: E, opts: &[&str]| {
            let mut c = run.card(id).clone();
            c.enhancement = e;
            crate::teacher::with_options(opts, || card_worth(&run, &c))
        };
        let tiers = ["card-tiers"];
        let on: Vec<f64> = [E::Glass, E::Lucky, E::Steel, E::Gold, E::Mult, E::Bonus]
            .iter()
            .map(|&e| worth(e, &tiers))
            .collect();
        assert!(
            on.windows(2).all(|w| w[0] >= w[1]),
            "Glass, Lucky, Steel, Gold, Mult, Bonus: {on:?}"
        );
        assert!(
            worth(E::Mult, &[]) > worth(E::Lucky, &[]),
            "the old order, -d6's default"
        );
        assert!(
            worth(E::Mult, &["no-card-tiers"]) > worth(E::Lucky, &["no-card-tiers"]),
            "the old order"
        );
    }

    /// C9's premise checked (lab #30): the one-deal measure (a hand dealt, at most two throws) does credit a thinned
    /// deck. Removing the 2s and 3s is worth about +0.2 in log (x1.22), with four Glass Kings about +0.47; a measure
    /// over the whole round (every hand and discard, the log of the round's total) credited less in every case tried.
    #[test]
    fn a_thinned_deck_already_counts_in_the_deck_measure() {
        let run = first_shop("VALUE5");
        let thin_of = |r: &Run| {
            let mut t = r.clone();
            let junk: Vec<_> = t
                .playing_cards
                .iter()
                .copied()
                .filter(|&id| matches!(t.card(id).rank as u8, 2 | 3))
                .collect();
            assert_eq!(junk.len(), 8, "the 2s and 3s");
            t.playing_cards.retain(|id| !junk.contains(id));
            t.deck.retain(|id| !junk.contains(id));
            t
        };
        let mut glass = run.clone();
        let kings: Vec<_> = glass
            .playing_cards
            .iter()
            .copied()
            .filter(|&id| glass.card(id).rank as u8 == 13)
            .collect();
        for id in kings {
            glass.card_mut(id).enhancement = crate::card::Enhancement::Glass;
        }
        let gain = |r: &Run| deck_power(&thin_of(r), 3, DECK_DEALS) - deck_power(r, 3, DECK_DEALS);
        let (plain, glassy) = (gain(&run), gain(&glass));
        assert!(plain > 0.12, "thinning a plain deck: {plain}");
        assert!(
            glassy > plain,
            "more with cards worth seeing: {glassy} against {plain}"
        );
    }

    fn the_deck_is_measured_by_the_hands_it_deals_off() {
        let run = first_shop("VALUE5");
        let base = deck_power(&run, 3, DECK_DEALS);
        assert_eq!(
            base,
            deck_power(&run, 3, DECK_DEALS),
            "the same deals each time"
        );
        // One suit deals flushes, with no joker asking for them.
        let mut hearts = run.clone();
        for id in hearts.playing_cards.clone() {
            hearts.card_mut(id).suit = Suit::Hearts;
        }
        assert!(deck_power(&hearts, 3, DECK_DEALS) > base + 0.3, "one suit");
        // Red Seals retrigger.
        let mut red = run.clone();
        for id in red.playing_cards.clone().into_iter().take(20) {
            red.card_mut(id).seal = Seal::Red;
        }
        assert!(deck_power(&red, 3, DECK_DEALS) > base + 0.05, "Red Seals");
        // With Baron, Kings held multiply: low cards made Kings are worth more than without him.
        let mut baron = run.clone();
        baron.add_joker(JokerKind::Baron);
        let mut kings = baron.clone();
        for id in kings.playing_cards.clone() {
            if kings.card(id).rank.id() <= 4 {
                kings.card_mut(id).rank = Rank::King;
            }
        }
        let with_baron = deck_power(&kings, 3, DECK_DEALS) - deck_power(&baron, 3, DECK_DEALS);
        let mut plain = run.clone();
        for id in plain.playing_cards.clone() {
            if plain.card(id).rank.id() <= 4 {
                plain.card_mut(id).rank = Rank::King;
            }
        }
        let without = deck_power(&plain, 3, DECK_DEALS) - base;
        assert!(with_baron > without + 0.1, "{with_baron} vs {without}");
        // The Idol pays for every copy of its card.
        let mut idol = run;
        idol.add_joker(JokerKind::TheIdol);
        let before = deck_power(&idol, 3, DECK_DEALS);
        let (r, s) = idol.idol;
        for id in idol.playing_cards.clone().into_iter().take(10) {
            let c = idol.card_mut(id);
            c.rank = r;
            c.suit = s;
        }
        assert!(
            deck_power(&idol, 3, DECK_DEALS) > before + 0.2,
            "copies of The Idol's card"
        );
    }

    #[test]
    fn dna_is_worth_holding_for_the_cards_it_copies() {
        // With Baron and a deck of strong Kings, DNA's copies count; it no longer looks like a joker that
        // does nothing.
        let mut run = first_shop("VALUE5");
        run.add_joker(JokerKind::Baron);
        for id in run.playing_cards.clone().into_iter().take(8) {
            let c = run.card_mut(id);
            c.rank = Rank::King;
            c.enhancement = Enhancement::Steel;
            c.seal = Seal::Red;
        }
        let mut with = run.clone();
        with.add_joker(JokerKind::DNA);
        assert!(deck_growth(&with, 3, DECK_DEALS) > 0.01);
        let f = flows_for(&with, &[1.0 / 12.0; 12]);
        assert_eq!(f.deck, 0.0, "measured by the breakdown, not the table");
        let b = breakdown(&with, 3).unwrap();
        assert!(b.flows.deck > 0.0);
    }

    #[test]
    fn a_fifth_joker_is_worth_its_price_when_rich() {
        // Four jokers in five slots and $40: a +4 mult joker for $5 fills the last slot. Filling it must
        // not cost all the money held a share of its worth.
        let mut run = first_shop("VALUE6");
        run.jokers.clear();
        for k in [
            JokerKind::JollyJoker,
            JokerKind::Banner,
            JokerKind::GreenJoker,
            JokerKind::RideTheBus,
        ] {
            run.add_joker(k);
        }
        run.joker_slots = 5;
        run.money = 40;
        let base = value(&run, 11);
        let mut bought = run.clone();
        bought.add_joker(JokerKind::Joker);
        bought.money -= 5;
        let v = value(&bought, 11);
        assert!(v > base, "the fifth joker: {base} -> {v}");
    }

    #[test]
    fn growth_is_counted_for_a_growing_joker() {
        let run = first_shop("VALUE4");
        let mut g = run;
        g.add_joker(JokerKind::GreenJoker);
        let o = outlook(&g, 9, SAMPLES).unwrap();
        let f = flows(&g, o.main);
        assert!(f.mult > 0.0 && growth(&f, &o, &g, 6.0) > 0.0);
    }

    #[test]
    fn a_settled_value_is_the_value_until_something_was_skipped() {
        use crate::teacher::with_options;
        let run = Run::new(RunConfig::new("SETTLED1"));
        with_options(&["light"], || {
            assert_eq!(value_settled(&run, 5), value(&run, 5));
            // With a blind skipped and no networks loaded, the formula alone, as `value` would give it.
            let mut skipped = run.clone();
            skipped.slots[0] = SlotState::Skipped;
            skipped.slots[1] = SlotState::Select;
            skipped.skips = 1;
            let v = value_settled(&skipped, 5);
            assert!(v.is_finite() && v > -1e5);
            assert_eq!(v, value(&skipped, 5));
        });
    }
}
