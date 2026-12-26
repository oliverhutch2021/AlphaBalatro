//! The end of a round, searched wide: with few hands left, every play and every discard is tried on fair copies
//! and the move that beats the blind most often replaces the policy's, if fresh copies confirm it.
//!
//! The policy's own search looks at its few likeliest moves; the losses it leaves are mostly hands played for a few
//! chips now that break up the draw the last hand needed (which cards to throw in beside the scoring ones, or a
//! hand played with discards left that cannot win). Only the chance of beating the blind counts here, so a move
//! that already beats it on every copy is never touched and keeps whatever else the policy wanted from it.
//!
//! Fair play: the real run is read only through `fair_copy` and `screen`. Inside a copy, the hands the search would
//! play later are chosen on another copy of that copy, so they never read its chance rolls or face-down cards.

use crate::bots::{candidate_masks, preview_score};
use crate::card::Enhancement;
use crate::env::{apply, run_auto_premoves, Action, MoveKind};
use crate::joker_data::JokerKind;
use crate::observe::{encode, fair_copy, screen};
use crate::planner::{options_for, plan_move, quick_best, seen, throw_smart, Plan};
use crate::state::{Phase, Run};

pub type Move = (MoveKind, u64);

/// Copies the policy's move must beat the blind on, every one, to be left alone.
const SURE: u64 = 16;
/// Copies per move in the wide screen (every play and discard, a quick continuation).
const SCREEN: u64 = 12;
/// Moves kept from the screen, and copies per move in the second look (the planning continuation).
const KEPT: usize = 10;
const LOOK: u64 = 16;
/// The best of the second look, tried on as many copies again before one is chosen.
const FINAL: usize = 5;
/// Fresh paired copies that must confirm the one challenger.
const CONFIRM: u64 = 128;
/// Inner deals per plan in the continuation.
const INNER: u64 = 4;
const PLANS: usize = 5;
/// The least gain in the chance of beating the blind, and its z, to replace the policy's move.
const MARGIN: f64 = 0.03;
const Z: f64 = 2.0;
/// Hands larger than this skip the wide screen (the plans' moves are still tried).
const WIDE: usize = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Not a play or discard with few enough hands left.
    Outside,
    /// The policy's move beats the blind on every copy.
    Sure,
    /// Searched; nothing better confirmed.
    Kept,
    /// Replaced.
    Changed,
}

#[derive(Clone, Copy, Debug)]
pub struct Solved {
    pub verdict: Verdict,
    pub mv: Move,
    /// The chance of beating the blind, by the policy's move and by the one returned (same copies).
    pub before: f64,
    pub after: f64,
}

fn need(r: &Run) -> f64 {
    r.blind.as_ref().map_or(0.0, |b| b.chips) - r.round_chips
}

fn beaten(r: &Run) -> bool {
    r.won || r.phase == Phase::RoundEval
}

/// A move as the learner's engine makes it (jokers and cards put in their best order first).
fn act(r: &mut Run, m: Move, order: bool) -> bool {
    if !order {
        return apply(r, m.0, m.1).is_ok();
    }
    let Some(a) = Action::from_raw(m.0 as i64, m.1) else {
        return false;
    };
    let a = run_auto_premoves(r, a, |r, k, x| apply(r, k, x).is_ok());
    let (k, x) = a.to_raw();
    apply(r, k, x).is_ok()
}

/// Whether a hand's score depends on something the player cannot see before playing it.
fn uncertain(r: &Run) -> bool {
    r.hand.iter().any(|&id| {
        let c = r.card(id);
        c.face_down || c.enhancement == Enhancement::Lucky
    }) || r
        .jokers
        .iter()
        .any(|j| j.face_down || matches!(j.kind, JokerKind::Misprint | JokerKind::Bloodstone))
}

/// The last hand: of every play, the one that beats the blind on most copies (then the highest score).
fn last_play(r: &Run, salt: u64) -> u64 {
    let copies: Vec<Run> = (0..if uncertain(r) { 6 } else { 1 })
        .map(|k| fair_copy(r, salt.wrapping_add(k)))
        .collect();
    let need = need(r);
    let quick = quick_best(&copies[0]);
    if copies.len() == 1 && quick.0 >= need {
        return quick.1;
    }
    let mut best = (-1i32, f64::MIN, 1u64);
    let masks = if r.hand.len() <= WIDE {
        candidate_masks(r.hand.len(), r.forced_card())
    } else {
        vec![quick.1]
    };
    for m in masks {
        let (mut wins, mut sum) = (0, 0.0);
        for c in &copies {
            let s = preview_score(c, m);
            wins += i32::from(s >= need);
            sum += s;
        }
        if (wins, sum) > (best.0, best.1) {
            best = (wins, sum, m);
        }
    }
    best.2
}

/// A play filled up to five cards with the ones the run would throw, so it draws more.
fn filled(r: &Run, m: u64) -> u64 {
    let junk = throw_smart(r, &seen(r), m);
    let mut out = m;
    for i in 0..r.hand.len() {
        if out.count_ones() >= 5 {
            break;
        }
        if junk >> i & 1 == 1 {
            out |= 1 << i;
        }
    }
    out
}

/// How the search plays on inside a copy: win if it can; the last hand as `last_play`; else the shape that beats
/// the blind on most of a few inner deals (`inner` 0, the quick way: always the best of the usual shapes).
fn play_on(r: &Run, salt: u64, inner: u64) -> Move {
    if inner > 0 && r.hands_left <= 1 && r.discards_left <= 0 {
        return (MoveKind::Play, last_play(r, salt));
    }
    let look = fair_copy(r, salt);
    let best = quick_best(&look);
    if best.0 >= need(r) {
        return (MoveKind::Play, best.1);
    }
    if inner == 0 {
        return plan_move(r, Plan::Best, best);
    }
    let mut firsts: Vec<(Move, Plan)> = Vec::with_capacity(PLANS);
    for p in options_for(r) {
        let mut m = plan_move(r, p, best);
        if m.0 == MoveKind::Play && r.hands_left > 1 {
            m.1 = filled(r, m.1);
        }
        if firsts.len() < PLANS && !firsts.iter().any(|f| f.0 == m) {
            firsts.push((m, p));
        }
    }
    let target = r.blind.as_ref().map_or(1.0, |b| b.chips).max(1.0);
    let mut top = (f64::MIN, firsts[0].0);
    if firsts.len() == 1 {
        return top.1;
    }
    for (m, p) in firsts {
        let mut v = 0.0;
        for t in 0..inner {
            let mut c = fair_copy(r, salt.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(t));
            let mut step = m;
            for _ in 0..20 {
                if apply(&mut c, step.0, step.1).is_err() || c.phase != Phase::Round {
                    break;
                }
                step = plan_move(&c, p, quick_best(&c));
            }
            v += if beaten(&c) {
                1.0
            } else {
                0.2 * (c.round_chips / target).min(1.0)
            };
        }
        if v > top.0 {
            top = (v, m);
        }
    }
    top.1
}

/// Whether `m`, then `play_on`, beats the blind on this copy (`None`: the game refuses `m`).
fn try_on(r: &Run, m: Move, salt: u64, inner: u64) -> Option<bool> {
    let mut c = fair_copy(r, salt);
    if !act(&mut c, m, inner > 0) {
        return None;
    }
    for n in 1..20u64 {
        if c.phase != Phase::Round {
            break;
        }
        let own = salt ^ n.wrapping_mul(0xD1B5_4A32_D192_ED03);
        let next = play_on(&c, own, inner);
        if !act(&mut c, next, inner > 0) {
            let m = last_play(&c, own);
            if !act(&mut c, (MoveKind::Play, m), inner > 0) {
                break;
            }
        }
    }
    Some(beaten(&c))
}

fn chance(r: &Run, m: Move, from: u64, n: u64, inner: u64) -> Option<f64> {
    let mut wins = 0u64;
    for s in 0..n {
        wins += u64::from(try_on(r, m, from.wrapping_add(s), inner)?);
    }
    Some(wins as f64 / n as f64)
}

/// Search budget for `solve_with`.
#[derive(Clone, Copy, Debug)]
struct Budget {
    sure: u64,
    screen: u64,
    kept: usize,
    look: u64,
    final_k: usize,
    confirm: u64,
    inner: u64,
    margin: f64,
    z: f64,
}

const FULL_BUDGET: Budget = Budget {
    sure: SURE,
    screen: SCREEN,
    kept: KEPT,
    look: LOOK,
    final_k: FINAL,
    confirm: CONFIRM,
    inner: INNER,
    margin: MARGIN,
    z: Z,
};

/// Fast budget (~3.5x faster than `FULL_BUDGET`) tuned to preserve ~90% of round-solver saves.
const FAST_BUDGET: Budget = Budget {
    sure: 8,
    screen: 8,
    kept: 6,
    look: 10,
    final_k: 4,
    confirm: 48,
    inner: 2,
    margin: 0.03,
    z: 1.6,
};

/// The move to make instead of the policy's `made`, with at most `max_hands` hands left.
pub fn solve(run: &Run, made: Move, max_hands: i64) -> Solved {
    solve_with(run, made, max_hands, FULL_BUDGET)
}

/// Faster fair-play solver for PPO rollout assistance (~7x faster than `solve`).
pub fn solve_fast(run: &Run, made: Move, max_hands: i64) -> Solved {
    solve_with(run, made, max_hands, FAST_BUDGET)
}

fn solve_with(run: &Run, made: Move, max_hands: i64, b: Budget) -> Solved {
    let keep = |verdict, p| Solved {
        verdict,
        mv: made,
        before: p,
        after: p,
    };
    if run.phase != Phase::Round
        || !matches!(made.0, MoveKind::Play | MoveKind::Discard)
        || i64::from(run.hands_left) > max_hands
    {
        return keep(Verdict::Outside, 0.0);
    }
    // The same screen, the same copies: nothing here depends on the seed or the draw order.
    let mut x = Vec::new();
    encode(&screen(run), &mut x);
    let salt = crate::learner::screen_salt(&x) ^ 0x2A4D_501E;
    match chance(run, made, salt, b.sure, 0) {
        None => return keep(Verdict::Outside, 0.0),
        Some(p) if p >= 1.0 => return keep(Verdict::Sure, 1.0),
        _ => {}
    }
    let look = fair_copy(run, salt ^ 0xFA1);
    let mut wide: Vec<(f64, Move)> = Vec::new();
    if run.hand.len() <= WIDE {
        for m in candidate_masks(run.hand.len(), run.forced_card()) {
            for k in [MoveKind::Play, MoveKind::Discard] {
                if (k, m) == made || (k == MoveKind::Discard && run.discards_left <= 0) {
                    continue;
                }
                if let Some(p) = chance(run, (k, m), salt, b.screen, 0) {
                    wide.push((p, (k, m)));
                }
            }
        }
        wide.sort_by(|a, b| b.0.total_cmp(&a.0));
    }
    let mut tried: Vec<Move> = wide.into_iter().take(b.kept).map(|w| w.1).collect();
    let best = quick_best(&look);
    for p in options_for(&look) {
        let m = plan_move(&look, p, best);
        let full = (
            m.0,
            if m.0 == MoveKind::Play {
                filled(&look, m.1)
            } else {
                m.1
            },
        );
        for m in [m, full] {
            if m != made && !tried.contains(&m) {
                tried.push(m);
            }
        }
    }
    let second = (salt >> 1).wrapping_add(1 << 20);
    let look_at = |m: Move, half: u64| chance(run, m, second + half * b.look, b.look, b.inner);
    let mut looked: Vec<(f64, Move)> = tried
        .into_iter()
        .filter_map(|m| Some((look_at(m, 0)?, m)))
        .collect();
    looked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let own = (look_at(made, 0).unwrap_or(0.0) + look_at(made, 1).unwrap_or(0.0)) / 2.0;
    let mut top = (own, made);
    for (first, m) in looked.into_iter().take(b.final_k) {
        let p = (first + look_at(m, 1).unwrap_or(0.0)) / 2.0;
        if p > top.0 {
            top = (p, m);
        }
    }
    if top.1 == made {
        return keep(Verdict::Kept, own);
    }
    let third = salt.wrapping_add(1 << 21);
    let (mut a, mut b_wins, mut gained, mut lost) = (0u64, 0u64, 0u64, 0u64);
    for s in 0..b.confirm {
        let x = try_on(run, made, third.wrapping_add(s), b.inner) == Some(true);
        let y = try_on(run, top.1, third.wrapping_add(s), b.inner) == Some(true);
        a += u64::from(x);
        b_wins += u64::from(y);
        gained += u64::from(y && !x);
        lost += u64::from(x && !y);
    }
    let (before, after) = (a as f64 / b.confirm as f64, b_wins as f64 / b.confirm as f64);
    let net = gained as f64 - lost as f64;
    if after - before >= b.margin && net >= b.z * ((gained + lost) as f64).sqrt() {
        Solved {
            verdict: Verdict::Changed,
            mv: top.1,
            before,
            after,
        }
    } else {
        keep(Verdict::Kept, before)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::RunConfig;

    fn at_two_hands(seed: &str) -> Run {
        let mut r = Run::new(RunConfig::at_stake(seed, 8));
        r.select_blind().unwrap();
        while r.hands_left > 2 {
            r.play(&[0]).unwrap();
        }
        r
    }

    /// Two runs that look the same but hold another future get the same answer.
    #[test]
    fn reads_only_the_screen() {
        for seed in ["ABCDEFGH", "X5CHZZ5R", "MFXNOGLI"] {
            let r = at_two_hands(seed);
            let made = (MoveKind::Play, 1);
            let a = solve(&r, made, 2);
            for salt in [7, 8] {
                let b = solve(&fair_copy(&r, salt), made, 2);
                assert_eq!(
                    (a.verdict, a.mv, a.before, a.after),
                    (b.verdict, b.mv, b.before, b.after)
                );
            }
        }
    }

    #[test]
    fn leaves_other_moves_alone() {
        let r = at_two_hands("ABCDEFGH");
        assert_eq!(solve(&r, (MoveKind::Play, 1), 1).verdict, Verdict::Outside);
        assert_eq!(
            solve(&r, (MoveKind::MoveJoker, 0), 2).verdict,
            Verdict::Outside
        );
    }

    #[test]
    fn a_change_is_a_confirmed_gain() {
        let mut changed = 0;
        for seed in [
            "ABCDEFGH", "X5CHZZ5R", "MFXNOGLI", "DW8EVADH", "9Q7ZK9R5", "TESTSEED",
        ] {
            let r = at_two_hands(seed);
            let s = solve(&r, (MoveKind::Play, 1), 2);
            if s.verdict == Verdict::Changed {
                changed += 1;
                assert!(s.after >= s.before + MARGIN);
                assert!(act(&mut r.clone(), s.mv, true));
            }
        }
        assert!(
            changed > 0,
            "one card alone is never the best of two hands left"
        );
    }
}
