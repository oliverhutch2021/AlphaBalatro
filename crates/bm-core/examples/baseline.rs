//! A bot's baseline: it plays fresh-seed runs on every thread and reports as it goes.
//!
//!     cargo run --release -p bm-core --example baseline -- [--bot greedy|teacher] [--runs N] [--seconds S]
//!         [--threads T] [--seed BASE] [--salt K] [--out results/baseline/greedy.json]
//!         [--value-net models/value-1.bin] [--value-weight W] [--record DIR]
//!
//! `greedy` is the simple bot (bots.rs); `teacher` the rule-based one written to teach the network
//! (teacher.rs). `--value-net` gives the teacher a learned value (learned.rs; `--value-weight` scales it).
//!
//! `--record DIR` keeps the bot's training data for the learned value: every position the teacher values
//! between rounds (blind choice, shop, open packs) as the value network's input (sparse, half precision),
//! labelled with how its run ended. Chunks of 250 runs in run order (`chunk-NNNNN-{idx,val,ptr,lab}.npy`
//! and `-runs.json`), then `manifest.json` once every run is in, so the same seeds give the same files.
//! Each chunk also keeps every move of its runs (`-mkind.npy`, `-marg.npy`; `runs.json` gives each run's
//! count), and the manifest says so (`"moves_kept": true`).
//! `--record-moves DIR` keeps every move instead, for the network that learns to play (`make train`): each
//! position's screen input (`observe::encode`), the move kinds it allowed and the bot's move
//! (`-mov.npy`: kind, argument, legal kinds as bits), in the same chunks.
//!
//! `--replay DIR --record NEW` plays the runs of a recording made with `--record` again, each by its own
//! moves (no bot, no search: seconds for a whole round), and records their positions as this code encodes
//! them: a new value input needs no new recording. Each run must end as it was recorded, after the same
//! moves; if one doesn't (the engine's rules changed since), it says which and leaves NEW without a
//! manifest. The manifest keeps how the runs were played (bot, seed base, networks, options).
//!
//! `--offsets` (with `--record` and `--value-net`) also keeps, for every recorded position, the value networks'
//! log-odds of winning as the teacher uses them (`learned::base_logit`), in `chunk-NNNNN-off.npy`: what a residual
//! stake correction learns on top of (`train_value.py --offset`). `--offsets-into DIR --value-net NETS` adds them
//! to a recording made without: its runs are played again by their moves (each must end as recorded, with as many
//! positions), and only `-off.npy` files and `offsets.json` are written into DIR, nothing else touched.
//! `--stake-net NETS` (input layout 3) corrects the value networks' chance by the stake (`learned::StakeMode`):
//! `--stake-mode residual` (the default: networks trained with `--offset`) or `delta`.
//!
//! `--forks DIR` (with `--bot teacher`, usually on a `--replay`) forks decisions as the runs go (`forks.rs`): at a
//! share `--fork-chance` (0.1) of the shops entered and packs opened in antes `--fork-antes` (2-6), the teacher's
//! `--fork-best` (3) best options and doing nothing (and its own choice and the run's move, if others) are each
//! played out to the end by the teacher on `--fork-copies` (6) fair copies that share their seeds across the
//! options (`--fork-play-options light`: the play-outs with that option added, the same for every option). DIR gets the positions the options leave and how each play-out ended, in the recording's chunks
//! (`chunk-NNNNN-{idx,val,ptr,lab}.npy`, `FORK_LABELS`), for `train_value.py --forks`; the report says how often
//! the teacher's own choice was the option that went best and what its choices gave away (`forks`).
//!
//! `--multipliers FILE --at 5,7` writes the multiplier table's line (multipliers.rs, S, lab #33) for each build at the
//! first blind choice of each ante named: power and bench before and after each single change, with the run's ending.
//! `--calibrate FILE` writes one JSON line per run (E1 step 1, lab #27 and #30): at each round's start the value's
//! measured power and its projections three, six and nine rounds on, split by source (`value::calibration`), with what
//! that round then scored; the forecast's dataset. A diagnosis: play is unchanged.
//! `--leaks FILE` writes one JSON line per run with the leak tally (`leaks.rs`, lab #19): what the run did with its
//! seals, consumables, rounds already won, shops and packs, counted move by move; played live, it also notes how each
//! way of finishing a won round fared in `planner::finish_choice`. Play doesn't change: the runs are the same runs.
//!
//! `--force-buy SPEC --force-out FILE` (with `--bot teacher`): the forced-buy forks (lab #20). SPEC names jokers,
//! each optionally with its antes (`Blueprint,Campfire,Mr. Bones@7-8`; antes 2-8 by default; names as the game shows
//! them, case and spaces ignored). Wherever the run passes one that was on sale and affordable (leaves the shop or
//! rerolls with it in the row; or skips it in a Buffoon pack), once per joker and shop, the position is kept; when the
//! run has ended, one kept position per joker (picked by a hash) is forked: the run's own move against taking the joker (after selling the held
//! joker the run would miss least, if the row is full: `teacher::take_joker_anyway`), once held (the game's Eternal
//! sticker put on it in that line, so it can't be sold again: the primary line) and once as the bot then plays it,
//! each line on the same `--force-copies` (2) fair copies played out by the teacher (`forks::forced_fork`, with
//! `--fork-play-options`). SPEC items are `Name[@LO-HI][*COPIES][%SHARE]`: a joker's own copies, and the share of runs
//! whose pass is forked (a cap for the commonest).
//! One JSON line per fork. The forks run after the run, so the run itself is played exactly as without them.
//!
//! `--diagnose OUT.csv` (usually on a `--replay`, with the teacher's networks) writes one row per run about how
//! it went: where it ended and by how much it fell short, its build then, and ante by ante its biggest hand, money
//! and x mult jokers; for a share `--deep-share` (0.25) of the lost runs, the blind they lost is played again from
//! its start by the teacher with `--deep` (4) times the usual samples, to tell a build that couldn't have scored it
//! from play that fell short (`scripts/diagnose.py` reads the table; `--deep 1` is the control, the blind played
//! again at the usual samples, since a second try beats some blinds by luck alone; `--deep 0` plays none again;
//! `--deep-tries K` plays each K times, its own samples each, for the table's `deep_share`: the blind's chance of
//! being beaten at that budget; `deep_won` and the report's `beaten` stay the first try's).
//! A diagnosis, never the bot's play or its training: that replay sees the run's own cards.
//!
//! With `BM_WATCH_DIR` set (the job runner sets it), it writes there for the live viewer:
//! `progress.json` about once a second (runs, runs a second, win rate, final antes, what ended the
//! runs, the jokers bought and held, the hands played, the best runs so far), and runs to replay in
//! `samples/` (a seed and every move; the viewer replays them move by move with the same engine):
//! the best runs so far (`best-*.json`, kept up to date as better runs turn up) and every few seconds a
//! typical one picked at random (`typical-*.json`), and the first 30 runs that rerolled a boss (`reroll-*.json`). Best means: won first, and among wins the biggest
//! single hand; among losses, the furthest blind reached, then how close the run came to its target.
//! The final numbers go to `--out`; for up to 50,000 runs they include `run_stages`, one letter per run in
//! seed order for paired comparisons between bots on the same seeds: the blind the run ended at, `A` (ante
//! 1's small blind) to `X` (ante 8's boss), or `Y` for a win.
//!
//! Seeds come from a fixed sampler (`--seed`), so a rerun plays the same runs. The bot sees only what
//! the screen shows (bots.rs works on fair copies). A run is fixed by its seed, its index (the salt of the bot's
//! own samples), the code and the options, so playing a bot again replays the same runs; `--salt K` draws the bot's
//! samples afresh on the same deals (run i's salt becomes `i | K << 24`; K = 0 is the usual runs).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bm_core::blinds::BlindKind;
use bm_core::bots::greedy_move;
use bm_core::env::{
    apply, learner_kinds_for, legal_kinds, observe_run, position, run_seed, MoveKind,
    POLICY_OBS_LEN,
};
use bm_core::forks::{fork, Fork};
use bm_core::joker_data::{JokerKind, N_JOKERS};
use bm_core::learned::{self, le_bytes, npy_bytes, Rows};
use bm_core::observe::{
    encode, encode_value, screen, OBS_LEN, VALUE_INPUT_VERSION, VALUE_LAYOUTS, VALUE_LEN,
};
use bm_core::packs::PackCard;
use bm_core::poker::HandType;
use bm_core::shop::RowItem;
use bm_core::state::STAKES;
use bm_core::teacher::teacher_move;
use bm_core::{Phase, Run, RunConfig};

const MAX_STEPS: u64 = 3000;
const SAMPLE_EVERY: Duration = Duration::from_secs(3);
const KEEP_TYPICAL: usize = 40;
const KEEP_BEST: usize = 30;
const KEEP_REROLLS: u64 = 30;

/// One run's summary.
#[derive(Default)]
struct RunSummary {
    seed: String,
    won: bool,
    /// Final ante (the ante lost in; 9 for a win).
    end: usize,
    lost_to: &'static str,
    moves: u64,
    blinds_beaten: u64,
    money_end: i64,
    rerolls: u64,
    /// Boss rerolls made (Director's Cut, Retcon).
    boss_rerolls: u64,
    skips: u64,
    packs: u64,
    vouchers: u64,
    refused: bool,
    bought: Vec<JokerKind>,
    held: Vec<JokerKind>,
    hands: [u64; 12],
    /// The biggest single hand of the run (Balatro's "best hand").
    best_hand: f64,
    /// Blinds reached: (ante - 1) * 3 + the blind lost to (0 small, 1 big, 2 boss); 24 for a win.
    stage: u32,
    /// How close the run came to the target of the blind it lost to (1 for a win).
    closeness: f64,
    /// Every move, when this run may become a sample.
    record: Option<Vec<(u8, u64)>>,
    /// One CSV row about how the run ended (`--runs-csv`), for studying where the bot falls short.
    detail: Option<String>,
    /// The positions the teacher valued (`--record`).
    recorded: Option<Recorded>,
    /// `--replay`: the recorded moves ran out before the run ended.
    unfinished: bool,
    /// `--endless`, for a win: blinds beaten after the win before the run was lost (0 to `ENDLESS_DEPTH`; that
    /// many if it reached `ENDLESS_LAST_ANTE`'s end).
    endless: Option<u32>,
    /// `--forks`: the decisions forked, with the step each was at.
    forks: Vec<(u64, Fork)>,
    /// `--diagnose`: the run's row of the table.
    diagnosis: Option<String>,
}

impl RunSummary {
    /// Better runs sort higher: won first; among wins the biggest hand; among losses the furthest
    /// blind, then the closest to its target, then the biggest hand.
    fn key(&self) -> (bool, u32, f64, f64) {
        if self.won {
            (true, self.stage, self.best_hand, self.best_hand)
        } else {
            (false, self.stage, self.closeness, self.best_hand)
        }
    }

    fn better_than(&self, o: &RunSummary) -> bool {
        let (a, b) = (self.key(), o.key());
        (a.0, a.1)
            .cmp(&(b.0, b.1))
            .then(a.2.total_cmp(&b.2))
            .then(a.3.total_cmp(&b.3))
            == std::cmp::Ordering::Greater
    }

    fn result(&self) -> String {
        if self.won {
            format!("won the run, best hand {}", thousands(self.best_hand))
        } else {
            format!(
                "lost at ante {} to {} ({:.0}% of its target)",
                self.end,
                self.lost_to,
                100.0 * self.closeness
            )
        }
    }
}

fn thousands(x: f64) -> String {
    let s = format!("{:.0}", x.max(0.0));
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn blind_name(kind: BlindKind) -> &'static str {
    match kind {
        BlindKind::Small => "Small Blind",
        BlindKind::Big => "Big Blind",
        BlindKind::Boss(b) => b.name(),
    }
}

/// A bot: its move for a run (it sees only the screen and fair copies).
type Bot = fn(&Run, u64) -> (MoveKind, u64);

/// One run by `bot`, start to end.
/// The header of the `--runs-csv` table (one row per run, written by `detail_row`).
const DETAIL_HEADER: &str = "seed,won,ante,lost_to,stage,closeness,money_end,jokers,n_jokers,n_xmult,\
main_hand,main_level,hands_played,rerolls,packs,vouchers,skips,best_hand,deck,hand_size,joker_slots";

fn detail_row(run: &Run, s: &RunSummary) -> String {
    let jokers: Vec<&str> = run.jokers.iter().map(|j| j.kind.name()).collect();
    let n_xmult = run.jokers.iter().filter(|j| j.x_mult > 1.0).count();
    let (main, played) = HandType::ALL
        .iter()
        .map(|&h| (h, run.hand_levels.get(h).played))
        .max_by_key(|&(h, n)| (n, std::cmp::Reverse(h as usize)))
        .unwrap_or((HandType::HighCard, 0));
    format!(
        "{},{},{},{},{},{:.3},{},{},{},{},{},{},{},{},{},{},{},{:.0},{},{},{}",
        s.seed,
        u8::from(s.won),
        s.end,
        s.lost_to,
        s.stage,
        s.closeness,
        run.money,
        jokers.join(";"),
        jokers.len(),
        n_xmult,
        main.name(),
        run.hand_levels.get(main).level,
        played,
        s.rerolls,
        s.packs,
        s.vouchers,
        s.skips,
        s.best_hand,
        run.playing_cards.len(),
        run.hand_size_real,
        run.joker_slots
    )
}

/// `script`: the run's recorded moves (`--replay`), played in place of the bot's.
/// Run `index` of the job, its bot's samples salted by `salt` (the index itself, or with `--salt K` the index and K
/// above it): the index names the run in a diagnosis's table and picks its blinds to play again; the salt only
/// draws samples.
fn play(
    seed: String,
    index: u64,
    salt: u64,
    keep: bool,
    bot: Bot,
    script: Option<&[(u8, u64)]>,
) -> RunSummary {
    bm_core::teacher::new_run();
    let mut cfg = RunConfig::at_stake(&seed, STAKE.load(Ordering::Relaxed));
    cfg.play_on = PLAY_ON.load(Ordering::Relaxed);
    let mut run = Run::new(cfg);
    let mut s = RunSummary {
        record: keep.then(Vec::new),
        recorded: RECORD.load(Ordering::Relaxed).then(Recorded::default),
        ..RunSummary::default()
    };
    let rec_mode = RECORD_MODE.load(Ordering::Relaxed);
    let moves = rec_mode == 2;
    let policy_moves = rec_mode == 3;
    let mut input = Vec::with_capacity(if policy_moves {
        POLICY_OBS_LEN
    } else {
        VALUE_LEN
    });
    let mut high = 0i32;
    let endless = ENDLESS.load(Ordering::Relaxed);
    // `--endless`: the run at its win and what the summary had counted by then (the reports count up to the win).
    let mut at_win: Option<(Run, WinCounts)> = None;
    let forking = FORKS.load(Ordering::Relaxed);
    let diagnose = DIAGNOSE.load(Ordering::Relaxed);
    // `--diagnose`: the run at the start of the blind it is in, its biggest hand in that blind, and ante by ante its
    // biggest hand, its money and its x mult jokers as the ante began.
    let mut diag = diagnose.then(Diagnosis::default);
    let mut leaks = LEAKS_OUT.get().is_some().then(bm_core::leaks::Leaks::new);
    // `--calibrate FILE`: each round's start (ante, blind, the value's power now and its projections) and what the
    // round then scored: (ante, blind, record, round total, best hand).
    type CalibEntry = (i32, usize, String, f64, f64);
    let mut calib: Option<Vec<CalibEntry>> = CALIB_OUT.get().is_some().then(Vec::new);
    // With --calibrate, the shop before each round (S, lab #27): money as it opened, rerolls, jokers, Tarots and
    // other cards bought, packs opened, vouchers, and money as it was left; written into the next round's record.
    let mut shop_open: Option<(i64, [u32; 6])> = None;
    // The value's chance of living through the ante as the shop opened (B, lab #33: the danger before any buy).
    let mut seen_open = String::from("null");
    // `--bench FILE`: the bench's score of the build as each ante from 5 began (its boss known), for the validation.
    let mut bench_at: Vec<(i32, [f64; 4])> = Vec::new();
    // `--multipliers FILE`: the multiplier lines of this run's builds, by ante, written with its ending.
    let mut mult_at: Vec<(i32, String)> = Vec::new();
    // `--offers FILE`: this shop's rows read (by the row's jokers, so a row is read once) and the shops done.
    let mut offer_rows: Vec<String> = Vec::new();
    let mut offer_seen: Vec<Vec<u64>> = Vec::new();
    let mut offer_shops: Vec<String> = Vec::new();
    // `--danger-bench FILE`: the run as it left the shop before each boss of antes 4 to 6 (S, lab #33, A2).
    let mut pre_boss: Option<(i32, Run)> = None;
    let mut shop_done: Option<String> = None;
    let force = FORCE_SPEC.get().filter(|_| FORCE_OUT.get().is_some());
    let mut passed: Vec<Passed> = Vec::new();
    let mut forced_at: std::collections::HashSet<(i32, usize, JokerKind)> = Default::default();
    let mut prev_phase = run.phase;
    let mut step = 0u64;
    while run.phase != Phase::GameOver
        && !run.won
        && step < MAX_STEPS
        && !(at_win.is_some() && run.ante > ENDLESS_LAST_ANTE)
    {
        if let Some(d) = diag.as_mut() {
            d.ante_begins(&run);
        }
        if BENCH_OUT.get().is_some()
            && at_win.is_none()
            && run.phase == Phase::BlindSelect
            && run.ante >= 5
            && run.slots.iter().all(|x| {
                matches!(
                    x,
                    bm_core::blinds::SlotState::Upcoming | bm_core::blinds::SlotState::Select
                )
            })
            && bench_at.last().is_none_or(|b| b.0 != run.ante)
        {
            // On fair copies with their own salt: the run itself is untouched.
            if let Some(sc) = bm_core::bench::ante_score(
                &run,
                run.ante,
                Some(run.boss),
                bm_core::bench::TRIES,
                salt << 20 ^ 0xBE4C ^ run.ante as u64,
            ) {
                bench_at.push((run.ante, sc));
            }
        }
        if MULT_OUT.get().is_some()
            && at_win.is_none()
            && run.phase == Phase::BlindSelect
            && MULT_AT.get().is_some_and(|a| a.contains(&run.ante))
            && run.slots.iter().all(|x| {
                matches!(
                    x,
                    bm_core::blinds::SlotState::Upcoming | bm_core::blinds::SlotState::Select
                )
            })
            && mult_at.last().is_none_or(|b| b.0 != run.ante)
        {
            // On copies with their own salt: the run itself is untouched.
            if let Some(l) = bm_core::multipliers::line(
                &run,
                salt << 20 ^ 0x3017 ^ run.ante as u64,
                bm_core::bench::TRIES,
            ) {
                mult_at.push((run.ante, l));
            }
        }
        if OFFER_OUT.get().is_some() && at_win.is_none() {
            if run.phase == Phase::Shop && (2..=7).contains(&run.ante) {
                let ids: Vec<u64> = run
                    .shop
                    .as_ref()
                    .map(|sh| {
                        sh.row
                            .iter()
                            .map(|r| match &r.item {
                                bm_core::shop::RowItem::Joker(j) => j.sort_id,
                                bm_core::shop::RowItem::Consumable(c) => c.sort_id,
                                bm_core::shop::RowItem::Card(c) => c.sort_id,
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if !ids.is_empty() && !offer_seen.contains(&ids) {
                    offer_seen.push(ids);
                    if let Some(l) =
                        bm_core::multipliers::offer_line(&run, salt << 20 ^ 0x0FFE ^ step)
                    {
                        offer_rows.push(l);
                    }
                }
            } else if prev_phase == Phase::Shop && !offer_seen.is_empty() {
                let held: Vec<String> = run
                    .jokers
                    .iter()
                    .map(|j| format!("\"{}\"", j.kind.name()))
                    .collect();
                offer_shops.push(format!(
                    "{{\"ante\":{},\"rows\":[{}],\"left_with\":[{}],\"money_left\":{}}}",
                    run.ante,
                    offer_rows.join(","),
                    held.join(","),
                    run.money
                ));
                offer_rows.clear();
                offer_seen.clear();
            }
        }
        if forking
            && at_win.is_none()
            && (run.phase == Phase::Shop || run.phase == Phase::Pack)
            && prev_phase != run.phase
            && fork_here(&run, salt, step)
        {
            let made = script.and_then(|m| m.get(step as usize)).map(|&(k, a)| {
                (
                    MoveKind::from_index(i64::from(k)).expect("a recorded move's kind"),
                    a,
                )
            });
            let (best, copies) = (
                FORK_BEST.load(Ordering::Relaxed) as usize,
                FORK_COPIES.load(Ordering::Relaxed) as usize,
            );
            // With `--salt K` the run salt's K lands at bit 36 here, where it mixes with `--fork-salt`: forks never
            // run with a salt today; give one of them a different meaning before they do.
            let fork_salt = (salt << 12 | step) ^ (FORK_SALT.load(Ordering::Relaxed) << 36);
            if let Some(f) = fork(&run, made, fork_salt, best, copies) {
                s.forks.push((step, f));
            }
        }
        prev_phase = run.phase;
        high = high.max(position(&run));
        let keep_this = match s.recorded.as_mut() {
            Some(r)
                if at_win.is_none() && !policy_moves && (moves || learned::values_here(&run)) =>
            {
                if moves {
                    encode(&screen(&run), &mut input);
                } else {
                    encode_value(&screen(&run), &mut input);
                }
                r.rows.push(&input);
                if OFFSETS.load(Ordering::Relaxed) {
                    r.off
                        .push(learned::base_logit(&input).expect("--offsets needs --value-net"));
                }
                r.at.push([
                    step as f32,
                    phase_code(run.phase),
                    run.ante as f32,
                    stage_now(&run),
                ]);
                true
            }
            _ => false,
        };
        let audited = AUDIT_OUT.get().is_some()
            && script.is_none()
            && run.phase == Phase::Shop
            && (AUDIT_LO.load(Ordering::Relaxed)..=AUDIT_HI.load(Ordering::Relaxed))
                .contains(&(run.ante as u64));
        if audited {
            bm_core::teacher::audit_begin();
        }
        let tallied = leaks.is_some() && at_win.is_none();
        if tallied && script.is_none() && run.phase == Phase::Round {
            bm_core::planner::finish_log_begin();
        }
        let (k, a) = match script {
            None => bot(&run, salt << 20 | step),
            Some(m) => match m.get(step as usize) {
                Some(&(k, a)) => (
                    MoveKind::from_index(i64::from(k)).expect("a recorded move's kind"),
                    a,
                ),
                None => {
                    s.unfinished = true;
                    break;
                }
            },
        };
        if audited {
            let notes = bm_core::teacher::audit_take();
            if let Some(out) = AUDIT_OUT.get() {
                use std::io::Write as _;
                let line = audit_line(&run, index, step, (k, a), &notes);
                let mut w = out.lock().unwrap();
                writeln!(w, "{line}").expect("--audit-shops: writing");
            }
        }
        let finish = if tallied {
            bm_core::planner::finish_log_take()
        } else {
            Vec::new()
        };
        let before = tallied.then(|| run.clone());
        if let Some(spec) = force.filter(|_| at_win.is_none()) {
            for (kind, edition, take) in passed_jokers(&run, (k, a), spec) {
                let behind = run
                    .slots
                    .iter()
                    .filter(|x| {
                        matches!(
                            x,
                            bm_core::blinds::SlotState::Defeated
                                | bm_core::blinds::SlotState::Skipped
                        )
                    })
                    .count();
                if forced_at.insert((run.ante, behind, kind)) {
                    passed.push(Passed {
                        run: run.clone(),
                        step,
                        own: (k, a),
                        kind,
                        edition,
                        take,
                    });
                }
            }
        }
        if keep_this && moves {
            let legal = legal_kinds(&run)
                .iter()
                .enumerate()
                .fold(0i64, |m, (i, &ok)| m | (i64::from(ok) << i));
            if let Some(r) = s.recorded.as_mut() {
                r.moves.push([k as i64, a as i64, legal]);
            }
        } else if policy_moves && at_win.is_none() {
            let lk = learner_kinds_for(&run, true, false);
            let n_legal = lk.iter().filter(|&&ok| ok).count();
            if lk[k as usize] && n_legal > 1 {
                if let Some(r) = s.recorded.as_mut() {
                    input.clear();
                    observe_run(&run, high, true, &mut input);
                    r.rows.push(&input);
                    r.at.push([
                        step as f32,
                        phase_code(run.phase),
                        run.ante as f32,
                        stage_now(&run),
                    ]);
                    let legal = lk
                        .iter()
                        .enumerate()
                        .fold(0i64, |m, (i, &ok)| m | (i64::from(ok) << i));
                    r.moves.push([k as i64, a as i64, legal]);
                }
            }
        }
        match k {
            MoveKind::Buy | MoveKind::BuyAndUse => {
                if let Some(slot) = run.shop.as_ref().and_then(|sh| sh.row.get(a as usize)) {
                    if let RowItem::Joker(j) = &slot.item {
                        s.bought.push(j.kind);
                    }
                }
            }
            MoveKind::PackChoose => {
                if let Some(PackCard::Joker(j)) = run
                    .pack
                    .as_ref()
                    .and_then(|p| p.cards.get((a & 0xFF) as usize))
                {
                    s.bought.push(j.kind);
                }
            }
            MoveKind::Reroll => s.rerolls += 1,
            MoveKind::RerollBoss => s.boss_rerolls += 1,
            MoveKind::SkipBlind => s.skips += 1,
            MoveKind::OpenBooster => s.packs += 1,
            MoveKind::RedeemVoucher => s.vouchers += 1,
            MoveKind::CashOut => {
                s.blinds_beaten += 1;
                if let Some(d) = diag.as_mut() {
                    d.blind_beaten();
                }
            }
            _ => {}
        }
        if DANGER_OUT.get().is_some()
            && at_win.is_none()
            && run.phase == Phase::Shop
            && k == MoveKind::LeaveShop
            && (4..=6).contains(&run.ante)
            && bm_core::value::blinds_left_this_ante(&run) == 1
        {
            pre_boss = Some((run.ante, run.clone()));
        }
        if calib.is_some() && run.phase == Phase::Shop {
            if shop_open.is_none() {
                seen_open = bm_core::value::ante_chances(
                    &run,
                    salt << 20 ^ step ^ 0x09E,
                    bm_core::value::SAMPLES,
                )
                .map_or("null".to_string(), |(ps, prod)| {
                    let ps: Vec<String> = ps.iter().map(|p| format!("{p:.4}")).collect();
                    format!("{{\"chances\":[{}],\"survive\":{prod:.4}}}", ps.join(","))
                });
            }
            let (_, n) = shop_open.get_or_insert((run.money, [0; 6]));
            let row = run
                .shop
                .as_ref()
                .and_then(|sh| sh.row.get(a as usize))
                .map(|r| &r.item);
            match k {
                MoveKind::Reroll => n[0] += 1,
                MoveKind::Buy | MoveKind::BuyAndUse => match row {
                    Some(bm_core::shop::RowItem::Joker(_)) => n[1] += 1,
                    Some(bm_core::shop::RowItem::Consumable(c))
                        if c.kind.set() == bm_core::content::ConsumableSet::Tarot =>
                    {
                        n[2] += 1
                    }
                    _ => n[3] += 1,
                },
                MoveKind::OpenBooster => n[4] += 1,
                MoveKind::RedeemVoucher => n[5] += 1,
                MoveKind::LeaveShop => {
                    let (open, n) = shop_open.take().unwrap_or((run.money, [0; 6]));
                    // What the value saw as the shop closed (S, lab #33): its chance of beating each blind left in
                    // this ante, and their product. On fair copies with their own salt; play is unchanged.
                    let seen = bm_core::value::ante_chances(
                        &run,
                        salt << 20 ^ step ^ 0x5EE,
                        bm_core::value::SAMPLES,
                    )
                    .map_or("null".to_string(), |(ps, prod)| {
                        let ps: Vec<String> = ps.iter().map(|p| format!("{p:.4}")).collect();
                        format!("{{\"chances\":[{}],\"survive\":{prod:.4}}}", ps.join(","))
                    });
                    shop_done = Some(format!(
                        "{{\"money_open\":{open},\"money_left\":{},\"rerolls\":{},\"jokers\":{},\"tarots\":{},\"other\":{},\"packs\":{},\"vouchers\":{},\"seen_open\":{seen_open},\"seen\":{seen}}}",
                        run.money, n[0], n[1], n[2], n[3], n[4], n[5]
                    ));
                }
                _ => {}
            }
        }
        let chips_before = run.round_chips;
        if let Err(why) = bm_core::run::live(|| apply(&mut run, k, a)) {
            // Never expected: the bots only make legal moves (tested). Say which, for a fix.
            eprintln!(
                "refused: seed {seed}, move {step}: {k:?} {a:#x} in {:?}: {}",
                run.phase, why.0
            );
            s.refused = true;
            break;
        }
        if let (Some(l), Some(b)) = (leaks.as_mut(), before.as_ref()) {
            l.observe(b, (k, a), &run, &finish);
        }
        if k == MoveKind::Play {
            if let Some(h) = run.last_hand {
                s.hands[h as usize] += 1;
            }
            let scored = if run.round_chips >= chips_before {
                run.round_chips - chips_before
            } else {
                run.round_chips
            };
            s.best_hand = s.best_hand.max(scored);
            if let Some(last) = calib.as_mut().and_then(|c| c.last_mut()) {
                last.3 = run.round_chips.max(last.3);
                last.4 = last.4.max(scored);
            }
            if let Some(d) = diag.as_mut() {
                d.hand_scored(&run, scored);
            }
        }
        if k == MoveKind::SelectBlind && run.phase == Phase::Round {
            if let Some(d) = diag.as_mut() {
                d.blind_begins(&run);
            }
            if let Some(c) = calib.as_mut().filter(|_| at_win.is_none()) {
                let slot = run.blind.as_ref().map_or(0, |b| match b.kind {
                    BlindKind::Small => 0,
                    BlindKind::Big => 1,
                    BlindKind::Boss(_) => 2,
                });
                // Its own salt, on fair copies: the run and its decisions are untouched.
                let rec =
                    bm_core::value::calibration(&run, salt << 20 ^ step ^ 0xCA1B, CALIB_SAMPLES)
                        .unwrap_or_else(|| "null".into());
                // With --play-on: the blinds lost before this one (a lost round shows as the next count up).
                let rec = if run.cfg.play_on && rec.starts_with('{') {
                    rec.replacen('{', &format!("{{\"lost_before\":{},", run.played_on), 1)
                } else {
                    rec
                };
                let rec = match shop_done.take() {
                    Some(sh) if rec.starts_with('{') => {
                        rec.replacen('{', &format!("{{\"shop_before\":{sh},"), 1)
                    }
                    _ => rec,
                };
                // The boss being played (S, lab #33: kills per appearance by boss at antes 4 to 6).
                let rec = match run.blind.as_ref().and_then(|b| b.boss()) {
                    Some(b) if rec.starts_with('{') => {
                        rec.replacen('{', &format!("{{\"boss\":\"{}\",", b.name()), 1)
                    }
                    _ => rec,
                };
                c.push((run.ante, slot, rec, 0.0, 0.0));
            }
        }
        if let Some(r) = s.record.as_mut() {
            r.push((k as u8, a));
        }
        step += 1;
        if endless && run.won && at_win.is_none() {
            // Played on: the win is kept as it stands, the run aims for the next showdown ante.
            at_win = Some((run.clone(), WinCounts::of(&s)));
            run.won = false;
            run.win_ante = ENDLESS_WIN_ANTE;
        }
    }
    s.seed = seed;
    s.moves = step;
    if let Some((won_run, counts)) = at_win {
        s.endless = Some(endless_depth(&run));
        counts.restore(&mut s);
        run = won_run;
    }
    s.won = run.won;
    s.end = if run.won {
        9
    } else {
        run.ante.clamp(1, 8) as usize
    };
    s.lost_to = if run.won {
        ""
    } else {
        run.blind.as_ref().map_or("unknown", |b| blind_name(b.kind))
    };
    if run.won {
        s.stage = 24;
        s.closeness = 1.0;
    } else {
        let slot = run.blind.as_ref().map_or(0, |b| match b.kind {
            BlindKind::Small => 0,
            BlindKind::Big => 1,
            BlindKind::Boss(_) => 2,
        });
        s.stage = (run.ante.clamp(1, 8) as u32 - 1) * 3 + slot;
        s.closeness = run.blind.as_ref().map_or(0.0, |b| {
            if b.chips > 0.0 {
                (run.round_chips / b.chips).clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
    }
    s.money_end = run.money;
    if let (Some(l), Some(out)) = (leaks.as_ref(), LEAKS_OUT.get()) {
        if !s.refused && !s.unfinished {
            use std::io::Write as _;
            let line = format!(
                "{{\"seed\":{},\"run\":{index},\"won\":{},\"stage\":{},\"tally\":{}}}",
                esc(&s.seed),
                s.won,
                s.stage,
                l.json()
            );
            writeln!(out.lock().unwrap(), "{line}").expect("--leaks: writing");
        }
    }
    if let (Some(out), Some((ante, shop))) = (DANGER_OUT.get(), pre_boss.as_ref()) {
        // Lost at that boss, with $10 or more as the shop closed: the ceiling of spending it (3 fair sample shops).
        let at_boss =
            !run.won && run.ante == *ante && run.blind.as_ref().is_some_and(|b| b.boss().is_some());
        if at_boss && shop.money >= 10 && !s.refused && !s.unfinished {
            use std::io::Write as _;
            let tries: Vec<(f64, f64)> = (0..3u64)
                .filter_map(|t| {
                    bm_core::bench::spend_for_boss(shop, *ante, shop.boss, salt << 20 ^ 0xDA4 ^ t)
                })
                .collect();
            if !tries.is_empty() {
                let before = tries[0].0;
                let after: Vec<String> = tries.iter().map(|t| format!("{:.4}", t.1)).collect();
                let mean = tries.iter().map(|t| t.1).sum::<f64>() / tries.len() as f64;
                let line = format!(
                    "{{\"seed\":{},\"run\":{index},\"ante\":{ante},\"boss\":\"{}\",\"money\":{},\"before\":{before:.4},\"after\":[{}],\"after_mean\":{mean:.4}}}",
                    esc(&s.seed),
                    shop.boss.name(),
                    shop.money,
                    after.join(",")
                );
                writeln!(out.lock().unwrap(), "{line}").expect("--danger-bench: writing");
            }
        }
    }
    if let Some(out) = OFFER_OUT.get().filter(|_| !s.refused && !s.unfinished) {
        use std::io::Write as _;
        let line = format!(
            "{{\"seed\":{},\"run\":{index},\"won\":{},\"end_ante\":{},\"shops\":[{}]}}",
            esc(&s.seed),
            run.won,
            run.ante,
            offer_shops.join(",")
        );
        writeln!(out.lock().unwrap(), "{line}").expect("--offers: writing");
    }
    if let Some(out) = MULT_OUT.get().filter(|_| !s.refused && !s.unfinished) {
        use std::io::Write as _;
        let mut out = out.lock().unwrap();
        for (a, l) in &mult_at {
            // The line's own object, opened with the seed and how the run went on from this ante.
            let line = format!(
                "{{\"seed\":{},\"run\":{index},\"won\":{},\"end_ante\":{},\"cleared\":{},{}",
                esc(&s.seed),
                run.won,
                run.ante,
                run.won || run.ante > *a,
                &l[1..]
            );
            writeln!(out, "{line}").expect("--multipliers: writing");
        }
    }
    if let Some(out) = BENCH_OUT.get().filter(|_| !s.refused && !s.unfinished) {
        use std::io::Write as _;
        let f = |x: &[f64; 4]| format!("[{:.4},{:.4},{:.4},{:.4}]", x[0], x[1], x[2], x[3]);
        let entered: Vec<String> = bench_at
            .iter()
            .map(|(a, sc)| {
                format!(
                    "{{\"ante\":{a},\"score\":{},\"cleared\":{}}}",
                    f(sc),
                    run.won || run.ante > *a
                )
            })
            .collect();
        // The final build, frozen, at antes 5 to 8 (each boss the ante can hold, averaged).
        let finals: Vec<String> = (5..=8)
            .filter_map(|a| {
                bm_core::bench::ante_score(
                    &run,
                    a,
                    None,
                    bm_core::bench::TRIES,
                    salt << 20 ^ 0xF1A1 ^ a as u64,
                )
                .map(|sc| format!("\"{a}\":{}", f(&sc)))
            })
            .collect();
        let jokers: Vec<String> = run
            .jokers
            .iter()
            .map(|j| format!("\"{}\"", j.kind.name()))
            .collect();
        let line = format!(
            "{{\"seed\":{},\"run\":{index},\"won\":{},\"end_ante\":{},\"entered\":[{}],\"final\":{{{}}},\"jokers\":[{}]}}",
            esc(&s.seed),
            run.won,
            run.ante,
            entered.join(","),
            finals.join(","),
            jokers.join(",")
        );
        writeln!(out.lock().unwrap(), "{line}").expect("--bench: writing");
    }
    if let (Some(c), Some(out)) = (calib.as_ref(), CALIB_OUT.get()) {
        if !s.refused && !s.unfinished {
            use std::io::Write as _;
            let rounds: Vec<String> = c
                .iter()
                .map(|(ante, slot, rec, total, best)| {
                    format!("{{\"ante\":{ante},\"blind\":{slot},\"round_total\":{total:.1},\"best_hand\":{best:.1},\"at_start\":{rec}}}")
                })
                .collect();
            let line = format!(
                "{{\"seed\":{},\"run\":{index},\"won\":{},\"stage\":{},\"rounds\":[{}]}}",
                esc(&s.seed),
                s.won,
                s.stage,
                rounds.join(",")
            );
            writeln!(out.lock().unwrap(), "{line}").expect("--calibrate: writing");
        }
    }
    if !passed.is_empty() {
        force_forks(&s.seed, index, salt, passed);
    }
    s.held = run.jokers.iter().map(|j| j.kind).collect();
    if DETAIL.load(Ordering::Relaxed) {
        s.detail = Some(detail_row(&run, &s));
    }
    // A replay that went another way (a move refused, the script run out) gets no row: it would be left out of the
    // diagnosis anyway, and its lost blind needn't be played again with deeper search.
    if let Some(d) = diag.filter(|_| !s.refused && !s.unfinished) {
        s.diagnosis = Some(d.row(&run, &s, index, salt));
    }
    s
}

/// Whether to fork the decision at this step of this run (`--fork-chance`): by a hash, so a run forks the same
/// decisions on any thread.
fn fork_here(run: &Run, salt: u64, step: u64) -> bool {
    let (lo, hi) = (
        FORK_ANTE_LO.load(Ordering::Relaxed),
        FORK_ANTE_HI.load(Ordering::Relaxed),
    );
    if run.ante < i32::from(lo) || run.ante > i32::from(hi) {
        return false;
    }
    let h = (salt.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ step.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ FORK_SALT
            .load(Ordering::Relaxed)
            .wrapping_mul(0x94D0_49BB_1331_11EB))
    .rotate_left(23)
    .wrapping_mul(0xD6E8_FEB8_6659_FD93);
    (h % 1_000_000) < FORK_CHANCE_PPM.load(Ordering::Relaxed)
}

/// `--diagnose`: what a run's row of the table is built from as the run goes.
#[derive(Default)]
struct Diagnosis {
    /// The run as the blind it is in began (the blind it loses is played again from here, `--deep`).
    blind_start: Option<Run>,
    /// The biggest hand of the blind it is in.
    blind_best: f64,
    /// By ante (1 to 8): the biggest hand, and money, x mult jokers and jokers as the ante began.
    ante_best: [f64; 9],
    ante_money: [i64; 9],
    ante_xmult: [u8; 9],
    ante_jokers: [u8; 9],
    seen_ante: i32,
    /// The hand type of the biggest hand in the blind it is in, and how many blinds each hand type cleared as
    /// the blind's biggest hand (the scoring hands, not the throwaway plays).
    blind_best_hand: Option<HandType>,
    win_hands: [u32; 12],
    /// The hand type of the run's biggest hand.
    best_hand_type: Option<HandType>,
    best_hand: f64,
}

/// Jokers whose x mult is above one now (a scaling joker counts once it has grown).
fn xmult_jokers(run: &Run) -> usize {
    run.jokers.iter().filter(|j| j.x_mult > 1.0).count()
}

impl Diagnosis {
    fn ante_begins(&mut self, run: &Run) {
        if run.ante > self.seen_ante && (1..=8).contains(&run.ante) {
            self.seen_ante = run.ante;
            let a = run.ante as usize;
            self.ante_money[a] = run.money;
            self.ante_xmult[a] = xmult_jokers(run) as u8;
            self.ante_jokers[a] = run.jokers.len() as u8;
        }
    }

    fn blind_begins(&mut self, run: &Run) {
        self.blind_start = Some(run.clone());
        self.blind_best = 0.0;
        self.blind_best_hand = None;
    }

    fn hand_scored(&mut self, run: &Run, scored: f64) {
        if scored >= self.blind_best {
            self.blind_best = scored;
            self.blind_best_hand = run.last_hand;
        }
        if scored >= self.best_hand {
            self.best_hand = scored;
            self.best_hand_type = run.last_hand;
        }
        if (1..=8).contains(&run.ante) {
            let a = run.ante as usize;
            self.ante_best[a] = self.ante_best[a].max(scored);
        }
    }

    /// The blind was beaten: its biggest hand's type cleared it.
    fn blind_beaten(&mut self) {
        if let Some(h) = self.blind_best_hand {
            self.win_hands[h as usize] += 1;
        }
    }

    /// The lost blind played again from its start by the teacher with `DEEP` times the usual samples (the run's
    /// own cards: a diagnosis of the play, never the bot's play): whether it beat the blind, and its biggest hand.
    /// `--deep 1` is the control: the same blind played again at the usual samples, with fresh samples, so the
    /// share deeper play beats can be set against the share a second try beats by luck alone. Try `t` plays with
    /// its own samples; try 0's are those a single try always had, so an older table plays again the same.
    fn deep(&self, salt: u64, t: u64) -> Option<(bool, f64)> {
        let x = DEEP_X.load(Ordering::Relaxed) as f64 / 100.0;
        let start = self.blind_start.as_ref()?;
        if x < 1.0 {
            return None;
        }
        let salt = salt ^ t.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let s = bm_core::value::scales();
        let scaled = bm_core::value::Scales {
            full: s.full * x,
            quick: s.quick * x,
            looks: s.looks * x,
            rounds: s.rounds * x,
        };
        bm_core::value::with_scales(scaled, || {
            bm_core::teacher::new_run();
            let mut run = start.clone();
            let mut best = 0.0f64;
            let mut step = 0u64;
            while run.phase == Phase::Round && step < 400 {
                let (k, a) = teacher_move(&run, (salt ^ 0xDEE9) << 20 | step);
                let before = run.round_chips;
                if apply(&mut run, k, a).is_err() {
                    break;
                }
                if k == MoveKind::Play {
                    let scored = if run.round_chips >= before {
                        run.round_chips - before
                    } else {
                        run.round_chips
                    };
                    best = best.max(scored);
                }
                step += 1;
            }
            bm_core::teacher::new_run();
            Some((
                run.phase != Phase::GameOver && run.phase != Phase::Round,
                best,
            ))
        })
    }

    fn row(&self, run: &Run, s: &RunSummary, run_index: u64, salt: u64) -> String {
        let needed = run.blind.as_ref().map_or(0.0, |b| b.chips);
        let (main, _) = HandType::ALL
            .iter()
            .map(|&h| (h, run.hand_levels.get(h).played))
            .max_by_key(|&(h, n)| (n, std::cmp::Reverse(h as usize)))
            .unwrap_or((HandType::HighCard, 0));
        let xmult_total: f64 = run
            .jokers
            .iter()
            .filter(|j| j.x_mult > 1.0)
            .map(|j| j.x_mult)
            .product();
        // The row and the choice of blinds played again follow the run's index alone, so a table at another
        // `--salt` pairs with it run by run (diagnose.py); the salt draws only the tries' samples.
        let deep = if s.won {
            None
        } else {
            let share = DEEP_SHARE_PPM.load(Ordering::Relaxed);
            let h = run_index
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left(31)
                % 1_000_000;
            (h < share).then(|| self.deep(salt, 0)).flatten()
        };
        // `--deep-tries K`: the share of K tries that beat the blind (try 0 is `deep`'s), a blind's chance of being
        // beaten at that budget rather than one try's luck.
        let tries = DEEP_TRIES.load(Ordering::Relaxed).max(1);
        let deep_share = deep.map(|(w, _)| {
            let more = (1..tries).filter(|&t| self.deep(salt, t).is_some_and(|(w, _)| w));
            (u64::from(w) + more.count() as u64) as f64 / tries as f64
        });
        let by_ante = |f: &dyn Fn(usize) -> String| (1..=8).map(f).collect::<Vec<_>>().join(",");
        // The hand type that cleared most blinds as the blind's biggest hand (ties to the higher type).
        let (win_hand, win_blinds) = HandType::ALL
            .iter()
            .map(|&h| (h, self.win_hands[h as usize]))
            .max_by_key(|&(h, n)| (n, h as usize))
            .unwrap_or((HandType::HighCard, 0));
        let jokers: Vec<&str> = run.jokers.iter().map(|j| j.kind.name()).collect();
        format!(
            "{},{},{},{},{},{},{:.3},{:.0},{:.0},{:.0},{},{},{},{},{},{:.3},{},{},{},{},{:.0},{},{},{},{},{},{},{},{},{},{},{:.4},{},{},{:.0}",
            s.seed,
            run_index,
            u8::from(s.won),
            s.end,
            s.lost_to,
            s.stage,
            s.closeness,
            needed,
            run.round_chips,
            self.blind_best,
            run.hands_left,
            run.discards_left,
            run.money,
            run.jokers.len(),
            xmult_jokers(run),
            xmult_total,
            main.name(),
            run.hand_levels.get(main).level,
            run.playing_cards.len(),
            run.hand_size_real,
            s.best_hand,
            by_ante(&|a| format!("{:.0}", self.ante_best[a])),
            by_ante(&|a| self.ante_money[a].to_string()),
            by_ante(&|a| self.ante_xmult[a].to_string()),
            by_ante(&|a| self.ante_jokers[a].to_string()),
            win_hand.name(),
            win_blinds,
            run.hand_levels.get(win_hand).level,
            self.best_hand_type.map_or("", |h| h.name()),
            jokers.join(";"),
            run.vouchers.iter().filter(|&&v| v).count(),
            deep_share.unwrap_or(-1.0),
            deep.map_or("-1".to_string(), |(w, _)| u8::from(w).to_string()),
            deep.map_or(-1.0, |(_, b)| b),
            needed
        )
    }
}

/// The header of `--diagnose`'s table (`Diagnosis::row`).
const DIAGNOSIS_HEADER: &str = "seed,run,won,ante,lost_to,stage,closeness,needed,scored,blind_best,hands_left,\
discards_left,money_end,n_jokers,n_xmult,xmult_total,main_hand,main_level,deck,hand_size,best_hand,\
ante_best_1,ante_best_2,ante_best_3,ante_best_4,ante_best_5,ante_best_6,ante_best_7,ante_best_8,\
ante_money_1,ante_money_2,ante_money_3,ante_money_4,ante_money_5,ante_money_6,ante_money_7,ante_money_8,\
ante_xmult_1,ante_xmult_2,ante_xmult_3,ante_xmult_4,ante_xmult_5,ante_xmult_6,ante_xmult_7,ante_xmult_8,\
ante_jokers_1,ante_jokers_2,ante_jokers_3,ante_jokers_4,ante_jokers_5,ante_jokers_6,ante_jokers_7,ante_jokers_8,\
win_hand,win_hand_blinds,win_hand_level,best_hand_type,jokers,vouchers,deep_share,deep_won,deep_best,deep_needed";

/// What a run's summary had counted when it won, so an endless run's reports count only up to its win.
struct WinCounts {
    blinds_beaten: u64,
    rerolls: u64,
    skips: u64,
    packs: u64,
    vouchers: u64,
    bought: usize,
    hands: [u64; 12],
    best_hand: f64,
}

impl WinCounts {
    fn of(s: &RunSummary) -> WinCounts {
        WinCounts {
            blinds_beaten: s.blinds_beaten,
            rerolls: s.rerolls,
            skips: s.skips,
            packs: s.packs,
            vouchers: s.vouchers,
            bought: s.bought.len(),
            hands: s.hands,
            best_hand: s.best_hand,
        }
    }

    fn restore(self, s: &mut RunSummary) {
        s.blinds_beaten = self.blinds_beaten;
        s.rerolls = self.rerolls;
        s.skips = self.skips;
        s.packs = self.packs;
        s.vouchers = self.vouchers;
        s.bought.truncate(self.bought);
        s.hands = self.hands;
        s.best_hand = self.best_hand;
    }
}

/// How far an endless run got after its win: the blinds it beat from ante 9 on (the one it lost at not counted),
/// or all of them through `ENDLESS_LAST_ANTE`.
fn endless_depth(run: &Run) -> u32 {
    if run.ante > ENDLESS_LAST_ANTE {
        return ENDLESS_DEPTH;
    }
    let ante = (run.ante.max(9) - 9) as u32 * 3;
    let here = if run.phase == Phase::GameOver {
        run.blind.as_ref().map_or(0, |b| match b.kind {
            BlindKind::Small => 0,
            BlindKind::Big => 1,
            BlindKind::Boss(_) => 2,
        })
    } else {
        learned::blinds_behind(run) as u32 % 3
    };
    (ante + here).min(ENDLESS_DEPTH)
}

/// Whether runs keep a `--runs-csv` row.
static DETAIL: AtomicBool = AtomicBool::new(false);
/// `--audit-shops FILE`: each shop decision of the antes `--audit-antes LO-HI` (6-8) as a JSON line: the shop, the
/// money, and what the teacher noted (`teacher::audit_begin`): every option's quick value, the reroll's samples
/// and cost, the finalists' full values and the move chosen. Play doesn't change.
static AUDIT_OUT: std::sync::OnceLock<Mutex<std::io::BufWriter<std::fs::File>>> =
    std::sync::OnceLock::new();
static AUDIT_LO: AtomicU64 = AtomicU64::new(6);
static AUDIT_HI: AtomicU64 = AtomicU64::new(8);
/// `--leaks FILE`: one leak tally line per run (leaks.rs).
static LEAKS_OUT: std::sync::OnceLock<Mutex<std::io::BufWriter<std::fs::File>>> =
    std::sync::OnceLock::new();
/// `--bench FILE`: one line per run: the bench's score of the build as each ante from 5 began and whether the run
/// cleared it, and the final build's score at antes 5 to 8 (bench.rs; the bench's validation, lab #33).
static BENCH_OUT: std::sync::OnceLock<Mutex<std::io::BufWriter<std::fs::File>>> =
    std::sync::OnceLock::new();
/// `--danger-bench FILE`: for each run lost at the boss of ante 4, 5 or 6 holding $10 or more as the shop before it
/// closed, the boss's chance as it was and after spending that money in fair copies of the shop (bench::spend_for_boss).
static DANGER_OUT: std::sync::OnceLock<Mutex<std::io::BufWriter<std::fs::File>>> =
    std::sync::OnceLock::new();
/// `--multipliers FILE --at 5,7` (S, lab #33): the multiplier table's line (multipliers::line) for each build at the
/// first blind choice of each ante named, with how the run ended; the run itself plays on untouched.
static MULT_OUT: std::sync::OnceLock<Mutex<std::io::BufWriter<std::fs::File>>> =
    std::sync::OnceLock::new();
static MULT_AT: std::sync::OnceLock<Vec<i32>> = std::sync::OnceLock::new();
/// `--offers FILE` (S and B, lab #33: offered and passed): every shop row the run sees at antes 2 to 7 (each new row:
/// the shop's first look and after each reroll), each joker on offer read as a multiplier on the build's power, and
/// what the run held when it left that shop; one line per shop.
static OFFER_OUT: std::sync::OnceLock<Mutex<std::io::BufWriter<std::fs::File>>> =
    std::sync::OnceLock::new();
/// `--calibrate FILE`: one line per run, each round's start with the value's power and projections (value::calibration)
/// and what that round scored.
static CALIB_OUT: std::sync::OnceLock<Mutex<std::io::BufWriter<std::fs::File>>> =
    std::sync::OnceLock::new();
/// Sample rounds behind each calibration record (twice the value's usual, for a steadier measure).
const CALIB_SAMPLES: usize = 12;
/// `--force-buy SPEC --force-out FILE`: the jokers forced (each with its antes) and where the forks go.
static FORCE_SPEC: std::sync::OnceLock<Vec<Forced>> = std::sync::OnceLock::new();
static FORCE_OUT: std::sync::OnceLock<Mutex<std::io::BufWriter<std::fs::File>>> =
    std::sync::OnceLock::new();
static FORCE_COPIES: AtomicU64 = AtomicU64::new(2);

/// A joker named in `--force-buy`: its antes, its copies (None: `--force-copies`) and the share of runs whose pass
/// is forked, in percent (a cap for the commonest, by a hash).
#[derive(Clone, Copy, Debug)]
struct Forced {
    kind: JokerKind,
    lo: i32,
    hi: i32,
    copies: Option<usize>,
    share: u64,
}

/// A position where the run passed a named joker, kept for its fork after the run.
struct Passed {
    run: Run,
    step: u64,
    own: (MoveKind, u64),
    kind: JokerKind,
    edition: bm_core::card::Edition,
    take: (MoveKind, u64),
}

/// A joker named in `--force-buy`: case, spaces, dots and dashes ignored.
fn joker_by_name(name: &str) -> Option<JokerKind> {
    let norm = |x: &str| {
        x.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    let want = norm(name);
    JokerKind::ALL
        .iter()
        .copied()
        .find(|k| norm(k.name()) == want)
}

/// `--force-buy SPEC`: comma-separated `Name[@LO-HI][*COPIES][%SHARE]` (antes 2-8, `--force-copies`, 100% by
/// default), e.g. `Photograph%60,Blueprint*4,Mr. Bones@7-8*4`.
fn force_spec(spec: &str) -> Vec<Forced> {
    spec.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|item| {
            let (item, share) = item.split_once('%').unwrap_or((item, "100"));
            let (item, copies) = match item.split_once('*') {
                Some((a, c)) => (a, Some(c.trim().parse().expect("--force-buy: copies"))),
                None => (item, None),
            };
            let (name, antes) = item.split_once('@').unwrap_or((item, "2-8"));
            let kind = joker_by_name(name.trim())
                .unwrap_or_else(|| panic!("--force-buy: no joker called {name:?}"));
            let (lo, hi) = antes.split_once('-').expect("--force-buy: antes as LO-HI");
            let share: u64 = share.trim().parse().expect("--force-buy: share in percent");
            assert!((1..=100).contains(&share), "--force-buy: share 1-100");
            Forced {
                kind,
                lo: lo.trim().parse().expect("--force-buy: ante"),
                hi: hi.trim().parse().expect("--force-buy: ante"),
                copies,
                share,
            }
        })
        .collect()
}

/// The named jokers the move passes: on sale in the shop the run leaves or rerolls (affordable, counting what
/// selling a held joker would bring when the row is full), or in a Buffoon pack it skips or takes something
/// else from. Each with the move that would take it.
fn passed_jokers(
    run: &Run,
    mv: (MoveKind, u64),
    spec: &[Forced],
) -> Vec<(JokerKind, bm_core::card::Edition, (MoveKind, u64))> {
    let named = |k: JokerKind| {
        spec.iter()
            .any(|f| f.kind == k && (f.lo..=f.hi).contains(&run.ante))
    };
    let mut out = Vec::new();
    match (run.phase, mv.0) {
        (Phase::Shop, MoveKind::LeaveShop | MoveKind::Reroll) => {
            let Some(shop) = run.shop.as_ref() else {
                return out;
            };
            let sale = run
                .jokers
                .iter()
                .filter(|j| !j.eternal)
                .map(|j| j.sell_cost)
                .max()
                .unwrap_or(0);
            for (i, slot) in shop.row.iter().enumerate() {
                if let RowItem::Joker(j) = &slot.item {
                    let room = run.jokers.len() as i32
                        + i32::from(j.edition != bm_core::card::Edition::Negative)
                        <= run.joker_slots;
                    let money = run.spendable() + if room { 0 } else { sale };
                    if named(j.kind) && (slot.cost <= 0 || slot.cost <= money) {
                        out.push((j.kind, j.edition, (MoveKind::Buy, i as u64)));
                    }
                }
            }
        }
        (Phase::Pack, MoveKind::PackChoose | MoveKind::PackSkip) => {
            let Some(p) = run.pack.as_ref() else {
                return out;
            };
            for (i, c) in p.cards.iter().enumerate() {
                if let PackCard::Joker(j) = c {
                    let taken = mv.0 == MoveKind::PackChoose && (mv.1 & 0xFF) as usize == i;
                    if named(j.kind) && !taken {
                        out.push((j.kind, j.edition, (MoveKind::PackChoose, i as u64)));
                    }
                }
            }
        }
        _ => {}
    }
    out
}

/// A fork's salt: from the run, its salt, the step and the joker, so a run forks the same way on any thread.
fn force_salt(index: u64, salt: u64, step: u64, kind: JokerKind) -> u64 {
    let mut z = index ^ salt.rotate_left(17) ^ step << 32 ^ (kind as u64) << 52 ^ 0xF0C3_D00B;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) & ((1 << 36) - 1)
}

/// Fork the kept positions (after the run), one per joker, picked among that joker's passes in the run by a hash
/// (the run's passes of one joker are alike, and one each keeps the forks' states independent): its own move
/// against taking the joker. One JSON line each, with how many passes it was picked from.
fn force_forks(seed: &str, index: u64, salt: u64, passed: Vec<Passed>) {
    use std::io::Write as _;
    let Some(out) = FORCE_OUT.get() else {
        return;
    };
    let mut by_kind: BTreeMap<u16, Vec<Passed>> = BTreeMap::new();
    for p in passed {
        by_kind.entry(p.kind as u16).or_default().push(p);
    }
    let spec = FORCE_SPEC.get().map_or(&[][..], Vec::as_slice);
    let rule = |k: JokerKind| spec.iter().find(|f| f.kind == k).copied();
    let passed: Vec<(Passed, usize)> = by_kind
        .into_values()
        .filter(|v| {
            // The share of runs forked for this joker (a cap for the commonest), by a hash of its own.
            let share = rule(v[0].kind).map_or(100, |f| f.share);
            force_salt(index, salt, 1, v[0].kind) % 100 < share
        })
        .map(|mut v| {
            let n = v.len();
            let pick = (force_salt(index, salt, 0, v[0].kind) % n as u64) as usize;
            (v.swap_remove(pick), n)
        })
        .collect();
    let mv = |m: &(MoveKind, u64)| format!("\"{:?} {}\"", m.0, m.1);
    for (p, passes) in passed {
        let copies = rule(p.kind)
            .and_then(|f| f.copies)
            .unwrap_or(FORCE_COPIES.load(Ordering::Relaxed) as usize);
        bm_core::teacher::new_run();
        let fs = force_salt(index, salt, p.step, p.kind);
        let head = format!(
            "{{\"seed\":{},\"run\":{index},\"passes\":{passes},\"step\":{},\"ante\":{},\"phase\":\"{}\",\"joker\":{},\"money\":{},\"jokers\":{},\"joker_slots\":{},\"own\":{}",
            esc(seed),
            p.step,
            p.run.ante,
            if p.run.phase == Phase::Shop { "shop" } else { "pack" },
            esc(p.kind.name()),
            p.run.money,
            p.run.jokers.len(),
            p.run.joker_slots,
            mv(&p.own),
        );
        let forced = bm_core::teacher::take_joker_anyway(&p.run, fs << 20, p.edition, p.take);
        let line = match forced {
            None => format!("{head},\"skipped\":\"nothing to sell\"}}"),
            Some(forced) => {
                let sold = forced
                    .iter()
                    .find(|m| m.0 == MoveKind::SellJoker)
                    .and_then(|m| p.run.jokers.get(m.1 as usize))
                    .map_or("null".to_string(), |j| esc(j.kind.name()));
                // The run's own move; taking the joker and keeping it (Eternal in that line); taking it, the bot
                // free to sell it again.
                let lines = vec![vec![p.own], forced.clone(), forced.clone()];
                let held = [false, true, false];
                match bm_core::forks::forced_fork(&p.run, &lines, &held, Some(p.kind), fs, copies) {
                    None => format!("{head},\"skipped\":\"can't be made\"}}"),
                    Some(ends) => {
                        let fmt = |l: &[bm_core::forks::LineEnd]| {
                            l.iter()
                                .map(|e| {
                                    format!(
                                        "[{},{},{},{}]",
                                        u8::from(e.outcome.won),
                                        e.outcome.stage,
                                        u8::from(e.kept_shop),
                                        u8::from(e.kept_end)
                                    )
                                })
                                .collect::<Vec<_>>()
                                .join(",")
                        };
                        format!(
                            "{head},\"forced\":[{}],\"sold\":{sold},\"copies\":{copies},\"own_ends\":[{}],\"held_ends\":[{}],\"forced_ends\":[{}]}}",
                            forced.iter().map(mv).collect::<Vec<_>>().join(","),
                            fmt(&ends[0]),
                            fmt(&ends[1]),
                            fmt(&ends[2]),
                        )
                    }
                }
            }
        };
        writeln!(out.lock().unwrap(), "{line}").expect("--force-out: writing");
    }
    bm_core::teacher::new_run();
}

/// One audited shop decision as a JSON line.
fn audit_line(
    run: &Run,
    index: u64,
    step: u64,
    chosen: (MoveKind, u64),
    notes: &[String],
) -> String {
    use bm_core::shop::RowItem;
    let shop = run.shop.as_ref();
    let row: Vec<String> = shop.map_or_else(Vec::new, |s| {
        s.row
            .iter()
            .map(|r| {
                let what = match &r.item {
                    RowItem::Joker(j) => format!("joker {}", j.kind.name()),
                    RowItem::Consumable(c) => format!("{:?}", c.kind),
                    RowItem::Card(_) => "card".to_string(),
                };
                format!("[{},{}]", esc(&what), r.cost)
            })
            .collect()
    });
    let packs: Vec<String> = shop.map_or_else(Vec::new, |s| {
        // [slot (OpenBooster's argument), kind, cost] for each pack still on sale.
        s.boosters
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.as_ref().map(|b| (i, b)))
            .map(|(i, b)| {
                let kind = bm_core::content::BOOSTERS[b.booster as usize].kind;
                format!("[{i},{},{}]", esc(&format!("{kind:?}")), b.cost)
            })
            .collect()
    });
    format!(
        "{{\"seed\":{},\"run\":{index},\"step\":{step},\"ante\":{},\"behind\":{},\"stake\":{},\"money\":{},\"interest_cap\":{},\"reroll_cost\":{},\"jokers\":{},\"joker_slots\":{},\"row\":[{}],\"packs\":[{}],\"chosen\":\"{:?} {}\",\"notes\":[{}]}}",
        esc(&run.cfg.seed),
        run.ante,
        // Blinds beaten or skipped this ante: with the ante, which shop this is.
        run.slots
            .iter()
            .filter(|x| matches!(x, bm_core::blinds::SlotState::Defeated | bm_core::blinds::SlotState::Skipped))
            .count(),
        run.cfg.stake,
        run.money,
        run.interest_cap,
        run.reroll_cost,
        run.jokers.len(),
        run.joker_slots,
        row.join(","),
        packs.join(","),
        chosen.0,
        chosen.1,
        notes.join(",")
    )
}
/// `--forks DIR`: fork decisions as the runs go (forks.rs), and how (`--fork-chance` in parts per million,
/// `--fork-antes`, `--fork-best`, `--fork-copies`).
static FORKS: AtomicBool = AtomicBool::new(false);
static FORK_CHANCE_PPM: AtomicU64 = AtomicU64::new(100_000);
static FORK_ANTE_LO: AtomicU8 = AtomicU8::new(2);
static FORK_ANTE_HI: AtomicU8 = AtomicU8::new(6);
static FORK_BEST: AtomicU64 = AtomicU64::new(3);
static FORK_COPIES: AtomicU64 = AtomicU64::new(6);
/// `--fork-salt N`: which decisions are forked and the copies' seeds differ by it, so another night on the same
/// recording forks other decisions, not the same ones again.
static FORK_SALT: AtomicU64 = AtomicU64::new(0);
/// `--diagnose OUT.csv`: a row about every run; `--deep X` (times 100) the samples the lost blind is played again
/// with, for a share `--deep-share` (parts per million) of the lost runs.
static DIAGNOSE: AtomicBool = AtomicBool::new(false);
static DEEP_X: AtomicU64 = AtomicU64::new(400);
static DEEP_SHARE_PPM: AtomicU64 = AtomicU64::new(250_000);
/// `--deep-tries K`: each lost blind played again K times, each with its own samples (the table's `deep_share`).
static DEEP_TRIES: AtomicU64 = AtomicU64::new(1);

/// The columns of a fork recording's `lab.npy` (f32), one row per option and copy: the run and step the fork was
/// at, the fork's number in its run, the option's number and how many there were, the copy's number, the ante and
/// phase, whether the option was the teacher's own choice and the run's move, the quick value the teacher gave it,
/// how the play-out ended (won, and the blinds behind the run), and the loaded networks' log-odds for the position
/// it left (NaN without networks).
const FORK_LABELS: [&str; 14] = [
    "run",
    "step",
    "fork",
    "option",
    "options",
    "copy",
    "ante",
    "phase",
    "chosen",
    "made",
    "quick",
    "won",
    "end_stage",
    "logit",
];

/// `--endless`: a won run plays on, as the game's Endless mode lets a player, until it loses or finishes ante
/// `ENDLESS_LAST_ANTE`; how far it got is a win's measure (`RunSummary::endless`, the recordings' `endless` label).
/// The win is counted as before, and everything the reports count stops at it; the positions recorded are the
/// win's own. A replay of an endless recording plays on the same way.
static ENDLESS: AtomicBool = AtomicBool::new(false);
/// `--play-on` (recording only, with `--calibrate`; B and S, lab #30): a lost blind is played on as if beaten. The
/// report says `"play_on": true` and `compare_runs.py` and the jobs' progress lines refuse it.
static PLAY_ON: AtomicBool = AtomicBool::new(false);
/// The last ante an endless run plays (the blinds grow about 5x, 13x and 40x from ante 9 to 12: few runs get
/// that far).
const ENDLESS_LAST_ANTE: i32 = 12;
/// The most blinds a win can beat after it (antes 9 to 12).
const ENDLESS_DEPTH: u32 = (ENDLESS_LAST_ANTE as u32 - 8) * 3;
/// The ante a won run aims for once it plays on: the game's next showdown boss comes at ante 16 (the boss rules
/// keep it there), and the teacher's formula plans for the blinds up to it.
const ENDLESS_WIN_ANTE: i32 = 16;

/// Whether runs keep their valued positions (`--record`).
static RECORD: AtomicBool = AtomicBool::new(false);

/// The stake every run is played at (`--stake`: 1 White ... 8 Gold).
static STAKE: AtomicU8 = AtomicU8::new(1);

/// Whether recorded positions keep the value networks' log-odds (`--offsets`, `--offsets-into`).
static OFFSETS: AtomicBool = AtomicBool::new(false);

/// Runs per chunk of recorded positions.
const RUNS_PER_CHUNK: u64 = 250;

/// The columns of a chunk's `lab.npy` (f32), one row per position.
const LABELS: [&str; 9] = [
    "run",
    "step",
    "phase",
    "ante",
    "stage",
    "won",
    "end_stage",
    "end_ante",
    "endless",
];

/// A run's valued positions: the network's input, and where in the run each was (step, phase, ante,
/// stage).
#[derive(Default)]
struct Recorded {
    rows: Rows,
    at: Vec<[f32; 4]>,
    /// With `--offsets`: each position's log-odds of winning by the value networks.
    off: Vec<f32>,
    /// With `--record-moves`: each position's move (kind, argument) and the kinds it allowed (bits).
    moves: Vec<[i64; 3]>,
    /// In a fork recording (`--forks`): each row's labels (`FORK_LABELS`), one row per option and copy.
    fork_lab: Vec<[f32; FORK_LABELS.len()]>,
}

/// A run's forks as rows for the recorder: the positions the options left, each labelled.
fn fork_rows(run: u64, s: &RunSummary) -> Recorded {
    let mut rec = Recorded::default();
    for (n, (step, f)) in s.forks.iter().enumerate() {
        for (i, o) in f.options.iter().enumerate() {
            for (c, (row, end)) in o.rows.iter().zip(&o.ends).enumerate() {
                rec.rows.push(row);
                let logit = learned::base_logit(row).unwrap_or(f32::NAN);
                rec.fork_lab.push([
                    run as f32,
                    *step as f32,
                    n as f32,
                    i as f32,
                    f.options.len() as f32,
                    c as f32,
                    f.ante as f32,
                    phase_code(f.phase),
                    f32::from(u8::from(o.chosen)),
                    f32::from(u8::from(o.made)),
                    o.quick as f32,
                    f32::from(u8::from(end.won)),
                    end.stage as f32,
                    logit,
                ]);
            }
        }
    }
    rec
}

/// What `--record` keeps: 1 the positions the teacher values, 2 every move.
static RECORD_MODE: AtomicU64 = AtomicU64::new(0);

/// The phase as `observe::encode` numbers it.
fn phase_code(p: Phase) -> f32 {
    match p {
        Phase::BlindSelect => 0.0,
        Phase::Round => 1.0,
        Phase::RoundEval => 2.0,
        Phase::Shop => 3.0,
        Phase::GameOver => 4.0,
        Phase::Pack => 5.0,
    }
}

/// Blinds behind the run: 3 per ante before this one, and this ante's beaten or skipped (0 to 23).
fn stage_now(run: &Run) -> f32 {
    learned::blinds_behind(run) as f32
}

/// One finished run's recording, waiting for the rest of its chunk.
struct RecordedRun {
    run: u64,
    seed: String,
    won: bool,
    end_stage: u32,
    end_ante: usize,
    /// `--endless`: how far a win got after it (`RunSummary::endless`); -1 when not known (a loss, or a recording
    /// that didn't play on).
    endless: f32,
    rec: Recorded,
    /// Every move of the run (kind, argument): with the seed they play the run again (`--replay`).
    moves: Vec<(u8, u64)>,
}

/// Recorded runs grouped into chunks by run number; a chunk is written once all its runs are in.
struct Recorder {
    dir: PathBuf,
    target: u64,
    open: BTreeMap<u64, Vec<RecordedRun>>,
    chunks: u64,
    rows: u64,
    runs: u64,
    /// `--offsets-into`: only each chunk's `-off.npy` (and `offsets.json`), into a recording already there.
    only_offsets: bool,
    /// `--forks`: the rows are forked options' positions, labelled with `FORK_LABELS`; no moves kept.
    forks: bool,
}

impl Recorder {
    fn new(dir: PathBuf, target: u64) -> Recorder {
        std::fs::create_dir_all(&dir).expect("make the record folder");
        // A rerun replaces the last recording.
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.starts_with("chunk-") || name == "manifest.json" {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
        Recorder {
            dir,
            target,
            open: BTreeMap::new(),
            chunks: 0,
            rows: 0,
            runs: 0,
            only_offsets: false,
            forks: false,
        }
    }

    /// `--offsets-into DIR`: the recording in DIR stays as it is; only the offsets are added beside its chunks.
    fn offsets_into(dir: PathBuf, target: u64) -> Recorder {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if (name.starts_with("chunk-") && name.ends_with("-off.npy"))
                    || name == "offsets.json"
                {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
        Recorder {
            dir,
            target,
            open: BTreeMap::new(),
            chunks: 0,
            rows: 0,
            runs: 0,
            only_offsets: true,
            forks: false,
        }
    }

    fn add(&mut self, r: RecordedRun) {
        let c = r.run / RUNS_PER_CHUNK;
        let want = RUNS_PER_CHUNK.min(self.target - c * RUNS_PER_CHUNK) as usize;
        let runs = self.open.entry(c).or_default();
        runs.push(r);
        if runs.len() == want {
            let runs = self.open.remove(&c).expect("just added");
            self.write(c, runs);
        }
    }

    /// Write the chunks still open (runs stopped early by `--seconds`).
    fn finish(&mut self) {
        let open = std::mem::take(&mut self.open);
        for (c, runs) in open {
            self.write(c, runs);
        }
    }

    fn write(&mut self, chunk: u64, mut runs: Vec<RecordedRun>) {
        runs.sort_by_key(|r| r.run);
        let mut rows = Rows::default();
        let mut lab: Vec<f32> = Vec::new();
        let mut mov: Vec<i64> = Vec::new();
        let (mut kinds, mut args): (Vec<u8>, Vec<u64>) = (Vec::new(), Vec::new());
        let mut list = Vec::new();
        for r in &runs {
            rows.extend(&r.rec.rows);
            for m in &r.rec.moves {
                mov.extend_from_slice(m);
            }
            kinds.extend(r.moves.iter().map(|&(k, _)| k));
            args.extend(r.moves.iter().map(|&(_, a)| a));
            for fl in &r.rec.fork_lab {
                lab.extend_from_slice(fl);
            }
            for at in &r.rec.at {
                lab.extend_from_slice(&[
                    r.run as f32,
                    at[0],
                    at[1],
                    at[2],
                    at[3],
                    f32::from(u8::from(r.won)),
                    r.end_stage as f32,
                    r.end_ante as f32,
                    r.endless,
                ]);
            }
            list.push(format!(
                "{{\"run\": {}, \"seed\": {}, \"won\": {}, \"end_stage\": {}, \"rows\": {}, \"moves\": {}}}",
                r.run,
                esc(&r.seed),
                r.won,
                r.end_stage,
                r.rec.rows.len(),
                r.moves.len()
            ));
        }
        let n = rows.len();
        let labels = if self.forks {
            FORK_LABELS.len()
        } else {
            LABELS.len()
        };
        assert_eq!(lab.len(), n * labels, "labels for every row");
        let name = |part: &str| self.dir.join(format!("chunk-{chunk:05}-{part}"));
        let off: Vec<f32> = runs
            .iter()
            .flat_map(|r| r.rec.off.iter().copied())
            .collect();
        let off_file = || {
            assert_eq!(off.len(), n, "an offset for every recorded position");
            (
                "off.npy",
                npy_bytes("<f4", &[n], &le_bytes(&off, f32::to_le_bytes)),
            )
        };
        if self.only_offsets {
            // Beside the chunk already there: it must hold as many positions (the runs played again alike).
            let held = npy_rows(&name("lab.npy"));
            assert_eq!(
                held,
                n,
                "{}: {held} positions recorded, {n} played again",
                name("lab.npy").display()
            );
            let (part, bytes) = off_file();
            let path = name(part);
            let tmp = path.with_extension("tmp");
            std::fs::write(&tmp, bytes).expect("write offsets");
            std::fs::rename(&tmp, &path).expect("write offsets");
            self.chunks += 1;
            self.rows += n as u64;
            self.runs += runs.len() as u64;
            return;
        }
        let files = [
            (
                "idx.npy",
                npy_bytes(
                    "<u2",
                    &[rows.idx.len()],
                    &le_bytes(&rows.idx, u16::to_le_bytes),
                ),
            ),
            (
                "val.npy",
                npy_bytes(
                    "<f2",
                    &[rows.val.len()],
                    &le_bytes(&rows.val, u16::to_le_bytes),
                ),
            ),
            (
                "ptr.npy",
                npy_bytes(
                    "<i8",
                    &[rows.ptr.len()],
                    &le_bytes(&rows.ptr, i64::to_le_bytes),
                ),
            ),
            (
                "lab.npy",
                npy_bytes("<f4", &[n, labels], &le_bytes(&lab, f32::to_le_bytes)),
            ),
            (
                "runs.json",
                format!("[\n{}\n]\n", list.join(",\n")).into_bytes(),
            ),
        ];
        let mut files = Vec::from(files);
        if OFFSETS.load(Ordering::Relaxed) {
            files.push(off_file());
        }
        if self.forks {
            // Forked options' positions: no moves to keep.
        } else if matches!(RECORD_MODE.load(Ordering::Relaxed), 2 | 3) {
            assert_eq!(mov.len(), 3 * n, "a move for every recorded position");
            files.push((
                "mov.npy",
                npy_bytes("<i8", &[n, 3], &le_bytes(&mov, i64::to_le_bytes)),
            ));
        } else {
            // Every move of every run, in run order (`runs.json` gives each run's count): the runs can be
            // played again move by move, so their positions can be encoded afresh (`--replay`).
            files.push(("mkind.npy", npy_bytes("|u1", &[kinds.len()], &kinds)));
            files.push((
                "marg.npy",
                npy_bytes("<u8", &[args.len()], &le_bytes(&args, u64::to_le_bytes)),
            ));
        }
        for (part, bytes) in files {
            let path = name(part);
            let tmp = path.with_extension("tmp");
            std::fs::write(&tmp, bytes).expect("write recorded positions");
            std::fs::rename(&tmp, &path).expect("write recorded positions");
        }
        self.chunks += 1;
        self.rows += n as u64;
        self.runs += runs.len() as u64;
        if self.forks {
            // A fork recording can be read while it is still being made (a night of forks, trained on at any hour):
            // after each chunk, a manifest that says how many chunks are whole so far.
            self.fork_manifest(" \"partial\": true", true);
        }
    }

    /// A fork recording's manifest: the rows' layout and labels, how the forks were made, and `about` (the teacher,
    /// or that the recording is still being made).
    fn fork_manifest(&self, about: &str, partial: bool) {
        let labels: Vec<String> = FORK_LABELS.iter().map(|l| esc(l)).collect();
        let layouts: Vec<String> = VALUE_LAYOUTS
            .iter()
            .map(|&(v, n)| format!("[{v}, {n}]"))
            .collect();
        let text = format!(
            "{{\n \"format\": 1,\n \"kind\": \"forks\",\n \"input\": \"value\",\n \"input_version\": \
             {VALUE_INPUT_VERSION},\n \"inputs\": {VALUE_LEN},\n \"layouts\": [{}],\n \"runs\": {},\n \
             \"rows\": {},\n \"chunks\": {},\n \"runs_per_chunk\": {RUNS_PER_CHUNK},\n \"labels\": [{}],\n \
             \"fork_chance\": {},\n \"fork_antes\": [{}, {}],\n \"fork_best\": {},\n \"fork_copies\": {},\n \
             \"fork_salt\": {},\n \"stake\": {stake},\n{about}\n}}\n",
            layouts.join(", "),
            self.runs,
            self.rows,
            self.chunks,
            labels.join(", "),
            num(FORK_CHANCE_PPM.load(Ordering::Relaxed) as f64 / 1e6),
            FORK_ANTE_LO.load(Ordering::Relaxed),
            FORK_ANTE_HI.load(Ordering::Relaxed),
            FORK_BEST.load(Ordering::Relaxed),
            FORK_COPIES.load(Ordering::Relaxed),
            FORK_SALT.load(Ordering::Relaxed),
            stake = STAKE.load(Ordering::Relaxed),
        );
        debug_assert!(partial == about.contains("\"partial\": true"));
        write_atomic(&self.dir.join("manifest.json"), &text);
    }

    /// `offsets`: the value networks the offsets are the log-odds of (`--offsets`), if any.
    fn manifest(&self, about: &str, offsets: Option<&str>) {
        if self.only_offsets {
            let text = format!(
                "{{\n \"offset_net\": {},\n \"offset_net_hash\": {},\n \"runs\": {},\n \"rows\": {},\n \
                 \"chunks\": {}\n}}\n",
                offsets.map_or("null".into(), esc),
                offsets.map_or("null".into(), |o| esc(&nets_hash(o))),
                self.runs,
                self.rows,
                self.chunks
            );
            write_atomic(&self.dir.join("offsets.json"), &text);
            return;
        }
        if self.forks {
            self.fork_manifest(about, false);
            return;
        }
        let labels: Vec<String> = LABELS.iter().map(|l| esc(l)).collect();
        let rec_mode = RECORD_MODE.load(Ordering::Relaxed);
        let (input, inputs) = match rec_mode {
            2 => ("screen", OBS_LEN),
            3 => ("policy", POLICY_OBS_LEN),
            _ => ("value", VALUE_LEN),
        };
        let moves_kept = rec_mode == 1;
        // The input layouts the rows hold (`VALUE_LAYOUTS`: each one's floats start the next one's), so the trainer
        // can read them as an older layout too. Screen/policy recordings hold their own fixed input length.
        let layouts: Vec<String> = VALUE_LAYOUTS
            .iter()
            .map(|&(v, n)| format!("[{v}, {}]", if input == "value" { n } else { inputs }))
            .collect();
        let text = format!(
            "{{\n \"format\": 1,\n \"input\": \"{input}\",\n \"input_version\": {VALUE_INPUT_VERSION},\n \
             \"inputs\": {inputs},\n \"layouts\": [{}],\n \"runs\": {},\n \"rows\": {},\n \"chunks\": {},\n \
             \"runs_per_chunk\": {RUNS_PER_CHUNK},\n \"labels\": [{}],\n \"moves_kept\": {moves_kept},\n \
             \"endless\": {endless},\n \"endless_last_ante\": {ENDLESS_LAST_ANTE},\n \
             \"stake\": {stake},\n \"offset_net\": {offset},\n \"offset_net_hash\": {hash},\n{about}\n}}\n",
            layouts.join(", "),
            self.runs,
            self.rows,
            self.chunks,
            labels.join(", "),
            stake = STAKE.load(Ordering::Relaxed),
            endless = ENDLESS.load(Ordering::Relaxed),
            offset = offsets.map_or("null".into(), esc),
            hash = offsets.map_or("null".into(), |o| esc(&nets_hash(o))),
        );
        write_atomic(&self.dir.join("manifest.json"), &text);
    }
}

/// A recorded run to play again move by move (`--replay DIR`), and how it ended when it was recorded.
struct Replayed {
    seed: String,
    moves: Vec<(u8, u64)>,
    won: bool,
    end_stage: u32,
    /// Positions recorded.
    rows: usize,
}

/// The data of a `.npy` file this program wrote (version 1.0, its own dtype and shape).
fn npy_data(path: &Path) -> Vec<u8> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(
        b.len() >= 10 && b.starts_with(b"\x93NUMPY\x01\x00"),
        "{}: not a .npy file this program wrote",
        path.display()
    );
    let header = u16::from_le_bytes([b[8], b[9]]) as usize;
    b[10 + header..].to_vec()
}

/// The first dimension of a `.npy` file this program wrote (its rows), read from the header alone.
fn npy_rows(path: &Path) -> usize {
    use std::io::Read;
    let mut f = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut head = [0u8; 10];
    f.read_exact(&mut head)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(
        head.starts_with(b"\x93NUMPY\x01\x00"),
        "{}: not a .npy file this program wrote",
        path.display()
    );
    let mut header = vec![0u8; u16::from_le_bytes([head[8], head[9]]) as usize];
    f.read_exact(&mut header)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let text = String::from_utf8_lossy(&header);
    let shape = text
        .split("'shape': (")
        .nth(1)
        .unwrap_or_else(|| panic!("{}: no shape in its header", path.display()));
    shape[..shape.find([',', ')']).expect("a shape")]
        .trim()
        .parse()
        .unwrap_or_else(|_| panic!("{}: its shape isn't a number of rows", path.display()))
}

/// Whether a recording holds every position's offsets by these networks already (`--offsets-into` wrote them:
/// `offsets.json` names their fingerprint and as many positions as the manifest).
fn offsets_there(dir: &Path, nets: &str) -> bool {
    let (Ok(about), Ok(manifest)) = (
        std::fs::read_to_string(dir.join("offsets.json")),
        std::fs::read_to_string(dir.join("manifest.json")),
    ) else {
        return false;
    };
    let line = |text: &str, key: &str| {
        text.lines()
            .find(|l| l.trim_start().starts_with(&format!("\"{key}\": ")))
            .map(|l| field(l, key).trim_matches('"').to_string())
    };
    let chunks = std::fs::read_dir(dir).map_or(0, |rd| {
        rd.flatten()
            .filter(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                n.starts_with("chunk-") && n.ends_with("-off.npy")
            })
            .count()
    });
    line(&about, "offset_net_hash") == Some(nets_hash(nets))
        && line(&about, "rows").is_some()
        && line(&about, "rows") == line(&manifest, "rows")
        && line(&manifest, "chunks").and_then(|c| c.parse::<usize>().ok()) == Some(chunks)
}

/// A short fingerprint of a comma-separated list of network files (FNV-1a over their bytes, in order), so a
/// recording's offsets can be matched with the networks they came from.
fn nets_hash(paths: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in paths.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
        for b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h = (h ^ 0xff).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// A field's text in one line of `runs.json` (written by `Recorder::write`: one run to a line).
fn field<'a>(line: &'a str, key: &str) -> &'a str {
    let tag = format!("\"{key}\": ");
    let at = line
        .find(&tag)
        .unwrap_or_else(|| panic!("no {key:?} in runs.json line {line:?}"))
        + tag.len();
    let rest = &line[at..];
    rest[..rest.find([',', '}']).unwrap_or(rest.len())].trim()
}

/// The runs of a recording made with `--record`, in run order, and the lines of its manifest that say how it
/// was played (bot, seed base, networks, options), for the new recording's manifest.
fn load_replay(dir: &Path) -> (Vec<Replayed>, String, u8) {
    let manifest = std::fs::read_to_string(dir.join("manifest.json")).unwrap_or_else(|e| {
        panic!(
            "{}: no manifest.json ({e}): the recording is missing or didn't finish",
            dir.display()
        )
    });
    assert!(
        manifest.contains("\"moves_kept\": true"),
        "{}: recorded before recordings kept every move, so its runs can't be played again",
        dir.display()
    );
    let about: Vec<&str> = manifest
        .lines()
        .filter(|l| {
            [
                "bot",
                "seed_base",
                "value_net",
                "value_weight",
                "teacher_options",
                "stake_net",
                "stake_mode",
                "wins",
            ]
            .iter()
            .any(|k| l.starts_with(&format!(" \"{k}\": ")))
        })
        .map(|l| l.trim_end_matches(','))
        .collect();
    let mut chunks: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("chunk-") && n.ends_with("-runs.json"))
        })
        .collect();
    chunks.sort();
    let mut runs = Vec::new();
    for c in chunks {
        let stem = c
            .to_string_lossy()
            .trim_end_matches("-runs.json")
            .to_string();
        let kinds = npy_data(Path::new(&format!("{stem}-mkind.npy")));
        let args: Vec<u64> = npy_data(Path::new(&format!("{stem}-marg.npy")))
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| u64::from_le_bytes(b))
            .collect();
        assert_eq!(
            kinds.len(),
            args.len(),
            "{stem}: as many kinds as arguments"
        );
        let mut at = 0;
        for line in std::fs::read_to_string(&c)
            .expect("read runs.json")
            .lines()
            .filter(|l| l.trim_start().starts_with('{'))
        {
            let run: usize = field(line, "run").parse().expect("a run number");
            assert_eq!(run, runs.len(), "{stem}: runs in order, none missing");
            let n: usize = field(line, "moves").parse().expect("a move count");
            let moves = kinds[at..at + n]
                .iter()
                .copied()
                .zip(args[at..at + n].iter().copied())
                .collect();
            at += n;
            runs.push(Replayed {
                seed: field(line, "seed").trim_matches('"').to_string(),
                moves,
                won: field(line, "won") == "true",
                end_stage: field(line, "end_stage").parse().expect("an end stage"),
                rows: field(line, "rows").parse().expect("a position count"),
            });
        }
        assert_eq!(at, kinds.len(), "{stem}: every move belongs to a run");
    }
    let from = dir
        .file_name()
        .map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let about = format!("{},\n \"replayed_from\": {}", about.join(",\n"), esc(&from));
    // The stake the runs were played at (recordings from before stakes were named are White Stake's).
    let stake = manifest
        .lines()
        .find(|l| l.starts_with(" \"stake\": "))
        .map_or(1, |l| field(l, "stake").parse().expect("a stake number"));
    if manifest
        .lines()
        .any(|l| l.trim().trim_end_matches(',') == "\"endless\": true")
    {
        ENDLESS.store(true, Ordering::Relaxed);
    }
    (runs, about, stake)
}

/// Everything counted so far.
struct Totals {
    runs: u64,
    /// `--replay`: runs that went another way than recorded, kept out of every other count.
    left_out: u64,
    wins: u64,
    moves: u64,
    refused: u64,
    ante: [u64; 10],
    lost_to: HashMap<&'static str, u64>,
    bought: Vec<u64>,
    held: Vec<u64>,
    held_won: Vec<u64>,
    hands: [u64; 12],
    blinds_beaten: u64,
    money_end: i64,
    rerolls: u64,
    skips: u64,
    packs: u64,
    vouchers: u64,
    jokers_bought: u64,
    /// `--endless`: wins that played on, the blinds they beat after winning, and how many beat each number.
    endless_wins: u64,
    endless_blinds: u64,
    endless_hist: [u64; ENDLESS_DEPTH as usize + 1],
    /// `--forks`: decisions forked, those where the teacher's own choice went best (and where the run's move did),
    /// what its choices gave away in win rate, and the play-outs made.
    forks: u64,
    fork_agree: u64,
    fork_made_agree: u64,
    fork_regret: f64,
    fork_playouts: u64,
    /// `--diagnose`: lost blinds played again with deeper search, and how many were beaten.
    deep: u64,
    deep_won: u64,
}

impl Totals {
    fn new() -> Totals {
        Totals {
            runs: 0,
            left_out: 0,
            wins: 0,
            moves: 0,
            refused: 0,
            ante: [0; 10],
            lost_to: HashMap::new(),
            bought: vec![0; N_JOKERS],
            held: vec![0; N_JOKERS],
            held_won: vec![0; N_JOKERS],
            hands: [0; 12],
            blinds_beaten: 0,
            money_end: 0,
            rerolls: 0,
            skips: 0,
            packs: 0,
            vouchers: 0,
            jokers_bought: 0,
            endless_wins: 0,
            endless_blinds: 0,
            endless_hist: [0; ENDLESS_DEPTH as usize + 1],
            forks: 0,
            fork_agree: 0,
            fork_made_agree: 0,
            fork_regret: 0.0,
            fork_playouts: 0,
            deep: 0,
            deep_won: 0,
        }
    }

    fn add(&mut self, s: &RunSummary) {
        self.runs += 1;
        self.wins += s.won as u64;
        self.moves += s.moves;
        self.refused += s.refused as u64;
        self.ante[s.end] += 1;
        if !s.won {
            *self.lost_to.entry(s.lost_to).or_insert(0) += 1;
        }
        for k in &s.bought {
            self.bought[k.index()] += 1;
        }
        for k in &s.held {
            self.held[k.index()] += 1;
            if s.won {
                self.held_won[k.index()] += 1;
            }
        }
        for (t, n) in self.hands.iter_mut().zip(s.hands) {
            *t += n;
        }
        self.blinds_beaten += s.blinds_beaten;
        self.money_end += s.money_end;
        self.rerolls += s.rerolls;
        self.skips += s.skips;
        self.packs += s.packs;
        self.vouchers += s.vouchers;
        self.jokers_bought += s.bought.len() as u64;
        if let Some(d) = s.endless {
            self.endless_wins += 1;
            self.endless_blinds += u64::from(d);
            self.endless_hist[d.min(ENDLESS_DEPTH) as usize] += 1;
        }
        for (_, f) in &s.forks {
            self.forks += 1;
            let best = f.best();
            self.fork_agree += u64::from(f.chosen() == Some(best));
            self.fork_made_agree += u64::from(f.options.iter().position(|o| o.made) == Some(best));
            self.fork_regret += f.regret().unwrap_or(0.0);
            self.fork_playouts += (f.options.len() * f.copies) as u64;
        }
        if let Some(d) = &s.diagnosis {
            // The row ends ",deep_won,deep_best,deep_needed": deep_won is -1 when the blind wasn't played again.
            let mut tail = d.rsplit(',');
            let (_, _, won) = (tail.next(), tail.next(), tail.next());
            match won {
                Some("1") => {
                    self.deep += 1;
                    self.deep_won += 1;
                }
                Some("0") => self.deep += 1,
                _ => {}
            }
        }
    }

    fn merge(&mut self, o: &Totals) {
        self.runs += o.runs;
        self.wins += o.wins;
        self.moves += o.moves;
        self.refused += o.refused;
        self.left_out += o.left_out;
        for (a, b) in self.ante.iter_mut().zip(o.ante) {
            *a += b;
        }
        for (k, v) in &o.lost_to {
            *self.lost_to.entry(k).or_insert(0) += v;
        }
        for (a, b) in self.bought.iter_mut().zip(&o.bought) {
            *a += b;
        }
        for (a, b) in self.held.iter_mut().zip(&o.held) {
            *a += b;
        }
        for (a, b) in self.held_won.iter_mut().zip(&o.held_won) {
            *a += b;
        }
        for (a, b) in self.hands.iter_mut().zip(o.hands) {
            *a += b;
        }
        self.blinds_beaten += o.blinds_beaten;
        self.money_end += o.money_end;
        self.rerolls += o.rerolls;
        self.skips += o.skips;
        self.packs += o.packs;
        self.vouchers += o.vouchers;
        self.jokers_bought += o.jokers_bought;
        self.endless_wins += o.endless_wins;
        self.endless_blinds += o.endless_blinds;
        for (a, b) in self.endless_hist.iter_mut().zip(o.endless_hist) {
            *a += b;
        }
        self.forks += o.forks;
        self.fork_agree += o.fork_agree;
        self.fork_made_agree += o.fork_made_agree;
        self.fork_regret += o.fork_regret;
        self.fork_playouts += o.fork_playouts;
        self.deep += o.deep;
        self.deep_won += o.deep_won;
    }

    fn mean_ante(&self) -> f64 {
        if self.runs == 0 {
            return 0.0;
        }
        self.ante
            .iter()
            .enumerate()
            .map(|(a, n)| (a as f64) * (*n as f64))
            .sum::<f64>()
            / self.runs as f64
    }
}

/// Wilson 95% interval for k successes in n.
fn wilson(k: u64, n: u64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let (n, p, z) = (n as f64, k as f64 / n as f64, 1.96f64);
    let d = 1.0 + z * z / n;
    let c = (p + z * z / (2.0 * n)) / d;
    let h = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / d;
    ((c - h).max(0.0), (c + h).min(1.0))
}

fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn num(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.6}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    } else {
        "null".into()
    }
}

/// The most common jokers in a count, as [name, count, count per run of `per`].
fn joker_table(counts: &[u64], per: u64, top: usize) -> String {
    let mut v: Vec<(usize, u64)> = counts
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, n)| *n > 0)
        .collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let rows: Vec<String> = v
        .into_iter()
        .take(top)
        .map(|(i, n)| {
            format!(
                "[{}, {n}, {}]",
                esc(JokerKind::ALL[i].name()),
                num(n as f64 / per.max(1) as f64)
            )
        })
        .collect();
    format!("[{}]", rows.join(", "))
}

struct Report<'a> {
    t: &'a Totals,
    elapsed: f64,
    rate: f64,
    target: u64,
    threads: usize,
    history: &'a [(f64, u64, f64, f64)],
    /// The best runs so far, as a JSON list.
    best: String,
    bot: &'a str,
    done: bool,
}

fn report_json(r: &Report) -> String {
    let t = r.t;
    let runs = t.runs.max(1) as f64;
    let (lo, hi) = wilson(t.wins, t.runs);
    let mut lost: Vec<(&&str, &u64)> = t.lost_to.iter().collect();
    lost.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    let lost: Vec<String> = lost
        .iter()
        .take(12)
        .map(|(k, v)| format!("[{}, {v}]", esc(k)))
        .collect();
    let hands: Vec<String> = HandType::ALL
        .iter()
        .filter(|h| t.hands[**h as usize] > 0)
        .map(|h| format!("[{}, {}]", esc(h.name()), t.hands[*h as usize]))
        .collect();
    let hist: Vec<String> = r
        .history
        .iter()
        .map(|(s, n, a, w)| format!("[{}, {n}, {}, {}]", num(*s), num(*a), num(*w)))
        .collect();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let stake = STAKE.load(Ordering::Relaxed);
    let mut o = String::new();
    let _ = write!(
        o,
        "{{\n \"kind\": \"baseline\",\n \"bot\": {},\n \"deck\": \"Red Deck\",\n \"stake\": {},\n \"stake_number\": {},\n \
         \"done\": {},\n \"updated\": {},\n \"elapsed\": {},\n \"threads\": {},\n \"target\": {},\n \"runs\": {},\n \
         \"rate\": {},\n \"moves\": {},\n \"wins\": {},\n \"win_rate\": {},\n \"win_ci\": [{}, {}],\n \"mean_ante\": {},\n \
         \"ante_hist\": {:?},\n \"blinds_beaten_per_run\": {},\n \"refused_moves\": {},\n \"lost_to\": [{}],\n \
         \"hands_played\": [{}],\n \"jokers_bought\": {},\n \"jokers_held_at_end\": {},\n \"jokers_in_wins\": {},\n \
         \"per_run\": {{\"moves\": {}, \"jokers_bought\": {}, \"rerolls\": {}, \"skips\": {}, \"packs\": {}, \
         \"vouchers\": {}, \"money_at_end\": {}}},\n \"best_runs\": {},\n \"history\": [{}]\n}}\n",
        esc(r.bot),
        esc(STAKES[usize::from(stake) - 1]),
        stake,
        r.done,
        num(now),
        num(r.elapsed),
        r.threads,
        r.target,
        t.runs,
        num(r.rate),
        t.moves,
        t.wins,
        num(t.wins as f64 / runs),
        num(lo),
        num(hi),
        num(t.mean_ante()),
        &t.ante[1..],
        num(t.blinds_beaten as f64 / runs),
        t.refused,
        lost.join(", "),
        hands.join(", "),
        joker_table(&t.bought, t.runs, 20),
        joker_table(&t.held, t.runs, 20),
        joker_table(&t.held_won, t.wins, 20),
        num(t.moves as f64 / runs),
        num(t.jokers_bought as f64 / runs),
        num(t.rerolls as f64 / runs),
        num(t.skips as f64 / runs),
        num(t.packs as f64 / runs),
        num(t.vouchers as f64 / runs),
        num(t.money_end as f64 / runs),
        r.best,
        hist.join(", "),
    );
    if FORKS.load(Ordering::Relaxed) {
        // The judge test: how often the teacher's own choice was the option whose play-outs went best, and what
        // its choices gave away.
        let end = o.rfind("\n}").expect("the report ends with its brace");
        let n = t.forks.max(1) as f64;
        o.replace_range(
            end..,
            &format!(
                ",\n \"forks\": {{\"forked\": {}, \"playouts\": {}, \"copies\": {}, \"chosen_best\": {}, \
                 \"made_best\": {}, \"mean_regret\": {}}}\n}}\n",
                t.forks,
                t.fork_playouts,
                FORK_COPIES.load(Ordering::Relaxed),
                num(t.fork_agree as f64 / n),
                num(t.fork_made_agree as f64 / n),
                num(t.fork_regret / n)
            ),
        );
    }
    if DIAGNOSE.load(Ordering::Relaxed) {
        let end = o.rfind("\n}").expect("the report ends with its brace");
        o.replace_range(
            end..,
            &format!(
                ",\n \"deep\": {{\"lost_blinds_replayed\": {}, \"beaten\": {}, \"samples_x\": {}, \"tries\": {}}}\n}}\n",
                t.deep,
                t.deep_won,
                num(DEEP_X.load(Ordering::Relaxed) as f64 / 100.0),
                DEEP_TRIES.load(Ordering::Relaxed).max(1)
            ),
        );
    }
    if ENDLESS.load(Ordering::Relaxed) {
        // How strong the wins were: blinds beaten after the win, on average and by number.
        let end = o.rfind("\n}").expect("the report ends with its brace");
        let mean = if t.endless_wins > 0 {
            num(t.endless_blinds as f64 / t.endless_wins as f64)
        } else {
            "null".into()
        };
        o.replace_range(
            end..,
            &format!(
                ",\n \"endless\": true,\n \"endless_last_ante\": {ENDLESS_LAST_ANTE},\n \"endless_blinds_per_win\": {mean},\n \
                 \"endless_hist\": {:?}\n}}\n",
                t.endless_hist
            ),
        );
    }
    o
}

fn sample_json(s: &RunSummary, record: &[(u8, u64)], pick: &str, run: u64, bot: &str) -> String {
    let moves: Vec<String> = record.iter().map(|(k, a)| format!("[{k}, {a}]")).collect();
    format!(
        "{{\"seed\": {}, \"stake\": {}, \"bot\": {}, \"source\": \"baseline\", \"pick\": {}, \"run\": {run}, \
         \"label\": {}, \"result\": {}, \"won\": {}, \"ante\": {}, \"stage\": {}, \"closeness\": {}, \
         \"best_hand\": {}, \"moves\": [{}]}}\n",
        esc(&s.seed),
        STAKE.load(Ordering::Relaxed),
        esc(bot),
        esc(pick),
        esc(&match pick {
            "best" => format!("one of the {bot}'s best runs"),
            "reroll" => format!("a run in which the {bot} rerolled a boss"),
            _ => format!("a typical run by the {bot}"),
        }),
        esc(&s.result()),
        s.won,
        s.end,
        s.stage,
        num(s.closeness),
        num(s.best_hand),
        moves.join(", ")
    )
}

/// The best runs so far, best first, and the sample files they were written to.
struct Best {
    runs: Vec<(u64, RunSummary)>,
    written: HashMap<u64, PathBuf>,
    gone: Vec<PathBuf>,
}

impl Best {
    fn new() -> Best {
        Best {
            runs: Vec::new(),
            written: HashMap::new(),
            gone: Vec::new(),
        }
    }

    /// Would this run make the list?
    fn wants(&self, s: &RunSummary) -> bool {
        self.runs.len() < KEEP_BEST || self.runs.last().is_some_and(|(_, w)| s.better_than(w))
    }

    fn add(&mut self, i: u64, s: RunSummary) {
        let at = self
            .runs
            .iter()
            .position(|(_, o)| s.better_than(o))
            .unwrap_or(self.runs.len());
        self.runs.insert(at, (i, s));
        while self.runs.len() > KEEP_BEST {
            let (gone, _) = self.runs.pop().expect("non-empty");
            if let Some(f) = self.written.remove(&gone) {
                self.gone.push(f);
            }
        }
    }

    fn rows(&self, top: usize) -> String {
        let rows: Vec<String> = self
            .runs
            .iter()
            .take(top)
            .enumerate()
            .map(|(k, (i, s))| {
                format!(
                    "[{}, {}, {}, {}, {}, {}, {}]",
                    k + 1,
                    esc(&s.seed),
                    esc(&s.result()),
                    num(s.best_hand),
                    s.won,
                    i,
                    esc(&format!("best-{i:010}.json"))
                )
            })
            .collect();
        format!("[{}]", rows.join(", "))
    }
}

fn write_atomic(path: &Path, text: &str) {
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, text).is_ok() {
        let _ = std::fs::rename(&tmp, path); // the viewer is a nicety: never fail the job over it
    }
}

/// The sample files whose names start with `prefix`, oldest name first.
fn sample_files(dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|x| x == "json")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(prefix))
        })
        .collect();
    files.sort();
    files
}

fn prune_typical(dir: &Path) {
    let files = sample_files(dir, "typical-");
    let extra = files.len().saturating_sub(KEEP_TYPICAL);
    for f in files.into_iter().take(extra) {
        let _ = std::fs::remove_file(f);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    // `--replay DIR`: the runs of a recording made with `--record`, each played again by its own moves instead of
    // by a bot, so `--record` writes their positions as this code encodes them (a new input, no new search).
    // `--offsets-into DIR`: DIR's runs played again by their moves, for their positions' offsets alone.
    let offsets_into = opt("--offsets-into");
    if offsets_into.is_some()
        && [
            opt("--replay"),
            opt("--record"),
            opt("--record-moves"),
            opt("--record-policy"),
        ]
        .iter()
        .any(Option::is_some)
    {
        panic!("--offsets-into DIR plays DIR's runs again and writes beside them: no --replay or --record with it");
    }
    if let (Some(d), Some(nets)) = (&offsets_into, opt("--value-net")) {
        if offsets_there(Path::new(d), &nets) {
            println!("{d} has these networks' offsets already (offsets.json): nothing to do.");
            return;
        }
    }
    OFFSETS.store(
        offsets_into.is_some() || args.iter().any(|a| a == "--offsets"),
        Ordering::Relaxed,
    );
    let replay = opt("--replay")
        .or_else(|| offsets_into.clone())
        .map(|d| load_replay(Path::new(&d)));
    // `--stake N` (1 White ... 8 Gold); a replay plays at its recording's.
    let stake: u8 = match &replay {
        Some((_, _, s)) => *s,
        None => opt("--stake").map_or(1, |s| {
            s.parse().expect("--stake takes 1 (White) to 8 (Gold)")
        }),
    };
    assert!(
        (1..=8).contains(&stake),
        "--stake takes 1 (White) to 8 (Gold), not {stake}"
    );
    STAKE.store(stake, Ordering::Relaxed);
    if args.iter().any(|a| a == "--play-on") {
        assert!(
            opt("--calibrate").is_some() && replay.is_none() && opt("--record").is_none(),
            "--play-on: recording only, with --calibrate (never a result, a recording for training, or a replay)"
        );
        PLAY_ON.store(true, Ordering::Relaxed);
    }
    if args.iter().any(|a| a == "--endless") {
        assert!(
            replay.is_none(),
            "--endless: a replay plays on as its recording did"
        );
        ENDLESS.store(true, Ordering::Relaxed);
    }
    let runs_wanted: Option<u64> = opt("--runs").and_then(|s| s.replace('_', "").parse().ok());
    let target: u64 = match &replay {
        Some((runs, _, _)) => runs_wanted.map_or(runs.len() as u64, |n| n.min(runs.len() as u64)),
        None => runs_wanted.unwrap_or(1_000_000),
    };
    let seconds: Option<f64> = opt("--seconds").and_then(|s| s.parse().ok());
    let base: u64 = opt("--seed").and_then(|s| s.parse().ok()).unwrap_or(1);
    // `--salt K`: the same deals, the bot's own samples drawn afresh. A screen plays its control and every trial at
    // the same K, so they keep their common samples (scripts/jobs.py, champion_trials).
    let salt_k: u64 = opt("--salt").map_or(0, |s| s.parse().expect("--salt takes a number"));
    assert!(salt_k < 1 << 20, "--salt: under 2^20");
    assert!(
        salt_k == 0 || [opt("--forks"), opt("--record"), opt("--record-moves")].iter().all(Option::is_none),
        "--salt: not with --forks or --record yet (their files don't keep the salt, and the forks' salt meets it at bit 36)"
    );
    assert!(
        salt_k == 0 || target < 1 << 24,
        "--salt: fewer than 2^24 runs"
    );
    let run_salt = |i: u64| i | salt_k << 24;
    let threads: usize = match opt("--threads").and_then(|s| s.parse().ok()) {
        Some(t) if t > 0 => t,
        _ => std::thread::available_parallelism().map_or(1, |n| n.get()),
    };
    let out = opt("--out");
    // A table of every run (`--runs-csv`), and experimental teacher options (`--teacher-options a,b`) for
    // A/B tests on the same seeds.
    let runs_csv = opt("--runs-csv");
    DETAIL.store(runs_csv.is_some(), Ordering::Relaxed);
    // `--diagnose OUT.csv`: a row about every run, the lost blind played again with `--deep` times the samples for
    // a share `--deep-share` of the lost runs.
    if let Some(path) = opt("--audit-shops") {
        let f = std::fs::File::create(&path).expect("--audit-shops: creating the file");
        let _ = AUDIT_OUT.set(Mutex::new(std::io::BufWriter::new(f)));
        if let Some(r) = opt("--audit-antes") {
            let (lo, hi) = r.split_once('-').expect("--audit-antes takes LO-HI");
            AUDIT_LO.store(lo.parse().expect("--audit-antes LO"), Ordering::Relaxed);
            AUDIT_HI.store(hi.parse().expect("--audit-antes HI"), Ordering::Relaxed);
        }
    }
    let diagnose = opt("--diagnose");
    DIAGNOSE.store(diagnose.is_some(), Ordering::Relaxed);
    if let Some(x) = opt("--deep") {
        let x: f64 = x
            .parse()
            .expect("--deep takes a number (times the usual samples)");
        DEEP_X.store((x * 100.0).round() as u64, Ordering::Relaxed);
    }
    if let Some(k) = opt("--deep-tries") {
        let k: u64 = k
            .parse()
            .expect("--deep-tries takes a whole number of tries");
        DEEP_TRIES.store(k.max(1), Ordering::Relaxed);
    }
    if let Some(x) = opt("--deep-share") {
        let x: f64 = x.parse().expect("--deep-share takes a share, 0 to 1");
        DEEP_SHARE_PPM.store((x.clamp(0.0, 1.0) * 1e6).round() as u64, Ordering::Relaxed);
    }
    // `--forks DIR`: decisions forked as the runs go (forks.rs), each option played out by the teacher.
    let forks_dir = opt("--forks");
    FORKS.store(forks_dir.is_some(), Ordering::Relaxed);
    if let Some(x) = opt("--fork-chance") {
        let x: f64 = x.parse().expect("--fork-chance takes a share, 0 to 1");
        FORK_CHANCE_PPM.store((x.clamp(0.0, 1.0) * 1e6).round() as u64, Ordering::Relaxed);
    }
    if let Some(a) = opt("--fork-antes") {
        let (lo, hi) = a.split_once('-').expect("--fork-antes takes LO-HI, as 2-6");
        FORK_ANTE_LO.store(lo.parse().expect("an ante"), Ordering::Relaxed);
        FORK_ANTE_HI.store(hi.parse().expect("an ante"), Ordering::Relaxed);
    }
    if let Some(n) = opt("--fork-best") {
        FORK_BEST.store(
            n.parse().expect("--fork-best takes a count"),
            Ordering::Relaxed,
        );
    }
    if let Some(n) = opt("--fork-copies") {
        let n: u64 = n.parse().expect("--fork-copies takes a count");
        assert!(n >= 1, "--fork-copies: at least one copy");
        FORK_COPIES.store(n, Ordering::Relaxed);
    }
    if let Some(n) = opt("--fork-salt") {
        let n: u64 = n.parse().expect("--fork-salt takes a number");
        assert!(n < 1 << 20, "--fork-salt: under a million");
        FORK_SALT.store(n, Ordering::Relaxed);
    }
    if let Some(o) = opt("--teacher-options") {
        let names: Vec<String> = o
            .split(',')
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        if let Err(e) = bm_core::teacher::set_options(&names) {
            panic!("{e}");
        }
        println!("Teacher options: {}", names.join(", "));
    }
    // `--fork-play-options a,b`: options the forks' play-outs add to those (lighter play-outs, say).
    if let Some(o) = opt("--fork-play-options") {
        let names: Vec<String> = o
            .split(',')
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        if let Err(e) = bm_core::forks::set_play_options(&names) {
            panic!("{e}");
        }
        println!("Fork play-outs add: {}", names.join(", "));
    }
    // `--leaks FILE`: the leak tally, a line per run; `--force-buy SPEC --force-out FILE`: the forced-buy forks.
    // `--forecast FILE`: forecast v0's tables (S, lab #30), for teacher option "forecast".
    if let Some(path) = opt("--forecast") {
        let text = std::fs::read_to_string(&path).expect("--forecast: reading the tables");
        bm_core::value::load_forecast(&text).unwrap_or_else(|e| panic!("--forecast {path}: {e}"));
    }
    if let Some(path) = opt("--danger-bench") {
        let f = std::fs::File::create(&path).expect("--danger-bench: creating the file");
        let _ = DANGER_OUT.set(Mutex::new(std::io::BufWriter::new(f)));
    }
    if let Some(path) = opt("--offers") {
        let f = std::fs::File::create(&path).expect("--offers: creating the file");
        let _ = OFFER_OUT.set(Mutex::new(std::io::BufWriter::new(f)));
    }
    if let Some(path) = opt("--multipliers") {
        let f = std::fs::File::create(&path).expect("--multipliers: creating the file");
        let _ = MULT_OUT.set(Mutex::new(std::io::BufWriter::new(f)));
        let at: Vec<i32> = opt("--at")
            .unwrap_or_else(|| "5,7".to_string())
            .split(',')
            .map(|a| a.trim().parse().expect("--at: antes like 5,7"))
            .collect();
        let _ = MULT_AT.set(at);
    }
    if let Some(path) = opt("--bench") {
        let f = std::fs::File::create(&path).expect("--bench: creating the file");
        let _ = BENCH_OUT.set(Mutex::new(std::io::BufWriter::new(f)));
    }
    if let Some(path) = opt("--calibrate") {
        let f = std::fs::File::create(&path).expect("--calibrate: creating the file");
        let _ = CALIB_OUT.set(Mutex::new(std::io::BufWriter::new(f)));
    }
    if let Some(path) = opt("--leaks") {
        let f = std::fs::File::create(&path).expect("--leaks: creating the file");
        let _ = LEAKS_OUT.set(Mutex::new(std::io::BufWriter::new(f)));
    }
    match (opt("--force-buy"), opt("--force-out")) {
        (Some(spec), Some(path)) => {
            let f = std::fs::File::create(&path).expect("--force-out: creating the file");
            let _ = FORCE_OUT.set(Mutex::new(std::io::BufWriter::new(f)));
            let _ = FORCE_SPEC.set(force_spec(&spec));
            if let Some(c) = opt("--force-copies") {
                FORCE_COPIES.store(
                    c.parse().expect("--force-copies takes a number"),
                    Ordering::Relaxed,
                );
            }
        }
        (None, None) => {}
        _ => panic!("--force-buy and --force-out go together"),
    }
    let details: Mutex<Vec<String>> = Mutex::new(Vec::new());
    // `--replay`: runs that went another way than recorded.
    let diverged: Mutex<Vec<(u64, String)>> = Mutex::new(Vec::new());
    // The learned value (`--value-net`), and how much it counts (`--value-weight`).
    let value_net = opt("--value-net");
    if let Some(p) = &value_net {
        if let Err(e) = learned::load(p) {
            panic!("{e}");
        }
        println!("Value network: {p}");
    }
    if let Some(w) = opt("--value-weight") {
        let w: f64 = w.parse().expect("--value-weight takes a number");
        learned::set_weight(w);
        println!("Value network weight: {w}");
    }
    // `--stake-net NETS`: the value networks' chance corrected by the stake (`--stake-mode residual|delta`).
    let stake_net = opt("--stake-net");
    let stake_mode =
        learned::StakeMode::parse(&opt("--stake-mode").unwrap_or_else(|| "residual".into()))
            .unwrap_or_else(|e| panic!("{e}"));
    if let Some(p) = &stake_net {
        assert!(
            value_net.is_some(),
            "--stake-net corrects the chance of --value-net's networks: give both"
        );
        let reach = bm_core::teacher::options().iter().any(|o| {
            o.strip_prefix("reach=")
                .and_then(|k| k.parse::<f64>().ok())
                .is_some_and(|k| k >= 1.0)
        });
        assert!(
            !(reach && stake_mode == learned::StakeMode::Residual),
            "a residual stake correction corrects the win chance; teacher option reach rates by another"
        );
        if let Err(e) = learned::load_stake(p, stake_mode) {
            panic!("{e}");
        }
        println!("Stake correction ({}): {p}", stake_mode.name());
    }
    assert!(
        !OFFSETS.load(Ordering::Relaxed) || value_net.is_some(),
        "offsets are the value networks' log-odds: give --value-net"
    );
    let bot_label = opt("--bot").unwrap_or_else(|| "greedy".into());
    let (bot, bot_name): (Bot, &str) = match (bot_label.as_str(), value_net.is_some()) {
        ("greedy", _) => (greedy_move, "greedy bot"),
        ("teacher", false) => (teacher_move, "teacher bot"),
        ("teacher", true) => (teacher_move, "teacher bot with a learned value"),
        (other, _) => panic!("unknown bot {other:?}: greedy or teacher"),
    };
    assert!(
        !(FORKS.load(Ordering::Relaxed) || diagnose.is_some() || FORCE_OUT.get().is_some())
            || bot_label == "teacher",
        "--forks, --force-buy and --diagnose play options out with the teacher: give --bot teacher"
    );
    let bot_name = if replay.is_some() {
        "replayed runs"
    } else {
        bot_name
    };
    // How each run ended, in seed order (for paired comparisons), when there aren't too many runs.
    let stages: Option<Mutex<Vec<u8>>> =
        (target <= 50_000).then(|| Mutex::new(vec![b'?'; target as usize]));
    // `--endless`: how far each win got after it, in seed order (A for no blind further ... M for all twelve; a
    // dash for a loss), for paired comparisons of how strong the wins are.
    let endless_marks: Option<Mutex<Vec<u8>>> = (target <= 50_000
        && ENDLESS.load(Ordering::Relaxed))
    .then(|| Mutex::new(vec![b'?'; target as usize]));
    let (record_dir, mode) = match (
        opt("--record"),
        opt("--record-moves"),
        opt("--record-policy"),
        &offsets_into,
    ) {
        (Some(d), None, None, None) => (Some(d), 1),
        (None, Some(d), None, None) => (Some(d), 2),
        (None, None, Some(d), None) => (Some(d), 3),
        (None, None, None, Some(d)) => (Some(d.clone()), 1),
        (None, None, None, None) => (None, 0),
        _ => panic!("--record, --record-moves, or --record-policy, not more than one"),
    };
    assert!(
        !OFFSETS.load(Ordering::Relaxed) || mode == 1,
        "--offsets keeps the value networks' log-odds of the recorded positions: give --record DIR"
    );
    RECORD_MODE.store(mode, Ordering::Relaxed);
    RECORD.store(record_dir.is_some(), Ordering::Relaxed);
    let recorder = record_dir.map(|d| {
        let d = PathBuf::from(d);
        Mutex::new(if offsets_into.is_some() {
            Recorder::offsets_into(d, target)
        } else {
            Recorder::new(d, target)
        })
    });
    let fork_recorder = forks_dir.map(|d| {
        let mut r = Recorder::new(PathBuf::from(d), target);
        r.forks = true;
        Mutex::new(r)
    });
    let diagnoses: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let watch = std::env::var("BM_WATCH_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    if let Some(w) = &watch {
        let dir = w.join("samples");
        let _ = std::fs::create_dir_all(&dir);
        for f in sample_files(&dir, "best-")
            .into_iter()
            .chain(sample_files(&dir, "typical-"))
            .chain(sample_files(&dir, "reroll-"))
        {
            let _ = std::fs::remove_file(f); // a rerun of the job replaces the last run's samples
        }
    }

    let next = AtomicU64::new(0);
    // Runs that rerolled a boss, saved for the viewer's "Boss rerolls" (up to KEEP_REROLLS).
    let rerolls_saved = AtomicU64::new(0);
    let finished = AtomicBool::new(false);
    let totals = Mutex::new(Totals::new());
    let offer: Mutex<Option<(u64, RunSummary)>> = Mutex::new(None);
    let best = Mutex::new(Best::new());
    let start = Instant::now();
    let deadline = seconds.map(Duration::from_secs_f64);
    println!(
        "Baseline: the {bot_name} on {threads} threads, {target} runs (Red Deck, {}).",
        STAKES[usize::from(stake) - 1]
    );

    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut local = Totals::new();
                    let mut merged = Instant::now();
                    loop {
                        let over = deadline.is_some_and(|d| start.elapsed() >= d);
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= target || over {
                            break;
                        }
                        let mut other_way = false;
                        let mut s = match &replay {
                            None => play(run_seed(base, i), i, run_salt(i), true, bot, None),
                            Some((runs, _, _)) => {
                                let r = &runs[i as usize];
                                let s = play(r.seed.clone(), i, run_salt(i), true, bot, Some(&r.moves));
                                if s.refused
                                    || s.unfinished
                                    || s.moves != r.moves.len() as u64
                                    || s.won != r.won
                                    || s.stage != r.end_stage
                                    || (RECORD_MODE.load(Ordering::Relaxed) == 1
                                        && s.recorded
                                            .as_ref()
                                            .is_some_and(|rec| rec.at.len() != r.rows))
                                {
                                    other_way = true;
                                    diverged.lock().unwrap().push((i, format!(
                                        "run {i} (seed {}): recorded {} moves, {}; replayed {} moves, {}{}",
                                        r.seed,
                                        r.moves.len(),
                                        if r.won { "won".into() } else { format!("ended at stage {}", r.end_stage) },
                                        s.moves,
                                        if s.won { "won".into() } else { format!("ended at stage {}", s.stage) },
                                        if s.refused { " (a move refused)" } else if s.unfinished { " (not over)" } else { "" }
                                    )));
                                }
                                s
                            }
                        };
                        // A run that went another way on today's engine is left out of every count (the totals,
                        // the samples, the runs table, the diagnosis): what it played is not what the recording
                        // played. Its letter in run_stages is how the recording ended, so the runs still pair.
                        if other_way {
                            if let (Some(st), Some((runs, _, _))) = (&stages, &replay) {
                                st.lock().unwrap()[i as usize] = b'A' + runs[i as usize].end_stage.min(24) as u8;
                            }
                            local.left_out += 1;
                            continue;
                        }
                        if let Some(d) = s.detail.take() {
                            details.lock().unwrap().push(d);
                        }
                        if let Some(d) = s.diagnosis.clone() {
                            diagnoses.lock().unwrap().push(d);
                        }
                        if let Some(r) = &fork_recorder {
                            r.lock().unwrap().add(RecordedRun {
                                run: i,
                                seed: s.seed.clone(),
                                won: s.won,
                                end_stage: s.stage,
                                end_ante: s.end,
                                endless: -1.0,
                                rec: fork_rows(i, &s),
                                moves: Vec::new(),
                            });
                        }
                        if let Some(st) = &stages {
                            st.lock().unwrap()[i as usize] = b'A' + s.stage.min(24) as u8;
                        }
                        if let Some(em) = &endless_marks {
                            em.lock().unwrap()[i as usize] = s.endless.map_or(b'-', |d| b'A' + d as u8);
                        }
                        if let (Some(rec), Some(r)) = (s.recorded.take(), &recorder) {
                            r.lock().unwrap().add(RecordedRun {
                                run: i,
                                seed: s.seed.clone(),
                                won: s.won,
                                end_stage: s.stage,
                                end_ante: s.end,
                                endless: s.endless.map_or(-1.0, |d| d as f32),
                                rec,
                                moves: s.record.clone().unwrap_or_default(),
                            });
                        }
                        local.add(&s);
                        if let (Some(w), Some(rec)) = (&watch, &s.record) {
                            if s.boss_rerolls > 0
                                && rerolls_saved.fetch_add(1, Ordering::Relaxed) < KEEP_REROLLS
                            {
                                write_atomic(
                                    &w.join("samples").join(format!("reroll-{i:010}.json")),
                                    &sample_json(&s, rec, "reroll", i, bot_name),
                                );
                            }
                        }
                        let mut b = best.lock().unwrap();
                        if b.wants(&s) {
                            b.add(i, s);
                        } else if i.is_multiple_of(17) {
                            drop(b);
                            *offer.lock().unwrap() = Some((i, s));
                        }
                        // Into the shared totals every 64 runs, or every half second for a slow bot.
                        if local.runs >= 64 || merged.elapsed() >= Duration::from_millis(500) {
                            totals.lock().unwrap().merge(&local);
                            local = Totals::new();
                            merged = Instant::now();
                        }
                    }
                    totals.lock().unwrap().merge(&local);
                })
            })
            .collect();

        // The reporter: progress about once a second, a sample every few seconds, a line in the log every ten.
        let reporter = scope.spawn(|| {
            let mut history: Vec<(f64, u64, f64, f64)> = Vec::new();
            let mut last_sample = Instant::now() - SAMPLE_EVERY;
            let mut last_line = Instant::now();
            let mut window: Vec<(f64, u64)> = Vec::new(); // (time, runs) for the recent rate
            let mut prev_hist = (0u64, 0.0f64); // runs and ante sum at the last history point
            loop {
                let done = finished.load(Ordering::Relaxed);
                let el = start.elapsed().as_secs_f64();
                let snapshot = {
                    let t = totals.lock().unwrap();
                    let mut c = Totals::new();
                    c.merge(&t);
                    c
                };
                window.push((el, snapshot.runs));
                window.retain(|(t, _)| el - t <= 5.0);
                let rate = match (window.first(), window.last()) {
                    (Some(a), Some(b)) if b.0 > a.0 => (b.1 - a.1) as f64 / (b.0 - a.0),
                    _ => 0.0,
                };
                if history.last().is_none_or(|h| el - h.0 >= 5.0) || done {
                    let ante_sum = snapshot.mean_ante() * snapshot.runs as f64;
                    let n = snapshot.runs - prev_hist.0;
                    let recent = if n > 0 {
                        (ante_sum - prev_hist.1) / n as f64
                    } else {
                        snapshot.mean_ante()
                    };
                    prev_hist = (snapshot.runs, ante_sum);
                    history.push((
                        el,
                        snapshot.runs,
                        recent,
                        snapshot.wins as f64 / snapshot.runs.max(1) as f64,
                    ));
                }
                if let Some(w) = &watch {
                    let dir = w.join("samples");
                    // The best runs: write the newcomers, remove the ones pushed off the list.
                    let rows = {
                        let mut b = best.lock().unwrap();
                        let Best {
                            runs,
                            written,
                            gone,
                        } = &mut *b;
                        for (i, s) in runs.iter() {
                            if !written.contains_key(i) {
                                if let Some(rec) = &s.record {
                                    let f = dir.join(format!("best-{i:010}.json"));
                                    write_atomic(&f, &sample_json(s, rec, "best", *i, bot_name));
                                    written.insert(*i, f);
                                }
                            }
                        }
                        for f in gone.drain(..) {
                            let _ = std::fs::remove_file(f);
                        }
                        b.rows(10)
                    };
                    let r = Report {
                        t: &snapshot,
                        elapsed: el,
                        rate: if done {
                            snapshot.runs as f64 / el.max(1e-9)
                        } else {
                            rate
                        },
                        target,
                        threads,
                        history: &history,
                        best: rows,
                        bot: bot_name,
                        done,
                    };
                    write_atomic(&w.join("progress.json"), &report_json(&r));
                    if last_sample.elapsed() >= SAMPLE_EVERY {
                        if let Some((i, s)) = offer.lock().unwrap().take() {
                            if let Some(rec) = &s.record {
                                let ms = SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .map_or(0, |d| d.as_millis());
                                write_atomic(
                                    &dir.join(format!("typical-{ms:015}.json")),
                                    &sample_json(&s, rec, "typical", i, bot_name),
                                );
                                prune_typical(&dir);
                                last_sample = Instant::now();
                            }
                        }
                    }
                }
                if last_line.elapsed() >= Duration::from_secs(10) || done {
                    last_line = Instant::now();
                    if FORKS.load(Ordering::Relaxed) {
                        // Forking: the forks made and their pace, and the time cap when there is one.
                        let cap = deadline.map_or(String::new(), |d| {
                            format!(
                                ", {:.0} of {:.0} minutes",
                                el / 60.0,
                                d.as_secs_f64() / 60.0
                            )
                        });
                        println!(
                            "{} runs, {} forks ({} play-outs, {:.1} s a fork){cap}",
                            snapshot.runs,
                            snapshot.forks,
                            snapshot.fork_playouts,
                            el / snapshot.forks.max(1) as f64
                        );
                    }
                    println!(
                        "{} runs ({:.0} a second): mean final ante {:.2}, {} wins ({:.3}%)",
                        snapshot.runs,
                        rate,
                        snapshot.mean_ante(),
                        snapshot.wins,
                        100.0 * snapshot.wins as f64 / snapshot.runs.max(1) as f64
                    );
                }
                if done {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1000));
            }
        });

        // Every run played: the reporter writes its last report and stops.
        for w in workers {
            w.join().expect("a worker thread failed");
        }
        finished.store(true, Ordering::Relaxed);
        reporter.join().expect("the reporter thread failed");
    });

    let t = totals.into_inner().unwrap();
    let el = start.elapsed().as_secs_f64();
    // A replayed run that went another way means the engine no longer plays what was recorded: its positions and
    // labels would be wrong, so the new recording is left without a manifest (the trainer refuses it), and a plain
    // replay (a check that today's engine still plays the recording) fails. A diagnosis alone (`--diagnose`, nothing
    // recorded) leaves those runs out of every count, names them in the report (`left_out_runs`) and carries on,
    // unless more than one in a hundred went another way (then the engine has changed too much for the recording to
    // stand for it).
    let mut diverged = diverged.into_inner().unwrap();
    diverged.sort();
    if !diverged.is_empty() {
        eprintln!(
            "{} of {} runs replayed differently from how they were recorded (the engine's rules changed since?):",
            diverged.len(),
            t.runs + t.left_out
        );
        for (_, d) in diverged.iter().take(10) {
            eprintln!("  {d}");
        }
        let recording = recorder.is_some() || fork_recorder.is_some();
        if recording || diagnose.is_none() || t.left_out * 100 > (t.runs + t.left_out).max(1) {
            std::process::exit(1);
        }
        eprintln!("Those runs are left out of the report and the diagnosis; the rest go on.");
    }
    if let Some(r) = recorder {
        let mut r = r.into_inner().unwrap();
        r.finish();
        let opts = bm_core::teacher::options();
        let about = match &replay {
            // A replay keeps how the runs were played; only the encoding is this code's.
            Some((_, about, _)) => about.clone(),
            None => format!(
                " \"bot\": {},\n \"seed_base\": {base},\n \"value_net\": {},\n \"value_weight\": {},\n \
                 \"teacher_options\": [{}],\n \"stake_net\": {},\n \"stake_mode\": {},\n \"wins\": {},\n \
                 \"seconds\": {}",
                esc(bot_name),
                value_net.as_deref().map_or("null".into(), esc),
                num(learned::weight()),
                opts.iter().map(|o| esc(o)).collect::<Vec<_>>().join(", "),
                stake_net.as_deref().map_or("null".into(), esc),
                learned::stake_mode().map_or("null".into(), |m| esc(m.name())),
                t.wins,
                num(el)
            ),
        };
        r.manifest(
            &about,
            value_net
                .as_deref()
                .filter(|_| OFFSETS.load(Ordering::Relaxed)),
        );
        println!(
            "Recorded {} positions from {} runs in {} chunks: {}",
            r.rows,
            r.runs,
            r.chunks,
            r.dir.display()
        );
    }
    if let Some(r) = fork_recorder {
        let mut r = r.into_inner().unwrap();
        r.finish();
        let opts = bm_core::teacher::options();
        let about = format!(
            " \"bot\": {},\n \"seed_base\": {base},\n \"value_net\": {},\n \"value_weight\": {},\n \
             \"teacher_options\": [{}],\n \"replayed_from\": {},\n \"forks\": {},\n \"chosen_best\": {},\n \
             \"made_best\": {},\n \"mean_regret\": {},\n \"seconds\": {}",
            esc(bot_name),
            value_net.as_deref().map_or("null".into(), esc),
            num(learned::weight()),
            opts.iter().map(|o| esc(o)).collect::<Vec<_>>().join(", "),
            opt("--replay").map_or("null".into(), |d| esc(&d)),
            t.forks,
            num(t.fork_agree as f64 / t.forks.max(1) as f64),
            num(t.fork_made_agree as f64 / t.forks.max(1) as f64),
            num(t.fork_regret / t.forks.max(1) as f64),
            num(el)
        );
        r.manifest(&about, None);
        println!(
            "Forked {} decisions ({} play-outs) from {} runs: {} rows in {} chunks: {}. The teacher's own choice went \
             best at {:.1}%, giving away {:.3} in win rate on average.",
            t.forks,
            t.fork_playouts,
            r.runs,
            r.rows,
            r.chunks,
            r.dir.display(),
            100.0 * t.fork_agree as f64 / t.forks.max(1) as f64,
            t.fork_regret / t.forks.max(1) as f64
        );
    }
    let history = vec![(
        el,
        t.runs,
        t.mean_ante(),
        t.wins as f64 / t.runs.max(1) as f64,
    )];
    let r = Report {
        t: &t,
        elapsed: el,
        rate: t.runs as f64 / el.max(1e-9),
        target,
        threads,
        history: &history,
        best: best.lock().unwrap().rows(KEEP_BEST),
        bot: bot_name,
        done: true,
    };
    if let Some(out) = AUDIT_OUT.get() {
        use std::io::Write as _;
        out.lock().unwrap().flush().expect("--audit-shops: writing");
    }
    for (out, what) in [
        (LEAKS_OUT.get(), "--leaks"),
        (CALIB_OUT.get(), "--calibrate"),
        (BENCH_OUT.get(), "--bench"),
        (MULT_OUT.get(), "--multipliers"),
        (OFFER_OUT.get(), "--offers"),
        (DANGER_OUT.get(), "--danger-bench"),
        (FORCE_OUT.get(), "--force-out"),
    ] {
        if let Some(out) = out {
            use std::io::Write as _;
            out.lock()
                .unwrap()
                .flush()
                .unwrap_or_else(|e| panic!("{what}: writing: {e}"));
        }
    }
    let mut text = report_json(&r);
    // What the runs were played with, so two reports can be checked to pair seed by seed
    // (scripts/compare_runs.py), and each run's ending in seed order.
    let opts = bm_core::teacher::options();
    if PLAY_ON.load(Ordering::Relaxed) {
        // Never a result: lost blinds were played on, so its wins and stages mean nothing.
        text = text.replacen('{', "{\n \"play_on\": true,", 1);
    }
    let mut tail = format!(
        ",\n \"seed_base\": {base},\n \"salt\": {salt_k},\n \"value_net\": {},\n \"value_weight\": {},\n \"teacher_options\": [{}],\n \
         \"stake_net\": {},\n \"stake_mode\": {}",
        value_net.as_deref().map_or("null".into(), esc),
        if value_net.is_some() {
            num(learned::weight())
        } else {
            "null".into()
        },
        opts.iter().map(|o| esc(o)).collect::<Vec<_>>().join(", "),
        stake_net.as_deref().map_or("null".into(), esc),
        learned::stake_mode().map_or("null".into(), |m| esc(m.name())),
    );
    // The options the code had on by default and that weren't turned off ("boss-reroll", "held-cards", from
    // 13 November): a report without this line was played before they existed.
    if bot_label == "teacher" {
        let d = bm_core::teacher::defaults_in_force();
        tail += &format!(
            ",\n \"teacher_defaults\": [{}]",
            d.iter().map(|o| esc(o)).collect::<Vec<_>>().join(", ")
        );
    }
    if replay.is_some() {
        let ids: Vec<String> = diverged.iter().map(|(i, _)| i.to_string()).collect();
        tail += &format!(
            ",\n \"left_out\": {},\n \"left_out_runs\": [{}]",
            t.left_out,
            ids.join(", ")
        );
    }
    if let Some(st) = stages {
        let st = String::from_utf8(st.into_inner().unwrap()).expect("letters");
        tail += &format!(",\n \"run_stages\": {}", esc(&st));
    }
    if let Some(em) = endless_marks {
        let em = String::from_utf8(em.into_inner().unwrap()).expect("letters");
        tail += &format!(",\n \"run_endless\": {}", esc(&em));
    }
    let end = text.rfind("\n}").expect("the report ends with its brace");
    text.replace_range(end.., &format!("{tail}\n}}\n"));
    if let Some(p) = out {
        let p = Path::new(&p);
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir).expect("make the results folder");
        }
        std::fs::write(p, &text).expect("write the results");
        println!("Results: {}", p.display());
    }
    if let Some(p) = runs_csv {
        let mut rows = details.into_inner().unwrap();
        rows.sort();
        let mut text = String::from(DETAIL_HEADER);
        for r in rows {
            text.push('\n');
            text.push_str(&r);
        }
        text.push('\n');
        std::fs::write(&p, text).expect("write the runs table");
        println!("Runs table: {p}");
    }
    if let Some(p) = diagnose {
        let mut rows = diagnoses.into_inner().unwrap();
        rows.sort_by_key(|r| {
            r.split(',')
                .nth(1)
                .and_then(|n| n.parse::<u64>().ok())
                .unwrap_or(0)
        });
        let mut text = String::from(DIAGNOSIS_HEADER);
        for r in rows {
            text.push('\n');
            text.push_str(&r);
        }
        text.push('\n');
        if let Some(dir) = Path::new(&p).parent() {
            std::fs::create_dir_all(dir).expect("make the results folder");
        }
        std::fs::write(&p, text).expect("write the diagnosis");
        println!(
            "Diagnosis: {p} ({} lost blinds played again with deeper search, {} beaten)",
            t.deep, t.deep_won
        );
    }
    // A replayed run with a refused move went another way and is left out above, so no counted run may have one
    // (refused_moves counts runs: each stops at its first).
    assert!(
        t.refused == 0,
        "the engine refused a move in {} runs",
        t.refused
    );
}
