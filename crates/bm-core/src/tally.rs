//! What a run did, move by move, for the live numbers a job shows (`make watch`): the jokers it took, packs
//! opened, rerolls, skips, vouchers, blinds beaten, the hands it played and its biggest one, and how it
//! ended. `env::Env` keeps one per run and hands over a `RunEnd` when the run finishes, so the network's
//! training can show the same breakdown as `examples/baseline.rs` (whose counting this matches).

use crate::blinds::BlindKind;
use crate::card::{Edition, Enhancement, Seal};
use crate::content::{ConsumableSet, VoucherKind};
use crate::env::MoveKind;
use crate::joker_data::JokerKind;
use crate::packs::PackCard;
use crate::shop::RowItem;
use crate::{Phase, Run};

/// What ends a run cut short by its player's move limit.
pub const CUT: &str = "Too many moves";

/// A run's counts so far.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tally {
    /// Moves that went through.
    pub moves: u64,
    /// Moves the game refused (they change nothing).
    pub refused: u64,
    pub rerolls: u64,
    pub skips: u64,
    pub packs: u64,
    pub vouchers: u64,
    /// Blinds beaten (cash-outs).
    pub blinds_beaten: u64,
    /// Jokers bought from the shop or taken from packs, in order.
    pub bought: Vec<JokerKind>,
    /// Cumulative positive money gains across moves (cash-outs, econ jokers, sales, tarots).
    pub money_earned: u64,
    /// Cumulative money spent or drained across moves (shop buys, packs, vouchers, rerolls, rentals).
    pub money_spent: u64,
    /// Consumables used (via UseConsumable, BuyAndUse, or PackChoose).
    pub planets_used: u64,
    pub tarots_used: u64,
    pub spectrals_used: u64,
    /// Jokers sold during the run.
    pub jokers_sold: u64,
    /// Higher-stake stickers on jokers bought from shop or packs.
    pub eternals_bought: u64,
    pub perishables_bought: u64,
    pub rentals_bought: u64,
    /// Hands played, by `HandType` index.
    pub hands: [u64; 12],
    /// The biggest single hand.
    pub best_hand: f64,
    /// The bosses the run faced (selected), in order (lab #38, B's rule on the boss columns: deaths by boss against
    /// how often each boss comes).
    pub bosses: Vec<&'static str>,
    /// Each shop the run left: [ante, money as it opened, money as it was left, rerolls in it] (lab #38: the
    /// economy, the ante-5 wall of the exchange evaluation).
    pub shops: Vec<[i64; 4]>,
    /// The shop now open: (ante, money as it opened, rerolls before it).
    pub shop_open: Option<(i64, i64, u64)>,
    /// The ante of the blind last selected: a shop counts under the ante of the blind it follows (B's note: the
    /// ante goes up at a boss's end, before its cash-out).
    pub blind_ante: i64,
    /// B's hand-order gap (lab #38), counted when the evaluator asks (`Env::measure_order`): hands played with two or
    /// more jokers, those some other joker order would have scored more, and those where it would have beaten the
    /// blind the order used did not.
    pub order: [u64; 3],
    /// Native offered/bought/scaling telemetry (zero extra GPU cost across training + eval runs).
    pub jokers_offered: Vec<JokerKind>,
    pub vouchers_offered: Vec<VoucherKind>,
    pub vouchers_bought: Vec<VoucherKind>,
    pub consumables_sold: u64,
    pub consumables_used_in_pack: u64,
    /// `(joker.sort_id, rounds_held)` incremented at each CashOut for every currently held joker.
    pub joker_rounds: Vec<(u64, u32)>,
}

/// A move about to be made, read before it changes the run: the joker or consumable it would take, money and score before.
#[derive(Clone, Copy, Debug)]
pub struct Pending {
    kind: MoveKind,
    joker: Option<(JokerKind, bool, bool, bool)>,
    voucher: Option<VoucherKind>,
    consumable_used: Option<ConsumableSet>,
    in_pack_before: bool,
    money_before: i64,
    chips_before: f64,
}

impl Tally {
    pub fn before(run: &Run, kind: MoveKind, arg: u64) -> Pending {
        let idx = (arg & 0xFF) as usize;
        let joker = match kind {
            MoveKind::Buy | MoveKind::BuyAndUse => run
                .shop
                .as_ref()
                .and_then(|sh| sh.row.get(idx))
                .and_then(|slot| match &slot.item {
                    RowItem::Joker(j) => Some((j.kind, j.eternal, j.perishable, j.rental)),
                    _ => None,
                }),
            MoveKind::PackChoose => {
                run.pack
                    .as_ref()
                    .and_then(|p| p.cards.get(idx))
                    .and_then(|c| match c {
                        PackCard::Joker(j) => Some((j.kind, j.eternal, j.perishable, j.rental)),
                        _ => None,
                    })
            }
            _ => None,
        };
        let consumable_used = match kind {
            MoveKind::UseConsumable => run.consumables.get(idx).map(|c| c.kind.set()),
            MoveKind::BuyAndUse => {
                run.shop
                    .as_ref()
                    .and_then(|sh| sh.row.get(idx))
                    .and_then(|slot| match &slot.item {
                        RowItem::Consumable(c) => Some(c.kind.set()),
                        _ => None,
                    })
            }
            MoveKind::PackChoose => {
                run.pack
                    .as_ref()
                    .and_then(|p| p.cards.get(idx))
                    .and_then(|c| match c {
                        PackCard::Consumable(c) => Some(c.kind.set()),
                        _ => None,
                    })
            }
            _ => None,
        };
        let voucher = (kind == MoveKind::RedeemVoucher)
            .then(|| {
                run.shop
                    .as_ref()
                    .and_then(|sh| sh.vouchers.get(idx))
                    .map(|v| v.voucher)
            })
            .flatten();
        Pending {
            kind,
            joker,
            voucher,
            consumable_used,
            in_pack_before: run.phase == Phase::Pack,
            money_before: run.money,
            chips_before: run.round_chips,
        }
    }

    /// Count a move after it was tried; a refused one counts only as refused.
    pub fn after(&mut self, run: &Run, p: Pending, refused: bool) {
        if refused {
            self.refused += 1;
            return;
        }
        self.moves += 1;
        let dm = run.money - p.money_before;
        if dm > 0 {
            self.money_earned += dm as u64;
        } else if dm < 0 {
            self.money_spent += (-dm) as u64;
        }
        if let Some(set) = p.consumable_used {
            match set {
                ConsumableSet::Planet => self.planets_used += 1,
                ConsumableSet::Tarot => self.tarots_used += 1,
                ConsumableSet::Spectral => self.spectrals_used += 1,
            }
        }
        match p.kind {
            MoveKind::Buy | MoveKind::BuyAndUse | MoveKind::PackChoose => {
                if let Some((jk, eternal, perishable, rental)) = p.joker {
                    self.bought.push(jk);
                    if eternal {
                        self.eternals_bought += 1;
                    }
                    if perishable {
                        self.perishables_bought += 1;
                    }
                    if rental {
                        self.rentals_bought += 1;
                    }
                }
            }
            MoveKind::SellJoker => self.jokers_sold += 1,
            MoveKind::SellConsumable => self.consumables_sold += 1,
            MoveKind::UseConsumable if p.in_pack_before => self.consumables_used_in_pack += 1,
            MoveKind::Reroll => {
                self.rerolls += 1;
                self.record_shop_offers(run, false);
            }
            MoveKind::SkipBlind => self.skips += 1,
            MoveKind::OpenBooster => {
                self.packs += 1;
                if let Some(pack) = run.pack.as_ref() {
                    for c in &pack.cards {
                        if let PackCard::Joker(j) = c {
                            if !self.jokers_offered.contains(&j.kind) {
                                self.jokers_offered.push(j.kind);
                            }
                        }
                    }
                }
            }
            MoveKind::RedeemVoucher => {
                self.vouchers += 1;
                if let Some(vk) = p.voucher {
                    self.vouchers_bought.push(vk);
                }
            }
            MoveKind::CashOut => {
                self.blinds_beaten += 1;
                for j in &run.jokers {
                    if let Some((_, r)) = self.joker_rounds.iter_mut().find(|(id, _)| *id == j.sort_id) {
                        *r += 1;
                    } else {
                        self.joker_rounds.push((j.sort_id, 1));
                    }
                }
                self.shop_open = Some((self.blind_ante, run.money, self.rerolls));
                self.record_shop_offers(run, true);
            }
            MoveKind::LeaveShop => {
                if let Some((ante, open, r0)) = self.shop_open.take() {
                    self.shops
                        .push([ante, open, run.money, (self.rerolls - r0) as i64]);
                }
            }
            MoveKind::SelectBlind => {
                self.blind_ante = i64::from(run.ante);
                if let Some(b) = run.blind.as_ref() {
                    if matches!(b.kind, BlindKind::Boss(_)) {
                        self.bosses.push(blind_name(b.kind));
                    }
                }
            }
            MoveKind::Play => {
                if let Some(h) = run.last_hand {
                    self.hands[h as usize] += 1;
                }
                let scored = if run.round_chips >= p.chips_before {
                    run.round_chips - p.chips_before
                } else {
                    run.round_chips
                };
                self.best_hand = self.best_hand.max(scored);
            }
            _ => {}
        }
    }
}

impl Tally {
    fn record_shop_offers(&mut self, run: &Run, include_vouchers: bool) {
        let Some(sh) = run.shop.as_ref() else {
            return;
        };
        for slot in &sh.row {
            if let RowItem::Joker(j) = &slot.item {
                if !self.jokers_offered.contains(&j.kind) {
                    self.jokers_offered.push(j.kind);
                }
            }
        }
        if include_vouchers {
            for v in &sh.vouchers {
                if !self.vouchers_offered.contains(&v.voucher) {
                    self.vouchers_offered.push(v.voucher);
                }
            }
        }
    }

    /// One hand's order check (`Env::measure_order`): the score with the jokers' order used, the best any order
    /// scores, and what the blind still needed.
    pub fn order_check(&mut self, used: f64, best: f64, needed: f64) {
        self.order[0] += 1;
        if best > used * (1.0 + 1e-9) + 1e-9 {
            self.order[1] += 1;
            if used < needed && best >= needed {
                self.order[2] += 1;
            }
        }
    }
}

/// How a run ended, with its counts.
#[derive(Clone, Debug, PartialEq)]
pub struct RunEnd {
    pub won: bool,
    /// The ante it ended in (1 to 8), 9 for a win.
    pub ante: u8,
    /// What ended it: the blind it lost to, `CUT` for a run cut short, "" for a win.
    pub lost_to: &'static str,
    pub money: i64,
    /// The jokers it held at the end.
    pub held: Vec<JokerKind>,
    /// Final scaling stacks for each held joker: `(kind, chips, mult, x_mult, rounds_held)`.
    pub held_stacks: Vec<(JokerKind, f64, f64, f64, u32)>,
    /// Final deck composition (cards in playing_cards and their upgrades).
    pub deck_size: u64,
    pub enhanced_cards: u64,
    pub edition_cards: u64,
    pub seal_cards: u64,
    /// Total hand level upgrades gained across all 12 hand types (`sum(level - 1)`) and highest hand level.
    pub hand_levels_gained: u64,
    pub max_hand_level: u64,
    pub tally: Tally,
}

impl RunEnd {
    /// A run that is over: won, or lost to the blind it was in.
    pub fn new(run: &Run, tally: Tally) -> RunEnd {
        let lost_to = if run.won {
            ""
        } else {
            run.blind.as_ref().map_or("unknown", |b| blind_name(b.kind))
        };
        RunEnd::with(run, tally, lost_to)
    }

    /// A run its player's move limit cut short, counted as lost.
    pub fn cut(run: &Run, tally: Tally) -> RunEnd {
        RunEnd::with(run, tally, CUT)
    }

    fn with(run: &Run, tally: Tally, lost_to: &'static str) -> RunEnd {
        let won = run.won && lost_to.is_empty();
        let mut enhanced_cards = 0u64;
        let mut edition_cards = 0u64;
        let mut seal_cards = 0u64;
        for &cid in &run.playing_cards {
            let c = run.card(cid);
            if c.enhancement != Enhancement::None {
                enhanced_cards += 1;
            }
            if c.edition != Edition::None {
                edition_cards += 1;
            }
            if c.seal != Seal::None {
                seal_cards += 1;
            }
        }
        let mut hand_levels_gained = 0u64;
        let mut max_hand_level = 1u64;
        for h in &run.hand_levels.hands {
            let lvl = h.level.max(1) as u64;
            hand_levels_gained += lvl - 1;
            max_hand_level = max_hand_level.max(lvl);
        }
        let held_stacks: Vec<(JokerKind, f64, f64, f64, u32)> = run
            .jokers
            .iter()
            .map(|j| {
                let rounds = tally
                    .joker_rounds
                    .iter()
                    .find_map(|&(id, r)| (id == j.sort_id).then_some(r))
                    .unwrap_or(0);
                (j.kind, j.chips, j.mult, j.x_mult, rounds)
            })
            .collect();
        RunEnd {
            won,
            ante: if won { 9 } else { run.ante.clamp(1, 8) as u8 },
            lost_to,
            money: run.money,
            held: run.jokers.iter().map(|j| j.kind).collect(),
            held_stacks,
            deck_size: run.playing_cards.len() as u64,
            enhanced_cards,
            edition_cards,
            seal_cards,
            hand_levels_gained,
            max_hand_level,
            tally,
        }
    }
}

pub fn blind_name(kind: BlindKind) -> &'static str {
    match kind {
        BlindKind::Small => "Small Blind",
        BlindKind::Big => "Big Blind",
        BlindKind::Boss(b) => b.name(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bots::greedy_move;
    use crate::env::{Env, MoveKind};
    use crate::Phase;

    /// Greedy runs through `Env`: its tally of each finished run matches the moves made, as
    /// `examples/baseline.rs` counts them.
    #[test]
    fn a_finished_run_reports_its_moves_and_ending() {
        let mut env = Env::new(7, 1);
        for game in 0..3 {
            let mut want = Tally::default();
            let mut kinds = Vec::new();
            let mut step = 0u64;
            let start_money = env.run.money;
            let end = loop {
                let (k, a) = greedy_move(&env.run, game << 20 | step);
                let joker = Tally::before(&env.run, k, a).joker.map(|x| x.0);
                let info = env.step(k as i64, a);
                assert!(!info.refused, "the greedy bot only makes legal moves");
                kinds.push(k);
                want.bought.extend(joker);
                step += 1;
                if info.done {
                    break env
                        .ended
                        .take()
                        .expect("a finished run hands over its ending");
                }
                assert!(env.ended.is_none());
                assert!(step < 5000, "a greedy run ends");
            };
            let count = |m: MoveKind| kinds.iter().filter(|&&k| k == m).count() as u64;
            assert_eq!(end.tally.moves, kinds.len() as u64);
            assert_eq!(end.tally.refused, 0);
            assert_eq!(end.tally.rerolls, count(MoveKind::Reroll));
            assert_eq!(end.tally.skips, count(MoveKind::SkipBlind));
            assert_eq!(end.tally.packs, count(MoveKind::OpenBooster));
            assert_eq!(end.tally.vouchers, count(MoveKind::RedeemVoucher));
            assert_eq!(end.tally.blinds_beaten, count(MoveKind::CashOut));
            assert_eq!(end.tally.jokers_sold, count(MoveKind::SellJoker));
            assert_eq!(end.tally.hands.iter().sum::<u64>(), count(MoveKind::Play));
            assert_eq!(end.tally.bought, want.bought);
            assert_eq!(
                start_money + end.tally.money_earned as i64 - end.tally.money_spent as i64,
                end.money,
                "money earned minus spent reconciles with ending money"
            );
            assert!(end.deck_size > 0);
            assert!(end.max_hand_level >= 1);
            assert!(end.tally.best_hand > 0.0);
            if end.won {
                assert_eq!((end.ante, end.lost_to), (9, ""));
            } else {
                assert!(
                    (1..=8).contains(&end.ante) && !end.lost_to.is_empty() && end.lost_to != CUT
                );
            }
            assert_eq!(
                env.tally,
                Tally::default(),
                "the next run starts with a clean tally"
            );
            assert_eq!(env.run.phase, Phase::BlindSelect);
        }
    }

    #[test]
    fn a_refused_move_counts_as_refused_only() {
        let mut env = Env::new(3, 1);
        let info = env.step(MoveKind::Play as i64, 0b1);
        assert!(info.refused, "no playing before a blind is chosen");
        let info = env.step(99, 0);
        assert!(info.refused, "no such kind of move");
        assert_eq!(
            env.tally,
            Tally {
                refused: 2,
                ..Tally::default()
            }
        );
        let end = RunEnd::cut(&env.run, std::mem::take(&mut env.tally));
        assert_eq!((end.won, end.ante, end.lost_to), (false, 1, CUT));
        assert_eq!(end.tally.refused, 2);
    }
}
