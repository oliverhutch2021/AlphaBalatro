//! The hand planner: what to build towards this round, and so which cards to keep, play or throw now.
//!
//! A plan is a hand to build: a flush in one suit, three or four of a kind on one rank, a full house on two
//! ranks, a straight on five ranks, or simply playing the best hand every time. Each plan says, for any
//! hand, what to keep and what to throw: the throw is a discard while discards last, and after that, with
//! hands to spare, a hand played only to draw new cards (digging). Whatever the plan, a hand that beats the
//! blind is played as soon as it is there. The last hand is played once the discards are gone, never before
//! (with one hand, as against The Needle, the discards are the only way to a better hand).
//!
//! The planner tries every plan the hand allows many times on fair copies of the round: the deck's hidden
//! order is reshuffled in each, so it never learns the real draws, only the odds a player can work out from
//! the cards left in the deck. It picks the plan that beats the blind most often (then the one that gets
//! closest), and returns that plan's move now.

use crate::bots::preview_score;
use crate::card::{Enhancement, Rank, Suit};
use crate::env::{apply, MoveKind};
use crate::observe::fair_copy;
use crate::state::{Phase, Run};

/// Tries per plan. More is steadier and slower (`value::Scales::rounds`).
pub const TRIES: u64 = 10;

fn try_count(n: u64) -> u64 {
    crate::value::scale(n as usize, crate::value::scales().rounds) as u64
}
/// Most plans tried in one decision (the best-looking ones first).
const MAX_PLANS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// Play the best hand each time (discarding the cards outside it while discards last).
    Best,
    Flush(Suit),
    /// Three or four of a kind.
    Kind(Rank),
    /// A full house on two ranks (three of the first).
    House(Rank, Rank),
    /// A straight on the five ranks from `low` up (1 = Ace low).
    Straight(u8),
}

/// A hand card as plans see it: rank id (1..=14 where needed), suit, and whether it counts for either.
#[derive(Clone, Copy)]
pub(crate) struct Seen {
    rank: u8,
    suit: Suit,
    stone: bool,
    wild: bool,
}

pub(crate) fn seen(run: &Run) -> Vec<Seen> {
    run.hand
        .iter()
        .map(|&id| {
            let c = run.card(id);
            let hidden = c.face_down;
            Seen {
                rank: if hidden { 0 } else { c.rank.id() },
                suit: if hidden { Suit::Spades } else { c.suit },
                stone: c.enhancement == Enhancement::Stone || hidden,
                wild: c.enhancement == Enhancement::Wild && !hidden,
            }
        })
        .collect()
}

fn in_window(rank: u8, low: u8) -> bool {
    let r = if low == 1 && rank == 14 { 1 } else { rank };
    (low..low + 5).contains(&r)
}

impl Plan {
    /// Hand positions this plan keeps.
    pub(crate) fn keep(self, hand: &[Seen]) -> u64 {
        let mut mask = 0u64;
        match self {
            Plan::Best => {}
            Plan::Flush(s) => {
                for (i, c) in hand.iter().enumerate() {
                    if !c.stone && (c.suit == s || c.wild) {
                        mask |= 1 << i;
                    }
                }
            }
            Plan::Kind(r) => {
                for (i, c) in hand.iter().enumerate() {
                    if !c.stone && c.rank == r.id() {
                        mask |= 1 << i;
                    }
                }
            }
            Plan::House(a, b) => {
                for (i, c) in hand.iter().enumerate() {
                    if !c.stone && (c.rank == a.id() || c.rank == b.id()) {
                        mask |= 1 << i;
                    }
                }
            }
            Plan::Straight(low) => {
                let mut got = 0u32;
                for (i, c) in hand.iter().enumerate() {
                    let bit = if low == 1 && c.rank == 14 { 1 } else { c.rank };
                    if !c.stone && in_window(c.rank, low) && got & (1 << bit) == 0 {
                        got |= 1 << bit;
                        mask |= 1 << i;
                    }
                }
            }
        }
        mask
    }

    /// The plans this hand allows (Best always), most promising first.
    pub(crate) fn options(hand: &[Seen]) -> Vec<Plan> {
        let mut by_rank = [0u8; 15];
        let mut by_suit = [0u8; 4];
        let mut wild = 0u8;
        for c in hand.iter().filter(|c| !c.stone) {
            by_rank[c.rank as usize] += 1;
            if c.wild {
                wild += 1;
            } else {
                by_suit[c.suit as usize] += 1;
            }
        }
        let mut out = vec![(0u8, Plan::Best)];
        for s in Suit::ALL {
            let n = by_suit[s as usize] + wild;
            if n >= 3 {
                out.push((n * 2, Plan::Flush(s)));
            }
        }
        let mut pairs: Vec<Rank> = Rank::ALL
            .iter()
            .rev()
            .copied()
            .filter(|r| by_rank[r.id() as usize] >= 2)
            .collect();
        for &r in &pairs {
            out.push((by_rank[r.id() as usize] * 2 + 1, Plan::Kind(r)));
        }
        if pairs.len() >= 2 {
            pairs.sort_by_key(|r| std::cmp::Reverse((by_rank[r.id() as usize], r.id())));
            out.push((9, Plan::House(pairs[0], pairs[1])));
        }
        for low in 1..=10u8 {
            let have = (low..low + 5)
                .filter(|&r| by_rank[if r == 1 { 14 } else { r as usize }] > 0)
                .count() as u8;
            if have >= 3 {
                out.push((have * 2, Plan::Straight(low)));
            }
        }
        out.sort_by_key(|(k, _)| std::cmp::Reverse(*k));
        let mut plans: Vec<Plan> = out.into_iter().map(|(_, p)| p).collect();
        plans.truncate(MAX_PLANS);
        if !plans.contains(&Plan::Best) {
            plans.push(Plan::Best);
        }
        plans
    }
}

/// The plans this hand allows, most promising first for this run: by how far each shape is built (as
/// `Plan::options`), and by what the jokers pay for in the cards it keeps (a flush in Ancient Joker's or
/// Bloodstone's suit, Kings with Baron, copies of The Idol's card...). For the value's quick players, so they
/// chase what the run's jokers pay for as a player would.
pub(crate) fn options_for(run: &Run) -> Vec<Plan> {
    use crate::joker_data::JokerKind as J;
    let hand = seen(run);
    let mut plans = Plan::options(&hand);
    // Suit-joker digging: if holding Ancient Joker / Arrowhead / Onyx Agate / Bloodstone / Rough Gem
    // (or sin suit jokers), allow Flush(target_suit) from >=2 matching cards in hand so discard
    // candidates actively dig for the joker's suit instead of abandoning it for a random pair.
    let sm = run.smeared();
    let mut bonus_suits: Vec<Suit> = Vec::new();
    for j in run.jokers.iter().filter(|j| !j.debuffed) {
        let s = match j.kind {
            J::AncientJoker => run.ancient_suit,
            J::Arrowhead | J::WrathfulJoker => Some(Suit::Spades),
            J::OnyxAgate | J::GluttonousJoker => Some(Suit::Clubs),
            J::Bloodstone | J::LustyJoker => Some(Suit::Hearts),
            J::RoughGem | J::GreedyJoker => Some(Suit::Diamonds),
            _ => None,
        };
        if let Some(su) = s {
            if !bonus_suits.contains(&su) {
                bonus_suits.push(su);
            }
        }
    }
    for s in bonus_suits {
        if plans.contains(&Plan::Flush(s)) {
            continue;
        }
        let cnt = (0..run.hand.len())
            .filter(|&i| {
                let c = run.card(run.hand[i]);
                !c.face_down
                    && c.enhancement != Enhancement::Stone
                    && c.counts_for_flush(s, sm)
            })
            .count();
        if cnt >= 2 {
            plans.push(Plan::Flush(s));
        }
    }
    let ride_bus_no_par = !run.pareidolia()
        && run
            .jokers
            .iter()
            .any(|j| j.kind == J::RideTheBus && !j.debuffed);
    let built = |p: Plan| -> f64 {
        let n = p.keep(&hand).count_ones() as f64;
        let base = match p {
            Plan::Best => 0.0,
            Plan::Flush(_) | Plan::Straight(_) => 2.0 * n,
            Plan::Kind(_) => 2.0 * n + 1.0,
            Plan::House(..) => 9.0,
        };
        if ride_bus_no_par {
            match p {
                Plan::Kind(r) if r.is_face() => base - 12.0,
                Plan::House(a, b) if a.is_face() || b.is_face() => base - 10.0,
                Plan::Straight(low) if low >= 7 => base - 6.0,
                _ => base,
            }
        } else {
            base
        }
    };
    let pays = |p: Plan| -> f64 {
        if p == Plan::Best {
            return 0.0;
        }
        let keep = p.keep(&hand);
        (0..run.hand.len())
            .filter(|&i| keep >> i & 1 == 1)
            .map(|i| crate::value::joker_bonus(run, run.card(run.hand[i])) / 8.0)
            .sum()
    };
    let mut scored: Vec<(f64, Plan)> = plans.drain(..).map(|p| (built(p) + pays(p), p)).collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.into_iter().map(|(_, p)| p).collect()
}

/// The best hand among the usual shapes (each pair, trips, two pair, full house, flush, straight, the high
/// card), scored as the game would score it now: (score, mask). Quicker than trying every subset.
pub fn quick_best(run: &Run) -> (f64, u64) {
    let cands = shape_candidates(run);
    let mut best = (f64::MIN, cands.first().copied().unwrap_or(1));
    for &m in &cands {
        if m.count_ones() == 0 || m.count_ones() > 5 {
            continue;
        }
        let s = preview_score(run, m);
        if s > best.0 {
            best = (s, m);
        }
    }
    best
}

/// The hands `quick_best` chooses among: each pair, trips, two pair, full house, flush, straight, the high card
/// (and five of a rank with "five-kind"), with Cerulean Bell's card and The Psychic's five cards added.
pub(crate) fn shape_candidates(run: &Run) -> Vec<u64> {
    let hand = seen(run);
    let n = hand.len();
    let rules = crate::scoring::detect_rules(run);
    let mut cands: Vec<u64> = Vec::with_capacity(20);
    let mut high = (0u8, 0usize);
    let mut by_rank: [u64; 15] = [0; 15];
    let mut by_suit: [Vec<usize>; 4] = Default::default();
    let same_suit = |a: Suit, b: Suit| -> bool {
        a == b
            || (rules.smeared
                && matches!(
                    (a, b),
                    (Suit::Hearts, Suit::Diamonds)
                        | (Suit::Diamonds, Suit::Hearts)
                        | (Suit::Spades, Suit::Clubs)
                        | (Suit::Clubs, Suit::Spades)
                ))
    };
    for (i, c) in hand.iter().enumerate() {
        if c.stone {
            continue;
        }
        if c.rank > high.0 {
            high = (c.rank, i);
        }
        by_rank[c.rank as usize] |= 1 << i;
        for s in Suit::ALL {
            if same_suit(c.suit, s) || c.wild {
                by_suit[s as usize].push(i);
            }
        }
    }
    if n > 0 {
        cands.push(1 << high.1);
    }
    let card_worth = |i: usize| -> f64 { crate::value::card_value(run, run.hand[i]) };
    // Also include the highest card_value single non-Stone, non-held-value card (Glass/Polychrome/Red Seal/
    // Photochad/Gold Seal/Wee 2) so High Card builds don't ignore a Glass King for a plain Ace (while keeping
    // Baron Kings, Shoot the Moon Queens, Steel, Blue Seal, and Gold cards safely in hand!).
    let round_fixes = crate::teacher::on("round-fixes");
    if round_fixes {
        if let Some(best_single) = (0..n)
            .filter(|&i| !hand[i].stone && !worth_holding(run, i))
            .max_by(|&a, &b| card_worth(a).total_cmp(&card_worth(b)).then_with(|| b.cmp(&a)))
        {
            if best_single != high.1 {
                cands.push(1 << best_single);
            }
        }
    }
    let best_k = |m: u64, k: usize| -> u64 {
        if m.count_ones() as usize <= k {
            return m;
        }
        let mut idx: Vec<usize> = (0..n).filter(|&i| (m >> i) & 1 == 1).collect();
        idx.sort_by(|&a, &b| card_worth(b).total_cmp(&card_worth(a)).then_with(|| a.cmp(&b)));
        idx.into_iter().take(k).fold(0u64, |acc, i| acc | (1u64 << i))
    };
    let groups: Vec<u64> = (2..=14)
        .rev()
        .map(|r| by_rank[r])
        .filter(|m| m.count_ones() >= 2)
        .collect();
    let five = crate::teacher::on("five-kind");
    for &g in &groups {
        cands.push(best_k(g, 4));
        // Copies (Death, DNA, Cryptid) make five of a rank: a Five of a Kind, or a Flush Five in one suit.
        if five && g.count_ones() >= 5 {
            cands.push(best_k(g, 5));
            for s in Suit::ALL {
                let same = by_suit[s as usize].iter().fold(0u64, |m, &i| m | 1 << i) & g;
                if same.count_ones() >= 5 && same != g {
                    cands.push(best_k(same, 5));
                }
            }
        }
    }
    if groups.len() >= 2 {
        cands.push(best_k(groups[0], 2) | best_k(groups[1], 2));
        if round_fixes && groups.len() >= 3 {
            cands.push(best_k(groups[0], 2) | best_k(groups[2], 2));
            cands.push(best_k(groups[1], 2) | best_k(groups[2], 2));
        }
    }
    if let Some(&t) = groups.iter().find(|g| g.count_ones() >= 3) {
        if let Some(&p) = groups.iter().find(|&&g| g != t) {
            cands.push(best_k(t, 3) | best_k(p, 2));
            // Flush House when 3-of-a-kind + pair share a suit (respecting Smeared Joker).
            for s in Suit::ALL {
                let sm = by_suit[s as usize].iter().fold(0u64, |m, &i| m | 1 << i);
                let ts = sm & t;
                let ps = sm & p;
                if ts.count_ones() >= 3 && ps.count_ones() >= 2 {
                    cands.push(best_k(ts, 3) | best_k(ps, 2));
                }
            }
        }
    }
    let flush_need = if rules.four_fingers { 4 } else { 5 };
    let straight_need = if rules.four_fingers { 4usize } else { 5usize };
    for s in Suit::ALL {
        let mut cards = by_suit[s as usize].clone();
        if cards.len() >= flush_need {
            cards.sort_by(|&a, &b| {
                card_worth(b)
                    .total_cmp(&card_worth(a))
                    .then_with(|| hand[b].rank.cmp(&hand[a].rank))
                    .then_with(|| a.cmp(&b))
            });
            let take = cards.len().min(5);
            cands.push(cards.iter().take(take).fold(0, |m, &i| m | 1 << i));
            // Also check for a Straight Flush purely inside this suit so an off-suit duplicate rank with higher
            // card_value never breaks a Straight Flush into a plain Straight.
            if round_fixes {
                let mut suit_by_r = [0u64; 15];
                for &i in &cards {
                    suit_by_r[hand[i].rank as usize] |= 1u64 << i;
                }
                let max_step: i32 = if rules.shortcut { 2 } else { 1 };
                let s_present: Vec<u8> = (1..=14u8)
                    .rev()
                    .filter(|&r| suit_by_r[if r == 1 { 14 } else { r as usize }] != 0)
                    .collect();
                for &start in &s_present {
                    let mut chain: Vec<u8> = vec![start];
                    let mut cur = start as i32;
                    for &r in &s_present {
                        let ri = r as i32;
                        if ri < cur && cur - ri <= max_step {
                            if r == 1 && chain.contains(&14) {
                                continue;
                            }
                            chain.push(r);
                            cur = ri;
                            if chain.len() == straight_need {
                                break;
                            }
                        }
                    }
                    if chain.len() == straight_need {
                        let sf_m = chain.iter().fold(0u64, |acc, &r| {
                            let rid = if r == 1 { 14 } else { r as usize };
                            acc | best_k(suit_by_r[rid], 1)
                        });
                        cands.push(sf_m);
                    }
                }
            }
        }
    }
    if !rules.shortcut && !rules.four_fingers {
        for low in 1..=10u8 {
            let mut mask = 0u64;
            let mut ok = true;
            for r in low..low + 5 {
                let rid = if r == 1 { 14 } else { r as usize };
                let m = by_rank[rid];
                if m == 0 {
                    ok = false;
                    break;
                }
                mask |= best_k(m, 1); // highest-value card of the rank (Glass/Poly/Seal/suit synergy)
            }
            if ok {
                cands.push(mask);
            }
        }
    } else {
        // Respect Four Fingers (4-card straight) and/or Shortcut (1-rank gaps allowed).
        let max_step: i32 = if rules.shortcut { 2 } else { 1 };
        let present: Vec<u8> = (1..=14u8)
            .rev()
            .filter(|&r| by_rank[if r == 1 { 14 } else { r as usize }] != 0)
            .collect();
        for &start in &present {
            let mut chain: Vec<u8> = vec![start];
            let mut cur = start as i32;
            for &r in &present {
                let ri = r as i32;
                if ri < cur && cur - ri <= max_step {
                    // Don't use Ace as both 14 and 1 in the same straight.
                    if r == 1 && chain.contains(&14) {
                        continue;
                    }
                    chain.push(r);
                    cur = ri;
                    if chain.len() == straight_need {
                        break;
                    }
                }
            }
            if chain.len() == straight_need {
                let mask = chain.iter().fold(0u64, |acc, &r| {
                    let rid = if r == 1 { 14 } else { r as usize };
                    acc | best_k(by_rank[rid], 1)
                });
                cands.push(mask);
            }
        }
    }
    if let Some(f) = run.forced_card() {
        for c in &mut cands {
            *c |= 1 << f;
        }
    }
    // The Psychic scores only five-card hands: pad each with the lowest-value non-protected other cards
    // (preserving Steel, Blue Seal, Gold, Baron Kings, and Shoot the Moon Queens in hand).
    let psychic = run
        .blind
        .as_ref()
        .is_some_and(|b| b.active_boss() == Some(crate::blinds::Boss::Psychic));
    if psychic && n >= 5 {
        let mut low: Vec<usize> = (0..n).collect();
        low.sort_by(|&a, &b| {
            worth_holding(run, a)
                .cmp(&worth_holding(run, b))
                .then_with(|| card_worth(a).total_cmp(&card_worth(b)))
                .then_with(|| hand[a].rank.cmp(&hand[b].rank))
        });
        for c in &mut cands {
            for &i in &low {
                if c.count_ones() >= 5 {
                    break;
                }
                *c |= 1 << i;
            }
        }
    }
    cands
}

/// With Card Sharp (x3 for a hand type already played this round): the best hand of each type the hand can make
/// now, to play first so the hands after it repeat its type ("card-sharp"). A weaker Pair now can make the next
/// Pair score three times as much.
fn sharp_primers(run: &Run, salt: u64) -> Vec<u64> {
    // Scored on a fair copy: a hand's chance effects (Lucky cards...) are not read off the run's own streams.
    let fair = fair_copy(run, salt ^ 0x5A4F);
    let mut by_type: Vec<(crate::poker::HandType, f64, u64)> = Vec::new();
    for m in shape_candidates(&fair) {
        if m.count_ones() == 0 || m.count_ones() > 5 {
            continue;
        }
        let h = crate::bots::preview(&fair, m);
        match by_type.iter_mut().find(|x| x.0 == h.hand) {
            Some(x) if h.score > x.1 => *x = (h.hand, h.score, m),
            Some(_) => {}
            None => by_type.push((h.hand, h.score, m)),
        }
    }
    by_type.into_iter().map(|x| x.2).collect()
}

/// A card that pays by staying in hand rather than being played (the leak tally's seals, lab #27): a Blue Seal (a
/// Planet if held at the round's end), Steel (x1.5 while held), Gold (its $3 if held at the end), and a Purple Seal
/// while no consumable slot is free (thrown, it would make nothing). Never read off a face-down card.
pub(crate) fn worth_holding(run: &Run, i: usize) -> bool {
    use crate::card::Seal;
    use crate::joker_data::JokerKind as J;
    let c = run.card(run.hand[i]);
    if c.face_down {
        return false;
    }
    let room = run.consumables.len() < run.consumable_slots.max(0) as usize;
    let has_active = |k: J| run.jokers.iter().any(|j| j.kind == k && !j.debuffed);
    c.seal == Seal::Blue
        || matches!(c.enhancement, Enhancement::Steel | Enhancement::Gold)
        || (c.seal == Seal::Purple && !room)
        || (!c.debuffed && c.rank == Rank::Queen && has_active(J::ShootTheMoon))
        || (!c.debuffed && c.rank == Rank::King && has_active(J::Baron))
        || (!c.debuffed && c.is_face(run.pareidolia()) && has_active(J::ReservedParking))
}

/// A card never thrown while anything else can go: one that pays held (`worth_holding`), and any card with a seal,
/// an enhancement or an edition (worth playing or keeping), except a Purple Seal while a slot is free (it pays thrown).
fn not_to_throw(run: &Run, i: usize) -> bool {
    let c = run.card(run.hand[i]);
    if c.face_down || pays_thrown(run, i) {
        return false;
    }
    // A Stone card is thrown like any other unless Stone Joker pays for it (B, #27: Stone is an enhancement, and a
    // Marble Joker run would otherwise fill its hand with Stones it won't throw).
    let stone_kept = c.enhancement == Enhancement::Stone
        && run.count_jokers(crate::joker_data::JokerKind::StoneJoker) > 0;
    worth_holding(run, i)
        || c.seal != crate::card::Seal::None
        || stone_kept
        || !matches!(c.enhancement, Enhancement::None | Enhancement::Stone)
        || c.edition != crate::card::Edition::None
}

/// A Purple Seal card while a consumable slot is free: throwing it makes a Tarot, so it is thrown first.
pub(crate) fn pays_thrown(run: &Run, i: usize) -> bool {
    let c = run.card(run.hand[i]);
    !c.face_down
        && c.seal == crate::card::Seal::Purple
        && run.consumables.len() < run.consumable_slots.max(0) as usize
}

/// "round-fixes": a winning hand that leaves the cards worth holding in hand: `keep` without them if that still
/// scores `needed`, else the best of the usual shapes that avoids them and scores it, else `keep`. A Purple Seal
/// with discards left counts as worth holding here too (thrown later it makes a Tarot; played it makes nothing).
fn winning_keep(run: &Run, keep: u64, needed: f64) -> u64 {
    let purple_later = |i: usize| run.discards_left > 0 && pays_thrown(run, i);
    let protect = (0..run.hand.len())
        .filter(|&i| worth_holding(run, i) || purple_later(i))
        .fold(0u64, |m, i| m | 1 << i);
    if keep & protect == 0 {
        return keep;
    }
    let without = keep & !protect;
    if without != 0 && preview_score(run, without) >= needed {
        return without;
    }
    shape_candidates(run)
        .into_iter()
        .filter(|&m| m != 0 && m & protect == 0 && m.count_ones() <= 5)
        .map(|m| (preview_score(run, m), m))
        .filter(|&(s, _)| s >= needed)
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(keep, |(_, m)| m)
}

/// Up to five hand positions to throw: those outside `keep`, lowest rank first (Stone cards first of all). With
/// "round-fixes" by worth instead (lab #27, P1): a Purple Seal first while a slot is free (it pays), then the cards
/// worth least to the run, and never a card with a seal, an enhancement or an edition (`not_to_throw`) while anything
/// else can go.
pub(crate) fn throw(run: &Run, hand: &[Seen], keep: u64) -> u64 {
    throw_with_protection(run, hand, keep, crate::teacher::on("round-fixes"))
}

/// Like `throw`, always protecting held-value/enhanced cards and throwing Purple Seals first (for learner candidates).
pub(crate) fn throw_smart(run: &Run, hand: &[Seen], keep: u64) -> u64 {
    throw_with_protection(run, hand, keep, true)
}

fn throw_with_protection(run: &Run, hand: &[Seen], keep: u64, protect_cards: bool) -> u64 {
    let mut out: Vec<usize> = (0..hand.len()).filter(|&i| keep >> i & 1 == 0).collect();
    if protect_cards && hand.len() == run.hand.len() {
        let held: Vec<usize> = out
            .iter()
            .copied()
            .filter(|&i| not_to_throw(run, i))
            .collect();
        if held.len() < out.len() {
            out.retain(|i| !held.contains(i));
        }
        let has_hit_road = run
            .jokers
            .iter()
            .any(|j| j.kind == crate::joker_data::JokerKind::HitTheRoad && !j.debuffed);
        out.sort_by_key(|&i| {
            let c = run.card(run.hand[i]);
            let mut worth = if c.face_down {
                hand[i].rank as i64 * 10
            } else {
                (crate::value::card_value(run, run.hand[i]) * 10.0) as i64
            };
            // Hit the Road (+0.5x per discarded Jack): throw Jacks eagerly instead of hoarding them.
            if has_hit_road && !c.face_down && !c.debuffed && c.rank == Rank::Jack {
                worth -= 250;
            }
            (!pays_thrown(run, i), !hand[i].stone, worth)
        });
    } else {
        out.sort_by_key(|&i| (!hand[i].stone, hand[i].rank));
    }
    let mut mask = out.into_iter().take(5).fold(0u64, |m, i| m | 1 << i);
    if let Some(f) = run.forced_card() {
        if mask >> f & 1 == 0 {
            if mask.count_ones() == 5 {
                let top = 63 - mask.leading_zeros();
                mask &= !(1 << top);
            }
            mask |= 1 << f;
        }
    }
    mask
}

/// The plan's move now, given `best` (the best hand now) and whether it beats the blind.
pub(crate) fn plan_move(run: &Run, plan: Plan, best: (f64, u64)) -> (MoveKind, u64) {
    let target = run.blind.as_ref().map_or(0.0, |b| b.chips);
    let last = run.hands_left <= 1;
    if best.0 >= target - run.round_chips || (last && run.discards_left == 0) {
        return (MoveKind::Play, best.1);
    }
    let hand = seen(run);
    let keep = match plan {
        Plan::Best => best.1,
        p => p.keep(&hand),
    };
    let formed = match plan {
        Plan::Best => true,
        Plan::Flush(_) | Plan::Straight(_) => keep.count_ones() >= 5,
        Plan::Kind(_) => keep.count_ones() >= 4,
        Plan::House(..) => keep.count_ones() >= 5,
    };
    if plan != Plan::Best && formed {
        return (MoveKind::Play, best.1); // built: score with it
    }
    let out = throw(run, &hand, keep);
    if out == 0 {
        return (MoveKind::Play, best.1);
    }
    if run.discards_left > 0 {
        (MoveKind::Discard, out)
    } else if plan == Plan::Best || last {
        (MoveKind::Play, best.1)
    } else {
        (MoveKind::Play, out) // dig: a hand played to draw new cards
    }
}

/// How a try plays the rest of the round: towards a shape, or (the blind already beatable) taking value
/// first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Policy {
    Plan(Plan),
    Farm(Farm),
}

/// Ways to finish a round whose blind the hand in hand already beats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Farm {
    /// Play the winning hand now (`four`: padded with spare cards to exactly four, for Square Joker).
    Win { four: bool },
    /// Throw spare cards (outside the winning hand) for what throwing them pays, while discards last, then
    /// win (`single`: one card on its own first, for Trading Card).
    Throw { single: bool },
    /// Play spare cards as extra hands while more than one hand is left (`cards` at a time: one for Sixth
    /// Sense or DNA, four for Square Joker, five to draw the most), then win.
    Extra { cards: u8 },
}

fn policy_move(run: &Run, policy: Policy) -> (MoveKind, u64) {
    match policy {
        Policy::Plan(p) => plan_move(run, p, quick_best(run)),
        Policy::Farm(f) => farm_move(run, f),
    }
}

/// One try of `policy` from `first` on a fair copy: (beat the blind, how close it got, what the round added
/// besides, when `reference` is given: see `value::round_gain`).
pub(crate) fn try_policy(
    run: &Run,
    policy: Policy,
    first: (MoveKind, u64),
    salt: u64,
    reference: Option<(f64, f64)>,
) -> (bool, f64, f64) {
    let target = run.blind.as_ref().map_or(1.0, |b| b.chips).max(1.0);
    let mut c = fair_copy(run, salt);
    // The first move is an extra hand when it is one of the policy's from this hand.
    let first_extra =
        matches!(policy, Policy::Farm(Farm::Extra { .. })) && policy_step(&c, policy).1;
    let ok = if first_extra {
        play_extra(&mut c, first)
    } else {
        apply(&mut c, first.0, first.1).is_ok()
    };
    if !ok {
        return (false, 0.0, 0.0);
    }
    let mut steps = 0;
    while c.phase == Phase::Round && steps < 40 {
        let (m, extra) = policy_step(&c, policy);
        let ok = if extra {
            play_extra(&mut c, m)
        } else {
            apply(&mut c, m.0, m.1).is_ok()
        };
        if !ok {
            break;
        }
        steps += 1;
    }
    let beat = c.phase == Phase::RoundEval || c.won;
    let close = if beat {
        1.0
    } else {
        (c.round_chips / target).min(1.0)
    };
    let gain = match reference {
        Some(r) if beat => {
            if c.phase == Phase::RoundEval {
                let _ = apply(&mut c, MoveKind::CashOut, 0);
            }
            crate::value::round_gain(run, &c, r)
        }
        _ => 0.0,
    };
    (beat, close, gain)
}

/// Whether rounds are judged by what they add as well as by beating the blind (the value teacher).
fn value_aware() -> bool {
    crate::teacher::by_value()
}

/// Chips and mult of a hand, to weigh what a round adds against (on a fair copy: chance effects must not
/// peek at the run's streams).
fn reference(run: &Run, mask: u64, salt: u64) -> (f64, f64) {
    let h = crate::bots::preview(&fair_copy(run, salt ^ 0x2EF), mask);
    (h.chips.max(1.0), h.mult.max(1.0))
}

/// The planner's move for a round where the best hand now doesn't beat the blind: the move of the plan that
/// beats it most often on fair copies (the value teacher: among plans that beat it equally often, the one
/// that adds the most to the run). `best` is the best hand now (from a full search).
pub fn plan(run: &Run, best: (f64, u64), salt: u64) -> (MoveKind, u64) {
    if run.forced_card().is_some() {
        return (MoveKind::Play, best.1); // Cerulean Bell: every selection holds its card; keep it simple
    }
    let reference = value_aware().then(|| reference(run, best.1, salt));
    let hand = seen(run);
    // Each plan from its own first move; with DNA on the first hand, the best-hand plan after copying the
    // most valuable card too (a hand played for DNA, judged like the rest).
    let mut tries: Vec<(Plan, Option<(MoveKind, u64)>)> = Plan::options(&hand)
        .into_iter()
        .map(|p| (p, None))
        .collect();
    let dna = run.hands_played_round == 0
        && run.hands_left > 1
        && run
            .jokers
            .iter()
            .any(|j| j.kind == crate::joker_data::JokerKind::DNA && !j.debuffed);
    if dna && value_aware() {
        if let Some(i) = dna_pick(run) {
            tries.push((Plan::Best, Some((MoveKind::Play, 1 << i))));
        }
    }
    // Card Sharp: each hand type played first, the best hand after it (which its x3 favours repeating).
    let sharp = crate::teacher::on("card-sharp")
        && run.hands_left > 1
        && run
            .jokers
            .iter()
            .any(|j| j.kind == crate::joker_data::JokerKind::CardSharp && !j.debuffed);
    if sharp {
        for m in sharp_primers(run, salt) {
            if m != best.1 {
                tries.push((Plan::Best, Some((MoveKind::Play, m))));
            }
        }
    }
    // Each plan tried `try_count(TRIES)` times: how often it beats the blind, how close it gets, what the round
    // adds (the value teacher).
    struct Tried {
        plan: Plan,
        first: (MoveKind, u64),
        n: u64,
        tries: u64,
        beats: u64,
        close: f64,
        gain: f64,
    }
    let run_tries = |t: &mut Tried, from: u64, count: u64| {
        for i in from..from + count {
            let (beat, c, g) = try_policy(
                run,
                Policy::Plan(t.plan),
                t.first,
                salt.wrapping_mul(0x9E37).wrapping_add(t.n << 32 | i),
                reference,
            );
            t.beats += u64::from(beat);
            t.close += c;
            t.gain += g;
        }
        t.tries += count;
    };
    // Beating the blind first; then what the round adds (when it is beaten at all), else how close.
    let key = |t: &Tried| {
        (
            t.beats as f64 / t.tries.max(1) as f64,
            if t.beats > 0 && reference.is_some() {
                t.gain / t.beats as f64
            } else {
                t.close / t.tries.max(1) as f64
            },
        )
    };
    let better = |a: (f64, f64), b: (f64, f64)| a.0 > b.0 || (a.0 == b.0 && a.1 > b.1);
    let mut tried: Vec<Tried> = Vec::new();
    let mut top: Option<usize> = None;
    for (n, (p, own)) in tries.into_iter().enumerate() {
        let first = own.unwrap_or_else(|| plan_move(run, p, best));
        if top.is_some_and(|i| tried[i].first == first) {
            continue; // the same move now as a better-scoring plan
        }
        let mut t = Tried {
            plan: p,
            first,
            n: n as u64,
            tries: 0,
            beats: 0,
            close: 0.0,
            gain: 0.0,
        };
        run_tries(&mut t, 0, try_count(TRIES));
        tried.push(t);
        let i = tried.len() - 1;
        if top.is_none_or(|b| better(key(&tried[i]), key(&tried[b]))) {
            top = Some(i);
        }
    }
    let Some(mut a) = top else {
        return (MoveKind::Play, best.1);
    };
    // "close-x": when the two best plans beat the blind nearly as often (within "close-beats" of the tries),
    // both are tried that many times more, and the totals decide. Most rounds have a clear plan; the close
    // ones get the care.
    let close_x = crate::teacher::param("close-x").unwrap_or(1.0);
    if close_x > 1.0 && tried.len() > 1 {
        let mut b: Option<usize> = None;
        for i in 0..tried.len() {
            if i != a && b.is_none_or(|j| better(key(&tried[i]), key(&tried[j]))) {
                b = Some(i);
            }
        }
        let b = b.expect("a second plan");
        let within = (crate::teacher::param("close-beats").unwrap_or(CLOSE_BEATS)
            * tried[a].tries as f64)
            .ceil() as u64;
        if tried[a].beats.abs_diff(tried[b].beats) <= within {
            let more = ((close_x - 1.0) * try_count(TRIES) as f64).ceil() as u64;
            for i in [a, b] {
                let from = tried[i].tries;
                let mut t = Tried {
                    plan: tried[i].plan,
                    first: tried[i].first,
                    n: tried[i].n,
                    tries: 0,
                    beats: 0,
                    close: 0.0,
                    gain: 0.0,
                };
                run_tries(&mut t, from, more);
                tried[i].tries += t.tries;
                tried[i].beats += t.beats;
                tried[i].close += t.close;
                tried[i].gain += t.gain;
            }
            if better(key(&tried[b]), key(&tried[a])) {
                a = b;
            }
        }
    }
    tried[a].first
}

/// How near in beats (as a share of the tries) the two best plans must be for "close-x" to try them again.
const CLOSE_BEATS: f64 = 0.1;

/// How often the best-hand plan beats the blind from here, on fair copies (a quick read of a round's
/// difficulty).
pub fn beat_rate(run: &Run, salt: u64) -> f64 {
    beat_rate_with(run, salt, 6)
}

/// `beat_rate` from `n` tries (more for a steadier estimate).
pub fn beat_rate_with(run: &Run, salt: u64, n: u64) -> f64 {
    let fair = fair_copy(run, salt ^ 0xBEA7);
    let best = quick_best(&fair);
    let first = plan_move(&fair, Plan::Best, best);
    let n = n.max(1);
    let beats = (0..n)
        .filter(|&t| {
            try_policy(
                run,
                Policy::Plan(Plan::Best),
                first,
                salt.wrapping_add(0xB0 + t),
                None,
            )
            .0
        })
        .count();
    beats as f64 / n as f64
}

/// Tries per way of finishing a beatable round.
const FARM_TRIES: u64 = 6;
/// The least gain worth taking value before winning (below it, estimates differ by noise).
const FARM_MARGIN: f64 = 0.005;

/// Spare cards ordered for throwing: the ones throwing pays for first (Mail-In Rebate's rank, Purple Seals,
/// Jacks for Hit the Road, Castle's suit, face cards for Faceless Joker when three or more can go at once),
/// the ones worth more kept in hand last (Steel and Gold cards, Gold and Blue Seals, face cards for Reserved
/// Parking, Kings for Baron, Queens for Shoot the Moon), lowest rank first otherwise.
fn throw_order(run: &Run, spare: &[usize]) -> Vec<usize> {
    use crate::card::Seal;
    use crate::joker_data::JokerKind as J;
    let has = |k: J| run.count_jokers(k) > 0;
    let (mail, road, castle) = (has(J::MailInRebate), has(J::HitTheRoad), has(J::Castle));
    let (parking, baron, moon) = (has(J::ReservedParking), has(J::Baron), has(J::ShootTheMoon));
    let faces = spare
        .iter()
        .filter(|&&i| {
            let c = run.card(run.hand[i]);
            !c.face_down && c.rank.is_face()
        })
        .count();
    let faceless = has(J::FacelessJoker) && faces >= 3;
    let mut v = spare.to_vec();
    v.sort_by_key(|&i| {
        let c = run.card(run.hand[i]);
        if c.face_down {
            return (1, 0);
        }
        let pays = (mail && c.rank == run.mail_rank)
            || c.seal == Seal::Purple
            || (road && c.rank == Rank::Jack)
            || (castle && c.suit == run.castle_suit)
            || (faceless && c.rank.is_face());
        let keep = matches!(c.enhancement, Enhancement::Steel | Enhancement::Gold)
            || matches!(c.seal, Seal::Blue | Seal::Gold)
            || (parking && c.rank.is_face())
            || (baron && c.rank == Rank::King)
            || (moon && c.rank == Rank::Queen);
        // Within each group, the cards worth least to this run first (jokers' builds included).
        let worth = (crate::value::card_value(run, run.hand[i]) * 10.0) as i64;
        (
            if pays {
                0
            } else if keep {
                2
            } else {
                1
            },
            worth,
        )
    });
    v
}

/// Spare cards to play as an extra hand: one card (a 6 for Sixth Sense, the best card for DNA, a Gold
/// Seal card that pays when it scores), or the lowest `cards` (the ones worth keeping in hand last).
fn extra_play(run: &Run, spare: &[usize], cards: usize) -> u64 {
    use crate::joker_data::JokerKind as J;
    let order = throw_order(run, spare);
    if cards == 1 {
        let first_hand = run.hands_played_round == 0;
        let gold = || {
            spare.iter().copied().find(|&i| {
                let c = run.card(run.hand[i]);
                !c.face_down && c.seal == crate::card::Seal::Gold
            })
        };
        let pick = if first_hand && run.count_jokers(J::SixthSense) > 0 {
            spare
                .iter()
                .copied()
                .find(|&i| {
                    let c = run.card(run.hand[i]);
                    !c.face_down && c.rank == Rank::Six
                })
                .or_else(gold)
        } else if first_hand && run.count_jokers(J::DNA) > 0 {
            dna_pick(run)
        } else {
            gold()
        };
        return 1 << pick.unwrap_or(order[0]);
    }
    order.into_iter().take(cards).fold(0u64, |m, i| m | 1 << i)
}

/// The card DNA should copy: the most valuable in hand to this run (its copy comes back to the hand, so a
/// winning hand keeps it).
fn dna_pick(run: &Run) -> Option<usize> {
    (0..run.hand.len())
        .filter(|&i| !run.card(run.hand[i]).face_down)
        .max_by(|&a, &b| {
            crate::value::card_value(run, run.hand[a])
                .total_cmp(&crate::value::card_value(run, run.hand[b]))
                .then(b.cmp(&a))
        })
}

/// The move of a way to finish a beatable round. If the hand no longer beats the blind (a boss took a card),
/// it plays to beat it like the planner's best-hand plan.
pub(crate) fn farm_move(run: &Run, farm: Farm) -> (MoveKind, u64) {
    farm_step(run, farm, None).0
}

/// `farm_move`, and whether the move is an extra hand (spare cards played, the round to go on).
fn farm_step(run: &Run, farm: Farm, given: Option<(f64, u64)>) -> ((MoveKind, u64), bool) {
    let plain = |m: (MoveKind, u64)| (m, false);
    let best = given.unwrap_or_else(|| quick_best(run));
    let target = run.blind.as_ref().map_or(0.0, |b| b.chips);
    if best.0 < target - run.round_chips {
        return plain(plan_move(run, Plan::Best, best));
    }
    let fixes = crate::teacher::on("round-fixes");
    // "round-fixes": win with a hand that leaves the cards worth holding in hand when one still beats the blind
    // (`winning_keep`: a Blue Seal's Planet, Steel's x1.5, Gold's $3, a Purple Seal to throw later).
    let keep = if fixes {
        winning_keep(run, best.1, target - run.round_chips)
    } else {
        best.1
    };
    let spare: Vec<usize> = (0..run.hand.len())
        .filter(|&i| keep >> i & 1 == 0)
        .collect();
    // "round-fixes": throwing for what it pays never throws the cards worth holding.
    let throwable: Vec<usize> = if fixes {
        spare
            .iter()
            .copied()
            .filter(|&i| !not_to_throw(run, i))
            .collect()
    } else {
        spare.clone()
    };
    match farm {
        Farm::Win { four } => {
            if four && keep.count_ones() < 4 && spare.len() + (keep.count_ones() as usize) >= 4 {
                let need = 4 - keep.count_ones() as usize;
                let padded = throw_order(run, &spare)
                    .into_iter()
                    .take(need)
                    .fold(keep, |m, i| m | 1 << i);
                if preview_score(run, padded) >= target - run.round_chips {
                    return plain((MoveKind::Play, padded));
                }
            }
            plain((MoveKind::Play, keep))
        }
        Farm::Throw { single } => {
            let first_throw = run.discards_used_round == 0;
            if run.discards_left > 0 && !throwable.is_empty() && (!single || first_throw) {
                let n = if single { 1 } else { 5 };
                let out = throw_order(run, &throwable)
                    .into_iter()
                    .take(n)
                    .fold(0u64, |m, i| m | 1 << i);
                plain((MoveKind::Discard, out))
            } else {
                plain((MoveKind::Play, keep))
            }
        }
        Farm::Extra { cards } => {
            let c = cards as usize;
            let gold_left = spare
                .iter()
                .any(|&i| run.card(run.hand[i]).seal == crate::card::Seal::Gold);
            let single_done = c == 1 && run.hands_played_round > 0 && !gold_left;
            // "round-fixes": an extra hand never plays away a card that pays held (a Blue Seal, Steel, Gold), nor a
            // Purple Seal that a discard left could still throw for its Tarot.
            let pool: Vec<usize> = if fixes {
                spare
                    .iter()
                    .copied()
                    .filter(|&i| {
                        !worth_holding(run, i) && !(run.discards_left > 0 && pays_thrown(run, i))
                    })
                    .collect()
            } else {
                spare
            };
            if run.hands_left > 1 && pool.len() >= c && !single_done {
                ((MoveKind::Play, extra_play(run, &pool, c)), true)
            } else {
                plain((MoveKind::Play, keep))
            }
        }
    }
}

/// The value teacher's move when the hand in hand beats the blind: win now, or take value first (throwing
/// spare cards for what that pays, playing spare cards to grow jokers or for Sixth Sense or DNA, a fourth
/// card for Square Joker), whichever adds the most to the run on fair copies, among ways that still beat
/// the blind every time.
pub fn finish(run: &Run, best: (f64, u64), salt: u64) -> (MoveKind, u64) {
    finish_choice(run, best, salt).0
}

/// How one way of finishing a beatable round fared in `finish_choice` (the leak tally, `leaks.rs`).
#[derive(Clone, Debug, PartialEq)]
pub struct FarmNote {
    /// "win", "win4", "throw", "throw1", "extra5", "extra4", "extra1".
    pub name: &'static str,
    pub tries: u32,
    /// Tries that failed to beat the blind (any one drops the way).
    pub fails: u32,
    /// Its mean gain over the tries (what the round added besides, `value::round_gain`).
    pub gain: f64,
    pub outcome: FarmOutcome,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FarmOutcome {
    /// Its first move is one an earlier way already makes (never tried on its own).
    SameMove,
    /// Failed one or more tries.
    Failed,
    /// Beat the blind every try but didn't gain enough over the way kept (`FARM_MARGIN`).
    Passed,
    /// Kept so far (the last one kept is the move).
    Kept,
}

/// One `finish_choice` at the top of a decision: the ways offered and how each fared, and the move made.
#[derive(Clone, Debug, PartialEq)]
pub struct FinishNote {
    pub ways: Vec<FarmNote>,
    pub chosen: (MoveKind, u64),
    pub extra: bool,
}

thread_local! {
    /// While set (`finish_log_begin`), each outermost `finish_choice` notes how its ways fared. Play doesn't change.
    static FINISH_LOG: std::cell::RefCell<Option<Vec<FinishNote>>> = const { std::cell::RefCell::new(None) };
    static IN_FINISH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Start noting this thread's `finish_choice` calls (the leak tally).
pub fn finish_log_begin() {
    FINISH_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
}

/// Stop noting, and the notes since `finish_log_begin`.
pub fn finish_log_take() -> Vec<FinishNote> {
    FINISH_LOG.with(|l| l.borrow_mut().take().unwrap_or_default())
}

/// `finish`'s move, and whether it is an extra hand (played for what playing it gives, the round to go on).
pub(crate) fn finish_choice(run: &Run, best: (f64, u64), salt: u64) -> ((MoveKind, u64), bool) {
    let logging = FINISH_LOG.with(|l| l.borrow().is_some()) && !IN_FINISH.with(|f| f.get());
    if !logging {
        return finish_choice_noted(run, best, salt, None);
    }
    IN_FINISH.with(|f| f.set(true));
    let mut ways = Vec::new();
    let out = finish_choice_noted(run, best, salt, Some(&mut ways));
    IN_FINISH.with(|f| f.set(false));
    FINISH_LOG.with(|l| {
        if let Some(v) = l.borrow_mut().as_mut() {
            v.push(FinishNote {
                ways,
                chosen: out.0,
                extra: out.1,
            });
        }
    });
    out
}

fn farm_name(f: Farm) -> &'static str {
    match f {
        Farm::Win { four: false } => "win",
        Farm::Win { four: true } => "win4",
        Farm::Throw { single: false } => "throw",
        Farm::Throw { single: true } => "throw1",
        Farm::Extra { cards: 5 } => "extra5",
        Farm::Extra { cards: 4 } => "extra4",
        Farm::Extra { .. } => "extra1",
    }
}

fn finish_choice_noted(
    run: &Run,
    best: (f64, u64),
    salt: u64,
    mut notes: Option<&mut Vec<FarmNote>>,
) -> ((MoveKind, u64), bool) {
    use crate::joker_data::JokerKind as J;
    if run.forced_card().is_some() {
        return ((MoveKind::Play, best.1), false);
    }
    let has = |k: J| run.count_jokers(k) > 0;
    let reference = reference(run, best.1, salt);
    // Moves are worked out on a fair copy (the same cards in hand): never on the run's own streams.
    let fair = fair_copy(run, salt ^ 0xF00D);
    let mut options = vec![Farm::Win { four: false }];
    if has(J::SquareJoker) {
        options.push(Farm::Win { four: true });
    }
    if run.discards_left > 0 {
        options.push(Farm::Throw { single: false });
        if has(J::TradingCard) && run.discards_used_round == 0 {
            options.push(Farm::Throw { single: true });
        }
    }
    if run.hands_left > 1 {
        options.push(Farm::Extra { cards: 5 });
        if has(J::SquareJoker) {
            options.push(Farm::Extra { cards: 4 });
        }
        let gold_seal = run
            .hand
            .iter()
            .any(|&id| run.card(id).seal == crate::card::Seal::Gold);
        if gold_seal || (run.hands_played_round == 0 && (has(J::SixthSense) || has(J::DNA))) {
            options.push(Farm::Extra { cards: 1 });
        }
    }
    let mut chosen: Option<(f64, (MoveKind, u64), bool)> = None;
    for (n, f) in options.into_iter().enumerate() {
        // "round-fixes": the first move acts on the hand the teacher's own search found (`best`), not on a second,
        // quicker search that may differ (lab #27, P8).
        let given = crate::teacher::on("round-fixes").then_some(best);
        let (first, extra) = farm_step(&fair, f, given);
        let mut note = |tries: u64, fails: u32, gain: f64, outcome: FarmOutcome| {
            if let Some(v) = notes.as_mut() {
                v.push(FarmNote {
                    name: farm_name(f),
                    tries: tries as u32,
                    fails,
                    gain,
                    outcome,
                });
            }
        };
        if chosen.as_ref().is_some_and(|(_, m, _)| *m == first) {
            note(0, 0, f64::NAN, FarmOutcome::SameMove);
            continue;
        }
        let tries = if matches!(f, Farm::Win { .. }) {
            1
        } else {
            try_count(FARM_TRIES)
        };
        let (mut fails, mut gain) = (0u32, 0.0);
        for t in 0..tries {
            let (beat, _, g) = try_policy(
                run,
                Policy::Farm(f),
                first,
                salt.wrapping_mul(0x51ED).wrapping_add((n as u64) << 32 | t),
                Some(reference),
            );
            fails += u32::from(!beat);
            gain += g;
        }
        let g = gain / tries as f64;
        if fails > 0 {
            note(tries, fails, g, FarmOutcome::Failed);
            continue;
        }
        let margin = if chosen.is_none() { 0.0 } else { FARM_MARGIN };
        if chosen.as_ref().is_none_or(|(b, _, _)| g > *b + margin) {
            note(tries, 0, g, FarmOutcome::Kept);
            chosen = Some((g, first, extra));
        } else {
            note(tries, 0, g, FarmOutcome::Passed);
        }
    }
    chosen.map_or(((MoveKind::Play, best.1), false), |(_, m, e)| (m, e))
}

/// One move of `policy` in a try, and whether it is an extra hand (see `farm_step`).
fn policy_step(run: &Run, policy: Policy) -> ((MoveKind, u64), bool) {
    match policy {
        Policy::Farm(f) => farm_step(run, f, None),
        Policy::Plan(_) => (policy_move(run, policy), false),
    }
}

/// An extra hand in a try is played as the teacher plays it: with the jokers in the order that scores least,
/// so it doesn't end the round early; they go back to scoring order after it.
fn play_extra(c: &mut Run, m: (MoveKind, u64)) -> bool {
    if c.jokers.len() < 2 || c.jokers.iter().any(|j| j.face_down) {
        return apply(c, m.0, m.1).is_ok();
    }
    let low = crate::teacher::low_order(c);
    set_order(c, low);
    let ok = apply(c, m.0, m.1).is_ok();
    let back = crate::teacher::joker_order(c);
    set_order(c, back);
    ok
}

fn set_order(c: &mut Run, order: Vec<usize>) {
    c.jokers = order.iter().map(|&i| c.jokers[i].clone()).collect();
}

/// Every subset-based best hand, for the planner's tests.
#[cfg(test)]
pub(crate) fn full_best(run: &Run) -> (f64, u64) {
    let mut best = (f64::MIN, 1u64);
    for mask in crate::bots::candidate_masks(run.hand.len(), run.forced_card()) {
        let s = preview_score(run, mask);
        if s > best.0 {
            best = (s, mask);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(rank: u8, suit: Suit) -> Seen {
        Seen {
            rank,
            suit,
            stone: false,
            wild: false,
        }
    }

    #[test]
    fn plans_keep_what_they_build() {
        use Suit::*;
        let hand = [
            s(14, Hearts),
            s(9, Hearts),
            s(4, Hearts),
            s(4, Spades),
            s(10, Clubs),
            s(11, Hearts),
            s(12, Diamonds),
            s(2, Clubs),
        ];
        assert_eq!(Plan::Flush(Hearts).keep(&hand), 0b0010_0111);
        assert_eq!(Plan::Kind(Rank::Four).keep(&hand), 0b0000_1100);
        // 10, J, Q, (K missing), A: one card per rank in the window 10..14.
        assert_eq!(Plan::Straight(10).keep(&hand), 0b0111_0001);
        let opts = Plan::options(&hand);
        assert!(
            opts.contains(&Plan::Best)
                && opts.contains(&Plan::Flush(Hearts))
                && opts.contains(&Plan::Kind(Rank::Four))
        );
        assert!(opts.contains(&Plan::Straight(10)));
        assert!(
            !opts.contains(&Plan::Flush(Clubs)),
            "two clubs make no flush plan"
        );
    }

    #[test]
    fn with_five_kind_the_quick_search_plays_five_of_a_rank() {
        use crate::blinds::BlindKind;
        use crate::card::Rank::{Ace, Five, King, Three, Two};
        use Suit::*;
        // Five Kings (a Five of a Kind); six Kings, five of them Spades, with the Ace of Spades (a Flush Five,
        // where the flush the quick search tries is the Ace and four Kings).
        for (kings, ace) in [
            (&[Spades, Hearts, Clubs, Diamonds, Spades][..], false),
            (&[Hearts, Spades, Spades, Spades, Spades, Spades][..], true),
        ] {
            let mut run = Run::scenario("FIVEKIND", BlindKind::Small);
            run.hand.clear();
            for &s in kings {
                run.add_card_to_hand(s, King);
            }
            if ace {
                run.add_card_to_hand(Spades, Ace);
            }
            for (s, r) in [(Clubs, Two), (Hearts, Three), (Diamonds, Five)] {
                run.add_card_to_hand(s, r);
            }
            let (full, _) = full_best(&run);
            let (plain, m) = crate::teacher::with_options(&["no-five-kind"], || quick_best(&run));
            assert!(
                plain < full,
                "without the option the quick search misses it"
            );
            if !ace {
                assert_eq!(m.count_ones(), 4, "four of the Kings");
            }
            let (q, m) = crate::teacher::with_options(&["five-kind"], || quick_best(&run));
            assert_eq!(m.count_ones(), 5);
            assert!(
                (q - full).abs() < 1e-9,
                "the full search's best: {q} against {full}"
            );
        }
    }

    #[test]
    fn with_card_sharp_each_hand_type_is_tried_first() {
        use crate::blinds::BlindKind;
        use crate::card::Rank::{Ace, Five, King, Nine, Seven, Ten};
        use crate::poker::HandType;
        use Suit::*;
        let mut run = Run::scenario("SHARP1", BlindKind::Big);
        run.hand.clear();
        // A pair of Kings, a pair of Fives, and an Ace, Ten, Nine and Seven: a High Card, two Pairs, a Two Pair.
        for (s, r) in [
            (Spades, King),
            (Hearts, King),
            (Clubs, Five),
            (Diamonds, Five),
            (Spades, Ace),
            (Hearts, Ten),
            (Clubs, Nine),
            (Diamonds, Seven),
        ] {
            run.add_card_to_hand(s, r);
        }
        let primers = sharp_primers(&run, 7);
        let types: Vec<HandType> = primers
            .iter()
            .map(|&m| crate::bots::preview(&run, m).hand)
            .collect();
        for t in [HandType::HighCard, HandType::Pair, HandType::TwoPair] {
            assert_eq!(
                types.iter().filter(|&&x| x == t).count(),
                1,
                "{t:?} once: {types:?}"
            );
        }
        // The Pair tried is the better one (the Kings).
        let pair = primers[types.iter().position(|&t| t == HandType::Pair).unwrap()];
        assert_eq!(pair.count_ones(), 2);
        assert!((0..run.hand.len())
            .filter(|&i| pair >> i & 1 == 1)
            .all(|i| run.card(run.hand[i]).rank == King));
    }

    #[test]
    fn the_quick_best_hand_matches_the_full_search_on_plain_hands() {
        let mut seeds = crate::bm_rng::SeedSampler::new(31);
        let mut same = 0;
        let mut total = 0;
        for _ in 0..40 {
            let mut run = Run::new(crate::RunConfig::new(&seeds.next_seed()));
            apply(&mut run, MoveKind::SelectBlind, 0).unwrap();
            let (q, _) = quick_best(&run);
            let (f, _) = full_best(&run);
            assert!(q <= f + 1e-9, "the quick search can't beat the full one");
            same += usize::from((q - f).abs() < 1e-9);
            total += 1;
        }
        assert!(same * 10 >= total * 9, "{same} of {total} the same");
    }
}
