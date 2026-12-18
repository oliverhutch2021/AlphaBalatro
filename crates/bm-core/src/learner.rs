//! The learner's computed inputs (lab #38, Stage 0): what the engine can tell the network cheaply, so it need not be
//! rediscovered from outcomes.
//!
//! `fast_capacity`: the build's scoring capacity, the best of the usual hand shapes (`planner::quick_best`) on k
//! fair deals of the coming round, times the round's hands (our own planner's fast multi-deal preview), set against
//! the asks of this ante's next blind and boss and of the next two antes. The build is frozen, so the far asks say how far
//! today's build would carry. Everything is read from what the screen shows: the deals are fair copies whose salt
//! comes from the screen itself, so two positions that look the same get the same reading (B's test 4).

use crate::blinds::{blind_target, scaling_for_stake, BlindKind, Boss};
use crate::state::{Phase, Run};

/// The hand-written strategy rules (the candidate promotions and filters, the engine's own sales and copies, the
/// masks on Buffoon/Celestial pack skips and consumable sales): on by default. Off, the learner sees the plain
/// candidates (legal, best score first) and makes those choices itself; ordering jokers and cards for scoring and
/// the atomic full-roster swap stay, since they hold no strategic choice. A process-wide switch so an evaluation can
/// measure what the rules are worth (`BM_RULES=0`); training never turns it off by itself.
static RULES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the hand-written strategy rules are on (see `RULES`).
pub fn rules_on() -> bool {
    RULES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Turn the hand-written strategy rules on or off for the whole process (see `RULES`).
pub fn set_rules(on: bool) {
    RULES.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Fair deals behind a reading.
pub const DEALS: u64 = 4;
/// The asks a reading is set against: this ante's next blind, this ante's boss, the next ante's Small, Big and
/// boss, and the boss two antes on.
pub const ASKS: usize = 6;
/// The learner block's columns `fast_capacity` fills (after column 0, `env`'s blinds paid ahead): ln capacity /
/// 20, then for each ask its log margin / 4 (clamped to +-1) and the share of deals that clear it.
pub const CAPACITY_COLUMNS: usize = 1 + 2 * ASKS;
/// Offered shop/pack joker slots previewed into the reserved learner columns `14..24` (2 floats each:
/// `delta_ln_power / 2` clamped to `[-1, 1]`, and `delta_boss_clear` in `[-1, 1]`).
pub const SHOP_PREVIEW_SLOTS: usize = 5;
pub const SHOP_PREVIEW_COLUMNS: usize = 2 * SHOP_PREVIEW_SLOTS;

/// A capacity reading: ln of the round's capacity (mean over deals), and against each ask its mean log margin and
/// the share of deals whose capacity clears it.
#[derive(Clone, Debug, PartialEq)]
pub struct Capacity {
    pub ln: f64,
    pub margin: [f64; ASKS],
    pub clear: [f64; ASKS],
}

/// `asks[0]` and `asks[2..]` read against the coming round's plain deal; `asks[1]` (this ante's boss) applies
/// `run.boss`'s actual effect (Needle hands, Flint halving, Plant/suit/Pillar debuffs, Psychic 5-card rule, Manacle
/// hand size, Eye no-repeat hands, Crimson Heart joker debuff, Cerulean Bell forced card, Verdant Leaf debuff unless
/// a non-eternal joker can be sold; Chicot disables the boss) on fair copies without touching hidden `sort_id`.
///
/// The asks (chips) for `run` as it stands: (this ante's next blind, its boss, the next ante's three, the boss two
/// antes on). A boss not yet known counts as a plain boss (x2).
pub fn asks(run: &Run) -> [f64; ASKS] {
    let sc = scaling_for_stake(run.cfg.stake);
    let a = run.ante.max(1);
    let next = match (&run.blind, run.phase) {
        (Some(b), Phase::Round) => b.chips,
        _ => {
            let kind = match run.on_deck() {
                crate::blinds::BlindSlot::Small => BlindKind::Small,
                crate::blinds::BlindSlot::Big => BlindKind::Big,
                crate::blinds::BlindSlot::Boss => BlindKind::Boss(run.boss),
            };
            blind_target(a, sc, kind, 1.0)
        }
    };
    let plain = BlindKind::Boss(Boss::Hook);
    [
        next,
        blind_target(a, sc, BlindKind::Boss(run.boss), 1.0),
        blind_target(a + 1, sc, BlindKind::Small, 1.0),
        blind_target(a + 1, sc, BlindKind::Big, 1.0),
        blind_target(a + 1, sc, plain, 1.0),
        blind_target(a + 2, sc, plain, 1.0),
    ]
}

/// True when left-to-right order of the played cards in `mask` can change score (e.g. Hanging Chad, Photograph,
/// Glass/Polychrome multipliers, Triboulet, Idol, Ancient, Bloodstone) and no card in hand is face down.
pub fn play_order_matters(run: &Run, mask: u64) -> bool {
    use crate::card::{Edition, Enhancement};
    use crate::joker_data::JokerKind as J;
    if run.hand.iter().any(|&id| run.card(id).face_down) {
        return false;
    }
    // Held-in-hand ordering (applies even on 1-card High Card plays): Raised Fist / Shoot the Moon trigger
    // left-to-right alongside held Steel cards AND held Kings under Baron (x1.5 per held King).
    let has_baron = run.has_joker(J::Baron);
    if (run.has_joker(J::RaisedFist) || run.has_joker(J::ShootTheMoon))
        && (0..run.hand.len()).any(|i| {
            let c = run.card(run.hand[i]);
            (mask >> i) & 1 == 0
                && (c.enhancement == Enhancement::Steel
                    || (has_baron && !c.face_down && c.rank == crate::card::Rank::King && c.enhancement != Enhancement::Stone))
        })
    {
        return true;
    }
    if mask.count_ones() < 2 {
        return false;
    }
    if run.has_joker(J::HangingChad)
        || run.has_joker(J::Photograph)
        || run.has_joker(J::Triboulet)
        || run.has_joker(J::TheIdol)
        || run.has_joker(J::AncientJoker)
        || run.has_joker(J::Bloodstone)
    {
        return true;
    }
    for i in 0..run.hand.len() {
        if (mask >> i) & 1 == 1 {
            let c = run.card(run.hand[i]);
            if c.enhancement == Enhancement::Glass || c.edition == Edition::Polychrome {
                return true;
            }
        }
    }
    false
}

/// Non-deterministic / economy / permanent-scaling retrigger value of the first scoring card under
/// `HangingChad` (2 extra retriggers on `hs.scoring[0]`). Purely screen-visible card/joker facts.
fn chad_first_card_bonus(run: &Run, hs: &crate::scoring::HandScore) -> i32 {
    use crate::card::{Enhancement, Rank, Seal, Suit};
    use crate::joker_data::JokerKind as J;
    if !run
        .jokers
        .iter()
        .any(|j| j.kind == J::HangingChad && !j.debuffed)
    {
        return 0;
    }
    let Some(&cid) = hs.scoring.first() else {
        return 0;
    };
    let c = run.card(cid);
    if c.face_down || c.debuffed {
        return 0;
    }
    let has = |k: J| run.jokers.iter().any(|j| j.kind == k && !j.debuffed);
    let mut b = 0i32;
    if c.seal == Seal::Gold {
        b += 30;
    }
    if c.seal == Seal::Red {
        b += 6;
    }
    if c.enhancement == Enhancement::Gold && has(J::GoldenTicket) {
        b += 35;
    }
    if c.enhancement == Enhancement::Lucky {
        b += if has(J::LuckyCat) || has(J::OopsAllSixes) {
            36
        } else {
            24
        };
    }
    if c.rank == Rank::Two && c.enhancement != Enhancement::Stone && has(J::WeeJoker) {
        b += 22;
    }
    if has(J::Hiker) {
        b += 16;
    }
    if c.is_face(run.pareidolia()) && has(J::BusinessCard) {
        b += 15;
    }
    if c.enhancement != Enhancement::Stone
        && c.counts_for_flush(Suit::Diamonds, run.smeared())
        && has(J::RoughGem)
    {
        b += 12;
    }
    if c.rank == Rank::Eight && c.enhancement != Enhancement::Stone && has(J::EightBall) {
        b += 10;
    }
    if c.is_face(run.pareidolia()) && c.enhancement != Enhancement::Gold && has(J::MidasMask) {
        b += 8;
    }
    b
}

/// Optimal left-to-right ordering for playing `mask` on an already-fair-copied `Run`: tries moving each played card
/// to the leftmost or rightmost played position (up to 2 moves), returning `(best_score, moves, updated_mask)`.
/// Zero-allocation fast path when `!play_order_matters(fair, mask)`, and reuses a thread-local scratch `Run`
/// with in-place `hand` mutation + restore (zero inner `Run::clone()`s).
pub fn best_play_order(
    fair: &Run,
    mask: u64,
) -> (crate::scoring::HandScore, Vec<(usize, usize)>, u64) {
    let base = crate::bots::preview(fair, mask);
    if !play_order_matters(fair, mask) {
        return (base, Vec::new(), mask);
    }
    let needed = fair
        .blind
        .as_ref()
        .map_or(f64::INFINITY, |b| (b.chips - fair.round_chips).max(0.0));
    thread_local! {
        static ORDER_SCRATCH: std::cell::RefCell<Option<Run>> = const { std::cell::RefCell::new(None) };
    }
    ORDER_SCRATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        let cur = match slot.as_mut() {
            Some(r) => {
                r.clone_from(fair);
                r
            }
            None => slot.insert(fair.clone()),
        };
        let mut cur_mask = mask;
        let mut best_score = base;
        let mut best_chad = chad_first_card_bonus(cur, &best_score);
        let mut moves = Vec::new();
        let mut saved_hand = [0u32; crate::observe::MAX_HAND];
        let mut played = [0usize; 5];
        let mut ids = [0u32; 5];
        for _ in 0..2 {
            let hlen = cur.hand.len();
            if hlen > saved_hand.len() {
                break;
            }
            let mut n_played = 0usize;
            for i in 0..hlen {
                if (cur_mask >> i) & 1 == 1 && n_played < 5 {
                    played[n_played] = i;
                    ids[n_played] = cur.hand[i];
                    n_played += 1;
                }
            }
            if n_played < 2 {
                break;
            }
            saved_hand[..hlen].copy_from_slice(&cur.hand);
            let first = played[0];
            let last = played[n_played - 1];
            let mut step_best: Option<(usize, usize, u64, crate::scoring::HandScore, i32)> = None;
            let mut threshold = best_score.score * 1.001 + 1.0;
            let mut cur_best_chad = best_chad;
            let mut cur_best_score = best_score.score;
            for &p in &played[..n_played] {
                for to in [first, last] {
                    if p == to {
                        continue;
                    }
                    if cur.move_hand_card(p, to).is_err() {
                        continue;
                    }
                    let mut m = 0u64;
                    for (i, &cid) in cur.hand.iter().enumerate() {
                        if ids[..n_played].contains(&cid) {
                            m |= 1u64 << i;
                        }
                    }
                    let hs = crate::bots::preview(cur, m);
                    let cb = chad_first_card_bonus(cur, &hs);
                    cur.hand.copy_from_slice(&saved_hand[..hlen]);
                    let both_clear = needed > 0.0 && hs.score >= needed && cur_best_score >= needed;
                    let tied_score = hs.score >= cur_best_score * 0.999 - 1.0;
                    let better_chad = cb > cur_best_chad && (tied_score || both_clear);
                    let better_score = hs.score > threshold && (!both_clear || cb >= cur_best_chad);
                    if better_score || better_chad {
                        if hs.score > threshold {
                            threshold = hs.score;
                        }
                        cur_best_score = hs.score;
                        cur_best_chad = cb;
                        step_best = Some((p, to, m, hs, cb));
                    }
                }
            }
            let Some((p, to, next_mask, next_score, next_chad)) = step_best else {
                break;
            };
            if cur.move_hand_card(p, to).is_err() {
                break;
            }
            moves.push((p, to));
            cur_mask = next_mask;
            best_score = next_score;
            best_chad = next_chad;
        }
        // Held-in-hand Steel / Baron King interaction: move lowest-rank unplayed card (Raised Fist) or unplayed
        // Queens (Shoot the Moon) to index 0 (left of all held Steel cards and held Baron Kings) if that strictly
        // boosts score.
        use crate::card::{Enhancement, Rank};
        use crate::joker_data::JokerKind as J;
        let has_held_mult = cur.has_joker(J::RaisedFist) || cur.has_joker(J::ShootTheMoon);
        if has_held_mult && cur.hand.len() <= saved_hand.len() {
            let has_baron = cur.has_joker(J::Baron);
            let has_held_xmult = (0..cur.hand.len()).any(|i| {
                let c = cur.card(cur.hand[i]);
                (cur_mask >> i) & 1 == 0
                    && (c.enhancement == Enhancement::Steel
                        || (has_baron && !c.face_down && c.rank == Rank::King && c.enhancement != Enhancement::Stone))
            });
            if has_held_xmult {
                let mut try_held: Vec<usize> = Vec::new();
                if cur.has_joker(J::RaisedFist) {
                    if let Some(low_i) = (0..cur.hand.len())
                        .filter(|&i| {
                            (cur_mask >> i) & 1 == 0
                                && !cur.card(cur.hand[i]).face_down
                                && cur.card(cur.hand[i]).enhancement != Enhancement::Stone
                        })
                        .min_by_key(|&i| cur.card(cur.hand[i]).rank.id())
                    {
                        try_held.push(low_i);
                    }
                }
                if cur.has_joker(J::ShootTheMoon) {
                    for i in 0..cur.hand.len() {
                        if (cur_mask >> i) & 1 == 0
                            && !cur.card(cur.hand[i]).face_down
                            && cur.card(cur.hand[i]).rank == Rank::Queen
                            && !try_held.contains(&i)
                        {
                            try_held.push(i);
                        }
                    }
                }
                let mut played_ids = [0u32; 5];
                let mut n_p = 0usize;
                for (i, &cid) in cur.hand.iter().enumerate() {
                    if (cur_mask >> i) & 1 == 1 && n_p < 5 {
                        played_ids[n_p] = cid;
                        n_p += 1;
                    }
                }
                let target_ids: Vec<u32> = try_held.into_iter().map(|i| cur.hand[i]).collect();
                for tid in target_ids {
                    let Some(p) = cur.hand.iter().position(|&cid| cid == tid) else {
                        continue;
                    };
                    if p == 0 {
                        continue;
                    }
                    let hlen = cur.hand.len();
                    saved_hand[..hlen].copy_from_slice(&cur.hand);
                    if cur.move_hand_card(p, 0).is_err() {
                        continue;
                    }
                    let mut m = 0u64;
                    for (i, &cid) in cur.hand.iter().enumerate() {
                        if played_ids[..n_p].contains(&cid) {
                            m |= 1u64 << i;
                        }
                    }
                    let hs = crate::bots::preview(cur, m);
                    if hs.score > best_score.score * 1.001 + 1.0 {
                        moves.push((p, 0));
                        cur_mask = m;
                        best_score = hs;
                    } else {
                        cur.hand.copy_from_slice(&saved_hand[..hlen]);
                    }
                }
            }
        }
        (best_score, moves, cur_mask)
    })
}

/// Card-scoring or held-in-hand xMult jokers whose relative position against card/held +Mult jokers matters.
fn is_card_xmult_joker(k: crate::joker_data::JokerKind) -> bool {
    use crate::joker_data::JokerKind as J;
    matches!(
        k,
        J::Photograph | J::Triboulet | J::Bloodstone | J::AncientJoker | J::TheIdol | J::Baron
    )
}

/// Card-scoring or held-in-hand +Mult jokers that should trigger left of card/held xMult jokers.
fn is_card_plus_mult_joker(k: crate::joker_data::JokerKind) -> bool {
    use crate::joker_data::JokerKind as J;
    matches!(
        k,
        J::SmileyFace
            | J::EvenSteven
            | J::Fibonacci
            | J::Scholar
            | J::GreedyJoker
            | J::LustyJoker
            | J::WrathfulJoker
            | J::GluttonousJoker
            | J::WalkieTalkie
            | J::OnyxAgate
            | J::ShootTheMoon
            | J::RaisedFist
    )
}

/// Whether per-hand joker ordering can improve score on `run` (active Blueprint/Brainstorm, Baseball Card,
/// Polychrome/Holographic editions, Ceremonial Dagger +Mult alongside xMult, or card/held +Mult alongside
/// card/held xMult, with all jokers face-up).
pub fn joker_order_matters(run: &Run) -> bool {
    use crate::card::Edition;
    use crate::joker_data::JokerKind as J;
    if run.jokers.len() < 2 || run.jokers.iter().any(|j| j.face_down) {
        return false;
    }
    if run.jokers.iter().any(|j| {
        !j.debuffed
            && (matches!(j.kind, J::Blueprint | J::Brainstorm | J::BaseballCard)
                || matches!(j.edition, Edition::Polychrome | Edition::Holographic))
    }) {
        return true;
    }
    // Card-scoring / held-in-hand +Mult (Smiley Face, Even Steven, Shoot the Moon, etc.) must sit left of
    // card-scoring / held-in-hand xMult (Photograph, Triboulet, Bloodstone, Ancient, Idol, Baron).
    if run.jokers.iter().any(|j| !j.debuffed && is_card_xmult_joker(j.kind))
        && run
            .jokers
            .iter()
            .any(|j| !j.debuffed && is_card_plus_mult_joker(j.kind))
    {
        return true;
    }
    // Ceremonial Dagger is pinned far-right between rounds to avoid destroying jokers on SelectBlind,
    // but during Play it is pure +Mult and must move left of any xMult joker!
    let has_dagger = run
        .jokers
        .iter()
        .any(|j| !j.debuffed && j.kind == J::CeremonialDagger && j.mult > 0.0);
    has_dagger
        && run
            .jokers
            .iter()
            .any(|j| !j.debuffed && crate::teacher::multiplies(j.kind))
}

/// Optimal per-hand joker ordering when active Blueprint/Brainstorm, Baseball Card, Polychrome/Holographic
/// editions, Ceremonial Dagger + xMult, or card/held +Mult + xMult are held. Deterministic purely over visible
/// joker slot indices (never hidden `sort_id`), and skipped if any joker is face-down (Amber Acorn).
pub fn best_joker_order_for_play(
    fair: &Run,
    mask: u64,
) -> (crate::scoring::HandScore, Vec<(usize, usize)>) {
    use crate::card::Edition;
    use crate::joker_data::JokerKind as J;
    let base = best_play_order(fair, mask).0;
    let n = fair.jokers.len();
    if !joker_order_matters(fair) {
        return (base, Vec::new());
    }
    let has_baseball = fair
        .jokers
        .iter()
        .any(|j| !j.debuffed && j.kind == J::BaseballCard);
    let is_mult_step = |j: &crate::jokers::Joker| -> bool {
        crate::teacher::multiplies(j.kind)
            || j.edition == Edition::Polychrome
            || (has_baseball && j.kind.info().rarity == 2)
    };
    let mut prints: Vec<usize> = Vec::new();
    let mut storms: Vec<usize> = Vec::new();
    let mut rest: Vec<usize> = Vec::new();
    for (i, j) in fair.jokers.iter().enumerate() {
        match j.kind {
            J::Blueprint if !j.debuffed => prints.push(i),
            J::Brainstorm if !j.debuffed => storms.push(i),
            // During Play, Ceremonial Dagger cannot destroy anything: treat it as a normal +Mult joker in `rest`
            // so it sits left of xMults; post-Play / between-round `teacher::reorder` restores it rightmost.
            _ => rest.push(i),
        }
    }
    // Tier 0: plain non-mult, non-card-xMult (includes Smiley Face / Even Steven / etc.)
    // -> Tier 1: plain card-xMult (Photograph / Triboulet / Bloodstone / Ancient / Idol / Baron)
    // -> Tier 2/3: Poly/Baseball-Uncommon non-joker-xMult (Holo first)
    // -> Tier 4: Holographic joker-phase xMult -> Tier 5: plain/Poly/Baseball joker-phase xMult.
    rest.sort_by_key(|&i| {
        let j = &fair.jokers[i];
        let mult = crate::teacher::multiplies(j.kind);
        let poly_or_unc = j.edition == Edition::Polychrome || (has_baseball && j.kind.info().rarity == 2);
        let holo = j.edition == Edition::Holographic;
        let cxm = is_card_xmult_joker(j.kind);
        let tier = match (mult, poly_or_unc, holo, cxm) {
            (false, false, _, false) => 0u8,
            (false, false, _, true) => 1u8,
            (false, true, true, _) => 2u8,
            (false, true, false, _) => 3u8,
            (true, _, true, _) => 4u8,
            (true, _, false, _) => 5u8,
        };
        (tier, i)
    });

    let mut orders: Vec<Vec<usize>> = Vec::with_capacity(16);
    let mut push_order = |cand: Vec<usize>| {
        if !orders.contains(&cand) {
            orders.push(cand);
        }
    };
    if prints.is_empty() && storms.is_empty() {
        let mut canon = Vec::with_capacity(n);
        canon.extend_from_slice(&rest);
        push_order(canon.clone());
        // Also test moving each Polychrome / Holographic / Baseball-Uncommon / card-xMult joker to the front or
        // back of `rest` (e.g., Polychrome +Mult left of Polychrome Chips, or Smiley Face(Poly) left of Photograph).
        let nr = rest.len();
        if nr >= 2 {
            for (pos, &j_idx) in rest.iter().enumerate() {
                let j = &fair.jokers[j_idx];
                let special = matches!(j.edition, Edition::Polychrome | Edition::Holographic)
                    || (has_baseball && j.kind.info().rarity == 2)
                    || is_card_xmult_joker(j.kind);
                if !special {
                    continue;
                }
                for dest in [0usize, nr - 1] {
                    if dest == pos {
                        continue;
                    }
                    let mut cand = canon.clone();
                    let moved = cand.remove(pos);
                    cand.insert(dest, moved);
                    push_order(cand);
                }
            }
        }
    } else {
        let targets: Vec<usize> = rest
            .iter()
            .copied()
            .filter(|&i| !fair.jokers[i].debuffed && fair.jokers[i].kind.info().blueprint_compat)
            .collect();
        if targets.is_empty() {
            return (base, Vec::new());
        }
        let split_mult_step = rest
            .iter()
            .position(|&i| is_mult_step(&fair.jokers[i]))
            .unwrap_or(rest.len());
        for &t in &targets {
            if !storms.is_empty() {
                let others: Vec<usize> = rest.iter().copied().filter(|&i| i != t).collect();
                let split = if crate::teacher::multiplies(fair.jokers[t].kind) {
                    others.len()
                } else {
                    others
                        .iter()
                        .position(|&i| is_mult_step(&fair.jokers[i]))
                        .unwrap_or(others.len())
                };
                let mut want = Vec::with_capacity(n);
                want.push(t);
                want.extend_from_slice(&others[..split]);
                want.extend_from_slice(&prints);
                want.extend_from_slice(&storms);
                want.extend_from_slice(&others[split..]);
                push_order(want);

                // Also test placing Brainstorm immediately after `t` (left of all `others`), which is optimal
                // for Holographic Brainstorm copying Baseball Card or +Mult when Uncommon/Polychrome jokers sit
                // in `others`.
                if split > 0 {
                    let mut w_early = Vec::with_capacity(n);
                    w_early.push(t);
                    w_early.extend_from_slice(&prints);
                    w_early.extend_from_slice(&storms);
                    w_early.extend_from_slice(&others);
                    push_order(w_early);
                }

                // When both Blueprint and Brainstorm are held, also test Blueprint copying a second target `t2`
                // in its natural adder/multiplier slot while Brainstorm copies `t` at Slot 0.
                if !prints.is_empty() && targets.len() >= 2 {
                    for &t2 in &targets {
                        if t2 == t {
                            continue;
                        }
                        let mut w2 = Vec::with_capacity(n);
                        let at2 = others.iter().position(|&i| i == t2).unwrap_or(others.len());
                        w2.push(t);
                        w2.extend_from_slice(&others[..at2]);
                        w2.extend_from_slice(&prints);
                        w2.extend_from_slice(&others[at2..]);
                        w2.extend_from_slice(&storms);
                        push_order(w2);
                    }
                }
            } else {
                let at = rest.iter().position(|&i| i == t).unwrap_or(rest.len());
                let mut want = Vec::with_capacity(n);
                want.extend_from_slice(&rest[..at]);
                want.extend_from_slice(&prints);
                want.extend_from_slice(&rest[at..]);
                push_order(want);

                // When Blueprint copies a Baseball-Uncommon/Polychrome +Mult joker (e.g. Bootstraps alongside
                // Uncommon Bull), moving `[Blueprint..., t]` together ahead of the first multiplier step ensures
                // Blueprint's copied +Mult triggers before other Uncommon/Polychrome x1.5 multipliers.
                if at > split_mult_step {
                    let mut w_front = Vec::with_capacity(n);
                    w_front.extend_from_slice(&rest[..split_mult_step]);
                    w_front.extend_from_slice(&prints);
                    w_front.push(t);
                    for &r_idx in &rest[split_mult_step..] {
                        if r_idx != t {
                            w_front.push(r_idx);
                        }
                    }
                    push_order(w_front);
                }
            }
        }
    }

    thread_local! {
        static JOKER_ORDER_SCRATCH: std::cell::RefCell<Option<Run>> = const { std::cell::RefCell::new(None) };
    }
    JOKER_ORDER_SCRATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        let scratch = match slot.as_mut() {
            Some(r) => {
                r.clone_from(fair);
                r
            }
            None => slot.insert(fair.clone()),
        };
        let mut best_score = base;
        let mut best_want: Option<Vec<usize>> = None;
        let mut threshold = best_score.score * 1.0001 + 0.5;
        for want in orders {
            if want.len() != n {
                continue;
            }
            scratch.jokers.clear();
            for &idx in &want {
                scratch.jokers.push(fair.jokers[idx].clone());
            }
            let hs = best_play_order(scratch, mask).0;
            if hs.score > threshold {
                threshold = hs.score;
                best_score = hs;
                best_want = Some(want);
            }
        }
        let Some(want) = best_want else {
            return (best_score, Vec::new());
        };
        let mut cur: Vec<usize> = (0..n).collect();
        let mut moves = Vec::new();
        for (pos, &orig_idx) in want.iter().enumerate() {
            if let Some(from) = cur.iter().position(|&x| x == orig_idx) {
                if from != pos {
                    let x = cur.remove(from);
                    cur.insert(pos, x);
                    moves.push((from, pos));
                }
            }
        }
        (best_score, moves)
    })
}

/// Best hand score under optimal card ordering AND optimal joker ordering.
fn best_play_score(fair: &Run, mask: u64) -> crate::scoring::HandScore {
    if joker_order_matters(fair) {
        best_joker_order_for_play(fair, mask).0
    } else {
        best_play_order(fair, mask).0
    }
}

/// Like `planner::quick_best`, but scores each candidate under `best_play_score` so capacity & shop previews see
/// Photochad, Glass, and dynamic Blueprint/Brainstorm power in the shop and rounds.
fn learner_quick_best(fair: &Run) -> f64 {
    let mut best = 0.0f64;
    for m in crate::planner::shape_candidates(fair) {
        if m == 0 || m.count_ones() > 5 {
            continue;
        }
        let s = best_play_score(fair, m).score;
        if s > best {
            best = s;
        }
    }
    best
}

/// Distinct-hand-type capacity under The Eye: sum of the best score for each distinct hand type, up to `hands` hands.
fn eye_capacity(run: &Run, hands: usize) -> f64 {
    let mut best_by_type = [0.0f64; 12];
    for m in crate::planner::shape_candidates(run) {
        if m == 0 || m.count_ones() > 5 {
            continue;
        }
        let h = best_play_score(run, m);
        let idx = h.hand as usize;
        if idx < best_by_type.len() && h.score > best_by_type[idx] {
            best_by_type[idx] = h.score;
        }
    }
    best_by_type.sort_by(|a, b| b.total_cmp(a));
    best_by_type.into_iter().take(hands).sum::<f64>()
}

/// Capacity (`ln(chips)`) on one fair deal `c` when facing `boss` (already reordered jokers, fair-play invariant).
fn boss_deal_ln(c: &Run, run_in_round: bool, boss: Boss, deal_idx: usize, plain_best: f64, plain_ln: f64) -> f64 {
    use crate::joker_data::JokerKind as J;
    let already_boss = c.blind.as_ref().is_some_and(|b| b.boss().is_some());
    // Chicot disables any boss blind on blind start.
    if c.jokers.iter().any(|j| j.kind == J::Chicot && !j.debuffed) {
        if !run_in_round {
            return plain_ln;
        }
        let full_hands = (c.hands_per_round.max(1) + 3 * c.count_jokers(J::Burglar) as i32).max(1) as f64;
        return (plain_best.max(1.0) * full_hands).ln();
    }
    let full_hands = if run_in_round && !already_boss {
        (c.hands_per_round.max(1) + 3 * c.count_jokers(J::Burglar) as i32).max(1)
    } else {
        c.hands_left.max(1)
    };
    if already_boss {
        if boss == Boss::Eye && !c.blind.as_ref().is_some_and(|b| b.disabled) && full_hands > 1 {
            return eye_capacity(c, full_hands as usize).max(1.0).ln();
        }
        return plain_ln;
    }
    match boss {
        Boss::Needle => {
            // Needle sets hands to 1, then Burglar adds +3 per Burglar during SettingBlind.
            let hands = (1 + 3 * c.count_jokers(J::Burglar) as i32).max(1) as f64;
            (plain_best.max(1.0) * hands).ln()
        }
        Boss::Eye => {
            if full_hands <= 1 {
                (plain_best.max(1.0) * full_hands as f64).ln()
            } else {
                eye_capacity(c, full_hands as usize).max(1.0).ln()
            }
        }
        Boss::Flint
        | Boss::Plant
        | Boss::Club
        | Boss::Goad
        | Boss::Head
        | Boss::Window
        | Boss::Pillar
        | Boss::Psychic
        | Boss::Manacle
        | Boss::Water
        | Boss::AmberAcorn
        | Boss::CrimsonHeart
        | Boss::CeruleanBell
        | Boss::VerdantLeaf => {
            thread_local! {
                static BOSS_SCRATCH: std::cell::RefCell<Option<Run>> = const { std::cell::RefCell::new(None) };
            }
            BOSS_SCRATCH.with(|cell| {
                let mut slot = cell.borrow_mut();
                let b = match slot.as_mut() {
                    Some(r) => {
                        r.clone_from(c);
                        r
                    }
                    None => slot.insert(c.clone()),
                };
                b.hands_left = full_hands;
                b.force_blind(BlindKind::Boss(boss));
                match boss {
                    Boss::Manacle => {
                        let max_h = b.hand_size().max(0) as usize;
                        while b.hand.len() > max_h {
                            if let Some(id) = b.hand.pop() {
                                b.deck.push(id);
                            }
                        }
                    }
                    Boss::Water => {
                        b.discards_left = 0;
                    }
                    Boss::AmberAcorn if b.jokers.len() > 1 => {
                        // Fair-copy shuffled joker order: Amber Acorn flips and shuffles all jokers at blind
                        // start, preventing optimal left-to-right +Mult -> xMult ordering. Deterministically
                        // reverse/rotate across deals (never touching hidden sort_id) and mark face_down so
                        // `learner_quick_best` scores the shuffled order without re-optimizing it.
                        if deal_idx % 2 == 1 {
                            b.jokers.reverse();
                        } else {
                            let rot = (deal_idx / 2 + 1) % b.jokers.len();
                            b.jokers.rotate_left(rot);
                        }
                        for j in &mut b.jokers {
                            j.face_down = true;
                        }
                        b.refresh_frame_values();
                    }
                    Boss::CrimsonHeart if !b.jokers.is_empty() => {
                        // Deterministic round-robin over visible joker slots (never hidden sort_id).
                        let pick = deal_idx % b.jokers.len();
                        for i in 0..b.jokers.len() {
                            b.set_joker_debuff(i, i == pick);
                        }
                    }
                    Boss::CeruleanBell if !b.hand.is_empty() => {
                        // Deterministic pick over visible hand order (never hidden sort_id).
                        let pick = deal_idx % b.hand.len();
                        let id = b.hand[pick];
                        b.card_mut(id).forced = true;
                    }
                    Boss::VerdantLeaf => {
                        if let Some(idx) = smart_verdant_sale(b) {
                            let _ = crate::env::apply(b, crate::env::MoveKind::SellJoker, idx as u64);
                        }
                    }
                    _ => {}
                }
                let best = learner_quick_best(b);
                let hands = b.hands_left.max(1) as f64;
                (best.max(1.0) * hands).ln()
            })
        }
        _ => {
            if run_in_round {
                (plain_best.max(1.0) * full_hands as f64).ln()
            } else {
                plain_ln
            }
        }
    }
}

/// The build's capacity on `deals` fair deals of its coming round (salt from the screen: `screen_salt`).
pub fn fast_capacity(run: &Run, salt: u64, deals: u64) -> Option<Capacity> {
    fast_capacity_with_previews(run, salt, deals, false).0
}

/// Like `fast_capacity`, and when `preview_shop` is true in Shop/Pack phase also computes fair-copy "what-if"
/// joker deltas (`[delta_ln_power / 2, delta_boss_clear]` for offered slots `0..SHOP_PREVIEW_SLOTS`) reusing the
/// first 2 fair deals already dealt.
pub fn fast_capacity_with_previews(
    run: &Run,
    salt: u64,
    deals: u64,
    preview_shop: bool,
) -> (Option<Capacity>, [f32; SHOP_PREVIEW_COLUMNS]) {
    let mut previews = [0.0f32; SHOP_PREVIEW_COLUMNS];
    if run.phase == Phase::GameOver || run.won {
        return (None, previews);
    }
    let asks = asks(run);
    let run_in_round = run.phase == Phase::Round;
    let offered: Vec<(usize, &crate::jokers::Joker, Option<i64>)> = if preview_shop {
        match run.phase {
            Phase::Shop => run
                .shop
                .as_ref()
                .map(|s| {
                    s.row
                        .iter()
                        .enumerate()
                        .take(SHOP_PREVIEW_SLOTS)
                        .filter_map(|(i, r)| match &r.item {
                            crate::shop::RowItem::Joker(j) => Some((i, j, Some(r.cost))),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default(),
            Phase::Pack => run
                .pack
                .as_ref()
                .map(|p| {
                    p.cards
                        .iter()
                        .enumerate()
                        .take(SHOP_PREVIEW_SLOTS)
                        .filter_map(|(i, c)| match c {
                            crate::packs::PackCard::Joker(j) => Some((i, j, None)),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    } else {
        Vec::new()
    };

    let mut lns = Vec::with_capacity(deals as usize);
    let mut boss_lns = Vec::with_capacity(deals as usize);
    let mut saved_deals: Vec<(Run, f64, f64)> = Vec::new();
    for k in 0..deals {
        let Some(c) = next_round_fair(run, salt.wrapping_add(k.wrapping_mul(0x9E37_79B9)))
        else {
            return (None, previews);
        };
        let best = learner_quick_best(&c);
        let hands = c.hands_left.max(1) as f64;
        let ln_k = (best.max(1.0) * hands).ln();
        let boss_ln_k = boss_deal_ln(&c, run_in_round, run.boss, k as usize, best, ln_k);
        if !offered.is_empty() && saved_deals.len() < 2 {
            saved_deals.push((c, ln_k, boss_ln_k));
        }
        lns.push(ln_k);
        boss_lns.push(boss_ln_k);
    }
    if lns.is_empty() {
        return (None, previews);
    }
    let n = lns.len() as f64;
    let ln = lns.iter().sum::<f64>() / n;
    let mut margin = [0.0; ASKS];
    let mut clear = [0.0; ASKS];
    for (i, &ask) in asks.iter().enumerate() {
        let l = ask.max(1.0).ln();
        let sample = if i == 1 { &boss_lns } else { &lns };
        margin[i] = sample.iter().map(|x| x - l).sum::<f64>() / n;
        clear[i] = sample.iter().filter(|&&x| x >= l).count() as f64 / n;
    }

    if !offered.is_empty() && !saved_deals.is_empty() {
        let boss_ask_ln = asks[1].max(1.0).ln();
        let showman = run.has_joker(crate::joker_data::JokerKind::Showman);
        let slots_full = (run.jokers.len() as i32) >= run.joker_slots;
        let can_free_slot = (run.jokers.len() as i32) == run.joker_slots;
        let base0 = &saved_deals[0].0;
        let weakest_free = if slots_full && can_free_slot {
            best_swap_out_on_deal(base0, run, None)
        } else {
            None
        };

        let m_deals = saved_deals.len() as f64;
        thread_local! {
            static PREVIEW_SCRATCH: std::cell::RefCell<Option<Run>> = const { std::cell::RefCell::new(None) };
        }
        PREVIEW_SCRATCH.with(|cell| {
            let mut slot = cell.borrow_mut();
            for (slot_i, joker, cost_opt) in offered {
                if !showman && run.jokers.iter().any(|own| own.kind == joker.kind) {
                    continue;
                }
                let is_neg = joker.edition == crate::card::Edition::Negative;
                let drop_idx = if slots_full && !is_neg {
                    if !can_free_slot {
                        continue;
                    }
                    let chosen = match cost_opt {
                        Some(c) if c > 0 && !run.can_afford(c) => {
                            best_swap_out_on_deal(base0, run, Some(c))
                        }
                        _ => weakest_free,
                    };
                    match chosen {
                        Some(rm) => Some(rm),
                        None => continue,
                    }
                } else {
                    None
                };
                let mut sum_dln = 0.0f64;
                let mut sum_dbclear = 0.0f64;
                for (di, (base_c, base_ln, base_bln)) in saved_deals.iter().enumerate() {
                    let t = match slot.as_mut() {
                        Some(r) => {
                            r.clone_from(base_c);
                            r
                        }
                        None => slot.insert(base_c.clone()),
                    };
                    t.jokers.clone_from(&run.jokers);
                    if let Some(rm) = drop_idx {
                        if rm < t.jokers.len() {
                            t.jokers[rm] = joker.clone();
                        } else {
                            t.jokers.push(joker.clone());
                        }
                    } else {
                        t.jokers.push(joker.clone());
                    }
                    t.refresh_frame_values();
                    let best = learner_quick_best(t);
                    let hands = t.hands_left.max(1) as f64;
                    let new_ln = (best.max(1.0) * hands).ln();
                    let new_bln = boss_deal_ln(t, false, run.boss, di, best, new_ln);
                    sum_dln += new_ln - base_ln;
                    let c0 = f64::from(*base_bln >= boss_ask_ln);
                    let c1 = f64::from(new_bln >= boss_ask_ln);
                    sum_dbclear += c1 - c0;
                }
                previews[2 * slot_i] = ((sum_dln / m_deals) / 2.0).clamp(-1.0, 1.0) as f32;
                previews[2 * slot_i + 1] = (sum_dbclear / m_deals).clamp(-1.0, 1.0) as f32;
            }
        });
    }

    (Some(Capacity { ln, margin, clear }), previews)
}

/// Whether held joker `j` can be atomically sold to free a joker slot when `auto=true` buys or takes a joker
/// into a full roster. Excludes Eternal (unsellable), Negative (selling shrinks `joker_slots` by 1 so it frees
/// no slot), and Invisible Joker (keep for explicit manual `SellJoker` so it never duplicates into the freed slot).
pub fn is_swappable_joker(j: &crate::jokers::Joker) -> bool {
    !j.eternal
        && j.edition != crate::card::Edition::Negative
        && j.kind != crate::joker_data::JokerKind::InvisibleJoker
}

/// Spendable dollars immediately after selling held joker `idx`.
pub fn spendable_after_selling_joker(run: &Run, idx: usize) -> i64 {
    let j = &run.jokers[idx];
    let has_other_cc = run
        .jokers
        .iter()
        .enumerate()
        .any(|(k, x)| k != idx && x.kind == crate::joker_data::JokerKind::CreditCard);
    let bankrupt_after = if has_other_cc { -20 } else { 0 };
    (run.money + j.sell_cost) - bankrupt_after
}

/// Whether `slot` in Shop can be bought via full-slot atomic `SellJoker(weakest) + Buy(slot)` under `auto=true`.
pub fn can_swap_buy_joker(run: &Run, slot: &crate::shop::RowSlot) -> bool {
    let crate::shop::RowItem::Joker(j) = &slot.item else {
        return false;
    };
    if j.edition == crate::card::Edition::Negative
        || (run.jokers.len() as i32) != run.joker_slots
    {
        return false;
    }
    run.jokers.iter().enumerate().any(|(idx, held)| {
        is_swappable_joker(held)
            && (slot.cost <= 0 || spendable_after_selling_joker(run, idx) >= slot.cost)
    })
}

/// Whether `card` in Pack can be chosen via full-slot atomic `SellJoker(weakest) + PackChoose(slot)` under `auto=true`.
pub fn can_swap_pack_joker(run: &Run, card: &crate::packs::PackCard) -> bool {
    let crate::packs::PackCard::Joker(j) = card else {
        return false;
    };
    if j.edition == crate::card::Edition::Negative
        || (run.jokers.len() as i32) != run.joker_slots
    {
        return false;
    }
    run.jokers.iter().any(is_swappable_joker)
}

/// Objective tie-breaker bonus (in ln-score units) for atomic full-slot swaps, derived from visible
/// Joker state (rarity, edition, live scaling, debuffed/rental/perishable status) plus only truly
/// non-scoring utility mechanics (`Blueprint`/`Brainstorm`, `Mr. Bones`, pure econ/deck generators).
fn swap_keep_bonus(j: &crate::jokers::Joker) -> f64 {
    swap_keep_bonus_ctx(j, 4)
}

fn swap_keep_bonus_ctx(j: &crate::jokers::Joker, ante: i32) -> f64 {
    use crate::card::Edition;
    use crate::joker_data::JokerKind as J;
    if j.debuffed && j.perishable && j.perish_tally <= 0 {
        return -10.0;
    }
    let mut b = 0.0;
    if j.debuffed {
        b -= 2.0;
    }
    if j.rental {
        b -= 0.12;
    }
    if j.perishable && j.perish_tally <= 1 {
        b -= 0.10;
    }
    // Objective rarity & edition value (covers Legendaries like Perkeo/Chicot/Triboulet/Yorick/Canio naturally).
    b += match j.kind.info().rarity {
        2 => 0.18,
        3 => 0.38,
        4 => 1.40,
        _ => 0.0,
    };
    b += match j.edition {
        Edition::Foil => 0.08,
        Edition::Holographic => 0.15,
        Edition::Polychrome => 0.30,
        _ => 0.0,
    };
    // Live accumulated scaling state protects built-up scalers even if a single deal doesn't trigger them.
    if j.x_mult > 1.05 {
        b += (j.x_mult.ln() * 0.35).min(0.60);
    }
    if j.mult >= 8.0 {
        b += ((j.mult / 6.0).ln().max(0.0) * 0.25 + 0.18).min(0.55);
    }
    if j.chips >= 40.0 {
        b += ((j.chips / 40.0).ln().max(0.0) * 0.15 + 0.12).min(0.35);
    }
    if j.extra_value >= 4 {
        b += 0.20;
    }
    // Only non-scoring meta/utility mechanics invisible to a single-round chip simulation:
    b += match j.kind {
        J::Blueprint | J::Brainstorm => 1.25,
        J::MrBones => if ante >= 5 { 1.45 } else { 0.65 },
        J::DNA
        | J::TradingCard
        | J::BurntJoker
        | J::Certificate
        | J::Vagabond
        | J::Luchador
        | J::Astronomer
        | J::Cartomancer
        | J::Rocket
        | J::ToTheMoon
        | J::Cloud9
        | J::GoldenJoker
        | J::MailInRebate
        | J::GiftCard
        | J::Egg
        | J::Satellite
        | J::ReservedParking
        | J::DelayedGratification
        | J::BusinessCard
        | J::FacelessJoker => 0.25,
        _ => 0.0,
    };
    b
}

/// Evaluate total expected round score for a fair deal `t`, naturally capturing multi-hand & final-hand
/// jokers (`Card Sharp`, `Acrobat`, `Dusk`, `Burglar`, and `Blueprint`/`Brainstorm` copies) via the real
/// scoring engine rather than hardcoded joker name bonuses.
fn swap_round_score(t: &mut Run) -> f64 {
    use crate::joker_data::JokerKind as J;
    // Match `env.rs::run_auto_premoves` on SelectBlind: Blueprint/Brainstorm copy Burglar for +3 hands each!
    let n_burglar = t.count_jokers(J::Burglar) as i32;
    let n_copy = if n_burglar > 0 {
        t.jokers
            .iter()
            .filter(|j| !j.debuffed && matches!(j.kind, J::Blueprint | J::Brainstorm))
            .count() as i32
    } else {
        0
    };
    let hands = (t.hands_per_round.max(1) + 3 * (n_burglar + n_copy)).max(1);
    t.hands_left = hands;
    t.hands_played_round = 0;
    let mut best_h1 = 0.0f64;
    let mut best_hand_type = None;
    for m in crate::planner::shape_candidates(t) {
        if m == 0 || m.count_ones() > 5 {
            continue;
        }
        let hs = best_play_score(t, m);
        if hs.score > best_h1 {
            best_h1 = hs.score;
            best_hand_type = Some(hs.hand);
        }
    }
    if hands <= 1 {
        return best_h1.max(1.0);
    }
    let has_card_sharp = t.jokers.iter().any(|j| j.kind == J::CardSharp && !j.debuffed);
    let has_final_hand = t
        .jokers
        .iter()
        .any(|j| matches!(j.kind, J::Acrobat | J::Dusk) && !j.debuffed);
    if !has_card_sharp && !has_final_hand {
        return (best_h1 * (hands as f64)).max(1.0);
    }
    // Simulate repeat-hand state for Card Sharp (Hand 2+): mark Hand 1's type + repeatable Pair/HighCard as played.
    if has_card_sharp {
        if let Some(ht) = best_hand_type {
            t.hand_levels.get_mut(ht).played_this_round = 1;
        }
        t.hand_levels.get_mut(crate::poker::HandType::Pair).played_this_round = 1;
        t.hand_levels.get_mut(crate::poker::HandType::HighCard).played_this_round = 1;
    }
    t.hands_played_round = 1;
    let h_mid = if hands > 2 {
        if has_card_sharp {
            t.hands_left = 2;
            learner_quick_best(t)
        } else {
            best_h1
        }
    } else {
        0.0
    };
    let h_last = if has_final_hand {
        t.hands_left = 1;
        t.hands_played_round = hands - 1;
        learner_quick_best(t)
    } else if has_card_sharp {
        if hands > 2 {
            h_mid
        } else {
            t.hands_left = 1;
            learner_quick_best(t)
        }
    } else {
        best_h1
    };
    (best_h1 + ((hands - 2).max(0) as f64) * h_mid + h_last).max(1.0)
}

/// Choose the single weakest swappable held joker on a pre-dealt fair round `deal` (for both shop previews
/// and atomic full-slot `Buy`/`PackChoose` execution). Deterministic by slot index; never reads `sort_id`.
pub fn best_swap_out_on_deal(deal: &Run, run: &Run, cost: Option<i64>) -> Option<usize> {
    thread_local! {
        static SWAP_SCRATCH: std::cell::RefCell<Option<Run>> = const { std::cell::RefCell::new(None) };
    }
    SWAP_SCRATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        let mut best_idx: Option<usize> = None;
        let mut best_val = f64::NEG_INFINITY;
        for (idx, held) in run.jokers.iter().enumerate() {
            if !is_swappable_joker(held) {
                continue;
            }
            if let Some(c) = cost {
                if c > 0 && spendable_after_selling_joker(run, idx) < c {
                    continue;
                }
            }
            let t = match slot.as_mut() {
                Some(r) => {
                    r.clone_from(deal);
                    r
                }
                None => slot.insert(deal.clone()),
            };
            t.jokers.clone_from(&run.jokers);
            if idx < t.jokers.len() {
                t.jokers.remove(idx);
            }
            t.refresh_frame_values();
            let sc = swap_round_score(t).ln() - swap_keep_bonus_ctx(held, run.ante);
            if sc > best_val + 1e-12 {
                best_val = sc;
                best_idx = Some(idx);
            }
        }
        best_idx
    })
}

/// Fair-copy check on active Verdant Leaf: if current debuffed hand cannot clear the blind, returns the
/// non-Eternal joker index whose sale most improves best-hand score (preferring dead Perishables / Rentals on ties)
/// when selling boosts best-hand score by >15%.
pub fn smart_verdant_sale(run: &Run) -> Option<usize> {
    if run.phase != Phase::Round || run.hands_left <= 0 || run.hand.is_empty() || run.won {
        return None;
    }
    let blind = run.blind.as_ref()?;
    if blind.active_boss() != Some(Boss::VerdantLeaf) {
        return None;
    }
    let sellable: Vec<usize> = run
        .jokers
        .iter()
        .enumerate()
        .filter_map(|(i, j)| (!j.eternal).then_some(i))
        .collect();
    if sellable.is_empty() {
        return None;
    }
    let mut sv = Vec::new();
    crate::observe::encode(&crate::observe::screen(run), &mut sv);
    let fair = crate::observe::fair_copy(run, screen_salt(&sv) ^ 0x5E2D_4A7F);
    let needed = (blind.chips - fair.round_chips).max(0.0);
    let best_now = learner_quick_best(&fair);
    if best_now >= needed {
        return None;
    }
    thread_local! {
        static VERDANT_SCRATCH: std::cell::RefCell<Option<Run>> = const { std::cell::RefCell::new(None) };
    }
    VERDANT_SCRATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        let mut best: Option<(bool, f64, f64, usize)> = None;
        for &idx in &sellable {
            let t = match slot.as_mut() {
                Some(r) => {
                    r.clone_from(&fair);
                    r
                }
                None => slot.insert(fair.clone()),
            };
            if crate::env::apply(t, crate::env::MoveKind::SellJoker, idx as u64).is_err() {
                continue;
            }
            let score = learner_quick_best(t);
            let clears = score >= needed;
            let drop_pref = -swap_keep_bonus(&run.jokers[idx]);
            let better = best.is_none_or(|(bc, bs, bp, _)| {
                (clears != bc && clears)
                    || (clears == bc
                        && (score > bs * 1.005 + 1.0
                            || ((score - bs).abs() <= bs * 0.005 + 1.0 && drop_pref > bp)))
            });
            if better {
                best = Some((clears, score, drop_pref, idx));
            }
        }
        // Verdant Leaf is the Ante 8 finisher: if selling a joker strictly boosts best-hand score (or clears),
        // sell it to undebuff all playing cards and their seals/enhancements.
        best.filter(|&(clears, score, _, _)| clears || score > best_now * 1.01 + 1.0)
            .map(|(_, _, _, idx)| idx)
    })
}

/// Whether `run` holds an active (non-debuffed, face-up) Blueprint or Brainstorm.
pub fn has_copy_joker(run: &Run) -> bool {
    use crate::joker_data::JokerKind as J;
    run.jokers.iter().any(|j| {
        !j.debuffed && !j.face_down && matches!(j.kind, J::Blueprint | J::Brainstorm)
    })
}

/// Whether `run` holds a Ceremonial Dagger (needs post-Play rightmost restoration before SelectBlind).
pub fn has_ceremonial_dagger(run: &Run) -> bool {
    run.jokers
        .iter()
        .any(|j| j.kind == crate::joker_data::JokerKind::CeremonialDagger)
}

/// Fair-copy check on an active non-disabled Boss Blind when holding a non-Eternal Luchador:
/// if the current hand cannot clear the blind and selling Luchador either clears, slashes the boss target
/// by >= 30% (The Wall / Violet Vessel), boosts score/target ratio by >= +25% (The Plant / Flint / Crimson Heart /
/// Psychic / Eye / Mouth / suit debuffs), or improves final-hand survival, returns Luchador's index.
pub fn smart_luchador_sale(run: &Run) -> Option<usize> {
    use crate::joker_data::JokerKind as J;
    if run.phase != Phase::Round || run.hands_left <= 0 || run.hand.is_empty() || run.won {
        return None;
    }
    let blind = run.blind.as_ref()?;
    if blind.boss().is_none() || blind.disabled {
        return None;
    }
    let idx = run
        .jokers
        .iter()
        .position(|j| j.kind == J::Luchador && !j.eternal && !j.debuffed)?;
    let mut sv = Vec::new();
    crate::observe::encode(&crate::observe::screen(run), &mut sv);
    let fair = crate::observe::fair_copy(run, screen_salt(&sv) ^ 0x10C4_AD02);
    let needed = (blind.chips - fair.round_chips).max(1.0);
    let best_now = learner_quick_best(&fair);
    if best_now >= needed {
        return None;
    }
    let mut after = fair.clone();
    if crate::env::apply(&mut after, crate::env::MoveKind::SellJoker, idx as u64).is_err() {
        return None;
    }
    let needed_after = after
        .blind
        .as_ref()
        .map_or(needed, |b| (b.chips - after.round_chips).max(1.0));
    let score_after = learner_quick_best(&after);
    let ratio_now = best_now / needed;
    let ratio_after = score_after / needed_after;
    let clears = score_after >= needed_after;
    let huge_target_cut = needed_after <= needed * 0.70;
    let big_ratio_gain = ratio_after >= ratio_now * 1.25 + 0.05;
    let final_hand_help = fair.hands_left == 1 && ratio_after > ratio_now + 0.02;
    (clears || huge_target_cut || big_ratio_gain || final_hand_help).then_some(idx)
}

/// Auto-sell a non-Eternal, non-debuffed Diet Cola for its free Double Tag + $3 + open joker slot,
/// unless it is needed as the sole Ante 8 Verdant Leaf sacrifice, jokers are face-down, or a synergy
/// (`AbstractJoker`, `Swashbuckler`, `Campfire`, or a held/shop `Temperance`) benefits from holding it.
pub fn smart_diet_cola_sale(run: &Run) -> Option<usize> {
    use crate::content::ConsumableKind;
    use crate::joker_data::JokerKind as J;
    if run.phase == Phase::GameOver || run.won || run.jokers.iter().any(|j| j.face_down) {
        return None;
    }
    if run.ante == 8
        && run.boss == Boss::VerdantLeaf
        && run.jokers.iter().filter(|j| !j.eternal).count() <= 1
    {
        return None;
    }
    if run.has_joker(J::AbstractJoker)
        || run.has_joker(J::Swashbuckler)
        || run.has_joker(J::Campfire)
    {
        return None;
    }
    let has_temperance = run
        .consumables
        .iter()
        .any(|c| c.kind == ConsumableKind::Temperance)
        || run.shop.as_ref().is_some_and(|s| {
            s.row.iter().any(|r| {
                matches!(
                    &r.item,
                    crate::shop::RowItem::Consumable(c) if c.kind == ConsumableKind::Temperance
                )
            })
        });
    if has_temperance {
        return None;
    }
    run.jokers
        .iter()
        .position(|j| j.kind == J::DietCola && !j.eternal && !j.debuffed)
}

/// Strictly dominant Shop auto-sale: a completely dead Perishable (`perishable == Some(0) && debuffed`) that is ALSO
/// a Rental (`-$3/round` bleed for zero effect), unless needed as a free Ante 8 Verdant Leaf sacrifice or counted by
/// Abstract Joker / Swashbuckler / Campfire.
pub fn dead_rental_perishable_sale(run: &Run) -> Option<usize> {
    use crate::joker_data::JokerKind as J;
    if run.phase != Phase::Shop || run.won {
        return None;
    }
    if run.ante == 8 && run.boss == Boss::VerdantLeaf {
        return None;
    }
    if run.has_joker(J::AbstractJoker)
        || run.has_joker(J::Swashbuckler)
        || run.has_joker(J::Campfire)
    {
        return None;
    }
    run.jokers
        .iter()
        .enumerate()
        .find(|(_, j)| !j.eternal && j.rental && j.debuffed && j.perishable && j.perish_tally == 0)
        .map(|(i, _)| i)
}

/// Fair-copy wrapper around `best_swap_out_on_deal` for `Env::step` atomic full-slot joker swaps.
pub fn best_swap_out_joker(run: &Run, salt: u64, cost: Option<i64>) -> Option<usize> {
    if let Some(deal) = next_round_fair(run, salt) {
        return best_swap_out_on_deal(&deal, run, cost);
    }
    // Fallback if next_round_fair is unavailable: still pick a legal swappable joker by lowest keep bonus.
    run.jokers
        .iter()
        .enumerate()
        .filter(|&(idx, held)| {
            is_swappable_joker(held)
                && cost.is_none_or(|c| c <= 0 || spendable_after_selling_joker(run, idx) >= c)
        })
        .min_by(|&(ia, a), &(ib, b)| {
            swap_keep_bonus(a)
                .total_cmp(&swap_keep_bonus(b))
                .then_with(|| ia.cmp(&ib))
        })
        .map(|(i, _)| i)
}

/// A fair copy moved on to the start of its coming round (`value::next_round`), or the round it is in.
fn next_round_fair(run: &Run, salt: u64) -> Option<Run> {
    crate::value::next_round(run, salt)
}

/// A salt from what the screen shows (its encoding), so the same screen always reads the same.
pub fn screen_salt(screen_floats: &[f32]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &x in screen_floats {
        h ^= u64::from(x.to_bits());
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

/// The learner block's capacity columns, written into `out` (CAPACITY_COLUMNS floats; zeros when the run is over).
pub fn write_capacity(out: &mut [f32], c: Option<&Capacity>) {
    let Some(c) = c else { return };
    out[0] = (c.ln / 20.0) as f32;
    for i in 0..ASKS {
        out[1 + 2 * i] = (c.margin[i] / 4.0).clamp(-1.0, 1.0) as f32;
        out[2 + 2 * i] = c.clear[i] as f32;
    }
}

/// Play candidates (lab #38, A's queue after the exchange evaluation): with the network's shops, the teacher's play
/// took ante-1 deaths from 17% to 2%, and the network alone almost never found a Flush or a Straight (0.4% of hands),
/// which a free pick of cards has to assemble card by card. So the engine offers its own best plays as choices, each
/// with what it scores, and the network can still pick its own cards (the last slot).
///
/// In a round with a hand left: the planner's hand shapes (`planner::shape_candidates`: each pair, trips, two pair,
/// full house, flush, straight, high card, Cerulean Bell's card and The Psychic's padding), each scored on a fair copy
/// whose salt is the screen's, so a chance effect (Lucky cards, Misprint) is never read off the run's own streams,
/// the best `PLAY_CANDS` by score, best first.
pub const PLAY_CANDS: usize = 8;
/// The candidates' slots: `PLAY_CANDS` candidates, then the free pick (present whenever a play is).
pub const PLAY_SLOTS: usize = PLAY_CANDS + 1;
/// Floats per candidate slot (`write_candidates`): 0 present; 1 to 12 the hand type; 13 ln score / 20; 14 log margin
/// against the chips still to score this round / 4 (+-1); 15 it clears the blind now; 16 log margin of its score
/// times the hands left against the chips still to score / 4 (+-1); 17 cards / 5; 18 its place in the list /
/// PLAY_CANDS; 19 ln chips / 10; 20 ln mult / 10; 21 the boss makes it score nothing; 22 scoring cards / 5; 23 the
/// free pick's flag; then `MAX_HAND` columns: the hand positions it plays (1 or 0).
pub const CAND_FEATURES: usize = 24 + crate::observe::MAX_HAND;
/// The first of the card columns.
pub const CAND_CARDS: usize = 24;

/// A candidate: the hand positions played and what the play scores.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub mask: u64,
    pub score: crate::scoring::HandScore,
}

/// The play candidates of `run` (empty outside a round or with no hand left), best first, at most `PLAY_CANDS`.
pub fn play_candidates(run: &Run, salt: u64) -> Vec<Candidate> {
    if run.phase != Phase::Round || run.hands_left <= 0 || run.hand.is_empty() || run.won {
        return Vec::new();
    }
    let fair = crate::observe::fair_copy(run, salt ^ 0xC4_4D5);
    let mut seen: Vec<u64> = Vec::new();
    let mut out: Vec<Candidate> = Vec::new();
    let push_cand = |seen: &mut Vec<u64>, out: &mut Vec<Candidate>, m: u64| {
        if m == 0 || m.count_ones() > 5 || seen.contains(&m) {
            return;
        }
        seen.push(m);
        out.push(Candidate {
            mask: m,
            score: best_play_score(&fair, m),
        });
    };
    for m in crate::planner::shape_candidates(&fair) {
        push_cand(&mut seen, &mut out, m);
    }
    // Five of a Kind & Flush Five (DNA/Death/Cryptid): always surface natively in learner play_candidates
    // without requiring teacher::on("five-kind").
    {
        let sm = fair.smeared();
        let forced = fair.forced_card();
        let mut by_rank = [0u64; 15];
        for i in 0..fair.hand.len() {
            let c = fair.card(fair.hand[i]);
            if !c.face_down && c.enhancement != crate::card::Enhancement::Stone {
                by_rank[c.rank.id() as usize] |= 1u64 << i;
            }
        }
        for g in by_rank.into_iter().filter(|&m| m.count_ones() >= 5) {
            let mut idx: Vec<usize> = (0..fair.hand.len()).filter(|&i| (g >> i) & 1 == 1).collect();
            idx.sort_by(|&a, &b| {
                crate::value::card_value(&fair, fair.hand[b])
                    .total_cmp(&crate::value::card_value(&fair, fair.hand[a]))
                    .then_with(|| a.cmp(&b))
            });
            let m5 = idx.iter().take(5).fold(0u64, |acc, &i| acc | (1u64 << i));
            if forced.is_none_or(|f| (m5 >> f) & 1 == 1) {
                push_cand(&mut seen, &mut out, m5);
            }
            for s in crate::card::Suit::ALL {
                let s_idx: Vec<usize> = idx
                    .iter()
                    .copied()
                    .filter(|&i| fair.card(fair.hand[i]).counts_for_flush(s, sm))
                    .collect();
                if s_idx.len() >= 5 {
                    let mf5 = s_idx.iter().take(5).fold(0u64, |acc, &i| acc | (1u64 << i));
                    if forced.is_none_or(|f| (mf5 >> f) & 1 == 1) {
                        push_cand(&mut seen, &mut out, mf5);
                    }
                }
            }
        }
    }
    // On The Eye (no repeat hand types), locked The Mouth (only one hand type allowed), or scaled Obelisk
    // (avoid resetting x_mult), also check 1-card High Card and 2-card Pair subsets so a legal non-resetting play
    // is always surfaced even when higher-rank shapes are disallowed or would reset Obelisk.
    use crate::joker_data::JokerKind as J;
    let active_boss = fair.blind.as_ref().and_then(|b| b.active_boss());
    let obelisk_max_played = if fair
        .jokers
        .iter()
        .any(|j| j.kind == J::Obelisk && !j.debuffed)
    {
        let mp = fair.hand_levels.hands.iter().map(|h| h.played).max().unwrap_or(0);
        let scaled = fair
            .jokers
            .iter()
            .any(|j| j.kind == J::Obelisk && !j.debuffed && j.x_mult >= 1.19);
        if scaled || mp >= 3 { mp } else { 0 }
    } else {
        0
    };
    let ride_bus_mult: Option<f64> = (!fair.pareidolia())
        .then(|| {
            fair.jokers
                .iter()
                .filter(|j| j.kind == J::RideTheBus && !j.debuffed)
                .map(|j| j.mult)
                .fold(None, |acc: Option<f64>, m| Some(acc.map_or(m, |a| a.max(m))))
        })
        .flatten();
    // Ride the Bus (+1 Mult per consecutive hand without a scoring face card; resets to +0 on any scoring face card):
    // generate shapes purely from visible non-face cards so a safe non-resetting play always enters the pool.
    if ride_bus_mult.is_some() {
        let nf_idx: Vec<usize> = (0..fair.hand.len())
            .filter(|&i| {
                let c = fair.card(fair.hand[i]);
                !c.face_down && !c.is_face(false)
            })
            .collect();
        if !nf_idx.is_empty() && nf_idx.len() < fair.hand.len() {
            let forced = fair.forced_card();
            let mut sub = fair.clone();
            sub.hand = nf_idx.iter().map(|&i| fair.hand[i]).collect();
            for sm in crate::planner::shape_candidates(&sub) {
                let mut m = 0u64;
                for (si, &oi) in nf_idx.iter().enumerate() {
                    if (sm >> si) & 1 == 1 {
                        m |= 1u64 << oi;
                    }
                }
                if forced.is_none_or(|f| (m >> f) & 1 == 1) {
                    push_cand(&mut seen, &mut out, m);
                }
            }
        }
    }
    if matches!(active_boss, Some(crate::blinds::Boss::Eye | crate::blinds::Boss::Mouth))
        || obelisk_max_played > 0
    {
        let forced = fair.forced_card();
        let n = fair.hand.len();
        for i in 0..n {
            if forced.is_none_or(|f| f == i) {
                push_cand(&mut seen, &mut out, 1u64 << i);
            }
            for j in (i + 1)..n {
                if forced.is_some_and(|f| f != i && f != j) {
                    continue;
                }
                let ci = fair.card(fair.hand[i]);
                let cj = fair.card(fair.hand[j]);
                if !ci.face_down && !cj.face_down && ci.rank == cj.rank {
                    push_cand(&mut seen, &mut out, (1u64 << i) | (1u64 << j));
                }
            }
        }
    }
    // Blackboard (x3 Mult if all cards held in hand are Spades/Clubs): try combining existing shapes with all
    // visible non-black cards when <= 5 cards total so x3 Blackboard-clearing plays surface cleanly.
    if fair.jokers.iter().any(|j| j.kind == J::Blackboard && !j.debuffed) {
        let sm = fair.smeared();
        let forced = fair.forced_card();
        let red_mask: u64 = (0..fair.hand.len())
            .filter(|&i| {
                let c = fair.card(fair.hand[i]);
                !c.face_down
                    && !(c.counts_for_flush(crate::card::Suit::Clubs, sm)
                        || c.counts_for_flush(crate::card::Suit::Spades, sm))
            })
            .fold(0u64, |acc, i| acc | (1u64 << i));
        if red_mask != 0 && red_mask.count_ones() <= 5 {
            if forced.is_none_or(|f| (red_mask >> f) & 1 == 1) {
                push_cand(&mut seen, &mut out, red_mask);
            }
            let base_masks: Vec<u64> = out.iter().map(|c| c.mask).collect();
            for bm in base_masks {
                let comb = bm | red_mask;
                if comb != bm
                    && comb.count_ones() <= 5
                    && forced.is_none_or(|f| (comb >> f) & 1 == 1)
                {
                    push_cand(&mut seen, &mut out, comb);
                }
            }
        }
    }
    // Square Joker (+4 permanent Chips on every exact 4-card play): pad top <4-card candidates to 4 cards with
    // lowest-value non-protected trash cards so Square Joker scales reliably without losing score.
    let has_square = fair.jokers.iter().any(|j| j.kind == J::SquareJoker && !j.debuffed)
        && fair.hand.len() >= 4
        && active_boss != Some(crate::blinds::Boss::Psychic);
    if has_square {
        let mut pad_order: Vec<usize> = (0..fair.hand.len()).collect();
        pad_order.sort_by(|&a, &b| {
            let ka = crate::planner::worth_holding(&fair, a);
            let kb = crate::planner::worth_holding(&fair, b);
            ka.cmp(&kb).then_with(|| {
                crate::value::card_value(&fair, fair.hand[a])
                    .total_cmp(&crate::value::card_value(&fair, fair.hand[b]))
            })
        });
        let base_masks: Vec<u64> = out
            .iter()
            .filter(|c| c.mask.count_ones() < 4)
            .take(6)
            .map(|c| c.mask)
            .collect();
        for bm in base_masks {
            let mut m = bm;
            for &pi in &pad_order {
                if m.count_ones() == 4 {
                    break;
                }
                if (m >> pi) & 1 == 0 {
                    m |= 1u64 << pi;
                }
            }
            if m.count_ones() == 4 {
                push_cand(&mut seen, &mut out, m);
            }
        }
    }
    // Stone cards (+50 Chips each, always score) & Splash (every played card scores): pad top <5-card
    // candidates with Stone cards (or high-value non-protected extras under Splash) so they enter PLAY_CANDS.
    let has_splash = fair.jokers.iter().any(|j| j.kind == J::Splash && !j.debuffed);
    let stone_idx: Vec<usize> = (0..fair.hand.len())
        .filter(|&i| {
            let c = fair.card(fair.hand[i]);
            !c.face_down && c.enhancement == crate::card::Enhancement::Stone
        })
        .collect();
    if !stone_idx.is_empty() || has_splash {
        let mut extras: Vec<usize> = if has_splash {
            let mut v: Vec<usize> = (0..fair.hand.len())
                .filter(|&i| !fair.card(fair.hand[i]).face_down && !crate::planner::worth_holding(&fair, i))
                .collect();
            v.sort_by(|&a, &b| {
                crate::value::card_value(&fair, fair.hand[b])
                    .total_cmp(&crate::value::card_value(&fair, fair.hand[a]))
                    .then_with(|| a.cmp(&b))
            });
            v
        } else {
            stone_idx.clone()
        };
        if !extras.is_empty() {
            let base_masks: Vec<u64> = out
                .iter()
                .filter(|c| c.mask.count_ones() < 5)
                .take(6)
                .map(|c| c.mask)
                .collect();
            for bm in base_masks {
                let mut m = bm;
                for &ei in &extras {
                    if m.count_ones() >= 5 {
                        break;
                    }
                    if (m >> ei) & 1 == 0 {
                        m |= 1u64 << ei;
                    }
                }
                if m != bm {
                    push_cand(&mut seen, &mut out, m);
                }
            }
            if !stone_idx.is_empty() {
                let st_m = stone_idx.iter().take(5).fold(0u64, |acc, &i| acc | (1u64 << i));
                if fair.forced_card().is_none_or(|f| (st_m >> f) & 1 == 1) {
                    push_cand(&mut seen, &mut out, st_m);
                }
            }
        }
        extras.clear();
    }
    // Conditional multi-suit jokers:
    // - Flower Pot (x3 Mult if scoring hand contains Diamond, Club, Heart, and Spade): construct suit-diverse
    //   Two Pair, Full House, 4-of-a-kind, and Straight variants so x3 actually fires.
    // - Seeing Double (x2 Mult if scoring hand contains a Club and another suit): construct Club+non-Club variants.
    let has_flower_pot = fair.jokers.iter().any(|j| j.kind == J::FlowerPot && !j.debuffed);
    let has_seeing_double = fair.jokers.iter().any(|j| j.kind == J::SeeingDouble && !j.debuffed);
    if has_flower_pot || has_seeing_double {
        let forced = fair.forced_card();
        let n = fair.hand.len();
        let sm = fair.smeared();
        let mut by_r: [Vec<usize>; 15] = Default::default();
        for i in 0..n {
            let c = fair.card(fair.hand[i]);
            if !c.face_down && c.enhancement != crate::card::Enhancement::Stone {
                by_r[c.rank.id() as usize].push(i);
            }
        }
        let suit_bit = |i: usize| -> u8 {
            let c = fair.card(fair.hand[i]);
            if c.enhancement == crate::card::Enhancement::Wild {
                0x0F
            } else {
                1u8 << (c.suit as u8)
            }
        };
        let is_club = |i: usize| -> bool {
            let c = fair.card(fair.hand[i]);
            c.counts_for_flush(crate::card::Suit::Clubs, sm)
        };
        if has_flower_pot {
            // 4-suit straights (preferring a distinct suit at each rank slot).
            for low in 1..=10u8 {
                let ranks: [usize; 5] = [0, 1, 2, 3, 4].map(|d| {
                    let r = low + d;
                    if r == 1 { 14 } else { r as usize }
                });
                if ranks.iter().any(|&r| by_r[r].is_empty()) {
                    continue;
                }
                let mut m = 0u64;
                let mut covered = 0u8;
                for &r in &ranks {
                    let pick = by_r[r]
                        .iter()
                        .copied()
                        .max_by_key(|&i| ((suit_bit(i) & !covered).count_ones(), i))
                        .unwrap();
                    covered |= suit_bit(pick);
                    m |= 1u64 << pick;
                }
                if covered.count_ones() >= 4 && forced.is_none_or(|f| (m >> f) & 1 == 1) {
                    push_cand(&mut seen, &mut out, m);
                }
            }
            // 4-suit Two Pairs and Full Houses.
            let pairs: Vec<usize> = (2..=14).rev().filter(|&r| by_r[r].len() >= 2).collect();
            for a in 0..pairs.len() {
                for b in (a + 1)..pairs.len() {
                    let ra = pairs[a];
                    let rb = pairs[b];
                    let mut best_m = 0u64;
                    let mut best_cov = 0u32;
                    for ia in 0..by_r[ra].len() {
                        for ja in (ia + 1)..by_r[ra].len() {
                            let ma = suit_bit(by_r[ra][ia]) | suit_bit(by_r[ra][ja]);
                            for ib in 0..by_r[rb].len() {
                                for jb in (ib + 1)..by_r[rb].len() {
                                    let cov = (ma | suit_bit(by_r[rb][ib]) | suit_bit(by_r[rb][jb]))
                                        .count_ones();
                                    if cov > best_cov {
                                        let cand = (1u64 << by_r[ra][ia])
                                            | (1u64 << by_r[ra][ja])
                                            | (1u64 << by_r[rb][ib])
                                            | (1u64 << by_r[rb][jb]);
                                        if forced.is_none_or(|f| (cand >> f) & 1 == 1) {
                                            best_cov = cov;
                                            best_m = cand;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if best_cov >= 4 && best_m != 0 {
                        push_cand(&mut seen, &mut out, best_m);
                    }
                }
            }
        }
        if has_seeing_double {
            // Pair / Trips with a Club + non-Club card so Seeing Double x2 triggers.
            for r in (2..=14).rev() {
                if by_r[r].len() >= 2 {
                    let club = by_r[r].iter().copied().find(|&i| is_club(i));
                    let other = by_r[r].iter().copied().find(|&i| !is_club(i));
                    if let (Some(ci), Some(oi)) = (club, other) {
                        let m = (1u64 << ci) | (1u64 << oi);
                        if forced.is_none_or(|f| (m >> f) & 1 == 1) {
                            push_cand(&mut seen, &mut out, m);
                        }
                    }
                }
            }
        }
    }
    // If any candidate is allowed by the active boss (scores > 0), drop disallowed 0-chip boss plays
    // (Psychic <5 cards, Eye repeat hand, Mouth wrong hand) so they never occupy candidate slots.
    if out.iter().any(|c| !c.score.not_allowed) {
        out.retain(|c| !c.score.not_allowed);
    }
    // Best first; equal scores keep the planner's order (stable).
    out.sort_by(|a, b| {
        b.score
            .score
            .partial_cmp(&a.score.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if !rules_on() {
        out.truncate(PLAY_CANDS);
        return out;
    }
    // Preserve utility-joker candidates that might otherwise be truncated past PLAY_CANDS (Slot 7):
    // - To Do List: target hand (+$4) on non-final hands.
    // - Superposition: Ace Straight (Tarot) when consumable room is open.
    // - Card Sharp: cheap repeatable Pair/High Card primer on Hand 1 when >= 2 hands remain.
    let mut preserve: Vec<Candidate> = Vec::new();
    if fair.hands_left >= 2 {
        for j in fair.jokers.iter().filter(|j| j.kind == J::ToDoList && !j.debuffed) {
            if let Some(target_h) = j.hand {
                if !out.iter().take(PLAY_CANDS).any(|c| c.score.hand == target_h) {
                    if let Some(c) = out.iter().skip(PLAY_CANDS).find(|c| c.score.hand == target_h) {
                        if !preserve.iter().any(|p| p.mask == c.mask) {
                            preserve.push(c.clone());
                        }
                    }
                }
            }
        }
    }
    if fair.consumable_room_now()
        && fair.jokers.iter().any(|j| j.kind == J::Superposition && !j.debuffed)
    {
        let is_ace_straight = |c: &Candidate| {
            matches!(
                c.score.hand,
                crate::poker::HandType::Straight | crate::poker::HandType::StraightFlush
            ) && c.score.scoring.iter().any(|&cid| fair.card(cid).rank == crate::card::Rank::Ace)
        };
        if !out.iter().take(PLAY_CANDS).any(is_ace_straight) {
            if let Some(c) = out.iter().skip(PLAY_CANDS).find(|c| is_ace_straight(c)) {
                if !preserve.iter().any(|p| p.mask == c.mask) {
                    preserve.push(c.clone());
                }
            }
        }
    }
    if fair.hands_played_round == 0
        && fair.hands_left >= 2
        && fair.jokers.iter().any(|j| j.kind == J::CardSharp && !j.debuffed)
    {
        let is_primer = |c: &Candidate| {
            matches!(
                c.score.hand,
                crate::poker::HandType::Pair | crate::poker::HandType::HighCard
            )
        };
        if !out.iter().take(PLAY_CANDS).any(is_primer) {
            if let Some(c) = out.iter().skip(PLAY_CANDS).find(|c| is_primer(c)) {
                if !preserve.iter().any(|p| p.mask == c.mask) {
                    preserve.push(c.clone());
                }
            }
        }
    }
    // Preserve best safe non-resetting play for Obelisk and Ride the Bus BEFORE truncating to PLAY_CANDS,
    // so high-scoring banned hands never crowd the only safe play out of the candidate window.
    if obelisk_max_played > 0 {
        let safe_ob = |c: &Candidate| {
            fair.hand_levels.hands[c.score.hand as usize].played != obelisk_max_played
        };
        if !out.iter().take(PLAY_CANDS).any(safe_ob) {
            if let Some(c) = out.iter().skip(PLAY_CANDS).find(|c| safe_ob(c)) {
                if !preserve.iter().any(|p| p.mask == c.mask) {
                    preserve.push(c.clone());
                }
            }
        }
    }
    if ride_bus_mult.is_some() {
        let safe_bus = |c: &Candidate| {
            !c.score.scoring.iter().any(|&cid| fair.card(cid).is_face(false))
        };
        if !out.iter().take(PLAY_CANDS).any(safe_bus) {
            if let Some(c) = out.iter().skip(PLAY_CANDS).find(|c| safe_bus(c)) {
                if !preserve.iter().any(|p| p.mask == c.mask) {
                    preserve.push(c.clone());
                }
            }
        }
    }
    out.truncate(PLAY_CANDS);
    if !preserve.is_empty() {
        let insert_at = usize::from(!out.is_empty());
        for (k, cand) in preserve.into_iter().enumerate() {
            let pos = (insert_at + k).min(out.len());
            out.insert(pos, cand);
        }
        out.truncate(PLAY_CANDS);
    }

    // Square Joker promotion: if Slot 0 has != 4 cards and an exact 4-card candidate scores >= 99% of Slot 0,
    // promote the 4-card play to Slot 0 so Square Joker banks +4 permanent Chips.
    if has_square && out.first().is_some_and(|c| c.mask.count_ones() != 4) {
        let top_score = out[0].score.score;
        if let Some(pos) = out
            .iter()
            .position(|c| c.mask.count_ones() == 4 && c.score.score >= top_score * 0.99)
        {
            let sq = out.remove(pos);
            out.insert(0, sq);
        }
    }

    // Held-value protection (Blue Seal, Steel, Gold, or throwable Purple Seal):
    // - On a clearing hand (`out[0].score >= needed`), promote the best blind-clearing play that keeps them in hand.
    // - On early non-clearing hands (`hands_left >= 2`), promote a keep-value play scoring >= 75% of `out[0]` so
    //   Hand 1-3 stops throwing away Blue Seals, Gold Cards, Steel Cards, and Purple Seals prematurely.
    let needed = fair
        .blind
        .as_ref()
        .map_or(f64::INFINITY, |b| (b.chips - fair.round_chips).max(0.0));
    let resets_obelisk_hs = |hs: &crate::scoring::HandScore| -> bool {
        obelisk_max_played > 0 && fair.hand_levels.hands[hs.hand as usize].played == obelisk_max_played
    };
    let resets_bus_hs = |hs: &crate::scoring::HandScore| -> bool {
        ride_bus_mult.is_some()
            && hs.scoring.iter().any(|&cid| fair.card(cid).is_face(false))
    };

    // Tiered held-value protection (Blue Seal, Purple Seal, Steel, Gold, Baron Kings, Shoot the Moon Queens):
    // Try keeping ALL worth_holding + throwable Purple Seals first; if no play meets min_score (e.g. a Gold/Queen/
    // King card was needed to clear), fall back to keeping Blue/Purple Seals + Steel + Gold, and then strictly
    // Blue/Purple Seals so a single required Gold/Queen card never sacrifices a Blue or Purple Seal!
    let clearing_now = needed > 0.0 && out.first().is_some_and(|c| c.score.score >= needed);
    let early_hand = !clearing_now && fair.hands_left >= 2 && out.first().is_some_and(|c| c.score.score > 0.0);
    if clearing_now || early_hand {
        let min_score = if clearing_now { needed } else { out[0].score.score * 0.75 };
        let forced = fair.forced_card();
        let psychic_now = fair
            .blind
            .as_ref()
            .is_some_and(|b| b.active_boss() == Some(crate::blinds::Boss::Psychic));
        let room = fair.consumable_room_now();
        let tier_all = (0..fair.hand.len())
            .filter(|&i| {
                let c = fair.card(fair.hand[i]);
                crate::planner::worth_holding(&fair, i)
                    || (fair.discards_left > 0 && !c.face_down && c.seal == crate::card::Seal::Purple && room)
            })
            .fold(0u64, |acc, i| acc | (1u64 << i));
        let tier_core = (0..fair.hand.len())
            .filter(|&i| {
                let c = fair.card(fair.hand[i]);
                !c.face_down
                    && (c.seal == crate::card::Seal::Blue
                        || matches!(c.enhancement, crate::card::Enhancement::Steel | crate::card::Enhancement::Gold)
                        || (fair.discards_left > 0 && c.seal == crate::card::Seal::Purple && room))
            })
            .fold(0u64, |acc, i| acc | (1u64 << i));
        let tier_seals = (0..fair.hand.len())
            .filter(|&i| {
                let c = fair.card(fair.hand[i]);
                !c.face_down
                    && (c.seal == crate::card::Seal::Blue
                        || (fair.discards_left > 0 && c.seal == crate::card::Seal::Purple && room))
            })
            .fold(0u64, |acc, i| acc | (1u64 << i));
        let mut best_keep: Option<Candidate> = None;
        let mut best_keep_is_seal = false;
        let tiers = [
            (tier_all, min_score, false),
            (tier_core, min_score, false),
            (
                tier_seals,
                if clearing_now {
                    needed
                } else {
                    out[0].score.score * 0.45
                },
                true,
            ),
        ];
        for (protect, tier_min, is_seal_tier) in tiers {
            if protect == 0 || (out[0].mask & protect) == 0 {
                continue;
            }
            let mut try_mask = |m: u64| {
                if m == 0
                    || m.count_ones() > 5
                    || (m & protect) != 0
                    || (psychic_now && m.count_ones() != 5)
                    || forced.is_some_and(|f| (m >> f) & 1 == 0)
                {
                    return;
                }
                let hs = best_play_score(&fair, m);
                // Never let held-card protection clobber a safe play into a scaled Obelisk or Ride the Bus reset!
                if !hs.not_allowed
                    && hs.score >= tier_min
                    && !resets_obelisk_hs(&hs)
                    && !resets_bus_hs(&hs)
                    && best_keep.as_ref().is_none_or(|b| hs.score > b.score.score)
                {
                    best_keep = Some(Candidate { mask: m, score: hs });
                }
            };
            try_mask(out[0].mask & !protect);
            for m in crate::planner::shape_candidates(&fair) {
                try_mask(m);
            }
            let orig_idx: Vec<usize> = (0..fair.hand.len())
                .filter(|&i| (protect >> i) & 1 == 0)
                .collect();
            if !orig_idx.is_empty() && orig_idx.len() < fair.hand.len() {
                let mut sub = fair.clone();
                sub.hand = orig_idx.iter().map(|&i| fair.hand[i]).collect();
                for sm in crate::planner::shape_candidates(&sub) {
                    let mut m = 0u64;
                    for (si, &oi) in orig_idx.iter().enumerate() {
                        if (sm >> si) & 1 == 1 {
                            m |= 1u64 << oi;
                        }
                    }
                    try_mask(m);
                }
            }
            if best_keep.is_some() {
                best_keep_is_seal = is_seal_tier || (out[0].mask & tier_seals) != 0;
                break;
            }
        }
        if let Some(wk) = best_keep {
            out.retain(|c| c.mask != wk.mask);
            // Strictly dominant on clearing hands -> Slot 0. On non-clearing early hands, protect Blue/Purple Seals
            // on Slot 0 (telemetry proved Slot 1 is selected <1.2%, costing 3,000+ Blue Seals), while keeping
            // non-seal held cards (Steel/Gold/Kings/Queens) at Slot 1 so Slot 0 stays pure for raw scoring.
            let pos = if clearing_now || best_keep_is_seal { 0 } else { 1.min(out.len()) };
            out.insert(pos, wk);
            out.truncate(PLAY_CANDS);
        }
        // On a clearing hand whenever a Blue/Purple Seal can be kept safely (either via Slot 0 already or via
        // `best_keep`), drop all seal-burning candidates so Slots 1..7 never tempt the policy into wasting a
        // guaranteed Planet or Tarot.
        if clearing_now
            && tier_seals != 0
            && out
                .iter()
                .any(|c| (c.mask & tier_seals) == 0 && c.score.score >= needed)
        {
            out.retain(|c| (c.mask & tier_seals) == 0);
        }
    }
    // The Mouth Hand-1 choice preservation: on Hand 1 of The Mouth (only one hand type allowed all blind),
    // keep Slot 0 as the pure highest-scoring hand, and ensure the best repeatable hand (High Card / Pair /
    // Two Pair / 3oak, or an established main hand) is surfaced right beside it at Slot 1 so the policy chooses.
    if active_boss == Some(crate::blinds::Boss::Mouth)
        && fair.hands_played_round == 0
        && fair.hands_left >= 2
        && out.first().is_some_and(|c| c.score.score < needed)
    {
        use crate::poker::HandType as H;
        let fragile = |h: H| {
            matches!(
                h,
                H::Straight | H::FullHouse | H::FourOfAKind | H::StraightFlush | H::FiveOfAKind | H::FlushHouse
            )
        };
        let repeatable = |h: H| {
            matches!(h, H::HighCard | H::Pair | H::TwoPair | H::ThreeOfAKind)
                || fair.hand_levels.hands[h as usize].played >= 6
        };
        if fragile(out[0].score.hand) {
            if let Some(pos) = out.iter().enumerate().skip(1).find_map(|(i, c)| {
                repeatable(c.score.hand).then_some(i)
            }) {
                if pos > 1 {
                    let safe = out.remove(pos);
                    out.insert(1, safe);
                }
            }
        }
    }
    // Scaled Obelisk anti-reset protection (runs AFTER `protect` so a keep-card play cannot clobber it):
    // - If any non-resetting play clears the blind, drop resetting plays so no candidate slot wipes Obelisk.
    // - On non-final hands (`hands_left >= 2`), place all non-resetting plays ahead of resetting plays
    //   (no arbitrary score floor that drops safe High Card/Pair plays when the banned hand is heavily leveled).
    if obelisk_max_played > 0 {
        let resets_ob = |c: &Candidate| resets_obelisk_hs(&c.score);
        if needed > 0.0 && out.iter().any(|c| !resets_ob(c) && c.score.score >= needed) {
            out.retain(|c| !resets_ob(c));
        } else if fair.hands_left >= 2 && out.first().is_some_and(resets_ob) {
            let mut safe: Vec<Candidate> = Vec::new();
            let mut rest: Vec<Candidate> = Vec::new();
            for c in out.drain(..) {
                if !resets_ob(&c) {
                    safe.push(c);
                } else {
                    rest.push(c);
                }
            }
            out.extend(safe);
            out.extend(rest);
        }
    }
    // Ride the Bus anti-reset protection (runs after `protect` so a face-card keep play cannot clobber it):
    // - If any non-face-scoring play clears the blind, drop resetting plays so no candidate slot wipes Ride the Bus.
    // - On non-final hands (`hands_left >= 2`), place all non-face plays ahead of resetting plays.
    if ride_bus_mult.is_some() {
        let resets_bus = |c: &Candidate| resets_bus_hs(&c.score);
        if needed > 0.0 && out.iter().any(|c| !resets_bus(c) && c.score.score >= needed) {
            out.retain(|c| !resets_bus(c));
        } else if fair.hands_left >= 2 && out.first().is_some_and(resets_bus) {
            let mut safe: Vec<Candidate> = Vec::new();
            let mut rest: Vec<Candidate> = Vec::new();
            for c in out.drain(..) {
                if !resets_bus(&c) {
                    safe.push(c);
                } else {
                    rest.push(c);
                }
            }
            out.extend(safe);
            out.extend(rest);
        }
    }

    // First-hand single-card utility jokers (DNA clones the single card; Sixth Sense destroys a single 6 for a
    // Spectral). Ensure they are not dropped by raw-score truncation.
    let psychic = fair
        .blind
        .as_ref()
        .is_some_and(|b| b.active_boss() == Some(crate::blinds::Boss::Psychic));
    if fair.hands_played_round == 0 && !psychic {
        use crate::joker_data::JokerKind as J;
        let forced = fair.forced_card();
        let mut extra: Vec<Candidate> = Vec::new();
        let mut queue = |mask: u64| {
            if mask == 0
                || mask.count_ones() != 1
                || out.iter().any(|c| c.mask == mask)
                || extra.iter().any(|c| c.mask == mask)
            {
                return;
            }
            extra.push(Candidate {
                mask,
                score: crate::bots::preview(&fair, mask),
            });
        };
        if fair.has_joker(J::DNA) {
            let best_i = (0..fair.hand.len())
                .filter(|&i| forced.is_none_or(|f| f == i) && !fair.card(fair.hand[i]).face_down)
                .max_by(|&a, &b| {
                    crate::value::card_value(&fair, fair.hand[a])
                        .total_cmp(&crate::value::card_value(&fair, fair.hand[b]))
                });
            if let Some(i) = best_i {
                queue(1u64 << i);
            }
        }
        if fair.has_joker(J::SixthSense) && fair.consumable_room_now() {
            let six_i = (0..fair.hand.len())
                .filter(|&i| {
                    forced.is_none_or(|f| f == i)
                        && !fair.card(fair.hand[i]).face_down
                        && fair.card(fair.hand[i]).rank_id() == Some(6)
                })
                .min_by(|&a, &b| {
                    crate::value::card_value(&fair, fair.hand[a])
                        .total_cmp(&crate::value::card_value(&fair, fair.hand[b]))
                });
            if let Some(i) = six_i {
                queue(1u64 << i);
            }
        }
        if !extra.is_empty() {
            // Place first-hand utility plays (DNA 1-card clone, Sixth Sense 6-destroy) right behind Slot 0
            // when hands remain so they are visible in top candidate slots instead of buried at Slot 7.
            let insert_at = usize::from(!out.is_empty());
            for (k, cand) in extra.into_iter().enumerate() {
                let pos = (insert_at + k).min(out.len());
                out.insert(pos, cand);
            }
            out.truncate(PLAY_CANDS);
        }
    }

    // Gold Stake macro deck-cycling when out of discards (`discards_left == 0`, `hands_left >= 2`, non-clearing):
    // Never overwrite Slot 0 (keep Slot 0 as the pure unmodified best hand so Blackboard/Photograph/Pillar/etc.
    // never suffer silent regressions); instead offer clean dig candidates in Slots 1..2 for the policy to choose:
    // 1. Safe Trash-Padded Play (Slot 1): pads a <5-card scoring play up to 5 cards preserving exact hand & score.
    // 2. Draw-Preserving Dig-Via-Play (Slot 2): surfaces up to 2 fake-discard plays keeping top Flush/Straight/House draws.
    let clearing_final = needed > 0.0 && out.first().is_some_and(|c| c.score.score >= needed);
    let forbid_pad_boss = matches!(
        active_boss,
        Some(crate::blinds::Boss::Tooth | crate::blinds::Boss::Serpent)
    ) || (fair.boss == crate::blinds::Boss::Pillar && active_boss.is_none());
    let has_half_joker = fair.jokers.iter().any(|j| j.kind == J::HalfJoker && !j.debuffed);
    let has_blackboard = fair.jokers.iter().any(|j| j.kind == J::Blackboard && !j.debuffed);
    let has_reserve_parking = fair
        .jokers
        .iter()
        .any(|j| j.kind == J::ReservedParking && !j.debuffed);
    let first_hand_1card_joker = fair.hands_played_round == 0
        && (fair.has_joker(J::DNA)
            || (fair.has_joker(J::SixthSense) && fair.consumable_room_now()));
    if fair.discards_left == 0
        && fair.hands_left >= 2
        && !clearing_final
        && !fair.deck.is_empty()
        && !forbid_pad_boss
        && !out.is_empty()
    {
        let sm = fair.smeared();
        let par = fair.pareidolia();
        let mut rank_cnt = [0u8; 15];
        let mut suit_cnt = [0u8; 4];
        for i in 0..fair.hand.len() {
            let c = fair.card(fair.hand[i]);
            if !c.face_down && c.enhancement != crate::card::Enhancement::Stone {
                rank_cnt[c.rank.id() as usize] += 1;
                for s in crate::card::Suit::ALL {
                    if c.counts_for_flush(s, sm) {
                        suit_cnt[s as usize] += 1;
                    }
                }
            }
        }
        let mut added_pad = false;
        // Part A: Offer Trash-Padded scoring play at Slot 1 (leaving Slot 0 intact so the policy chooses!).
        if out[0].mask.count_ones() < 5
            && !has_half_joker
            && !has_square
            && !has_splash
            && !first_hand_1card_joker
            && !out[0].score.not_allowed
        {
            let base = out[0].clone();
            let mut junk: Vec<usize> = (0..fair.hand.len())
                .filter(|&i| {
                    if (base.mask >> i) & 1 == 1 {
                        return false;
                    }
                    let c = fair.card(fair.hand[i]);
                    let is_black = c.counts_for_flush(crate::card::Suit::Clubs, sm)
                        || c.counts_for_flush(crate::card::Suit::Spades, sm);
                    if c.face_down
                        || crate::planner::worth_holding(&fair, i)
                        || c.seal != crate::card::Seal::None
                        || c.enhancement != crate::card::Enhancement::None
                        || c.edition != crate::card::Edition::None
                        || (has_reserve_parking && c.is_face(par))
                        || (has_blackboard && is_black)
                    {
                        return false;
                    }
                    // Never break an existing pair/trips or 4-card flush draw held in hand.
                    if rank_cnt[c.rank.id() as usize] >= 2 {
                        return false;
                    }
                    let in_4_flush = crate::card::Suit::ALL
                        .iter()
                        .any(|&s| suit_cnt[s as usize] >= 4 && c.counts_for_flush(s, sm));
                    if in_4_flush {
                        return false;
                    }
                    true
                })
                .collect();
            junk.sort_by(|&a, &b| {
                crate::value::card_value(&fair, fair.hand[a])
                    .total_cmp(&crate::value::card_value(&fair, fair.hand[b]))
                    .then_with(|| a.cmp(&b))
            });
            let mut pad_m = base.mask;
            for ji in junk {
                if pad_m.count_ones() >= 5 {
                    break;
                }
                let trial = pad_m | (1u64 << ji);
                let hs = best_play_score(&fair, trial);
                if !hs.not_allowed
                    && hs.hand == base.score.hand
                    && hs.score >= base.score.score * 0.9999
                    && !resets_obelisk_hs(&hs)
                    && !resets_bus_hs(&hs)
                {
                    pad_m = trial;
                }
            }
            if pad_m != base.mask && !out.iter().any(|c| c.mask == pad_m) {
                let padded = Candidate {
                    mask: pad_m,
                    score: best_play_score(&fair, pad_m),
                };
                out.insert(1.min(out.len()), padded);
                out.truncate(PLAY_CANDS);
                added_pad = true;
            }
        }
        // Part B: Draw-Preserving Fake-Discard Plays (up to 2 distinct draws: e.g. Flush draw & Straight/House/Kind
        // draw), ranked by fewest cards still needed (`need` ascending), then exact probability/outs proxy (9-out
        // Flush > 8-out open Straight > 4-out gutshot / 4oak), then more trash cards cycled.
        if !matches!(active_boss, Some(crate::blinds::Boss::Mouth)) {
            let hand_view = crate::planner::seen(&fair);
            let forced = fair.forced_card();
            let mut dig_cands: Vec<(u32, u32, u32, Candidate)> = Vec::new();
            for plan in crate::planner::options_for(&fair) {
                if matches!(plan, crate::planner::Plan::Best) {
                    continue;
                }
                let keep = plan.keep(&hand_view);
                let throw = crate::planner::throw_smart(&fair, &hand_view, keep);
                if throw.count_ones() < 3
                    || throw.count_ones() > 5
                    || forced.is_some_and(|f| (throw >> f) & 1 == 0)
                    || out.iter().any(|c| c.mask == throw)
                    || dig_cands.iter().any(|(_, _, _, c)| c.mask == throw)
                {
                    continue;
                }
                let hs = best_play_score(&fair, throw);
                if hs.not_allowed || resets_obelisk_hs(&hs) || resets_bus_hs(&hs) {
                    continue;
                }
                let need = match plan {
                    crate::planner::Plan::Kind(_) => 4u32.saturating_sub(keep.count_ones()),
                    _ => 5u32.saturating_sub(keep.count_ones()),
                };
                // Priority by natural outs: Flush (~9 outs) > House (~4-6) > Straight (~4-8) > Kind (~1-2)
                let plan_prio: u32 = match plan {
                    crate::planner::Plan::Flush(_) => 4,
                    crate::planner::Plan::House(_, _) => 3,
                    crate::planner::Plan::Straight(_) => 2,
                    crate::planner::Plan::Kind(_) => 1,
                    crate::planner::Plan::Best => 0,
                };
                dig_cands.push((
                    need,
                    plan_prio,
                    throw.count_ones(),
                    Candidate {
                        mask: throw,
                        score: hs,
                    },
                ));
            }
            dig_cands.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)).then_with(|| b.2.cmp(&a.2)));
            let base_pos = 1 + usize::from(first_hand_1card_joker) + usize::from(added_pad);
            for (k, (_, _, _, dc)) in dig_cands.into_iter().take(2).enumerate() {
                let insert_at = (base_pos + k).min(out.len());
                out.insert(insert_at, dc);
                out.truncate(PLAY_CANDS);
            }
        }
    }
    out
}

/// The candidates' block, written into `out` (PLAY_SLOTS x CAND_FEATURES floats, zeros outside a round).
pub fn write_candidates(out: &mut [f32], run: &Run, cands: &[Candidate]) {
    if run.phase != Phase::Round || run.hands_left <= 0 || run.hand.is_empty() || run.won {
        return;
    }
    let left = run
        .blind
        .as_ref()
        .map_or(1.0, |b| (b.chips - run.round_chips).max(1.0));
    let hands = run.hands_left.max(1) as f64;
    let lm = |x: f64| ((x.max(1.0).ln() - left.ln()) / 4.0).clamp(-1.0, 1.0) as f32;
    for (k, c) in cands.iter().enumerate().take(PLAY_CANDS) {
        let row = &mut out[k * CAND_FEATURES..(k + 1) * CAND_FEATURES];
        let s = &c.score;
        let score = if s.not_allowed { 0.0 } else { s.score };
        row[0] = 1.0;
        row[1 + s.hand as usize] = 1.0;
        row[13] = ((score + 1.0).ln() / 20.0) as f32;
        row[14] = lm(score);
        row[15] = f32::from(score >= left);
        row[16] = lm(score * hands);
        row[17] = c.mask.count_ones() as f32 / 5.0;
        row[18] = k as f32 / PLAY_CANDS as f32;
        row[19] = (s.chips.max(1.0).ln() / 10.0) as f32;
        row[20] = (s.mult.max(1.0).ln() / 10.0) as f32;
        row[21] = f32::from(s.not_allowed);
        row[22] = s.scoring.len() as f32 / 5.0;
        for i in 0..crate::observe::MAX_HAND {
            if c.mask & (1 << i) != 0 {
                row[CAND_CARDS + i] = 1.0;
            }
        }
    }
    let free = &mut out[PLAY_CANDS * CAND_FEATURES..PLAY_SLOTS * CAND_FEATURES];
    free[0] = 1.0;
    free[23] = 1.0;
}

/// Discard candidates (lab #38, smoke-3): the planner's own plans for the hand (`planner::options_for`: a flush in a
/// suit, a kind, a full house, a straight, the best hand), each as the cards it would throw (`planner::throw`, at
/// most 5, the cheapest first, Cerulean Bell's card kept in), with what the throw is for: the cards it keeps, the
/// cards it still needs, how many cards in the draw pile would help (from the deck view's counts of unseen cards,
/// scaled to the pile's share of them: face-down cards in hand can't be drawn), and the chance a throw of that size
/// draws what it needs (hypergeometric). Read on a
/// fair copy (the best hand's mask is scored there). The network can still pick its own cards (the last slot).
pub const DISCARD_CANDS: usize = 8;
/// The discard candidates' slots: `DISCARD_CANDS`, then the free pick (present whenever a discard is legal).
pub const DISCARD_SLOTS: usize = DISCARD_CANDS + 1;
/// Floats per discard slot (`write_discards`): 0 present; 1 to 5 the plan (best, flush, kind, full house,
/// straight); 6 cards kept / 8; 7 cards thrown / 5; 8 cards still needed / 5; 9 helping cards / cards in the pile;
/// 10 expected helping cards drawn / 5; 11 the chance of drawing all it needs; 12 discards left / 5; 13 hands left
/// / 5; 14 its place in the list / DISCARD_CANDS; 15 the free pick's flag; then `MAX_HAND` columns: the hand
/// positions it throws.
pub const DCAND_FEATURES: usize = 16 + crate::observe::MAX_HAND;
/// The first of the discard tokens' card columns.
pub const DCAND_CARDS: usize = 16;

/// A discard candidate: the hand positions thrown and what for.
#[derive(Clone, Debug)]
pub struct DiscardCand {
    pub mask: u64,
    /// 0 best, 1 flush, 2 kind, 3 full house, 4 straight.
    pub plan: u8,
    pub kept: u32,
    pub need: u32,
    pub outs: u32,
    pub pile: u32,
}

/// The chance that `draws` cards from a pile of `pile` holding `outs` helpers bring at least `need` of them.
pub fn chance_at_least(pile: u32, outs: u32, draws: u32, need: u32) -> f64 {
    if need == 0 {
        return 1.0;
    }
    let draws = draws.min(pile);
    if outs < need || draws < need || pile == 0 {
        return 0.0;
    }
    // ln C(n, k)
    let lc = |n: u32, k: u32| -> f64 {
        if k > n {
            return f64::NEG_INFINITY;
        }
        (1..=k)
            .map(|i| ((n - k + i) as f64).ln() - (i as f64).ln())
            .sum()
    };
    let total = lc(pile, draws);
    (need..=draws.min(outs))
        .map(|k| (lc(outs, k) + lc(pile - outs, draws - k) - total).exp())
        .sum::<f64>()
        .min(1.0)
}

fn discard_live(run: &Run) -> bool {
    run.phase == Phase::Round
        && run.discards_left > 0
        && run.hands_left > 0
        && !run.hand.is_empty()
        && !run.won
}

/// The discard candidates of `run` (empty when no discard is legal), in the planner's order, at most
/// `DISCARD_CANDS`, each throw distinct.
pub fn discard_candidates(run: &Run, salt: u64) -> Vec<DiscardCand> {
    use crate::planner::Plan;
    if !discard_live(run) {
        return Vec::new();
    }
    let fair = crate::observe::fair_copy(run, salt ^ 0xD15C);
    let hand = crate::planner::seen(&fair);
    // The deck view's counts: the cards not seen, the draw pile and the face-down cards in hand together (the
    // screen can't tell them apart). Only the pile can be drawn (B, lab #38): its size is shown, and each unseen
    // helper is in it with the pile's share of the unseen cards, so the helpers counted below are scaled to it.
    let pile_cards: Vec<&crate::card::Card> = fair
        .deck
        .iter()
        .chain(fair.hand.iter().filter(|&&id| fair.card(id).face_down))
        .map(|&id| fair.card(id))
        .collect();
    let unseen = pile_cards.len().max(1) as f64;
    let pile = fair.deck.len() as u32;
    let in_pile = |n: usize| -> u32 { ((n as f64) * f64::from(pile) / unseen).round() as u32 };
    let usable = |c: &crate::card::Card| c.enhancement != crate::card::Enhancement::Stone;
    let best = crate::planner::quick_best(&fair);
    let needed_disc = fair
        .blind
        .as_ref()
        .map_or(f64::INFINITY, |b| (b.chips - fair.round_chips).max(0.0));
    let purple_mask: u64 = (0..fair.hand.len())
        .filter(|&i| crate::planner::pays_thrown(&fair, i))
        .fold(0u64, |m, i| m | (1u64 << i));
    // Boss-aware discard plan filtering for The Mouth (locked hand type) and The Eye (banned hand types):
    // prevent wasting discards digging for banned hand types that score 0.
    let active_boss = fair.blind.as_ref().and_then(|b| b.active_boss());
    let mouth_locked = (active_boss == Some(Boss::Mouth))
        .then(|| fair.blind.as_ref().and_then(|b| b.mouth_hand))
        .flatten();
    let eye_banned = (active_boss == Some(Boss::Eye))
        .then(|| fair.blind.as_ref().map(|b| &b.eye_hands))
        .flatten();
    let plan_legal = |plan: &Plan| -> bool {
        use crate::poker::HandType as H;
        if let Some(mh) = mouth_locked {
            return match plan {
                Plan::Best => best.0 > 0.0,
                Plan::Flush(_) => matches!(mh, H::Flush | H::StraightFlush | H::FlushHouse | H::FlushFive),
                Plan::Straight(_) => matches!(mh, H::Straight | H::StraightFlush),
                Plan::House(_, _) => matches!(mh, H::FullHouse | H::TwoPair | H::FlushHouse),
                Plan::Kind(_) => matches!(
                    mh,
                    H::Pair | H::TwoPair | H::ThreeOfAKind | H::FourOfAKind | H::FiveOfAKind | H::FullHouse
                ),
            };
        }
        if let Some(eye) = eye_banned {
            return match plan {
                Plan::Best => best.0 > 0.0,
                Plan::Flush(_) => !eye.contains(H::Flush) || !eye.contains(H::StraightFlush),
                Plan::Straight(_) => !eye.contains(H::Straight) || !eye.contains(H::StraightFlush),
                Plan::House(_, _) => !eye.contains(H::FullHouse) || !eye.contains(H::TwoPair),
                Plan::Kind(_) => {
                    !eye.contains(H::Pair)
                        || !eye.contains(H::ThreeOfAKind)
                        || !eye.contains(H::FourOfAKind)
                        || !eye.contains(H::TwoPair)
                }
            };
        }
        true
    };
    let all_plans = crate::planner::options_for(&fair);
    let filtered: Vec<Plan> = all_plans.iter().copied().filter(plan_legal).collect();
    let plans_to_use = if filtered.is_empty() { all_plans } else { filtered };
    let mut out: Vec<DiscardCand> = Vec::new();
    for plan in plans_to_use {
        let mut keep = match plan {
            Plan::Best => best.1,
            p => p.keep(&hand),
        };
        // Never hold a throwable Purple Seal inside `keep`: every digging plan (even if best already clears)
        // should cash in the free Tarot while throwing up to 5 cards.
        if purple_mask != 0 {
            keep &= !purple_mask;
        }
        let mask = crate::planner::throw_smart(&fair, &hand, keep);
        if mask == 0 || out.iter().any(|d| d.mask == mask) {
            continue;
        }
        let kept = keep.count_ones();
        let (code, need, outs) = match plan {
            Plan::Best => (0u8, 0u32, 0u32),
            Plan::Flush(s) => {
                let n = pile_cards
                    .iter()
                    .filter(|c| {
                        usable(c)
                            && (c.suit == s || c.enhancement == crate::card::Enhancement::Wild)
                    })
                    .count();
                (1, 5u32.saturating_sub(kept), in_pile(n))
            }
            Plan::Kind(r) => {
                let n = pile_cards
                    .iter()
                    .filter(|c| usable(c) && c.rank == r)
                    .count();
                (2, 4u32.saturating_sub(kept), in_pile(n))
            }
            Plan::House(a, b) => {
                let n = pile_cards
                    .iter()
                    .filter(|c| usable(c) && (c.rank == a || c.rank == b))
                    .count();
                (3, 5u32.saturating_sub(kept), in_pile(n))
            }
            Plan::Straight(low) => {
                // Ranks of the window not yet held.
                let held: Vec<u8> = (0..hand.len())
                    .filter(|&i| keep >> i & 1 == 1)
                    .map(|i| fair.card(fair.hand[i]).rank.id())
                    .map(|r| if low == 1 && r == 14 { 1 } else { r })
                    .collect();
                let n = pile_cards
                    .iter()
                    .filter(|c| usable(c))
                    .filter(|c| {
                        let r = c.rank.id();
                        let r = if low == 1 && r == 14 { 1 } else { r };
                        (low..low + 5).contains(&r) && !held.contains(&r)
                    })
                    .count();
                (4, 5u32.saturating_sub(kept), in_pile(n))
            }
        };
        out.push(DiscardCand {
            mask,
            plan: code,
            kept,
            need,
            outs,
            pile,
        });
        if out.len() == DISCARD_CANDS {
            break;
        }
    }

    if !rules_on() {
        out.truncate(DISCARD_CANDS);
        return out;
    }
    // First-discard utility jokers: Trading Card (single-card destroy + $3) and Burnt Joker (level up the discarded
    // poker hand). Inject into the 8-slot candidate list when active on the round's first discard.
    if fair.discards_used_round == 0 && !fair.hand.is_empty() {
        use crate::joker_data::JokerKind as J;
        let forced = fair.forced_card();
        let mut extra: Vec<DiscardCand> = Vec::new();
        let mut queue_discard = |mask: u64| {
            if mask == 0
                || mask.count_ones() > 5
                || out.iter().any(|d| d.mask == mask)
                || extra.iter().any(|d| d.mask == mask)
            {
                return;
            }
            extra.push(DiscardCand {
                mask,
                plan: 0,
                kept: (fair.hand.len() as u32).saturating_sub(mask.count_ones()),
                need: 0,
                outs: 0,
                pile,
            });
        };
        if fair.has_joker(J::TradingCard) {
            let pick = forced.or_else(|| {
                (0..fair.hand.len())
                    .filter(|&i| !fair.card(fair.hand[i]).face_down)
                    .min_by(|&a, &b| {
                        let ka = crate::planner::worth_holding(&fair, a);
                        let kb = crate::planner::worth_holding(&fair, b);
                        ka.cmp(&kb).then_with(|| {
                            crate::value::card_value(&fair, fair.hand[a])
                                .total_cmp(&crate::value::card_value(&fair, fair.hand[b]))
                        })
                    })
            });
            if let Some(i) = pick {
                queue_discard(1u64 << i);
            }
        }
        if fair.has_joker(J::BurntJoker) {
            let rules = crate::scoring::detect_rules(&fair);
            let best_burnt = crate::planner::shape_candidates(&fair)
                .into_iter()
                .filter(|&m| m != 0 && m.count_ones() <= 5)
                .max_by(|&a, &b| {
                    let score_hand = |m: u64| {
                        let cards: Vec<&crate::card::Card> = (0..fair.hand.len())
                            .filter(|&i| (m >> i) & 1 == 1)
                            .map(|i| fair.card(fair.hand[i]))
                            .collect();
                        let h = crate::poker::detect(&cards, rules).hand;
                        let info = &fair.hand_levels.hands[h as usize];
                        (info.level, info.played, h as u8)
                    };
                    score_hand(a).cmp(&score_hand(b))
                });
            if let Some(m) = best_burnt {
                queue_discard(m);
            }
        }
        if !extra.is_empty() {
            // Place first-discard utility throws (Burnt Joker hand level-up, Trading Card destroy+$3) at
            // Slot 0 when >=2 discards remain (otherwise Slot 1) instead of burying them at Slot 7.
            let insert_at = if fair.discards_left >= 2 {
                0
            } else {
                usize::from(!out.is_empty())
            };
            for (k, cand) in extra.into_iter().enumerate() {
                let pos = (insert_at + k).min(out.len());
                out.insert(pos, cand);
            }
            out.truncate(DISCARD_CANDS);
        }
    }
    // Shortcut / Smeared Joker / Four Fingers boss-safe digging candidates: Plan::options only sees consecutive
    // 5-card straights and unsmeared 3+ suits; inject gapped-straight and smeared-flush digs when those jokers apply.
    {
        let rules = crate::scoring::detect_rules(&fair);
        let straight_ok = mouth_locked.is_none_or(|mh| {
            matches!(mh, crate::poker::HandType::Straight | crate::poker::HandType::StraightFlush)
        }) && eye_banned.is_none_or(|e| !e.contains(crate::poker::HandType::Straight));
        if rules.shortcut && straight_ok {
            let need_n = if rules.four_fingers { 4usize } else { 5usize };
            let mut by_r = [0u64; 15];
            for i in 0..fair.hand.len() {
                let c = fair.card(fair.hand[i]);
                if !c.face_down && c.enhancement != crate::card::Enhancement::Stone {
                    by_r[c.rank.id() as usize] |= 1u64 << i;
                }
            }
            let pres: Vec<u8> = (1..=14u8)
                .rev()
                .filter(|&r| by_r[if r == 1 { 14 } else { r as usize }] != 0)
                .collect();
            let mut best_chain: Vec<u8> = Vec::new();
            for &st in &pres {
                let mut ch = vec![st];
                let mut cur = st as i32;
                for &r in &pres {
                    let ri = r as i32;
                    if ri < cur && cur - ri <= 2 && !(r == 1 && ch.contains(&14)) {
                        ch.push(r);
                        cur = ri;
                        if ch.len() == need_n {
                            break;
                        }
                    }
                }
                if ch.len() > best_chain.len() && ch.len() < need_n {
                    best_chain = ch;
                }
            }
            if best_chain.len() >= 2 {
                let mut keep = best_chain.iter().fold(0u64, |acc, &r| {
                    let rid = if r == 1 { 14 } else { r as usize };
                    acc | by_r[rid].isolate_lowest_one()
                });
                if purple_mask != 0 && best.0 < needed_disc {
                    keep &= !purple_mask;
                }
                let mask = crate::planner::throw_smart(&fair, &hand, keep);
                if mask != 0 && !out.iter().any(|d| d.mask == mask) {
                    let cand = DiscardCand {
                        mask,
                        plan: 4,
                        kept: keep.count_ones(),
                        need: (need_n as u32).saturating_sub(keep.count_ones()),
                        outs: 0,
                        pile,
                    };
                    out.insert(0, cand);
                    out.truncate(DISCARD_CANDS);
                }
            }
        }
        let flush_ok = mouth_locked.is_none_or(|mh| {
            matches!(mh, crate::poker::HandType::Flush | crate::poker::HandType::StraightFlush)
        }) && eye_banned.is_none_or(|e| !e.contains(crate::poker::HandType::Flush));
        if (rules.smeared || rules.four_fingers) && flush_ok {
            let need_n = if rules.four_fingers { 4u32 } else { 5u32 };
            let min_keep = if rules.four_fingers { 2u32 } else { 3u32 };
            for s in crate::card::Suit::ALL {
                let mut keep = (0..fair.hand.len())
                    .filter(|&i| {
                        let c = fair.card(fair.hand[i]);
                        !c.face_down
                            && c.enhancement != crate::card::Enhancement::Stone
                            && c.counts_for_flush(s, rules.smeared)
                    })
                    .fold(0u64, |acc, i| acc | (1u64 << i));
                let kcnt = keep.count_ones();
                if kcnt >= min_keep && kcnt < need_n {
                    if purple_mask != 0 && best.0 < needed_disc {
                        keep &= !purple_mask;
                    }
                    let mask = crate::planner::throw_smart(&fair, &hand, keep);
                    if mask != 0 && !out.iter().any(|d| d.mask == mask) {
                        out.push(DiscardCand {
                            mask,
                            plan: 1,
                            kept: keep.count_ones(),
                            need: need_n.saturating_sub(keep.count_ones()),
                            outs: 0,
                            pile,
                        });
                        out.truncate(DISCARD_CANDS);
                    }
                }
            }
        }
    }
    // Discard-payoff utility jokers (Mail-In Rebate, Hit the Road, Castle, Faceless Joker): force-include
    // matching cards directly (since Jacks/Faces have high card_value and throw_smart would drop them for 2s/3s!).
    // When current hand already clears, only throw matching cards outside `best.1` so we bank free value without
    // breaking the winning hand.
    {
        use crate::joker_data::JokerKind as J;
        let has_active = |k: J| fair.jokers.iter().any(|j| j.kind == k && !j.debuffed);
        let clearing = best.0 >= needed_disc;
        let allowed_i = |i: usize| !clearing || ((best.1 >> i) & 1 == 0);
        let mut payoff_mask = 0u64;
        if has_active(J::MailInRebate) {
            for i in 0..fair.hand.len() {
                let c = fair.card(fair.hand[i]);
                if allowed_i(i) && !c.face_down && !c.debuffed && c.rank_id() == Some(fair.mail_rank.id()) {
                    payoff_mask |= 1u64 << i;
                }
            }
        }
        if has_active(J::HitTheRoad) {
            for i in 0..fair.hand.len() {
                let c = fair.card(fair.hand[i]);
                if allowed_i(i) && !c.face_down && !c.debuffed && c.rank == crate::card::Rank::Jack {
                    payoff_mask |= 1u64 << i;
                }
            }
        }
        if has_active(J::Castle) {
            let sm = fair.smeared();
            for i in 0..fair.hand.len() {
                let c = fair.card(fair.hand[i]);
                if allowed_i(i) && !c.face_down && !c.debuffed && c.counts_for_flush(fair.castle_suit, sm) {
                    payoff_mask |= 1u64 << i;
                }
            }
        }
        if has_active(J::FacelessJoker) {
            let par = fair.pareidolia();
            let faces: u64 = (0..fair.hand.len())
                .filter(|&i| {
                    let c = fair.card(fair.hand[i]);
                    allowed_i(i) && !c.face_down && !c.debuffed && c.is_face(par)
                })
                .fold(0u64, |acc, i| acc | (1u64 << i));
            if faces.count_ones() >= 3 {
                payoff_mask |= faces;
            }
        }
        if payoff_mask != 0 && !out.iter().any(|d| (d.mask & payoff_mask) == payoff_mask) {
            let mut forced_throw: Vec<usize> = (0..fair.hand.len())
                .filter(|&i| ((payoff_mask | purple_mask) >> i) & 1 == 1)
                .collect();
            // Prioritize Purple Seals first, then lowest card_value payoff cards up to 5.
            forced_throw.sort_by(|&a, &b| {
                let pa = (purple_mask >> a) & 1 == 1;
                let pb = (purple_mask >> b) & 1 == 1;
                pb.cmp(&pa).then_with(|| {
                    crate::value::card_value(&fair, fair.hand[a])
                        .total_cmp(&crate::value::card_value(&fair, fair.hand[b]))
                })
            });
            let mut mask = 0u64;
            if let Some(f) = fair.forced_card() {
                mask |= 1u64 << f;
            }
            for i in forced_throw {
                if mask.count_ones() >= 5 {
                    break;
                }
                mask |= 1u64 << i;
            }
            // If hand doesn't already clear, pad up to 5 cards with lowest-value trash outside `best.1`.
            if !clearing && mask.count_ones() < 5 {
                let extra_throw = crate::planner::throw_smart(&fair, &hand, best.1 | mask);
                let mut rest: Vec<usize> = (0..fair.hand.len())
                    .filter(|&i| (extra_throw >> i) & 1 == 1)
                    .collect();
                rest.sort_by(|&a, &b| {
                    crate::value::card_value(&fair, fair.hand[a])
                        .total_cmp(&crate::value::card_value(&fair, fair.hand[b]))
                });
                for i in rest {
                    if mask.count_ones() >= 5 {
                        break;
                    }
                    mask |= 1u64 << i;
                }
            }
            if mask != 0 && (mask & payoff_mask) != 0 {
                let cand = DiscardCand {
                    mask,
                    plan: 0,
                    kept: (fair.hand.len() as u32).saturating_sub(mask.count_ones()),
                    need: 0,
                    outs: 0,
                    pile,
                };
                out.retain(|d| d.mask != mask);
                let pos = usize::from(!out.is_empty() && (out[0].mask & purple_mask) != 0);
                out.insert(pos, cand);
                out.truncate(DISCARD_CANDS);
            }
        }
    }
    // Purple Seal free-Tarot discard candidate: whenever consumable room is open and visible Purple Seal cards exist
    // in hand, ensure a discard throwing them (alongside unneeded cards) is at the front of `out`.
    if purple_mask != 0 && !out.first().is_some_and(|d| (d.mask & purple_mask) == purple_mask) {
        let mask = crate::planner::throw_smart(&fair, &hand, best.1 & !purple_mask);
        if mask != 0 && (mask & purple_mask) != 0 {
            let cand = DiscardCand {
                mask,
                plan: 0,
                kept: (fair.hand.len() as u32).saturating_sub(mask.count_ones()),
                need: 0,
                outs: 0,
                pile,
            };
            out.retain(|d| d.mask != mask);
            out.insert(0, cand);
            out.truncate(DISCARD_CANDS);
        }
    }
    // Deep Deck-Power Dig (Steel / Blue Seal / Glass / Gold cards still sitting in draw pile):
    // When >= 2 high-value cards remain unseen in the pile, surface a pure max-5 trash discard keeping only
    // `worth_holding` cards so Pair/High Card builds can dig directly for Blue Seals, Steel, and Glass!
    let power_in_pile = pile_cards
        .iter()
        .filter(|c| {
            c.seal == crate::card::Seal::Blue
                || matches!(
                    c.enhancement,
                    crate::card::Enhancement::Steel | crate::card::Enhancement::Glass | crate::card::Enhancement::Gold
                )
        })
        .count();
    if power_in_pile >= 2 {
        let mask = crate::planner::throw_smart(&fair, &hand, 0);
        if mask.count_ones() >= 4 && !out.iter().any(|d| d.mask == mask) {
            let cand = DiscardCand {
                mask,
                plan: 0,
                kept: (fair.hand.len() as u32).saturating_sub(mask.count_ones()),
                need: 1,
                outs: in_pile(power_in_pile),
                pile,
            };
            if out.len() < DISCARD_CANDS {
                out.push(cand);
            } else {
                out[DISCARD_CANDS - 1] = cand;
            }
        }
    }
    out
}

/// The discard candidates' block, written into `out` (DISCARD_SLOTS x DCAND_FEATURES floats, zeros when no discard
/// is legal).
pub fn write_discards(out: &mut [f32], run: &Run, cands: &[DiscardCand]) {
    if !discard_live(run) {
        return;
    }
    for (k, d) in cands.iter().enumerate().take(DISCARD_CANDS) {
        let row = &mut out[k * DCAND_FEATURES..(k + 1) * DCAND_FEATURES];
        let thrown = d.mask.count_ones();
        row[0] = 1.0;
        row[1 + d.plan as usize] = 1.0;
        row[6] = d.kept as f32 / 8.0;
        row[7] = thrown as f32 / 5.0;
        row[8] = d.need as f32 / 5.0;
        row[9] = if d.pile > 0 {
            d.outs as f32 / d.pile as f32
        } else {
            0.0
        };
        row[10] = if d.pile > 0 {
            (thrown.min(d.pile) as f32 * d.outs as f32 / d.pile as f32) / 5.0
        } else {
            0.0
        };
        row[11] = if d.plan == 0 {
            0.0
        } else {
            chance_at_least(d.pile, d.outs, thrown, d.need) as f32
        };
        row[12] = run.discards_left as f32 / 5.0;
        row[13] = run.hands_left as f32 / 5.0;
        row[14] = k as f32 / DISCARD_CANDS as f32;
        for i in 0..crate::observe::MAX_HAND {
            if d.mask & (1 << i) != 0 {
                row[DCAND_CARDS + i] = 1.0;
            }
        }
    }
    let free = &mut out[DISCARD_CANDS * DCAND_FEATURES..DISCARD_SLOTS * DCAND_FEATURES];
    free[0] = 1.0;
    free[15] = 1.0;
    free[12] = run.discards_left as f32 / 5.0;
    free[13] = run.hands_left as f32 / 5.0;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The asks grow with the antes ahead, so the margins fall and the clears don't rise; the same salt reads the same.
    #[test]
    fn a_reading_falls_against_the_antes_ahead() {
        let run = Run::new(crate::RunConfig::new("CAPA1"));
        let a = asks(&run);
        assert!(a[2] > a[0] && a[4] > a[3] && a[5] > a[4], "{a:?}");
        let c = fast_capacity(&run, 7, DEALS).expect("a reading");
        assert!(c.ln > 0.0);
        assert!(
            c.margin[5] < c.margin[4] && c.margin[4] < c.margin[2] && c.margin[2] < c.margin[0]
        );
        assert!(c.clear[5] <= c.clear[2] && c.clear[2] <= c.clear[0]);
        assert_eq!(fast_capacity(&run, 7, DEALS), Some(c));
        let mut out = [0.0f32; CAPACITY_COLUMNS];
        write_capacity(&mut out, fast_capacity(&run, 7, DEALS).as_ref());
        assert!(out.iter().all(|x| (-1.0..=1.0).contains(x)));
    }

    /// In a round the candidates are distinct plays of 1 to 5 cards in hand, best first, the same for the same salt,
    /// and none outside a round; the block marks them and the free pick, and each card column is the play's mask.
    #[test]
    fn play_candidates_are_the_best_plays_in_hand() {
        let mut run = Run::new(crate::RunConfig::new("CANDS1"));
        let mut empty = vec![0.0f32; PLAY_SLOTS * CAND_FEATURES];
        assert!(play_candidates(&run, 3).is_empty());
        write_candidates(&mut empty, &run, &[]);
        assert!(empty.iter().all(|&x| x == 0.0), "nothing outside a round");
        crate::env::apply(&mut run, crate::env::MoveKind::SelectBlind, 0).unwrap();
        assert_eq!(run.phase, Phase::Round);
        let c = play_candidates(&run, 3);
        assert!(!c.is_empty() && c.len() <= PLAY_CANDS);
        let n = run.hand.len() as u32;
        for (i, x) in c.iter().enumerate() {
            assert!(
                (1..=5).contains(&x.mask.count_ones()) && x.mask >> n == 0,
                "{:b}",
                x.mask
            );
            assert!(c[..i]
                .iter()
                .all(|y| y.mask != x.mask && y.score.score >= x.score.score));
        }
        let again = play_candidates(&run, 3);
        assert_eq!(
            c.iter().map(|x| x.mask).collect::<Vec<_>>(),
            again.iter().map(|x| x.mask).collect::<Vec<_>>()
        );
        let mut out = vec![0.0f32; PLAY_SLOTS * CAND_FEATURES];
        write_candidates(&mut out, &run, &c);
        for (k, x) in c.iter().enumerate() {
            let row = &out[k * CAND_FEATURES..(k + 1) * CAND_FEATURES];
            assert_eq!(row[0], 1.0);
            let bits = (0..crate::observe::MAX_HAND)
                .fold(0u64, |m, i| m | (u64::from(row[CAND_CARDS + i] > 0.5) << i));
            assert_eq!(bits, x.mask);
            assert_eq!(row[1..13].iter().sum::<f32>(), 1.0);
        }
        let free = &out[PLAY_CANDS * CAND_FEATURES..];
        assert!(free[0] == 1.0 && free[23] == 1.0);
        // The best candidate scores at least what the planner's quick best does on the same fair copy.
        let fair = crate::observe::fair_copy(&run, 3 ^ 0xC4_4D5);
        assert!(c[0].score.score >= crate::planner::quick_best(&fair).0 - 1e-9);
    }

    /// The hypergeometric chance: certain with nothing needed, impossible without enough helpers or draws, and
    /// the textbook value for one helper drawn from four in a pile of ten with three draws.
    #[test]
    fn the_chance_of_drawing_what_a_throw_needs() {
        assert_eq!(chance_at_least(40, 0, 5, 0), 1.0);
        assert_eq!(chance_at_least(40, 1, 5, 2), 0.0);
        assert_eq!(chance_at_least(40, 9, 1, 2), 0.0);
        // P(at least 1 of 4 in 3 draws from 10) = 1 - C(6,3)/C(10,3) = 1 - 20/120.
        assert!((chance_at_least(10, 4, 3, 1) - (1.0 - 20.0 / 120.0)).abs() < 1e-12);
        let all: f64 = (0..=3)
            .map(|k| chance_at_least(10, 4, 3, k) - chance_at_least(10, 4, 3, k + 1))
            .sum();
        assert!((all - 1.0).abs() < 1e-12);
    }

    /// In a round with discards the candidates are distinct throws of 1 to 5 cards in hand, the same for the same
    /// salt, none without a discard left; the block marks them and the free pick, each card column is the throw.
    #[test]
    fn discard_candidates_are_the_plans_throws() {
        let mut run = Run::new(crate::RunConfig::new("DCANDS1"));
        assert!(discard_candidates(&run, 3).is_empty());
        crate::env::apply(&mut run, crate::env::MoveKind::SelectBlind, 0).unwrap();
        let d = discard_candidates(&run, 3);
        assert!(!d.is_empty() && d.len() <= DISCARD_CANDS);
        let n = run.hand.len() as u32;
        for (i, x) in d.iter().enumerate() {
            assert!(
                (1..=5).contains(&x.mask.count_ones()) && x.mask >> n == 0,
                "{:b}",
                x.mask
            );
            assert!(d[..i].iter().all(|y| y.mask != x.mask));
            assert!(x.outs <= x.pile && x.plan <= 4);
            assert_eq!(
                x.pile as usize,
                run.deck.len(),
                "only the draw pile can be drawn (B)"
            );
            assert!(
                crate::env::apply(&mut run.clone(), crate::env::MoveKind::Discard, x.mask).is_ok()
            );
        }
        let again = discard_candidates(&run, 3);
        assert_eq!(
            d.iter().map(|x| x.mask).collect::<Vec<_>>(),
            again.iter().map(|x| x.mask).collect::<Vec<_>>()
        );
        let mut out = vec![0.0f32; DISCARD_SLOTS * DCAND_FEATURES];
        write_discards(&mut out, &run, &d);
        for (k, x) in d.iter().enumerate() {
            let row = &out[k * DCAND_FEATURES..(k + 1) * DCAND_FEATURES];
            let bits = (0..crate::observe::MAX_HAND).fold(0u64, |m, i| {
                m | (u64::from(row[DCAND_CARDS + i] > 0.5) << i)
            });
            assert_eq!(bits, x.mask);
            assert_eq!(row[1..6].iter().sum::<f32>(), 1.0);
            assert!((0.0..=1.0).contains(&row[11]));
        }
        let free = &out[DISCARD_CANDS * DCAND_FEATURES..];
        assert!(free[0] == 1.0 && free[15] == 1.0);
        // No discard left: no candidates, and the block stays zero.
        run.discards_left = 0;
        assert!(discard_candidates(&run, 3).is_empty());
        let mut none = vec![0.0f32; DISCARD_SLOTS * DCAND_FEATURES];
        write_discards(&mut none, &run, &[]);
        assert!(none.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn special_jokers_unlock_shape_play_and_discard_candidates() {
        use crate::card::{Edition, Enhancement, Rank, Seal, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;
        use crate::poker::HandType;

        let mut run = Run::new(crate::RunConfig::new("SPECJ1"));
        crate::env::apply(&mut run, crate::env::MoveKind::SelectBlind, 0).unwrap();

        // Set up a hand: 3 Hearts + 2 Diamonds (Smeared Flush!), a Steel Red-Seal King, a plain 6,
        // and ranks 10, 8, 6, 4 (Four Fingers + Shortcut Straight!).
        let specs = [
            (Rank::King, Suit::Hearts, Enhancement::Steel, Seal::Red),
            (Rank::Ten, Suit::Hearts, Enhancement::None, Seal::None),
            (Rank::Eight, Suit::Diamonds, Enhancement::None, Seal::None),
            (Rank::Six, Suit::Hearts, Enhancement::None, Seal::None),
            (Rank::Four, Suit::Diamonds, Enhancement::None, Seal::None),
            (Rank::Two, Suit::Spades, Enhancement::None, Seal::None),
            (Rank::Two, Suit::Clubs, Enhancement::None, Seal::None),
            (Rank::Three, Suit::Clubs, Enhancement::None, Seal::None),
        ];
        for (i, &(r, s, enh, seal)) in specs.iter().enumerate() {
            let c = run.card_mut(run.hand[i]);
            c.rank = r;
            c.suit = s;
            c.enhancement = enh;
            c.seal = seal;
            c.edition = Edition::None;
        }

        // 1a. Smeared Joker alone unlocks a Smeared Flush (3 Hearts + 2 Diamonds).
        run.jokers.push(Joker::new(J::SmearedJoker, 1));
        let pc_sm = play_candidates(&run, 1);
        assert!(
            pc_sm.iter().any(|c| c.score.hand == HandType::Flush),
            "Smeared Joker must surface a Flush candidate"
        );
        // 1b. Four Fingers + Shortcut unlock a 4-card gapped Straight (10-8-6-4).
        run.jokers.clear();
        run.jokers.push(Joker::new(J::FourFingers, 2));
        run.jokers.push(Joker::new(J::Shortcut, 3));
        let pc_st = play_candidates(&run, 1);
        assert!(
            pc_st.iter().any(|c| c.score.hand == HandType::Straight),
            "Four Fingers + Shortcut must surface a Straight candidate"
        );
        // 1c. All three together surface a Straight Flush!
        run.jokers.push(Joker::new(J::SmearedJoker, 1));
        let pc_sf = play_candidates(&run, 1);
        assert!(
            pc_sf
                .iter()
                .any(|c| c.score.hand == HandType::StraightFlush),
            "Smeared + Four Fingers + Shortcut must surface a Straight Flush"
        );

        // 2. DNA + Sixth Sense inject single-card Steel Red-Seal King (bit 0) and single 6 (bit 3).
        run.jokers.clear();
        run.jokers.push(Joker::new(J::DNA, 4));
        run.jokers.push(Joker::new(J::SixthSense, 5));
        let pc2 = play_candidates(&run, 2);
        assert!(
            pc2.iter().any(|c| c.mask == (1u64 << 0)),
            "DNA must include the Steel Red-Seal King single-card play"
        );
        assert!(
            pc2.iter().any(|c| c.mask == (1u64 << 3)),
            "Sixth Sense must include the single 6 play"
        );

        // 3. Trading Card injects a 1-card discard; Burnt Joker injects the leveled Pair discard.
        run.jokers.clear();
        run.jokers.push(Joker::new(J::TradingCard, 6));
        run.jokers.push(Joker::new(J::BurntJoker, 7));
        run.hand_levels.level_up(HandType::Pair, 5);
        let dc = discard_candidates(&run, 3);
        assert!(
            dc.iter().any(|d| d.mask.count_ones() == 1),
            "Trading Card must include a 1-card discard candidate"
        );
        let pair_mask = (1u64 << 5) | (1u64 << 6);
        assert!(
            dc.iter().any(|d| d.mask == pair_mask),
            "Burnt Joker must include discarding the primary leveled Pair"
        );
    }

    #[test]
    fn fast_capacity_reflects_upcoming_boss_effects() {
        use crate::blinds::Boss;
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;
        use crate::poker::HandType;

        // 1. The Needle cuts hands from 4 -> 1 (1x target, 1/4 hands => ~ln(2) lower margin than a plain 2x boss),
        //    while Burglar restores +3 hands (4 hands vs 1x target => higher margin than plain 2x boss!).
        let mut run = Run::new(crate::RunConfig::new("BOSSCAP1"));
        run.boss = Boss::Hook;
        let cap_hook = fast_capacity(&run, 11, DEALS).unwrap();
        run.boss = Boss::Needle;
        let cap_needle = fast_capacity(&run, 11, DEALS).unwrap();
        assert!(
            cap_needle.margin[1] < cap_hook.margin[1] - 0.5,
            "Needle (1 hand) must sharply reduce boss margin vs Hook: needle={:.3}, hook={:.3}",
            cap_needle.margin[1],
            cap_hook.margin[1]
        );
        // Plain asks (0, 2..5) must stay identical.
        assert!((cap_needle.margin[0] - cap_hook.margin[0]).abs() < 1e-9);
        run.jokers.push(Joker::new(J::Burglar, 1));
        let cap_needle_burglar = fast_capacity(&run, 11, DEALS).unwrap();
        assert!(
            cap_needle_burglar.margin[1] > cap_needle.margin[1] + 1.0,
            "Burglar must counter The Needle in boss capacity"
        );

        // 2. Chicot disables The Flint so boss margin equals Hook.
        let mut flint = Run::new(crate::RunConfig::new("BOSSCAP2"));
        flint.boss = Boss::Hook;
        let c_plain = fast_capacity(&flint, 13, DEALS).unwrap();
        flint.boss = Boss::Flint;
        let c_flint = fast_capacity(&flint, 13, DEALS).unwrap();
        assert!(
            c_flint.margin[1] < c_plain.margin[1] - 0.8,
            "The Flint must sharply reduce boss margin: flint={:.3}, hook={:.3}",
            c_flint.margin[1],
            c_plain.margin[1]
        );
        flint.jokers.push(Joker::new(J::Chicot, 2));
        let c_flint_chicot = fast_capacity(&flint, 13, DEALS).unwrap();
        flint.boss = Boss::Hook;
        let c_hook_chicot = fast_capacity(&flint, 13, DEALS).unwrap();
        assert!(
            (c_flint_chicot.margin[1] - c_hook_chicot.margin[1]).abs() < 1e-9,
            "Chicot must neutralize boss penalty in fast_capacity"
        );

        // 3. The Eye penalizes a one-trick Pair build compared to repeating Pair 4 times.
        let mut eye = Run::new(crate::RunConfig::new("BOSSCAP3"));
        eye.hand_levels.level_up(HandType::Pair, 12);
        eye.boss = Boss::Hook;
        let c_eye_hook = fast_capacity(&eye, 17, DEALS).unwrap();
        eye.boss = Boss::Eye;
        let c_eye = fast_capacity(&eye, 17, DEALS).unwrap();
        assert!(
            c_eye.margin[1] < c_eye_hook.margin[1] - 0.3,
            "The Eye must penalize a heavily leveled single hand type: eye={:.3}, hook={:.3}",
            c_eye.margin[1],
            c_eye_hook.margin[1]
        );

        // 4. Verdant Leaf: all-Eternal Gold Stake jokers stay debuffed vs a sellable common joker.
        let mut leaf = Run::new(crate::RunConfig::new("BOSSCAP4"));
        leaf.boss = Boss::VerdantLeaf;
        let mut j1 = Joker::new(J::ScaryFace, 3);
        j1.eternal = true;
        let mut j2 = Joker::new(J::SmileyFace, 4);
        j2.eternal = true;
        leaf.jokers.push(j1);
        leaf.jokers.push(j2);
        let c_leaf_eternal = fast_capacity(&leaf, 19, DEALS).unwrap();
        leaf.jokers.push(Joker::new(J::Joker, 5)); // non-eternal sellable fodder
        let c_leaf_sellable = fast_capacity(&leaf, 19, DEALS).unwrap();
        assert!(
            c_leaf_sellable.margin[1] > c_leaf_eternal.margin[1],
            "Sellable fodder joker must improve Verdant Leaf boss margin vs all-eternal: sellable={:.3}, eternal={:.3}",
            c_leaf_sellable.margin[1],
            c_leaf_eternal.margin[1]
        );
    }

    #[test]
    fn photochad_and_glass_card_ordering_boosts_play_candidates() {
        use crate::card::{Edition, Enhancement, Rank, Seal, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        // Default rank-sorted hand puts Ace left of King: playing Two Pair (A, A, K, K) with
        // Photograph + Hanging Chad would retrigger Ace instead of King unless King is moved first!
        let mut run = Run::new(crate::RunConfig::new("PHOTO1"));
        crate::env::apply(&mut run, crate::env::MoveKind::SelectBlind, 0).unwrap();
        let specs = [
            (Rank::Ace, Suit::Spades),
            (Rank::Ace, Suit::Hearts),
            (Rank::King, Suit::Clubs),
            (Rank::King, Suit::Diamonds),
            (Rank::Seven, Suit::Spades),
            (Rank::Five, Suit::Clubs),
            (Rank::Three, Suit::Hearts),
            (Rank::Two, Suit::Diamonds),
        ];
        for (i, &(r, s)) in specs.iter().enumerate() {
            let c = run.card_mut(run.hand[i]);
            c.rank = r;
            c.suit = s;
            c.enhancement = Enhancement::None;
            c.edition = Edition::None;
            c.seal = Seal::None;
        }
        run.jokers.push(Joker::new(J::Photograph, 1));
        run.jokers.push(Joker::new(J::HangingChad, 2));

        let two_pair_mask = 0b0000_1111u64; // A, A, K, K (Aces leftmost!)
        let raw_score = crate::bots::preview(&run, two_pair_mask).score;
        let (opt_hs, moves, _) = best_play_order(&run, two_pair_mask);
        assert!(
            !moves.is_empty() && opt_hs.score > raw_score * 3.0,
            "Photochad card reordering must move King left of Aces for ~4x-8x score jump: raw={raw_score}, opt={}, moves={moves:?}",
            opt_hs.score
        );
        let cands = play_candidates(&run, 7);
        assert!(
            cands[0].score.score >= opt_hs.score - 1e-6,
            "play_candidates must expose the reordered Photochad score"
        );
    }

    #[test]
    fn winning_keep_and_shop_joker_previews_work() {
        use crate::card::{Edition, Enhancement, Rank, Seal, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;
        use crate::shop::{RowItem, RowSlot, Shop};

        // 1. winning_keep: a hand with a Steel Blue-Seal King + flush of 5 Spades vs a low target where
        //    playing 4 Spades + keeping the Steel Blue-Seal King clears the blind!
        let mut run = Run::new(crate::RunConfig::new("WKEEP1"));
        crate::env::apply(&mut run, crate::env::MoveKind::SelectBlind, 0).unwrap();
        let specs = [
            (Rank::King, Suit::Spades, Enhancement::Steel, Seal::Blue),
            (Rank::Ace, Suit::Spades, Enhancement::None, Seal::None),
            (Rank::Ace, Suit::Hearts, Enhancement::None, Seal::None),
            (Rank::Queen, Suit::Spades, Enhancement::None, Seal::None),
            (Rank::Jack, Suit::Spades, Enhancement::None, Seal::None),
            (Rank::Nine, Suit::Spades, Enhancement::None, Seal::None),
            (Rank::Seven, Suit::Spades, Enhancement::None, Seal::None),
            (Rank::Two, Suit::Clubs, Enhancement::None, Seal::None),
        ];
        for (i, &(r, s, enh, seal)) in specs.iter().enumerate() {
            let c = run.card_mut(run.hand[i]);
            c.rank = r;
            c.suit = s;
            c.enhancement = enh;
            c.seal = seal;
            c.edition = Edition::None;
        }
        if let Some(b) = run.blind.as_mut() {
            b.chips = 150.0; // easily cleared without playing the Steel Blue-Seal King (slot 0)
        }
        let cands = play_candidates(&run, 9);
        assert!(
            cands.iter().any(|c| (c.mask & 1) == 0 && c.score.score >= 150.0),
            "play_candidates must include a blind-clearing play that keeps the Steel Blue-Seal King in hand"
        );

        // 2. Shop What-If Joker Preview: Cavendish (x3) must produce a strong positive delta_ln_power (> 0.4)
        //    vs a zero-scoring utility joker (Chaos the Clown ~ 0.0).
        let mut shop_run = Run::new(crate::RunConfig::new("SHOPPREV1"));
        shop_run.phase = Phase::Shop;
        shop_run.shop = Some(Shop {
            row: vec![
                RowSlot {
                    item: RowItem::Joker(Joker::new(J::Cavendish, 1)),
                    cost: 4,
                    couponed: false,
                },
                RowSlot {
                    item: RowItem::Joker(Joker::new(J::ChaosTheClown, 2)),
                    cost: 4,
                    couponed: false,
                },
            ],
            vouchers: vec![],
            boosters: vec![None, None],
        });
        let (_, prev) = fast_capacity_with_previews(&shop_run, 21, DEALS, true);
        assert!(
            prev[0] > 0.45 && prev[2].abs() < 0.05,
            "Cavendish (x3) must show strong positive delta_ln ({:.3}) vs Chaos the Clown ({:.3})",
            prev[0],
            prev[2]
        );
    }

    #[test]
    fn atomic_swap_picks_debuffed_perishable_and_respects_eternal_negative() {
        use crate::card::Edition;
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        let mut run = Run::new(crate::RunConfig::new("SWAP1"));
        run.joker_slots = 4;
        let mut et = Joker::new(J::Joker, 1);
        et.eternal = true;
        let mut neg = Joker::new(J::Joker, 2);
        neg.edition = Edition::Negative;
        let carry = Joker::new(J::Cavendish, 3);
        let mut dead_p = Joker::new(J::AbstractJoker, 4);
        dead_p.perishable = true;
        dead_p.perish_tally = 0;
        dead_p.debuffed = true;
        run.jokers = vec![et, neg, carry, dead_p];
        run.joker_slots = 4;

        // Eternal (0) and Negative (1) must be excluded; dead debuffed Perishable (3) must beat Cavendish (2).
        assert!(!is_swappable_joker(&run.jokers[0]));
        assert!(!is_swappable_joker(&run.jokers[1]));
        assert_eq!(best_swap_out_joker(&run, 42, None), Some(3));

        // If slot 3 is not debuffed and we compare plain Joker (+4) vs Cavendish (x3), plain Joker must be picked.
        run.jokers[3] = Joker::new(J::Joker, 5);
        assert_eq!(best_swap_out_joker(&run, 42, None), Some(3));
    }

    #[test]
    fn boss_zero_score_plays_are_filtered_on_psychic_eye_and_mouth() {
        use crate::blinds::{BlindKind, Boss};
        use crate::card::{Rank, Suit};
        use crate::poker::HandType;

        let mut run = Run::new(crate::RunConfig::new("BOSS0P1"));
        run.boss = Boss::Psychic;
        run.slots[0] = crate::blinds::SlotState::Defeated;
        run.slots[1] = crate::blinds::SlotState::Defeated;
        run.slots[2] = crate::blinds::SlotState::Select;
        crate::env::apply(&mut run, crate::env::MoveKind::SelectBlind, 0).unwrap();
        assert!(matches!(
            run.blind.as_ref().map(|b| b.kind),
            Some(BlindKind::Boss(Boss::Psychic))
        ));
        let pc_psy = play_candidates(&run, 5);
        assert!(!pc_psy.is_empty());
        assert!(
            pc_psy.iter().all(|c| !c.score.not_allowed && c.mask.count_ones() == 5),
            "Active Psychic must filter out all <5-card 0-chip candidates"
        );

        // Locked Mouth on Pair: even when hand has Two Pair, a legal 2-card Pair candidate must be surfaced
        // and all disallowed Two Pair / High Card plays must be filtered out.
        let mut mouth = Run::new(crate::RunConfig::new("BOSS0P2"));
        mouth.boss = Boss::Mouth;
        mouth.slots[0] = crate::blinds::SlotState::Defeated;
        mouth.slots[1] = crate::blinds::SlotState::Defeated;
        mouth.slots[2] = crate::blinds::SlotState::Select;
        crate::env::apply(&mut mouth, crate::env::MoveKind::SelectBlind, 0).unwrap();
        let ranks = [
            Rank::King, Rank::King, Rank::Queen, Rank::Queen,
            Rank::Nine, Rank::Seven, Rank::Four, Rank::Two,
        ];
        for (i, &r) in ranks.iter().enumerate() {
            let c = mouth.card_mut(mouth.hand[i]);
            c.rank = r;
            c.suit = if i % 2 == 0 { Suit::Spades } else { Suit::Hearts };
        }
        mouth.blind.as_mut().unwrap().mouth_hand = Some(HandType::Pair);
        let pc_mouth = play_candidates(&mouth, 7);
        assert!(!pc_mouth.is_empty());
        assert!(
            pc_mouth.iter().all(|c| !c.score.not_allowed && c.score.hand == HandType::Pair),
            "Locked Mouth (Pair) must surface legal Pair plays and filter disallowed 0-chip hands"
        );
    }

    #[test]
    fn smart_verdant_and_dead_rental_perishable_sales() {
        use crate::blinds::Boss;
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        // 1. Active Verdant Leaf where cards are needed to clear: sells weakest non-Eternal joker.
        let mut run = Run::new(crate::RunConfig::new("VERDANT1"));
        run.ante = 8;
        run.boss = Boss::VerdantLeaf;
        run.slots[0] = crate::blinds::SlotState::Defeated;
        run.slots[1] = crate::blinds::SlotState::Defeated;
        run.slots[2] = crate::blinds::SlotState::Select;
        let mut et = Joker::new(J::GrosMichel, 1);
        et.eternal = true;
        let weak = Joker::new(J::Joker, 2);
        let strong = Joker::new(J::Cavendish, 3);
        run.jokers = vec![et, weak, strong];
        crate::env::apply(&mut run, crate::env::MoveKind::SelectBlind, 0).unwrap();
        // Make cards carry strong bonus chips so undebuffing hand boosts score sharply;
        // keeping Eternal Gros Michel (+15) + Cavendish (x3) crushes keeping +15 + Joker (+4).
        let hand_ids = run.hand.clone();
        for cid in hand_ids {
            run.card_mut(cid).perma_bonus = 200;
        }
        assert_eq!(smart_verdant_sale(&run), Some(1));

        // 2. Dead Rental Perishable in Shop is auto-sold unless Ante 8 Verdant Leaf or Abstract Joker present.
        let mut shop = Run::new(crate::RunConfig::new("DEADRP1"));
        shop.phase = Phase::Shop;
        shop.ante = 4;
        let mut dead_rp = Joker::new(J::Banner, 1);
        dead_rp.rental = true;
        dead_rp.perishable = true;
        dead_rp.perish_tally = 0;
        dead_rp.debuffed = true;
        shop.jokers = vec![dead_rp];
        assert_eq!(dead_rental_perishable_sale(&shop), Some(0));
        shop.ante = 8;
        shop.boss = Boss::VerdantLeaf;
        assert_eq!(dead_rental_perishable_sale(&shop), None);
        shop.ante = 4;
        shop.jokers.push(Joker::new(J::AbstractJoker, 2));
        assert_eq!(dead_rental_perishable_sale(&shop), None);
    }

    #[test]
    fn winning_keep_promotes_slot0_and_purple_seal_discards_first() {
        use crate::card::{Enhancement, Rank, Seal, Suit};

        let mut run = Run::new(crate::RunConfig::new("SEALKEEP1"));
        crate::env::apply(&mut run, crate::env::MoveKind::SelectBlind, 0).unwrap();
        // Hand: Pair of Aces (pos 0, 1) + 2..7 with Blue Seal at pos 2 (Gold at pos 3) and Purple Seal at pos 4.
        let ranks = [
            Rank::Ace, Rank::Ace, Rank::King, Rank::Queen,
            Rank::Nine, Rank::Seven, Rank::Four, Rank::Two,
        ];
        for (i, &r) in ranks.iter().enumerate() {
            let c = run.card_mut(run.hand[i]);
            c.rank = r;
            c.suit = if i % 2 == 0 { Suit::Spades } else { Suit::Hearts };
            c.enhancement = Enhancement::None;
            c.seal = Seal::None;
        }
        run.card_mut(run.hand[2]).seal = Seal::Blue;
        run.card_mut(run.hand[3]).enhancement = Enhancement::Gold;
        run.card_mut(run.hand[4]).seal = Seal::Purple;
        // Set remaining chips low so Pair of Aces (pos 0,1) clears blind without touching pos 2/3/4.
        run.round_chips = run.blind.as_ref().unwrap().chips - 40.0;
        let pc = play_candidates(&run, 11);
        assert!(!pc.is_empty());
        assert_eq!(
            pc[0].mask & ((1u64 << 2) | (1u64 << 3) | (1u64 << 4)),
            0,
            "Slot 0 winning-keep candidate must preserve Blue Seal, Gold Card, and Purple Seal"
        );
        // Discard candidates must offer throwing Purple Seal (pos 4) at slot 0 while protecting pos 2 (Blue) & 3 (Gold).
        let dc = discard_candidates(&run, 11);
        assert!(!dc.is_empty());
        assert_ne!(dc[0].mask & (1u64 << 4), 0, "Slot 0 discard must throw Purple Seal when consumable room is open");
        assert_eq!(dc[0].mask & ((1u64 << 2) | (1u64 << 3)), 0, "Smart discard must protect Blue Seal and Gold Card");
    }

    #[test]
    fn blackboard_square_and_obelisk_candidates_prevent_joker_sabotage() {
        use crate::card::{Enhancement, Rank, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;
        use crate::poker::HandType;

        // 1. Blackboard: 6 Spades/Clubs + 2 red Hearts -> Slot 0 splashes both Hearts to trigger x3 Mult!
        let mut bb = Run::new(crate::RunConfig::new("BBOARD1"));
        bb.jokers = vec![Joker::new(J::Blackboard, 1)];
        crate::env::apply(&mut bb, crate::env::MoveKind::SelectBlind, 0).unwrap();
        let ranks = [
            Rank::Ace, Rank::Ace, Rank::Nine, Rank::Seven,
            Rank::Five, Rank::Four, Rank::Three, Rank::Two,
        ];
        for (i, &r) in ranks.iter().enumerate() {
            let c = bb.card_mut(bb.hand[i]);
            c.rank = r;
            c.suit = if i >= 6 { Suit::Hearts } else { Suit::Spades };
            c.enhancement = Enhancement::None;
        }
        let pc_bb = play_candidates(&bb, 3);
        assert!(!pc_bb.is_empty());
        assert_eq!(
            pc_bb[0].mask & ((1u64 << 6) | (1u64 << 7)),
            (1u64 << 6) | (1u64 << 7),
            "Blackboard Slot 0 must play both red cards so remaining hand is all Spades/Clubs (x3 Mult)"
        );

        // 2. Square Joker: Pair of Kings + trash -> Slot 0 pads to exact 4 cards!
        let mut sq = Run::new(crate::RunConfig::new("SQUARE1"));
        sq.jokers = vec![Joker::new(J::SquareJoker, 1)];
        crate::env::apply(&mut sq, crate::env::MoveKind::SelectBlind, 0).unwrap();
        let sranks = [
            Rank::King, Rank::King, Rank::Ten, Rank::Eight,
            Rank::Six, Rank::Five, Rank::Three, Rank::Two,
        ];
        for (i, &r) in sranks.iter().enumerate() {
            let c = sq.card_mut(sq.hand[i]);
            c.rank = r;
            c.suit = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][i % 4];
            c.enhancement = Enhancement::None;
        }
        let pc_sq = play_candidates(&sq, 5);
        assert!(!pc_sq.is_empty());
        assert_eq!(pc_sq[0].mask.count_ones(), 4, "Square Joker Slot 0 must pad Pair to exact 4 cards");

        // 3. Scaled Obelisk (x2.0): Pair is most-played (10), High Card is 2, non-clearing hand -> Slot 0 avoids Pair!
        let mut ob = Run::new(crate::RunConfig::new("OBELISK1"));
        let mut ob_j = Joker::new(J::Obelisk, 1);
        ob_j.x_mult = 2.0;
        ob.jokers = vec![ob_j];
        ob.hand_levels.hands[HandType::Pair as usize].played = 10;
        ob.hand_levels.hands[HandType::HighCard as usize].played = 2;
        ob.hand_levels.hands[HandType::TwoPair as usize].played = 2;
        crate::env::apply(&mut ob, crate::env::MoveKind::SelectBlind, 0).unwrap();
        ob.blind.as_mut().unwrap().chips = 1_000_000.0; // non-clearing early hand
        for (i, &r) in sranks.iter().enumerate() {
            let c = ob.card_mut(ob.hand[i]);
            c.rank = r;
            c.suit = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][i % 4];
            c.enhancement = Enhancement::None;
        }
        let pc_ob = play_candidates(&ob, 9);
        assert!(!pc_ob.is_empty());
        assert_ne!(
            pc_ob[0].score.hand,
            HandType::Pair,
            "Scaled Obelisk Slot 0 must avoid resetting on most-played hand when non-clearing"
        );
    }

    #[test]
    fn ride_the_bus_and_burnt_dna_candidates_protect_scalers() {
        use crate::card::{Enhancement, Rank, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        // 1. Ride the Bus (+10 Mult): Pair of Kings scores slightly more than Pair of 10s,
        //    but Slot 0 must pick the non-face Pair of 10s so Ride the Bus never resets!
        let mut bus = Run::new(crate::RunConfig::new("RIDEBUS1"));
        let mut bj = Joker::new(J::RideTheBus, 1);
        bj.mult = 10.0;
        bus.jokers = vec![bj];
        crate::env::apply(&mut bus, crate::env::MoveKind::SelectBlind, 0).unwrap();
        bus.blind.as_mut().unwrap().chips = 1_000_000.0;
        let ranks = [
            Rank::King, Rank::King, Rank::Ten, Rank::Ten,
            Rank::Seven, Rank::Five, Rank::Three, Rank::Two,
        ];
        for (i, &r) in ranks.iter().enumerate() {
            let c = bus.card_mut(bus.hand[i]);
            c.rank = r;
            c.suit = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][i % 4];
            c.enhancement = Enhancement::None;
        }
        let pc_bus = play_candidates(&bus, 7);
        assert!(!pc_bus.is_empty());
        assert!(
            !pc_bus[0].score.scoring.iter().any(|&cid| bus.card(cid).is_face(false)),
            "Ride the Bus Slot 0 must avoid playing a scoring face card on an early hand"
        );

        // 2. Objective swap_keep_bonus protects higher-rarity, scaled, and copy jokers over plain fillers.
        assert!(swap_keep_bonus(&Joker::new(J::Hologram, 1)) > swap_keep_bonus(&Joker::new(J::Joker, 2)));
        let mut scaled_bus = Joker::new(J::RideTheBus, 1);
        scaled_bus.mult = 12.0;
        assert!(swap_keep_bonus(&scaled_bus) > swap_keep_bonus(&Joker::new(J::GoldenJoker, 2)));
        assert!(swap_keep_bonus(&Joker::new(J::Blueprint, 1)) > swap_keep_bonus(&Joker::new(J::GoldenJoker, 2)));

        // 3. Burnt Joker first-discard candidate surfaces at Slot 0 when >= 2 discards remain.
        let mut burnt = Run::new(crate::RunConfig::new("BURNT01"));
        burnt.jokers = vec![Joker::new(J::BurntJoker, 1)];
        burnt.hand_levels.level_up(crate::poker::HandType::Pair, 6);
        crate::env::apply(&mut burnt, crate::env::MoveKind::SelectBlind, 0).unwrap();
        for (i, &r) in ranks.iter().enumerate() {
            let c = burnt.card_mut(burnt.hand[i]);
            c.rank = r;
            c.suit = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][i % 4];
            c.enhancement = Enhancement::None;
        }
        let dc = discard_candidates(&burnt, 13);
        assert!(!dc.is_empty());
        assert_eq!(
            dc[0].mask.count_ones(),
            2,
            "Burnt Joker must surface leveling the primary Pair at Slot 0 on first discard"
        );
    }

    #[test]
    fn blueprint_and_brainstorm_dynamic_joker_order_beats_static_worth() {
        use crate::card::{Enhancement, Rank, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        // 1. Blueprint with Constellation (x1.1, static worth=7.0) vs Hologram (x4.5, static worth=6.0):
        //    static teacher::joker_order puts Blueprint on Constellation; dynamic best_joker_order_for_play
        //    must move Blueprint onto Hologram (x4.5) for ~4x higher score!
        let mut r = Run::new(crate::RunConfig::new("BPDYN01"));
        let mut con = Joker::new(J::Constellation, 1);
        con.x_mult = 1.1;
        let mut holo = Joker::new(J::Hologram, 2);
        holo.x_mult = 4.5;
        let bp = Joker::new(J::Blueprint, 3);
        r.jokers = vec![bp, con, holo];
        crate::env::apply(&mut r, crate::env::MoveKind::SelectBlind, 0).unwrap();
        let ranks = [
            Rank::Ace, Rank::Ace, Rank::Ten, Rank::Eight,
            Rank::Six, Rank::Five, Rank::Three, Rank::Two,
        ];
        for (i, &rk) in ranks.iter().enumerate() {
            let c = r.card_mut(r.hand[i]);
            c.rank = rk;
            c.suit = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][i % 4];
            c.enhancement = Enhancement::None;
        }
        let mask = 0b11u64; // Pair of Aces
        let raw = best_play_order(&r, mask).0.score;
        let (opt, moves) = best_joker_order_for_play(&r, mask);
        assert!(
            !moves.is_empty() && opt.score > raw * 3.5,
            "Blueprint must dynamically copy Hologram x4.5 over Constellation x1.1: raw={raw}, opt={}, moves={moves:?}",
            opt.score
        );

        // 2. Brainstorm with Campfire (x1.0) + Red Card (+50 Mult):
        //    static worth puts Campfire in Slot 0 (x1.0 = zero effect); dynamic order must put Red Card in Slot 0!
        let mut r2 = Run::new(crate::RunConfig::new("BSDYN01"));
        let mut cf = Joker::new(J::Campfire, 1);
        cf.x_mult = 1.0;
        let mut rc = Joker::new(J::RedCard, 2);
        rc.mult = 50.0;
        let bs = Joker::new(J::Brainstorm, 3);
        r2.jokers = vec![cf, rc, bs];
        crate::env::apply(&mut r2, crate::env::MoveKind::SelectBlind, 0).unwrap();
        for (i, &rk) in ranks.iter().enumerate() {
            let c = r2.card_mut(r2.hand[i]);
            c.rank = rk;
            c.suit = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][i % 4];
            c.enhancement = Enhancement::None;
        }
        let raw2 = best_play_order(&r2, mask).0.score;
        let (opt2, moves2) = best_joker_order_for_play(&r2, mask);
        assert!(
            !moves2.is_empty() && opt2.score > raw2 * 1.8,
            "Brainstorm must dynamically copy +50 Red Card over x1.0 Campfire: raw={raw2}, opt={}, moves={moves2:?}",
            opt2.score
        );
    }

    #[test]
    fn baseball_card_raised_fist_steel_and_mouth_hand1_anti_trap() {
        use crate::blinds::{BlindKind, Boss};
        use crate::card::{Enhancement, Rank, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;
        use crate::poker::HandType;

        // 1. Baseball Card + Uncommon (Bull, rarity=2) left of Common (+40 Mult Red Card):
        //    moving Common Red Card left of Uncommon Bull multiplies +40 Mult by 1.5x!
        let mut bb = Run::new(crate::RunConfig::new("BBASE01"));
        bb.money = 50;
        let mut rc = Joker::new(J::RedCard, 1);
        rc.mult = 40.0;
        let bull = Joker::new(J::Bull, 2); // Uncommon (rarity = 2)
        let base_j = Joker::new(J::BaseballCard, 3);
        bb.jokers = vec![bull, rc, base_j];
        crate::env::apply(&mut bb, crate::env::MoveKind::SelectBlind, 0).unwrap();
        let raw_bb = best_play_order(&bb, 0b1u64).0.score;
        let (opt_bb, jmoves) = best_joker_order_for_play(&bb, 0b1u64);
        assert!(
            !jmoves.is_empty() && opt_bb.score > raw_bb * 1.25,
            "Baseball Card must put Common +40 Red Card left of Uncommon Bull: raw={raw_bb}, opt={}",
            opt_bb.score
        );

        // 2. Raised Fist + Steel King left of plain 10 (held in hand):
        //    moving 10 left of Steel King multiplies +20 Raised Fist mult by 1.5x!
        let mut rf = Run::new(crate::RunConfig::new("RFSTL01"));
        rf.jokers = vec![Joker::new(J::RaisedFist, 1)];
        crate::env::apply(&mut rf, crate::env::MoveKind::SelectBlind, 0).unwrap();
        let hand_specs = [
            (Rank::Ace, Enhancement::None),
            (Rank::King, Enhancement::Steel),
            (Rank::Queen, Enhancement::Steel),
            (Rank::Jack, Enhancement::None),
            (Rank::Ten, Enhancement::None),
        ];
        rf.hand.truncate(5);
        for (i, &(rk, enh)) in hand_specs.iter().enumerate() {
            let c = rf.card_mut(rf.hand[i]);
            c.rank = rk;
            c.suit = Suit::Spades;
            c.enhancement = enh;
        }
        let raw_rf = crate::bots::preview(&rf, 0b1u64).score;
        let (opt_rf, cmoves, _) = best_play_order(&rf, 0b1u64);
        assert!(
            !cmoves.is_empty() && opt_rf.score > raw_rf * 1.5,
            "Raised Fist must move lowest card (10) left of Steel cards: raw={raw_rf}, opt={}",
            opt_rf.score
        );

        // 3. The Mouth Hand 1: Lv3 Pair build offered a higher-scoring 1-off Full House + repeatable Pair:
        //    keeps highest-scoring Full House at Slot 0 and surfaces repeatable Pair at Slot 1.
        let mut mo = Run::new(crate::RunConfig::new("MOUTH01"));
        mo.hand_levels.level_up(HandType::Pair, 2);
        mo.hand_levels.hands[HandType::Pair as usize].played = 12;
        crate::env::apply(&mut mo, crate::env::MoveKind::SelectBlind, 0).unwrap();
        mo.force_blind(BlindKind::Boss(Boss::Mouth));
        mo.hands_left = 4;
        mo.hands_played_round = 0;
        mo.blind.as_mut().unwrap().chips = 50_000.0;
        let mranks = [
            Rank::King, Rank::King, Rank::King, Rank::Nine,
            Rank::Nine, Rank::Seven, Rank::Four, Rank::Two,
        ];
        mo.hand.truncate(8);
        for (i, &rk) in mranks.iter().enumerate() {
            let c = mo.card_mut(mo.hand[i]);
            c.rank = rk;
            c.suit = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][i % 4];
            c.enhancement = Enhancement::None;
        }
        let pc_mo = play_candidates(&mo, 17);
        assert!(pc_mo.len() >= 2);
        assert_eq!(
            pc_mo[0].score.hand,
            HandType::FullHouse,
            "The Mouth Hand 1 keeps highest-scoring Full House at Slot 0"
        );
        assert!(
            matches!(pc_mo[1].score.hand, HandType::Pair | HandType::ThreeOfAKind | HandType::TwoPair),
            "The Mouth Hand 1 must surface a repeatable hand right beside Slot 0 at Slot 1: {:?}",
            pc_mo[1].score.hand
        );
    }

    #[test]
    fn mouth_eye_boss_aware_discards_and_mail_in_rebate_surface_cleanly() {
        use crate::blinds::{BlindKind, Boss};
        use crate::card::{Enhancement, Rank, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;
        use crate::poker::HandType;

        // 1. The Mouth locked to Flush with 4 Spades + Pair of Aces (Hearts/Clubs):
        //    must dig strictly for the Flush (keep all 4 Spades), NOT keep the banned Pair of Aces!
        let mut r = Run::new(crate::RunConfig::new("MOUTHD1"));
        crate::env::apply(&mut r, crate::env::MoveKind::SelectBlind, 0).unwrap();
        r.force_blind(BlindKind::Boss(Boss::Mouth));
        r.blind.as_mut().unwrap().mouth_hand = Some(HandType::Flush);
        r.blind.as_mut().unwrap().chips = 50_000.0;
        let specs = [
            (Rank::King, Suit::Spades),
            (Rank::Ten, Suit::Spades),
            (Rank::Seven, Suit::Spades),
            (Rank::Four, Suit::Spades),
            (Rank::Ace, Suit::Hearts),
            (Rank::Ace, Suit::Clubs),
            (Rank::Nine, Suit::Diamonds),
            (Rank::Two, Suit::Hearts),
        ];
        r.hand.truncate(8);
        for (i, &(rk, su)) in specs.iter().enumerate() {
            let c = r.card_mut(r.hand[i]);
            c.rank = rk;
            c.suit = su;
            c.enhancement = Enhancement::None;
        }
        let dc = discard_candidates(&r, 11);
        assert!(!dc.is_empty());
        assert_eq!(dc[0].plan, 1, "The Mouth locked to Flush must prioritize Flush dig (plan=1)");
        assert_eq!(dc[0].mask & 0b1111u64, 0, "Flush dig must keep all 4 Spades");

        // 2. The Eye with Flush already played: must NOT offer a Flush dig (plan=1) when Straight/Kind is legal.
        let mut eye = r.clone();
        eye.force_blind(BlindKind::Boss(Boss::Eye));
        eye.blind.as_mut().unwrap().eye_hands.insert(HandType::Flush);
        eye.blind.as_mut().unwrap().eye_hands.insert(HandType::StraightFlush);
        let dc_eye = discard_candidates(&eye, 13);
        assert!(
            dc_eye.iter().all(|d| d.plan != 1),
            "The Eye with Flush+StraightFlush already played must not suggest Flush digs"
        );

        // 3. Mail-In Rebate ($5/card): must surface a discard throwing visible matching-rank card.
        let mut mr = Run::new(crate::RunConfig::new("MAIL01"));
        mr.jokers = vec![Joker::new(J::MailInRebate, 1)];
        mr.mail_rank = Rank::Seven;
        crate::env::apply(&mut mr, crate::env::MoveKind::SelectBlind, 0).unwrap();
        mr.blind.as_mut().unwrap().chips = 50_000.0;
        for (i, &(rk, su)) in specs.iter().enumerate() {
            let c = mr.card_mut(mr.hand[i]);
            c.rank = rk;
            c.suit = su;
            c.enhancement = Enhancement::None;
        }
        let dc_mr = discard_candidates(&mr, 19);
        assert!(
            dc_mr.iter().any(|d| (d.mask >> 2) & 1 == 1),
            "Mail-In Rebate must surface a discard throwing the matching Seven (pos 2)"
        );
    }

    #[test]
    fn round7_shortcut_stone_shoot_the_moon_hit_the_road_and_five_of_a_kind() {
        use crate::card::{Edition, Enhancement, Rank, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;
        use crate::poker::HandType;

        // 1. Five of a Kind unlocked natively in shape_candidates (no teacher::on("five-kind") needed!).
        let mut f5 = Run::new(crate::RunConfig::new("FIVEK01"));
        crate::env::apply(&mut f5, crate::env::MoveKind::SelectBlind, 0).unwrap();
        for i in 0..5 {
            let c = f5.card_mut(f5.hand[i]);
            c.rank = Rank::King;
            c.suit = Suit::ALL[i % 4];
            c.enhancement = Enhancement::None;
        }
        let pc5 = play_candidates(&f5, 3);
        assert_eq!(pc5[0].score.hand, HandType::FiveOfAKind, "Five of a Kind must surface natively at Slot 0");

        // 2. Stone cards pad Pair to add +150 Chips in play_candidates.
        let mut st = Run::new(crate::RunConfig::new("STONE01"));
        crate::env::apply(&mut st, crate::env::MoveKind::SelectBlind, 0).unwrap();
        for (i, &(rk, enh)) in [
            (Rank::Ace, Enhancement::None),
            (Rank::Ace, Enhancement::None),
            (Rank::Two, Enhancement::Stone),
            (Rank::Three, Enhancement::Stone),
            (Rank::Four, Enhancement::Stone),
            (Rank::Nine, Enhancement::None),
            (Rank::Seven, Enhancement::None),
            (Rank::Five, Enhancement::None),
        ]
        .iter()
        .enumerate()
        {
            let c = st.card_mut(st.hand[i]);
            c.rank = rk;
            c.suit = Suit::ALL[i % 4];
            c.enhancement = enh;
        }
        let pc_st = play_candidates(&st, 5);
        assert_eq!(pc_st[0].mask.count_ones(), 5, "Stone cards must pad Pair to 5 cards for +150 Chips");

        // 3. Flush card-value pick includes Polychrome 2 of Hearts over plain 10 of Hearts!
        let mut fl = Run::new(crate::RunConfig::new("FLVAL01"));
        crate::env::apply(&mut fl, crate::env::MoveKind::SelectBlind, 0).unwrap();
        for (i, &(rk, ed)) in [
            (Rank::Ace, Edition::None),
            (Rank::King, Edition::None),
            (Rank::Queen, Edition::None),
            (Rank::Jack, Edition::None),
            (Rank::Eight, Edition::None),
            (Rank::Two, Edition::Polychrome),
            (Rank::Nine, Edition::None),
            (Rank::Three, Edition::None),
        ]
        .iter()
        .enumerate()
        {
            let c = fl.card_mut(fl.hand[i]);
            c.rank = rk;
            c.suit = if i < 6 { Suit::Hearts } else { Suit::Clubs };
            c.edition = ed;
            c.enhancement = Enhancement::None;
        }
        let pc_fl = play_candidates(&fl, 7);
        assert_ne!(
            pc_fl[0].mask & (1u64 << 5),
            0,
            "Flush candidate must include Polychrome 2 of Hearts (pos 5) over plain 10"
        );

        // 4. Shoot the Moon protects Queens in worth_holding, and Shortcut digs for gapped straights.
        let mut sc = Run::new(crate::RunConfig::new("SHORT01"));
        sc.jokers = vec![Joker::new(J::Shortcut, 1), Joker::new(J::HitTheRoad, 2)];
        crate::env::apply(&mut sc, crate::env::MoveKind::SelectBlind, 0).unwrap();
        sc.blind.as_mut().unwrap().chips = 50_000.0;
        for (i, &rk) in [
            Rank::King, Rank::Jack, Rank::Nine, Rank::Seven,
            Rank::Three, Rank::Three, Rank::Two, Rank::Two,
        ]
        .iter()
        .enumerate()
        {
            let c = sc.card_mut(sc.hand[i]);
            c.rank = rk;
            c.suit = Suit::ALL[i % 4];
            c.enhancement = Enhancement::None;
        }
        let dc_sc = discard_candidates(&sc, 11);
        assert!(dc_sc.iter().any(|d| d.plan == 4), "Shortcut must surface gapped-straight dig (plan=4)");
        assert!(dc_sc.iter().any(|d| (d.mask >> 1) & 1 == 1), "Hit the Road must surface discarding Jack (pos 1)");
    }

    #[test]
    fn round7b_dagger_obelisk_luchador_baron_flower_pot_faceless_and_celestial() {
        use crate::blinds::Boss;
        use crate::card::{Enhancement, Rank, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;
        use crate::poker::HandType;

        // 1. Ceremonial Dagger (+30 Mult) moves left of xMult (Cavendish x3) during Play for big score gain!
        let mut dg = Run::new(crate::RunConfig::new("DAGGER1"));
        let mut dagger = Joker::new(J::CeremonialDagger, 1);
        dagger.mult = 30.0;
        let cav = Joker::new(J::Cavendish, 2);
        dg.jokers = vec![cav, dagger]; // Cavendish left, Dagger right (the between-round safe order)
        crate::env::apply(&mut dg, crate::env::MoveKind::SelectBlind, 0).unwrap();
        assert!(joker_order_matters(&dg), "Ceremonial Dagger + xMult must trigger joker_order_matters");
        let base_s = crate::bots::preview(&dg, 1u64).score;
        let (opt_s, jmoves) = best_joker_order_for_play(&dg, 1u64);
        assert!(!jmoves.is_empty() && opt_s.score > base_s * 1.5, "Moving Dagger left of Cavendish must multiply its +30 Mult by x3");

        // 2. Baron + Shoot the Moon held-card ordering: move held Queen left of held King!
        let mut br = Run::new(crate::RunConfig::new("BARON01"));
        br.jokers = vec![Joker::new(J::Baron, 1), Joker::new(J::ShootTheMoon, 2)];
        crate::env::apply(&mut br, crate::env::MoveKind::SelectBlind, 0).unwrap();
        for (i, &rk) in [Rank::Ace, Rank::King, Rank::Queen, Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Six]
            .iter()
            .enumerate()
        {
            let c = br.card_mut(br.hand[i]);
            c.rank = rk;
            c.suit = Suit::ALL[i % 4];
            c.enhancement = Enhancement::None;
        }
        assert!(play_order_matters(&br, 1u64), "Shoot the Moon + Baron held King must trigger play_order_matters");
        let base_br = crate::bots::preview(&br, 1u64).score;
        let (opt_br, cmoves, _) = best_play_order(&br, 1u64);
        assert!(!cmoves.is_empty() && opt_br.score > base_br, "Moving held Queen left of held King must boost score under Baron");

        // 3. Scaled Obelisk blind-clearing anti-reset: when Pair (most-played) and High Card both clear,
        //    promote High Card to Slot 0 so Obelisk does NOT reset!
        let mut ob = Run::new(crate::RunConfig::new("OBEL001"));
        let mut ob_j = Joker::new(J::Obelisk, 1);
        ob_j.x_mult = 3.0;
        let mut flat = Joker::new(J::Joker, 2);
        flat.mult = 40.0;
        ob.jokers = vec![flat, ob_j];
        ob.hand_levels.hands[HandType::Pair as usize].played = 10;
        ob.hand_levels.hands[HandType::HighCard as usize].played = 2;
        crate::env::apply(&mut ob, crate::env::MoveKind::SelectBlind, 0).unwrap();
        ob.blind.as_mut().unwrap().chips = 300.0;
        for (i, &rk) in [Rank::King, Rank::King, Rank::Ace, Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Seven]
            .iter()
            .enumerate()
        {
            let c = ob.card_mut(ob.hand[i]);
            c.rank = rk;
            c.suit = Suit::ALL[i % 4];
            c.enhancement = Enhancement::None;
        }
        let pc_ob = play_candidates(&ob, 9);
        assert_ne!(
            pc_ob[0].score.hand,
            HandType::Pair,
            "Scaled Obelisk must not reset on a clearing hand when a non-resetting clearing play exists"
        );

        // 4. smart_luchador_sale disables The Wall when current hand falls short.
        let mut lu = Run::new(crate::RunConfig::new("LUCHA01"));
        lu.boss = Boss::Wall;
        lu.slots = [
            crate::blinds::SlotState::Defeated,
            crate::blinds::SlotState::Defeated,
            crate::blinds::SlotState::Select,
        ];
        lu.jokers = vec![Joker::new(J::Luchador, 1)];
        crate::env::apply(&mut lu, crate::env::MoveKind::SelectBlind, 0).unwrap();
        assert_eq!(smart_luchador_sale(&lu), Some(0), "Luchador must auto-sell to slash The Wall when hand falls short");

        // 5. Faceless Joker forces 3 face cards into discard candidate even when 5 low cards exist!
        let mut fc = Run::new(crate::RunConfig::new("FACE001"));
        fc.jokers = vec![Joker::new(J::FacelessJoker, 1)];
        crate::env::apply(&mut fc, crate::env::MoveKind::SelectBlind, 0).unwrap();
        fc.blind.as_mut().unwrap().chips = 50_000.0;
        for (i, &rk) in [
            Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Six,
            Rank::Jack, Rank::Queen, Rank::King,
        ]
        .iter()
        .enumerate()
        {
            let c = fc.card_mut(fc.hand[i]);
            c.rank = rk;
            c.suit = Suit::ALL[i % 4];
            c.enhancement = Enhancement::None;
        }
        let dc_fc = discard_candidates(&fc, 13);
        let face_bits = (1u64 << 5) | (1u64 << 6) | (1u64 << 7);
        assert!(
            dc_fc.iter().any(|d| (d.mask & face_bits) == face_bits),
            "Faceless Joker discard candidate must force-include all 3 face cards (pos 5,6,7)"
        );

        // 6. Flower Pot surfaces 4-suit Two Pair when 4 suits are available!
        let mut fp = Run::new(crate::RunConfig::new("FLOWER1"));
        fp.jokers = vec![Joker::new(J::FlowerPot, 1)];
        crate::env::apply(&mut fp, crate::env::MoveKind::SelectBlind, 0).unwrap();
        for (i, &(rk, su)) in [
            (Rank::King, Suit::Spades),
            (Rank::King, Suit::Hearts),
            (Rank::King, Suit::Spades),
            (Rank::Nine, Suit::Clubs),
            (Rank::Nine, Suit::Diamonds),
            (Rank::Two, Suit::Spades),
            (Rank::Four, Suit::Hearts),
            (Rank::Six, Suit::Clubs),
        ]
        .iter()
        .enumerate()
        {
            let c = fp.card_mut(fp.hand[i]);
            c.rank = rk;
            c.suit = su;
            c.enhancement = Enhancement::None;
        }
        let pc_fp = play_candidates(&fp, 17);
        assert!(pc_fp[0].score.mult >= 6.0, "Flower Pot must surface 4-suit Two Pair triggering x3 Mult");

        // 7. High Card best card_value: Glass 10 beats plain Ace!
        let mut hc = Run::new(crate::RunConfig::new("HIGHC01"));
        crate::env::apply(&mut hc, crate::env::MoveKind::SelectBlind, 0).unwrap();
        for (i, &(rk, enh)) in [
            (Rank::Ace, Enhancement::None),
            (Rank::Ten, Enhancement::Glass),
            (Rank::Eight, Enhancement::None),
            (Rank::Five, Enhancement::None),
            (Rank::Three, Enhancement::None),
            (Rank::Two, Enhancement::None),
            (Rank::Queen, Enhancement::None),
            (Rank::Seven, Enhancement::None),
        ]
        .iter()
        .enumerate()
        {
            let c = hc.card_mut(hc.hand[i]);
            c.rank = rk;
            c.suit = Suit::ALL[i % 4];
            c.enhancement = enh;
        }
        let pc_hc = play_candidates(&hc, 19);
        assert_eq!(pc_hc[0].mask, 1u64 << 1, "Glass 10 High Card must surface above plain Ace");
    }

    #[test]
    fn round8_buffoon_free_cash_invisible_auto_sell_tiered_blue_seal_and_obelisk_filter() {
        use crate::card::{Enhancement, Rank, Seal, Suit};
        use crate::content::{PackKind, BOOSTERS};
        use crate::env::{learner_kinds_full, run_auto_premoves, Action, MoveKind};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;
        use crate::packs::{OpenPack, PackCard};
        use crate::poker::HandType;

        // 1. Buffoon Pack with open joker slot + non-Eternal non-Rental joker disables PackSkip (free cash!).
        let mut bp = Run::new(crate::RunConfig::new("BUFF001"));
        bp.phase = Phase::Pack;
        let buff_id = BOOSTERS
            .iter()
            .position(|b| b.kind == PackKind::Buffoon)
            .unwrap() as u8;
        bp.pack = Some(OpenPack {
            booster: buff_id,
            choices_left: 1,
            cards: vec![PackCard::Joker(Joker::new(J::Joker, 99))],
            return_to: Phase::Shop,
        });
        let kinds_open = learner_kinds_full(&bp, true, true, true);
        assert!(kinds_open[MoveKind::PackChoose as usize]);
        assert!(!kinds_open[MoveKind::PackSkip as usize], "Buffoon pack with open slot + free-cash joker must disable PackSkip");
        // With Red Card or all-Eternal jokers, PackSkip MUST remain legal!
        bp.jokers.push(Joker::new(J::RedCard, 1));
        assert!(learner_kinds_full(&bp, true, true, true)[MoveKind::PackSkip as usize]);
        bp.jokers.clear();
        let mut et = Joker::new(J::Joker, 100);
        et.eternal = true;
        bp.pack.as_mut().unwrap().cards = vec![PackCard::Joker(et)];
        assert!(learner_kinds_full(&bp, true, true, true)[MoveKind::PackSkip as usize]);

        // 2. Ready Invisible Joker (counter >= 2) auto-sells on LeaveShop premove to duplicate!
        let mut inv_run = Run::new(crate::RunConfig::new("INVIS01"));
        inv_run.phase = Phase::Shop;
        let mut inv = Joker::new(J::InvisibleJoker, 1);
        inv.counter = 2;
        let bp_j = Joker::new(J::Blueprint, 2);
        inv_run.jokers = vec![inv, bp_j];
        let mut sold_inv = false;
        let _ = run_auto_premoves(&mut inv_run, Action::LeaveShop, |r, mk, ma| {
            if mk == MoveKind::SellJoker {
                sold_inv = true;
            }
            crate::env::apply(r, mk, ma).is_ok()
        });
        assert!(sold_inv, "Ready Invisible Joker (2/2) must auto-sell on LeaveShop");
        assert_eq!(inv_run.jokers.len(), 2, "Duplicated Blueprint replaces Invisible Joker");
        assert!(inv_run.jokers.iter().all(|j| j.kind == J::Blueprint));

        // 3. Tiered protect: when a Shoot-the-Moon Queen is needed to clear, fallback tier STILL keeps Blue Seal!
        let mut bs = Run::new(crate::RunConfig::new("BLUESL1"));
        let mut flat = Joker::new(J::Joker, 1);
        flat.mult = 40.0;
        bs.jokers = vec![flat, Joker::new(J::ShootTheMoon, 2)];
        crate::env::apply(&mut bs, MoveKind::SelectBlind, 0).unwrap();
        bs.blind.as_mut().unwrap().chips = 350.0;
        for (i, &(rk, seal)) in [
            (Rank::Queen, Seal::None),
            (Rank::Queen, Seal::None),
            (Rank::Three, Seal::Blue),
            (Rank::Two, Seal::None),
            (Rank::Four, Seal::None),
            (Rank::Six, Seal::None),
            (Rank::Seven, Seal::None),
            (Rank::Nine, Seal::None),
        ]
        .iter()
        .enumerate()
        {
            let c = bs.card_mut(bs.hand[i]);
            c.rank = rk;
            c.suit = Suit::ALL[i % 4];
            c.enhancement = Enhancement::None;
            c.seal = seal;
        }
        let pc_bs = play_candidates(&bs, 23);
        assert_eq!(
            pc_bs[0].mask & (1u64 << 2),
            0,
            "Tiered protect must keep Blue Seal (pos 2) even when Queens are played to clear"
        );

        // 4. Obelisk blind-clearing filter drops ALL resetting plays from PLAY_CANDS!
        let mut ob = Run::new(crate::RunConfig::new("OBEL002"));
        let mut ob_j = Joker::new(J::Obelisk, 1);
        ob_j.x_mult = 3.0;
        let mut flat2 = Joker::new(J::Joker, 2);
        flat2.mult = 40.0;
        ob.jokers = vec![flat2, ob_j];
        ob.hand_levels.hands[HandType::Pair as usize].played = 10;
        ob.hand_levels.hands[HandType::HighCard as usize].played = 2;
        crate::env::apply(&mut ob, MoveKind::SelectBlind, 0).unwrap();
        ob.blind.as_mut().unwrap().chips = 300.0;
        for (i, &rk) in [Rank::King, Rank::King, Rank::Ace, Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Seven]
            .iter()
            .enumerate()
        {
            let c = ob.card_mut(ob.hand[i]);
            c.rank = rk;
            c.suit = Suit::ALL[i % 4];
            c.enhancement = Enhancement::None;
        }
        let pc_ob = play_candidates(&ob, 29);
        assert!(
            pc_ob.iter().all(|c| c.score.hand != HandType::Pair),
            "Obelisk clearing filter must drop resetting Pair plays from all PLAY_CANDS slots"
        );
    }

    #[test]
    fn round9_card_xmult_and_baseball_copy_ordering() {
        use crate::card::{Edition, Enhancement, Rank, Suit};
        use crate::env::MoveKind;
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        // 1. Smiley Face (+5 Mult on face card) must move left of Photograph (x2 on first face card).
        let mut r1 = Run::new(crate::RunConfig::new("ORD9A1"));
        r1.jokers = vec![
            Joker::new(J::RiffRaff, 1),
            Joker::new(J::Photograph, 2),
            Joker::new(J::SmileyFace, 3),
            Joker::new(J::CrazyJoker, 4),
        ];
        crate::env::apply(&mut r1, MoveKind::SelectBlind, 0).unwrap();
        {
            let c = r1.card_mut(r1.hand[0]);
            c.rank = Rank::King;
            c.suit = Suit::Hearts;
            c.enhancement = Enhancement::None;
        }
        assert!(joker_order_matters(&r1));
        let base1 = crate::bots::preview(&r1, 1u64).score;
        let (opt1, moves1) = best_joker_order_for_play(&r1, 1u64);
        assert!(
            opt1.score > base1 && !moves1.is_empty(),
            "Smiley Face must move left of Photograph: base={base1}, opt={}",
            opt1.score
        );

        // 2. Holographic Brainstorm copying Baseball Card must move left of Uncommon Spare Trousers!
        let mut r2 = Run::new(crate::RunConfig::new("ORD9B1"));
        let mut st = Joker::new(J::SpareTrousers, 2);
        st.mult = 20.0;
        let mut bs = Joker::new(J::Brainstorm, 3);
        bs.edition = Edition::Holographic;
        r2.jokers = vec![
            Joker::new(J::BaseballCard, 1),
            st,
            bs,
            Joker::new(J::JokerStencil, 4),
        ];
        crate::env::apply(&mut r2, MoveKind::SelectBlind, 0).unwrap();
        let base2 = crate::bots::preview(&r2, 1u64).score;
        let (opt2, moves2) = best_joker_order_for_play(&r2, 1u64);
        assert!(
            opt2.score > base2 && !moves2.is_empty(),
            "Holo Brainstorm + Baseball Card must move left of Spare Trousers: base={base2}, opt={}",
            opt2.score
        );

        // 3. Blueprint copying Uncommon Bootstraps alongside Uncommon Bull + Baseball Card:
        //    [Blueprint, Bootstraps] must sit left of Bull so Blueprint's copied +Mult gets Bull's x1.5!
        let mut r3 = Run::new(crate::RunConfig::new("ORD9C1"));
        r3.money = 50;
        r3.jokers = vec![
            Joker::new(J::EvenSteven, 1),
            Joker::new(J::Bull, 2),
            Joker::new(J::Blueprint, 3),
            Joker::new(J::Bootstraps, 4),
            Joker::new(J::BaseballCard, 5),
        ];
        crate::env::apply(&mut r3, MoveKind::SelectBlind, 0).unwrap();
        let base3 = crate::bots::preview(&r3, 1u64).score;
        let (opt3, moves3) = best_joker_order_for_play(&r3, 1u64);
        assert!(
            opt3.score > base3 && !moves3.is_empty(),
            "Blueprint + Bootstraps must move left of Bull under Baseball Card: base={base3}, opt={}",
            opt3.score
        );
    }

    #[test]
    fn round11_chad_gold_seal_and_suit_dig_and_bus_and_cola_and_blue_seal() {
        use crate::card::{Enhancement, Rank, Seal, Suit};
        use crate::env::MoveKind;
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        let set_hand = |r: &mut Run, specs: &[(Rank, Suit, Seal, Enhancement)]| {
            r.hand.truncate(specs.len());
            for (i, &(rank, suit, seal, enh)) in specs.iter().enumerate() {
                let c = r.card_mut(r.hand[i]);
                c.rank = rank;
                c.suit = suit;
                c.original_suit = suit;
                c.seal = seal;
                c.enhancement = enh;
                c.face_down = false;
                c.debuffed = false;
            }
        };

        // 1. Hanging Chad moves a Gold Seal 10 to slot 0 of a Straight (A, K, Q, J, 10) for $9 instead of $3!
        let mut r1 = Run::new(crate::RunConfig::new("R11CHAD"));
        r1.jokers = vec![Joker::new(J::HangingChad, 1)];
        crate::env::apply(&mut r1, MoveKind::SelectBlind, 0).unwrap();
        set_hand(
            &mut r1,
            &[
                (Rank::Ace, Suit::Spades, Seal::None, Enhancement::None),
                (Rank::King, Suit::Hearts, Seal::None, Enhancement::None),
                (Rank::Queen, Suit::Clubs, Seal::None, Enhancement::None),
                (Rank::Jack, Suit::Diamonds, Seal::None, Enhancement::None),
                (Rank::Ten, Suit::Spades, Seal::Gold, Enhancement::None),
            ],
        );
        let gold_id = r1.hand[4];
        let mask5 = 0b11111u64;
        let (hs, moves, _) = best_play_order(&r1, mask5);
        assert!(
            !moves.is_empty() && hs.scoring.first() == Some(&gold_id),
            "Hanging Chad must move Gold Seal 10 to scoring[0]: moves={moves:?}, scoring={:?}",
            hs.scoring
        );

        // 2. Suit-joker 2-card flush digging (Ancient Joker / Arrowhead): even with only 2 Spades in hand,
        //    discard_candidates must include a Flush(Spades) digging candidate.
        let mut r2 = Run::new(crate::RunConfig::new("R11SUIT"));
        r2.jokers = vec![Joker::new(J::Arrowhead, 1)];
        crate::env::apply(&mut r2, MoveKind::SelectBlind, 0).unwrap();
        set_hand(
            &mut r2,
            &[
                (Rank::Ace, Suit::Spades, Seal::None, Enhancement::None),
                (Rank::Nine, Suit::Spades, Seal::None, Enhancement::None),
                (Rank::King, Suit::Hearts, Seal::None, Enhancement::None),
                (Rank::Queen, Suit::Hearts, Seal::None, Enhancement::None),
                (Rank::Seven, Suit::Clubs, Seal::None, Enhancement::None),
                (Rank::Five, Suit::Clubs, Seal::None, Enhancement::None),
                (Rank::Four, Suit::Diamonds, Seal::None, Enhancement::None),
                (Rank::Two, Suit::Diamonds, Seal::None, Enhancement::None),
            ],
        );
        let dc = discard_candidates(&r2, 42);
        assert!(
            dc.iter().any(|d| d.plan == 1 && (d.mask & 0b11) == 0),
            "Arrowhead must generate a Spades flush dig from 2 Spades in hand: {dc:?}"
        );

        // 3. Ride the Bus penalizes face cards so throw_smart throws J/Q/K ahead of 2..9.
        let mut r3 = Run::new(crate::RunConfig::new("R11BUS"));
        r3.jokers = vec![Joker::new(J::RideTheBus, 1)];
        crate::env::apply(&mut r3, MoveKind::SelectBlind, 0).unwrap();
        set_hand(
            &mut r3,
            &[
                (Rank::King, Suit::Spades, Seal::None, Enhancement::None),
                (Rank::Queen, Suit::Hearts, Seal::None, Enhancement::None),
                (Rank::Eight, Suit::Clubs, Seal::None, Enhancement::None),
                (Rank::Five, Suit::Diamonds, Seal::None, Enhancement::None),
                (Rank::Three, Suit::Spades, Seal::None, Enhancement::None),
            ],
        );
        let hand3 = crate::planner::seen(&r3);
        let t3 = crate::planner::throw_smart(&r3, &hand3, 0b11100);
        assert_eq!(t3 & 0b11, 0b11, "Ride the Bus throw must discard King & Queen");
        assert!(
            crate::value::card_value(&r3, r3.hand[0]) < crate::value::card_value(&r3, r3.hand[4]),
            "Under Ride the Bus, King value must be below 3 value"
        );

        // 4. Diet Cola auto-sells cleanly via Env::auto_steps for a Double Tag!
        let mut e4 = crate::env::Env::new(1, 8);
        e4.auto = true;
        e4.run.jokers.push(Joker::new(J::DietCola, 99));
        let tags_before = e4.run.tags.len();
        e4.auto_steps();
        assert!(
            !e4.run.jokers.iter().any(|j| j.kind == J::DietCola),
            "Diet Cola must be auto-sold by Env::auto_steps"
        );
        assert!(
            e4.run.tags.len() > tags_before,
            "Selling Diet Cola must grant a Double Tag"
        );

        // 5. Blue Seal on a clearing hand: drop Blue-Seal-burning candidates when a safe clear exists.
        let mut r5 = Run::new(crate::RunConfig::new("R11BLUE"));
        let mut jm = Joker::new(J::Joker, 1);
        jm.mult = 40.0;
        r5.jokers = vec![jm];
        crate::env::apply(&mut r5, MoveKind::SelectBlind, 0).unwrap();
        set_hand(
            &mut r5,
            &[
                (Rank::Ace, Suit::Spades, Seal::Blue, Enhancement::None),
                (Rank::King, Suit::Hearts, Seal::None, Enhancement::None),
                (Rank::King, Suit::Clubs, Seal::None, Enhancement::None),
                (Rank::Queen, Suit::Diamonds, Seal::None, Enhancement::None),
                (Rank::Nine, Suit::Spades, Seal::None, Enhancement::None),
            ],
        );
        let pc5 = play_candidates(&r5, 7);
        assert!(
            !pc5.is_empty() && pc5.iter().all(|c| (c.mask & 1) == 0),
            "When a safe clearing play keeps Blue Seal (bit 0), no candidate should play Blue Seal: {pc5:?}"
        );
    }

    #[test]
    fn round12_amber_acorn_water_boss_and_trash_pad_dig() {
        use crate::blinds::{BlindKind, Boss};
        use crate::card::{Enhancement, Rank, Seal, Suit};
        use crate::env::MoveKind;
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        let set_hand = |r: &mut Run, specs: &[(Rank, Suit, Seal, Enhancement)]| {
            r.hand.truncate(specs.len());
            for (i, &(rank, suit, seal, enh)) in specs.iter().enumerate() {
                let c = r.card_mut(r.hand[i]);
                c.rank = rank;
                c.suit = suit;
                c.original_suit = suit;
                c.seal = seal;
                c.enhancement = enh;
                c.face_down = false;
                c.debuffed = false;
            }
        };

        // 1. Safe Trash-Padding when discards == 0 & non-clearing: pads Pair of Aces with 3 plain junk cards,
        //    never touching Steel or Blue Seal cards!
        let mut r1 = Run::new(crate::RunConfig::new("R12PAD"));
        r1.ante = 4;
        crate::env::apply(&mut r1, MoveKind::SelectBlind, 0).unwrap();
        r1.discards_left = 0;
        r1.hands_left = 3;
        set_hand(
            &mut r1,
            &[
                (Rank::Ace, Suit::Spades, Seal::None, Enhancement::None),   // bit 0 (Pair)
                (Rank::Ace, Suit::Hearts, Seal::None, Enhancement::None),   // bit 1 (Pair)
                (Rank::Queen, Suit::Clubs, Seal::Blue, Enhancement::None),  // bit 2 (Blue Seal - KEEP!)
                (Rank::King, Suit::Diamonds, Seal::None, Enhancement::Steel), // bit 3 (Steel - KEEP!)
                (Rank::Two, Suit::Clubs, Seal::None, Enhancement::None),    // bit 4 (junk)
                (Rank::Four, Suit::Diamonds, Seal::None, Enhancement::None), // bit 5 (junk)
                (Rank::Seven, Suit::Hearts, Seal::None, Enhancement::None), // bit 6 (junk)
                (Rank::Nine, Suit::Spades, Seal::None, Enhancement::None),  // bit 7 (junk)
            ],
        );
        let pc1 = play_candidates(&r1, 11);
        assert!(pc1.len() >= 2);
        // Slot 0 remains the clean unmodified 2-card Pair; Slot 1 surfaces the 5-card trash-padded Pair
        // keeping Blue Seal (bit 2) and Steel (bit 3) untouched!
        assert_eq!(pc1[0].score.hand, crate::poker::HandType::Pair);
        assert_eq!(pc1[0].mask.count_ones(), 2, "Slot 0 must stay pure unmodified Pair: {:b}", pc1[0].mask);
        assert_eq!(pc1[1].score.hand, crate::poker::HandType::Pair);
        assert_eq!(
            pc1[1].mask.count_ones(),
            5,
            "Slot 1 should surface 5-card trash-padded Pair when discards==0: {:b}",
            pc1[1].mask
        );
        assert_eq!(
            pc1[1].mask & ((1 << 2) | (1 << 3)),
            0,
            "Trash-pad must never burn Blue Seal (bit 2) or Steel (bit 3): {:b}",
            pc1[1].mask
        );

        // 2. Half Joker & The Tooth & Blackboard safety:
        let mut r2 = r1.clone();
        r2.jokers = vec![Joker::new(J::HalfJoker, 1)];
        let pc2 = play_candidates(&r2, 11);
        assert!(
            pc2[0].mask.count_ones() <= 3,
            "Half Joker must never be padded past 3 cards: {:b}",
            pc2[0].mask
        );
        let mut r2b = r1.clone();
        r2b.force_blind(BlindKind::Boss(Boss::Tooth));
        let pc2b = play_candidates(&r2b, 11);
        assert!(
            pc2b.iter().all(|c| c.score.hand != crate::poker::HandType::Pair || c.mask.count_ones() == 2),
            "The Tooth (-$1/card) must never trash-pad Pair: {pc2b:?}"
        );

        // 3. Draw-preserving Dig-Via-Play when discards == 0: 4 Spades + 4 non-Spades trash -> Slot 1 digs trash.
        let mut r3 = Run::new(crate::RunConfig::new("R12DIG"));
        r3.ante = 4;
        crate::env::apply(&mut r3, MoveKind::SelectBlind, 0).unwrap();
        r3.discards_left = 0;
        r3.hands_left = 3;
        set_hand(
            &mut r3,
            &[
                (Rank::Ace, Suit::Spades, Seal::None, Enhancement::None),   // bit 0 (Spade)
                (Rank::King, Suit::Spades, Seal::None, Enhancement::None),  // bit 1 (Spade)
                (Rank::Nine, Suit::Spades, Seal::None, Enhancement::None),  // bit 2 (Spade)
                (Rank::Five, Suit::Spades, Seal::None, Enhancement::None),  // bit 3 (Spade)
                (Rank::Two, Suit::Hearts, Seal::None, Enhancement::None),   // bit 4 (trash)
                (Rank::Three, Suit::Clubs, Seal::None, Enhancement::None),  // bit 5 (trash)
                (Rank::Seven, Suit::Diamonds, Seal::None, Enhancement::None), // bit 6 (trash)
                (Rank::Eight, Suit::Hearts, Seal::None, Enhancement::None), // bit 7 (trash)
            ],
        );
        let pc3 = play_candidates(&r3, 13);
        let spade_bits = 0b0000_1111u64;
        assert!(
            pc3.iter().any(|c| c.mask.count_ones() >= 3 && (c.mask & spade_bits) == 0),
            "Should surface a draw-preserving fake-discard play keeping all 4 Spades: {pc3:?}"
        );

        // 4. Amber Acorn boss_deal_ln models shuffled joker order (xMult left of +Mult lowers boss margin).
        let mut r4 = Run::new(crate::RunConfig::new("R12ACORN"));
        let mut plus = Joker::new(J::AbstractJoker, 1);
        plus.mult = 40.0;
        let mut xm = Joker::new(J::Constellation, 2);
        xm.x_mult = 4.0;
        r4.jokers = vec![plus, xm];
        r4.boss = Boss::Hook;
        let cap_hook = fast_capacity(&r4, 42, 4).unwrap();
        r4.boss = Boss::AmberAcorn;
        let cap_acorn = fast_capacity(&r4, 42, 4).unwrap();
        assert!(
            cap_acorn.margin[1] < cap_hook.margin[1] - 0.05,
            "Amber Acorn should lower boss margin vs Hook: acorn={} hook={}",
            cap_acorn.margin[1],
            cap_hook.margin[1]
        );

        // 5. Water boss_deal_ln sets discards_left = 0 so Banner loses its +Chips in boss preview.
        let mut r5 = Run::new(crate::RunConfig::new("R12WATER"));
        r5.jokers = vec![Joker::new(J::Banner, 1)];
        r5.boss = Boss::Hook;
        let cap_w_hook = fast_capacity(&r5, 99, 4).unwrap();
        r5.boss = Boss::Water;
        let cap_water = fast_capacity(&r5, 99, 4).unwrap();
        assert!(
            cap_water.margin[1] < cap_w_hook.margin[1] - 0.05,
            "The Water should lower Banner boss margin vs Hook: water={} hook={}",
            cap_water.margin[1],
            cap_w_hook.margin[1]
        );
    }

    #[test]
    fn round13_swap_burglar_cardsharp_and_deck_power_dig() {
        use crate::card::{Enhancement, Rank, Seal, Suit};
        use crate::env::MoveKind;
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        // 1. Atomic swap in Ante 6 must keep Burglar (+3 hands) & CardSharp (x3) & MrBones & Blueprint over plain Joker.
        let mut r1 = Run::new(crate::RunConfig::new("R13SWAP"));
        r1.ante = 6;
        r1.jokers = vec![
            Joker::new(J::Burglar, 1),
            Joker::new(J::CardSharp, 2),
            Joker::new(J::MrBones, 3),
            Joker::new(J::Blueprint, 4),
            Joker::new(J::Joker, 5), // slot 4: plain +4 Mult filler
        ];
        let drop1 = best_swap_out_joker(&r1, 77, None);
        assert_eq!(
            drop1,
            Some(4),
            "Atomic swap must sacrifice plain Joker (slot 4), never Burglar/CardSharp/MrBones/Blueprint: {drop1:?}"
        );

        // 2. Deep Deck-Power Dig: when >= 2 Steel/Blue Seal cards remain in deck, discard_candidates surfaces
        //    a max-5 trash discard keeping held Steel/Blue Seal intact.
        let mut r2 = Run::new(crate::RunConfig::new("R13DIG2"));
        crate::env::apply(&mut r2, MoveKind::SelectBlind, 0).unwrap();
        // Put 3 Steel cards in the draw pile
        for &cid in r2.deck.clone().iter().take(3) {
            r2.card_mut(cid).enhancement = Enhancement::Steel;
        }
        // Hand: 1 Blue Seal Ace (keep!) + 1 Steel King (keep!) + 6 plain cards (including a Pair of 4s)
        let specs = [
            (Rank::Ace, Suit::Spades, Seal::Blue, Enhancement::None),
            (Rank::King, Suit::Hearts, Seal::None, Enhancement::Steel),
            (Rank::Four, Suit::Clubs, Seal::None, Enhancement::None),
            (Rank::Four, Suit::Diamonds, Seal::None, Enhancement::None),
            (Rank::Two, Suit::Spades, Seal::None, Enhancement::None),
            (Rank::Seven, Suit::Hearts, Seal::None, Enhancement::None),
            (Rank::Nine, Suit::Clubs, Seal::None, Enhancement::None),
            (Rank::Ten, Suit::Diamonds, Seal::None, Enhancement::None),
        ];
        r2.hand.truncate(specs.len());
        for (i, &(rank, suit, seal, enh)) in specs.iter().enumerate() {
            let c = r2.card_mut(r2.hand[i]);
            c.rank = rank;
            c.suit = suit;
            c.original_suit = suit;
            c.seal = seal;
            c.enhancement = enh;
            c.face_down = false;
            c.debuffed = false;
        }
        let dc2 = discard_candidates(&r2, 55);
        assert!(
            dc2.iter().any(|d| d.mask.count_ones() == 5 && (d.mask & 0b11) == 0),
            "Should surface a 5-card deck-power dig keeping Blue Seal (bit 0) & Steel (bit 1): {dc2:?}"
        );
    }

    #[test]
    fn round14_principled_swap_diet_cola_and_slot0_purity() {
        use crate::card::{Enhancement, Rank, Seal, Suit};
        use crate::content::ConsumableKind;
        use crate::create::Consumable;
        use crate::env::MoveKind;
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        // 1. Multi-hand swap_round_score naturally values CardSharp & Acrobat over plain +4 Joker without tier lists.
        let mut r1 = Run::new(crate::RunConfig::new("R14SWP"));
        r1.jokers = vec![
            Joker::new(J::CardSharp, 1),
            Joker::new(J::Acrobat, 2),
            Joker::new(J::Joker, 3), // plain +4 Mult filler -> must be sacrificed
        ];
        assert_eq!(
            best_swap_out_joker(&r1, 31, None),
            Some(2),
            "Multi-hand swap scoring must keep CardSharp & Acrobat over plain Joker"
        );

        // 2. smart_diet_cola_sale holds off when Temperance or Campfire is present, and sells otherwise.
        let mut r2 = Run::new(crate::RunConfig::new("R14COLA"));
        r2.jokers = vec![Joker::new(J::DietCola, 1)];
        assert_eq!(smart_diet_cola_sale(&r2), Some(0));
        r2.consumables.push(Consumable {
            kind: ConsumableKind::Temperance,
            sort_id: 10,
            edition: crate::card::Edition::None,
            extra_value: 0,
            cost: 3,
            sell_cost: 1,
        });
        assert_eq!(smart_diet_cola_sale(&r2), None, "Hold Diet Cola while Temperance is in hand");
        r2.consumables.clear();
        r2.jokers.push(Joker::new(J::Campfire, 2));
        assert_eq!(smart_diet_cola_sale(&r2), None, "Hold Diet Cola when Campfire is held");

        // 3. Non-clearing early hand: Blue Seal is protected on Slot 0 (>=65% score), while non-seal Steel/Gold
        //    keeps Slot 0 pure and puts the hold-play at Slot 1.
        let mut r3 = Run::new(crate::RunConfig::new("R14SLOT0"));
        r3.ante = 5;
        r3.hand_levels.level_up(crate::poker::HandType::Pair, 3);
        crate::env::apply(&mut r3, MoveKind::SelectBlind, 0).unwrap();
        r3.hands_left = 3;
        r3.blind.as_mut().unwrap().chips = 100_000.0;
        let specs = [
            (Rank::Ace, Suit::Spades, Seal::Blue, Enhancement::None), // bit 0: Blue Seal in Pair of Aces
            (Rank::Ace, Suit::Hearts, Seal::None, Enhancement::None), // bit 1
            (Rank::King, Suit::Clubs, Seal::None, Enhancement::None), // bit 2: Pair of Kings keeps Blue Seal!
            (Rank::King, Suit::Diamonds, Seal::None, Enhancement::None), // bit 3
            (Rank::Seven, Suit::Spades, Seal::None, Enhancement::None),
        ];
        r3.hand.truncate(specs.len());
        for (i, &(rank, suit, seal, enh)) in specs.iter().enumerate() {
            let c = r3.card_mut(r3.hand[i]);
            c.rank = rank;
            c.suit = suit;
            c.original_suit = suit;
            c.seal = seal;
            c.enhancement = enh;
            c.face_down = false;
            c.debuffed = false;
        }
        let pc3 = play_candidates(&r3, 19);
        assert!(pc3.len() >= 2);
        assert_eq!(
            pc3[0].mask & 1,
            0,
            "Blue Seal on non-clearing early hand must be protected on Slot 0 when >=65% Pair of Kings exists: {pc3:?}"
        );
        // Same hand with Gold instead of Blue Seal: Slot 0 stays pure Pair of Aces, Slot 1 holds Gold!
        r3.card_mut(r3.hand[0]).seal = Seal::None;
        r3.card_mut(r3.hand[0]).enhancement = Enhancement::Gold;
        let pc3b = play_candidates(&r3, 19);
        assert!(pc3b.len() >= 2);
        assert_ne!(pc3b[0].mask & 1, 0, "Non-seal Gold card keeps Slot 0 as pure Pair of Aces");
        assert_eq!(pc3b[1].mask & 1, 0, "Slot 1 surfaces the Gold-holding Pair of Kings");
    }
}
