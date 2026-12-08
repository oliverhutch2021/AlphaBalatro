//! A training environment around [`Run`]: moves as (kind, argument) pairs,
//! fresh seeds for every episode, and a random legal move for benchmarks
//! and baselines. Python wraps this (`balatro_meta._engine.VecEnv`).

use bm_rng::SeedSampler;

use crate::blinds::BlindSlot;
use crate::card::SortMode;
use crate::observe::{encode, obs_layout, screen, OBS_LEN};
use crate::state::{Phase, Run, RunConfig};
use crate::tally::{RunEnd, Tally};

/// Move kinds. The argument is:
/// - a hand bitmask for Play and Discard;
/// - `from | to << 8` for MoveCard and MoveJoker;
/// - a slot index for SellJoker, SellConsumable, Buy, BuyAndUse,
///   RedeemVoucher and OpenBooster;
/// - `index | hand mask << 8` for UseConsumable and PackChoose.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MoveKind {
    SelectBlind = 0,
    SkipBlind = 1,
    CashOut = 2,
    LeaveShop = 3,
    SortRank = 4,
    SortSuit = 5,
    Play = 6,
    Discard = 7,
    MoveCard = 8,
    MoveJoker = 9,
    SellJoker = 10,
    Reroll = 11,
    Buy = 12,
    BuyAndUse = 13,
    RedeemVoucher = 14,
    OpenBooster = 15,
    SellConsumable = 16,
    UseConsumable = 17,
    PackChoose = 18,
    PackSkip = 19,
    RerollBoss = 20,
}

pub const N_MOVE_KINDS: usize = 21;

impl MoveKind {
    pub fn from_index(i: i64) -> Option<MoveKind> {
        use MoveKind::*;
        Some(match i {
            0 => SelectBlind,
            1 => SkipBlind,
            2 => CashOut,
            3 => LeaveShop,
            4 => SortRank,
            5 => SortSuit,
            6 => Play,
            7 => Discard,
            8 => MoveCard,
            9 => MoveJoker,
            10 => SellJoker,
            11 => Reroll,
            12 => Buy,
            13 => BuyAndUse,
            14 => RedeemVoucher,
            15 => OpenBooster,
            16 => SellConsumable,
            17 => UseConsumable,
            18 => PackChoose,
            19 => PackSkip,
            20 => RerollBoss,
            _ => return None,
        })
    }
}

/// Strictly typed player move (discriminated union) — replaces untyped bit-packed `(i64, u64)` inside the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    SelectBlind,
    SkipBlind,
    CashOut,
    LeaveShop,
    SortRank,
    SortSuit,
    Play(u64),
    Discard(u64),
    MoveCard { from: usize, to: usize },
    MoveJoker { from: usize, to: usize },
    SellJoker(usize),
    Reroll,
    Buy(usize),
    BuyAndUse(usize),
    RedeemVoucher(usize),
    OpenBooster(usize),
    SellConsumable(usize),
    UseConsumable { slot: usize, hand: u64 },
    PackChoose { slot: usize, hand: u64 },
    PackSkip,
    RerollBoss,
}

impl Action {
    pub fn from_raw(kind: i64, arg: u64) -> Option<Self> {
        let idx = (arg & 0xff) as usize;
        let hi = (arg >> 8) & 0xff;
        Some(match MoveKind::from_index(kind)? {
            MoveKind::SelectBlind => Self::SelectBlind,
            MoveKind::SkipBlind => Self::SkipBlind,
            MoveKind::CashOut => Self::CashOut,
            MoveKind::LeaveShop => Self::LeaveShop,
            MoveKind::SortRank => Self::SortRank,
            MoveKind::SortSuit => Self::SortSuit,
            MoveKind::Play => Self::Play(arg),
            MoveKind::Discard => Self::Discard(arg),
            MoveKind::MoveCard => Self::MoveCard { from: idx, to: hi as usize },
            MoveKind::MoveJoker => Self::MoveJoker { from: idx, to: hi as usize },
            MoveKind::SellJoker => Self::SellJoker(idx),
            MoveKind::Reroll => Self::Reroll,
            MoveKind::Buy => Self::Buy(idx),
            MoveKind::BuyAndUse => Self::BuyAndUse(idx),
            MoveKind::RedeemVoucher => Self::RedeemVoucher(idx),
            MoveKind::OpenBooster => Self::OpenBooster(idx),
            MoveKind::SellConsumable => Self::SellConsumable(idx),
            MoveKind::UseConsumable => Self::UseConsumable { slot: idx, hand: arg >> 8 },
            MoveKind::PackChoose => Self::PackChoose { slot: idx, hand: arg >> 8 },
            MoveKind::PackSkip => Self::PackSkip,
            MoveKind::RerollBoss => Self::RerollBoss,
        })
    }

    pub fn kind(self) -> MoveKind {
        match self {
            Self::SelectBlind => MoveKind::SelectBlind,
            Self::SkipBlind => MoveKind::SkipBlind,
            Self::CashOut => MoveKind::CashOut,
            Self::LeaveShop => MoveKind::LeaveShop,
            Self::SortRank => MoveKind::SortRank,
            Self::SortSuit => MoveKind::SortSuit,
            Self::Play(_) => MoveKind::Play,
            Self::Discard(_) => MoveKind::Discard,
            Self::MoveCard { .. } => MoveKind::MoveCard,
            Self::MoveJoker { .. } => MoveKind::MoveJoker,
            Self::SellJoker(_) => MoveKind::SellJoker,
            Self::Reroll => MoveKind::Reroll,
            Self::Buy(_) => MoveKind::Buy,
            Self::BuyAndUse(_) => MoveKind::BuyAndUse,
            Self::RedeemVoucher(_) => MoveKind::RedeemVoucher,
            Self::OpenBooster(_) => MoveKind::OpenBooster,
            Self::SellConsumable(_) => MoveKind::SellConsumable,
            Self::UseConsumable { .. } => MoveKind::UseConsumable,
            Self::PackChoose { .. } => MoveKind::PackChoose,
            Self::PackSkip => MoveKind::PackSkip,
            Self::RerollBoss => MoveKind::RerollBoss,
        }
    }

    pub fn to_raw(self) -> (MoveKind, u64) {
        let arg = match self {
            Self::SelectBlind
            | Self::SkipBlind
            | Self::CashOut
            | Self::LeaveShop
            | Self::SortRank
            | Self::SortSuit
            | Self::Reroll
            | Self::PackSkip
            | Self::RerollBoss => 0,
            Self::Play(m) | Self::Discard(m) => m,
            Self::MoveCard { from, to } | Self::MoveJoker { from, to } => (from | (to << 8)) as u64,
            Self::SellJoker(i)
            | Self::Buy(i)
            | Self::BuyAndUse(i)
            | Self::RedeemVoucher(i)
            | Self::OpenBooster(i)
            | Self::SellConsumable(i) => i as u64,
            Self::UseConsumable { slot, hand } | Self::PackChoose { slot, hand } => {
                (slot as u64) | (hand << 8)
            }
        };
        (self.kind(), arg)
    }
}

/// Hand positions in a bitmask, ascending.
pub fn mask_positions(mask: u64) -> Vec<usize> {
    (0..64).filter(|i| mask & (1u64 << i) != 0).collect()
}

/// Zero-allocation hand-position decoder into a stack slice.
fn mask_positions_slice(mut mask: u64, buf: &mut [usize; 64]) -> &[usize] {
    let mut n = 0;
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        buf[n] = bit;
        n += 1;
        mask &= mask - 1;
    }
    &buf[..n]
}

/// Apply one move. `Err` if the game refuses it (the run is unchanged). Zero heap allocation.
pub fn apply(run: &mut Run, kind: MoveKind, arg: u64) -> Result<(), crate::Refused> {
    let idx = (arg & 0xff) as usize;
    let mut pos_buf = [0usize; 64];
    match kind {
        MoveKind::SelectBlind => run.select_blind(),
        MoveKind::SkipBlind => run.skip_blind(),
        MoveKind::CashOut => run.cash_out().map(|_| ()),
        MoveKind::LeaveShop => run.leave_shop(),
        MoveKind::SortRank => run.sort_hand_by(SortMode::Rank),
        MoveKind::SortSuit => run.sort_hand_by(SortMode::Suit),
        MoveKind::Play => run.play(mask_positions_slice(arg, &mut pos_buf)).map(|_| ()),
        MoveKind::Discard => run.discard(mask_positions_slice(arg, &mut pos_buf)),
        MoveKind::MoveCard => run.move_hand_card(idx, ((arg >> 8) & 0xff) as usize),
        MoveKind::MoveJoker => run.move_joker(idx, ((arg >> 8) & 0xff) as usize),
        MoveKind::SellJoker => run.sell_joker(idx).map(|_| ()),
        MoveKind::Reroll => run.reroll_shop(),
        MoveKind::Buy => run.buy(idx),
        MoveKind::BuyAndUse => run.buy_and_use(idx),
        MoveKind::RedeemVoucher => run.redeem_voucher(idx),
        MoveKind::OpenBooster => run.open_booster(idx),
        MoveKind::SellConsumable => run.sell_consumable(idx).map(|_| ()),
        MoveKind::UseConsumable => {
            run.use_consumable(idx, mask_positions_slice(arg >> 8, &mut pos_buf))
        }
        MoveKind::PackChoose => {
            run.pack_choose(idx, mask_positions_slice(arg >> 8, &mut pos_buf))
        }
        MoveKind::PackSkip => run.pack_skip(),
        MoveKind::RerollBoss => run.reroll_boss(),
    }
}

/// Unified `auto=true` pre-move planner and executor shared by `Env::step` and `bm-py` `RolloutSlot`:
/// emits legal `MoveCard` (Photochad/Glass play ordering, Death Tarot orientation) or `SellJoker`
/// (atomic full-slot Shop/Pack joker swap) via `exec`, returning the updated `Action` to apply next.
pub fn run_auto_premoves(
    run: &mut Run,
    action: Action,
    mut exec: impl FnMut(&mut Run, MoveKind, u64) -> bool,
) -> Action {
    match action {
        Action::Play(mask) if run.phase == Phase::Round && run.hands_left > 0 => {
            use crate::joker_data::JokerKind as J;
            let n = run.hand.len();
            let valid = mask != 0
                && mask.count_ones() <= 5
                && (n >= 64 || (mask >> n) == 0)
                && run.forced_card().is_none_or(|f| (mask >> f) & 1 == 1);
            // First-hand 1-card DNA play: auto-copy DNA with Blueprint/Brainstorm for 2 permanent clones!
            let copy_dna = valid
                && run.hands_played_round == 0
                && mask.count_ones() == 1
                && crate::learner::has_copy_joker(run)
                && !run.jokers.iter().any(|j| j.face_down)
                && run.jokers.iter().any(|j| j.kind == J::DNA && !j.debuffed && !j.face_down);
            // Non-final hand Vagabond play when money <= $4 and >= 2 consumable slots open: 2 free Tarots!
            let copy_vagabond = valid
                && !copy_dna
                && run.hands_left >= 2
                && run.money <= 4
                && run.consumables.len() + 2 <= run.consumable_slots as usize
                && crate::learner::has_copy_joker(run)
                && !run.jokers.iter().any(|j| j.face_down)
                && run.jokers.iter().any(|j| j.kind == J::Vagabond && !j.debuffed && !j.face_down);
            if copy_dna {
                try_auto_copy_utility_joker(run, J::DNA, &mut exec);
            } else if copy_vagabond {
                try_auto_copy_utility_joker(run, J::Vagabond, &mut exec);
            }
            let want_jokers = valid && !copy_dna && !copy_vagabond && crate::learner::joker_order_matters(run);
            let want_cards = valid && crate::learner::play_order_matters(run, mask);
            if !want_jokers && !want_cards {
                return action;
            }
            let mut sv = Vec::new();
            encode(&screen(run), &mut sv);
            let salt = crate::learner::screen_salt(&sv);
            if want_jokers {
                let fair = crate::observe::fair_copy(run, salt ^ 0xB10E_5702);
                let (_, jmoves) = crate::learner::best_joker_order_for_play(&fair, mask);
                for (from, to) in jmoves {
                    if !exec(run, MoveKind::MoveJoker, (from | (to << 8)) as u64) {
                        break;
                    }
                }
            }
            if !want_cards {
                return action;
            }
            sv.clear();
            encode(&screen(run), &mut sv);
            let fair = crate::observe::fair_copy(run, crate::learner::screen_salt(&sv) ^ 0xCA2D_02DE);
            let (_, moves, new_mask) = crate::learner::best_play_order(&fair, mask);
            if moves.is_empty() {
                return action;
            }
            if moves
                .into_iter()
                .all(|(from, to)| exec(run, MoveKind::MoveCard, (from | (to << 8)) as u64))
            {
                Action::Play(new_mask)
            } else {
                action
            }
        }
        Action::UseConsumable { slot, hand: mask } => {
            let is_death = run
                .consumables
                .get(slot)
                .is_some_and(|c| c.kind == crate::content::ConsumableKind::Death);
            if !is_death {
                return action;
            }
            if let Some(new_mask) = try_auto_orient_death(run, slot, mask, false, &mut exec) {
                Action::UseConsumable { slot, hand: new_mask }
            } else {
                action
            }
        }
        Action::PackChoose { slot, hand: mask } if run.phase == Phase::Pack => {
            let pack_item = run.pack.as_ref().and_then(|p| p.cards.get(slot));
            if let Some(crate::packs::PackCard::Consumable(c)) = pack_item {
                if c.kind == crate::content::ConsumableKind::Death {
                    if let Some(new_mask) = try_auto_orient_death(run, slot, mask, true, &mut exec) {
                        return Action::PackChoose { slot, hand: new_mask };
                    }
                }
                return action;
            }
            if pack_item.is_some_and(|c| crate::learner::can_swap_pack_joker(run, c)) {
                let mut sv = Vec::new();
                encode(&screen(run), &mut sv);
                let salt = crate::learner::screen_salt(&sv) ^ 0x5A0F_10CE;
                if let Some(w) = crate::learner::best_swap_out_joker(run, salt, None) {
                    let _ = exec(run, MoveKind::SellJoker, w as u64);
                }
            }
            action
        }
        Action::SelectBlind if run.phase == Phase::BlindSelect => {
            use crate::joker_data::JokerKind as J;
            if crate::learner::has_copy_joker(run) {
                let target = [
                    (J::Burglar, true),
                    (J::Certificate, true),
                    (J::Cartomancer, run.consumables.len() + 2 <= run.consumable_slots as usize),
                    (J::RiffRaff, (run.jokers.len() as i32) + 3 <= run.joker_slots),
                    (J::MarbleJoker, true),
                ]
                .into_iter()
                .find_map(|(k, cond)| {
                    (cond && run.jokers.iter().any(|j| j.kind == k && !j.debuffed && !j.face_down))
                        .then_some(k)
                });
                if let Some(tk) = target {
                    try_auto_copy_utility_joker(run, tk, &mut exec);
                }
            }
            // Guarantee Ceremonial Dagger sits rightmost before SelectBlind even if moved left during a prior hand.
            if !run.jokers.iter().any(|j| j.face_down) {
                let n = run.jokers.len();
                for _ in 0..n {
                    let Some(di) = run
                        .jokers
                        .iter()
                        .take(n.saturating_sub(1))
                        .position(|j| j.kind == J::CeremonialDagger)
                    else {
                        break;
                    };
                    if !exec(run, MoveKind::MoveJoker, (di | ((n - 1) << 8)) as u64) {
                        break;
                    }
                }
            }
            action
        }
        Action::LeaveShop if run.phase == Phase::Shop => {
            use crate::joker_data::JokerKind as J;
            // After finishing all Shop decisions (so weak jokers could be sold first), auto-sell a ready
            // Invisible Joker (counter >= 2) if duplication is guaranteed: keeping it into the blind gives
            // 0 scoring and wastes a joker slot.
            if (run.jokers.len() >= 2)
                && (run.jokers.len() as i32) <= run.joker_slots
                && !run.jokers.iter().any(|j| j.face_down)
            {
                if let Some(inv_idx) = run.jokers.iter().position(|j| {
                    j.kind == J::InvisibleJoker && !j.eternal && !j.debuffed && j.counter >= 2
                }) {
                    let _ = exec(run, MoveKind::SellJoker, inv_idx as u64);
                }
            }
            if crate::learner::has_copy_joker(run)
                && !run.consumables.is_empty()
                && run.jokers.iter().any(|j| j.kind == J::Perkeo && !j.debuffed && !j.face_down)
            {
                try_auto_copy_utility_joker(run, J::Perkeo, &mut exec);
            }
            action
        }
        Action::OpenBooster(_) if run.phase == Phase::Shop => {
            use crate::joker_data::JokerKind as J;
            if crate::learner::has_copy_joker(run)
                && run.consumable_room_now()
                && !run.jokers.iter().any(|j| j.face_down)
                && run.jokers.iter().any(|j| j.kind == J::Hallucination && !j.debuffed && !j.face_down)
            {
                try_auto_copy_utility_joker(run, J::Hallucination, &mut exec);
            }
            action
        }
        Action::Discard(mask)
            if run.phase == Phase::Round
                && run.discards_left > 0
                && mask != 0
                && mask.count_ones() <= 5 =>
        {
            use crate::joker_data::JokerKind as J;
            if crate::learner::has_copy_joker(run) && !run.jokers.iter().any(|j| j.face_down) {
                let has_active = |k: J| run.jokers.iter().any(|j| j.kind == k && !j.debuffed && !j.face_down);
                let target = if run.discards_used_round == 0 && has_active(J::BurntJoker) {
                    Some(J::BurntJoker)
                } else if has_active(J::MailInRebate)
                    && (0..run.hand.len()).any(|i| {
                        (mask >> i) & 1 == 1
                            && !run.card(run.hand[i]).face_down
                            && !run.card(run.hand[i]).debuffed
                            && run.card(run.hand[i]).rank_id() == Some(run.mail_rank.id())
                    })
                {
                    Some(J::MailInRebate)
                } else if has_active(J::FacelessJoker) {
                    let par = run.pareidolia();
                    let faces = (0..run.hand.len())
                        .filter(|&i| {
                            (mask >> i) & 1 == 1
                                && !run.card(run.hand[i]).face_down
                                && run.card(run.hand[i]).is_face(par)
                        })
                        .count();
                    (faces >= 3).then_some(J::FacelessJoker)
                } else {
                    None
                };
                if let Some(tk) = target {
                    try_auto_copy_utility_joker(run, tk, &mut exec);
                }
            }
            action
        }
        Action::Buy(slot) if run.phase == Phase::Shop => {
            let swap_cost = run
                .shop
                .as_ref()
                .and_then(|s| s.row.get(slot))
                .filter(|r| crate::learner::can_swap_buy_joker(run, r))
                .map(|r| r.cost);
            if let Some(cost) = swap_cost {
                let mut sv = Vec::new();
                encode(&screen(run), &mut sv);
                let salt = crate::learner::screen_salt(&sv) ^ 0x5A0F_10CE;
                if let Some(w) = crate::learner::best_swap_out_joker(run, salt, Some(cost)) {
                    let _ = exec(run, MoveKind::SellJoker, w as u64);
                }
            }
            action
        }
        _ => action,
    }
}

fn try_auto_orient_death(
    run: &mut Run,
    slot: usize,
    mask: u64,
    from_pack: bool,
    exec: &mut impl FnMut(&mut Run, MoveKind, u64) -> bool,
) -> Option<u64> {
    let n = run.hand.len();
    if mask.count_ones() != 2 || (n < 64 && (mask >> n) != 0) {
        return None;
    }
    let left = mask.trailing_zeros() as usize;
    let right = (mask & !(1u64 << left)).trailing_zeros() as usize;
    let left_id = run.hand[left];
    let right_id = run.hand[right];
    if run.card(left_id).face_down || run.card(right_id).face_down {
        return None;
    }
    if crate::value::card_value(run, left_id) <= crate::value::card_value(run, right_id) + 1e-6 {
        return None;
    }
    let usable = if from_pack {
        run.pack
            .as_ref()
            .and_then(|p| p.cards.get(slot))
            .is_some_and(|pc| match pc {
                crate::packs::PackCard::Consumable(c) => {
                    run.can_use_consumable(c, &[left_id, right_id], crate::consumables::UseFrom::Pack)
                }
                _ => false,
            })
    } else {
        run.consumables.get(slot).is_some_and(|c| {
            run.can_use_consumable(c, &[left_id, right_id], crate::consumables::UseFrom::Slots)
        })
    };
    if !usable || !exec(run, MoveKind::MoveCard, (left | (right << 8)) as u64) {
        return None;
    }
    Some((1u64 << (right - 1)) | (1u64 << right))
}

/// Position Blueprint / Brainstorm onto a non-scoring utility joker (`Burglar`, `Certificate`, `Cartomancer`,
/// `RiffRaff`, `MarbleJoker`, `Perkeo`, `BurntJoker`) via legal `MoveJoker` pre-moves while keeping
/// `CeremonialDagger` safely at the rightmost slot.
fn try_auto_copy_utility_joker(
    run: &mut Run,
    target: crate::joker_data::JokerKind,
    exec: &mut impl FnMut(&mut Run, MoveKind, u64) -> bool,
) {
    use crate::joker_data::JokerKind as J;
    if run.jokers.len() < 2 || run.jokers.iter().any(|j| j.face_down) {
        return;
    }
    let has_bs = run.jokers.iter().any(|j| j.kind == J::Brainstorm && !j.debuffed);
    if has_bs {
        if let Some(ti) = run.jokers.iter().position(|j| j.kind == target && !j.debuffed) {
            if ti != 0 && !exec(run, MoveKind::MoveJoker, ti as u64) {
                return;
            }
        }
    }
    let mut moved_bp = 0usize;
    let max_bp = run.jokers.iter().filter(|j| j.kind == J::Blueprint && !j.debuffed).count();
    while moved_bp < max_bp {
        let Some(ti) = run.jokers.iter().position(|j| j.kind == target && !j.debuffed) else {
            break;
        };
        let mut chain_left = ti;
        while chain_left > 0
            && run.jokers[chain_left - 1].kind == J::Blueprint
            && !run.jokers[chain_left - 1].debuffed
        {
            chain_left -= 1;
        }
        let Some(bp) = run.jokers.iter().enumerate().find_map(|(idx, j)| {
            (j.kind == J::Blueprint && !j.debuffed && (idx < chain_left || idx > ti)).then_some(idx)
        }) else {
            break;
        };
        let dest = if bp > chain_left { chain_left } else { chain_left - 1 };
        if bp == dest || !exec(run, MoveKind::MoveJoker, (bp | (dest << 8)) as u64) {
            break;
        }
        moved_bp += 1;
    }
    // Keep Ceremonial Dagger strictly rightmost so it never eats a joker on SelectBlind.
    let n = run.jokers.len();
    for _ in 0..n {
        let Some(di) = run
            .jokers
            .iter()
            .take(n.saturating_sub(1))
            .position(|j| j.kind == J::CeremonialDagger)
        else {
            break;
        };
        if !exec(run, MoveKind::MoveJoker, (di | ((n - 1) << 8)) as u64) {
            break;
        }
    }
}

/// Which move kinds are legal now (arguments still have to be valid).
pub fn legal_kinds(run: &Run) -> [bool; N_MOVE_KINDS] {
    let mut k = [false; N_MOVE_KINDS];
    match run.phase {
        Phase::BlindSelect => {
            k[MoveKind::SelectBlind as usize] = true;
            k[MoveKind::SkipBlind as usize] = run.on_deck() != BlindSlot::Boss;
            k[MoveKind::RerollBoss as usize] = run.can_reroll_boss();
        }
        Phase::Round => {
            k[MoveKind::Play as usize] = !run.hand.is_empty();
            k[MoveKind::Discard as usize] = !run.hand.is_empty() && run.discards_left > 0;
            k[MoveKind::SortRank as usize] = true;
            k[MoveKind::SortSuit as usize] = true;
            k[MoveKind::MoveCard as usize] = run.hand.len() > 1;
        }
        Phase::RoundEval => k[MoveKind::CashOut as usize] = true,
        Phase::Shop => {
            k[MoveKind::LeaveShop as usize] = true;
            k[MoveKind::Reroll as usize] =
                run.reroll_cost == 0 || run.spendable() - run.reroll_cost >= 0;
            if let Some(s) = run.shop.as_ref() {
                k[MoveKind::Buy as usize] = s.row.iter().any(|r| run.can_buy_slot(r));
                k[MoveKind::BuyAndUse as usize] = s.row.iter().any(|r| {
                    matches!(
                        &r.item,
                        crate::shop::RowItem::Consumable(c)
                            if run.can_afford(r.cost)
                                && run.can_use_consumable(
                                    c,
                                    &[],
                                    crate::consumables::UseFrom::Shop
                                )
                    )
                });
                k[MoveKind::RedeemVoucher as usize] =
                    s.vouchers.iter().any(|v| v.cost <= run.spendable());
                k[MoveKind::OpenBooster as usize] = s
                    .boosters
                    .iter()
                    .any(|b| b.as_ref().is_some_and(|b| run.can_afford(b.cost)));
            }
        }
        Phase::Pack => {
            k[MoveKind::PackChoose as usize] = run
                .pack
                .as_ref()
                .is_some_and(|p| p.cards.iter().any(|c| run.can_choose_pack_card(c)));
            k[MoveKind::PackSkip as usize] = true;
            k[MoveKind::MoveCard as usize] = run.hand.len() > 1;
        }
        Phase::GameOver => {}
    }
    if run.phase != Phase::GameOver {
        k[MoveKind::MoveJoker as usize] = run.jokers.len() > 1;
        k[MoveKind::SellJoker as usize] = run.jokers.iter().any(|j| !j.eternal);
        k[MoveKind::SellConsumable as usize] = !run.consumables.is_empty();
        k[MoveKind::UseConsumable as usize] = run
            .consumables
            .iter()
            .any(|c| run.can_use_consumable_any(c, crate::consumables::UseFrom::Slots));
    }
    k
}

/// A small fast generator for the env's own choices (never the game's).
#[derive(Clone, Debug)]
pub struct XorShift(pub u64);

impl XorShift {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }
}

/// A random legal move: play or discard 1-5 random cards most of the time,
/// sometimes reorder, select or skip blinds, buy, reroll, open packs and
/// use consumables. Never sells (so random runs keep their jokers). The
/// move may still be refused (e.g. too expensive); callers retry or fall
/// back to a safe move.
pub fn random_move(run: &Run, rng: &mut XorShift) -> (MoveKind, u64) {
    match run.phase {
        Phase::BlindSelect => {
            if run.on_deck() != BlindSlot::Boss && rng.below(4) == 0 {
                (MoveKind::SkipBlind, 0)
            } else {
                (MoveKind::SelectBlind, 0)
            }
        }
        Phase::Round => {
            let n = run.hand.len();
            if n > 1 && rng.below(8) == 0 {
                let (a, b) = (rng.below(n), rng.below(n));
                return (MoveKind::MoveCard, (a | b << 8) as u64);
            }
            if !run.consumables.is_empty() && rng.below(10) == 0 {
                let i = rng.below(run.consumables.len());
                let k = 1 + rng.below(n.clamp(1, 3));
                let mask = random_mask(run, rng, k);
                let sel: Vec<u32> = mask_positions(mask).iter().map(|&p| run.hand[p]).collect();
                if run.can_use_consumable(
                    &run.consumables[i],
                    &sel,
                    crate::consumables::UseFrom::Slots,
                ) {
                    return (MoveKind::UseConsumable, i as u64 | mask << 8);
                }
            }
            let k = 1 + rng.below(n.min(5));
            let mask = random_mask(run, rng, k);
            if run.discards_left > 0 && rng.below(3) == 0 {
                (MoveKind::Discard, mask)
            } else {
                (MoveKind::Play, mask)
            }
        }
        Phase::RoundEval => (MoveKind::CashOut, 0),
        Phase::Shop => {
            let Some(s) = run.shop.as_ref() else {
                return (MoveKind::LeaveShop, 0);
            };
            let afford = |c: i64| c <= 0 || c <= run.spendable();
            if !run.consumables.is_empty() && rng.below(4) == 0 {
                let i = rng.below(run.consumables.len());
                if run.can_use_consumable(
                    &run.consumables[i],
                    &[],
                    crate::consumables::UseFrom::Slots,
                ) {
                    return (MoveKind::UseConsumable, i as u64);
                }
            }
            match rng.below(6) {
                0 if !s.row.is_empty() => {
                    let i = rng.below(s.row.len());
                    let r = &s.row[i];
                    let room = match &r.item {
                        crate::shop::RowItem::Joker(_) => {
                            (run.jokers.len() as i32) < run.joker_slots
                        }
                        crate::shop::RowItem::Consumable(_) => {
                            run.consumables.len() < run.consumable_slots as usize
                        }
                        crate::shop::RowItem::Card(_) => true,
                    };
                    if afford(r.cost) && room {
                        (MoveKind::Buy, i as u64)
                    } else {
                        (MoveKind::LeaveShop, 0)
                    }
                }
                1 => {
                    let open: Vec<usize> = (0..s.boosters.len())
                        .filter(|&i| s.boosters[i].as_ref().is_some_and(|b| afford(b.cost)))
                        .collect();
                    if open.is_empty() {
                        (MoveKind::LeaveShop, 0)
                    } else {
                        (MoveKind::OpenBooster, open[rng.below(open.len())] as u64)
                    }
                }
                2 if s
                    .vouchers
                    .first()
                    .is_some_and(|v| v.cost <= run.spendable()) =>
                {
                    (MoveKind::RedeemVoucher, 0)
                }
                3 if run.reroll_cost == 0 || run.spendable() - run.reroll_cost >= 0 => {
                    (MoveKind::Reroll, 0)
                }
                _ => (MoveKind::LeaveShop, 0),
            }
        }
        Phase::Pack => {
            let Some(p) = run.pack.as_ref() else {
                return (MoveKind::PackSkip, 0);
            };
            if p.cards.is_empty() || rng.below(4) == 0 {
                return (MoveKind::PackSkip, 0);
            }
            let i = rng.below(p.cards.len());
            let k = 1 + rng.below(run.hand.len().clamp(1, 2));
            let mask = if run.hand.is_empty() {
                0
            } else {
                random_mask(run, rng, k)
            };
            let ok = match &p.cards[i] {
                crate::packs::PackCard::Joker(j) => {
                    j.edition == crate::card::Edition::Negative
                        || (run.jokers.len() as i32) < run.joker_slots
                }
                crate::packs::PackCard::Consumable(c) => {
                    let sel: Vec<u32> = mask_positions(mask).iter().map(|&p| run.hand[p]).collect();
                    run.can_use_consumable(c, &sel, crate::consumables::UseFrom::Pack)
                }
                crate::packs::PackCard::Card(_) => true,
            };
            if ok {
                (MoveKind::PackChoose, i as u64 | mask << 8)
            } else {
                (MoveKind::PackSkip, 0)
            }
        }
        Phase::GameOver => (MoveKind::SelectBlind, 0),
    }
}

/// `k` random distinct hand positions (always including Cerulean Bell's card).
fn random_mask(run: &Run, rng: &mut XorShift, k: usize) -> u64 {
    let n = run.hand.len();
    if n == 0 {
        return 0;
    }
    let k = k.min(n);
    let mut mask = 0u64;
    let mut chosen = 0;
    if let Some(f) = run.forced_card() {
        mask |= 1 << f;
        chosen = 1;
    }
    while chosen < k {
        let i = rng.below(n);
        if mask & (1 << i) == 0 {
            mask |= 1 << i;
            chosen += 1;
        }
    }
    mask
}

/// A safe move that is always accepted in this phase (falls back from a
/// refused random move).
pub fn safe_move(run: &Run) -> (MoveKind, u64) {
    match run.phase {
        Phase::BlindSelect => (MoveKind::SelectBlind, 0),
        Phase::Round => {
            let mut mask = 1u64;
            if let Some(f) = run.forced_card() {
                mask = 1 << f;
            }
            (MoveKind::Play, mask)
        }
        Phase::RoundEval => (MoveKind::CashOut, 0),
        Phase::Shop => (MoveKind::LeaveShop, 0),
        Phase::Pack => (MoveKind::PackSkip, 0),
        Phase::GameOver => (MoveKind::SelectBlind, 0),
    }
}

/// One environment: a run that restarts on a fresh seed when it ends.
#[derive(Clone, Debug)]
pub struct Env {
    pub run: Run,
    seeds: SeedSampler,
    pub stake: u8,
    pub episodes: u64,
    /// The run's counts so far (`tally::Tally`).
    pub tally: Tally,
    /// How the last finished run ended, until the caller takes it.
    pub ended: Option<RunEnd>,
    /// The run's high-water mark of position (`position`): what the learner's potential has already paid for.
    pub high: i32,
    /// The learner's engine (lab #38, Stage 0): moves with no decision in them are made here, never asked for (the
    /// only kind the learner may choose, cash-out, the jokers' order by `teacher::joker_order`), and a move that
    /// changes nothing on the screen counts as refused. Off by default (the other users of `Env`).
    pub auto: bool,
    /// Whether the learner may skip blinds (off from Stage 0: `learner_kinds`).
    pub skips: bool,
    /// Unlock `BuyAndUse` and `RerollBoss` in `learner_kinds` (keeping only cosmetic sorts masked).
    pub full_actions: bool,
    /// Seeds a new run never takes (the evaluator's and the exam's, so training never plays them: B, lab #38).
    pub reject: Option<std::sync::Arc<std::collections::HashSet<String>>>,
    /// Every move the run has made, the engine's own (`auto`) among them, as (kind, argument): a saved run replays
    /// from its seed by these. `ended_log` is the last finished run's.
    pub log: Vec<(i64, u64)>,
    pub ended_log: Vec<(i64, u64)>,
    /// B's hand-order gap (lab #38): before each hand played with two or more jokers, whether another order of them
    /// would have scored more (`teacher::order_gap`, into the tally). Costly: the evaluator's, off in training.
    pub measure_order: bool,
    /// Whether the discard candidates are worked out (lab #38): off when the network hides them
    /// (`--no-discard-cands`), so the engine doesn't spend the time; their part of the input is then all zeros,
    /// which a network that hides them never reads.
    pub discards: bool,
    /// True when the current episode started from a resampled mid-run snapshot rather than Ante 1.
    pub is_snapshot: bool,
}

/// Kinds the learner never chooses (train_policy.py's NEVER): the sorts, buy-and-use, the boss reroll.
pub const LEARNER_NEVER: [MoveKind; 4] = [
    MoveKind::SortRank,
    MoveKind::SortSuit,
    MoveKind::BuyAndUse,
    MoveKind::RerollBoss,
];
/// Cosmetic-only kinds masked when `full_actions` is enabled (unlocking `BuyAndUse` and `RerollBoss`).
pub const LEARNER_NEVER_FULL: [MoveKind; 2] = [MoveKind::SortRank, MoveKind::SortSuit];
/// Column offsets inside `LEARNER_FEATURES` for boss-reroll availability and stake-rules encoding (Red..Gold).
pub const LEARNER_CAN_REROLL_BOSS: usize = 24;
pub const LEARNER_STAKE_START: usize = 25;
/// Moves the engine makes by itself in a row at most (a guard; a few are ever needed).
const AUTO_MAX: usize = 32;

/// The learner's own inputs (lab #38), after the screen's (`observe::encode`, which the teacher's value networks
/// also read and so never changes): a block of LEARNER_FEATURES floats. Column 0: blinds already paid for ahead of
/// where the run stands, the high-water mark less the position, in antes (after Hieroglyph or Petroglyph the
/// potential pays nothing until the run gets back: B). Columns 1 to 13: `learner::fast_capacity` (ln capacity, and
/// against each of six asks, this ante's next blind and boss, the next ante's three, the boss two antes on, the log
/// margin and the share of deals that clear it). Columns 14 and 15: this ante's boss with its effect (margin, share
/// cleared), kept for that reading and 0 until it is built (S, lab #38, ruling 6). The rest are kept for later
/// inputs and are 0; a token input added later widens its part at the end (`train_policy.load_widened`).
pub const LEARNER_FEATURES: usize = 32;
/// Where the play candidates' block starts (`learner::play_candidates`): after the learner's block.
pub const CANDS_START: usize = OBS_LEN + LEARNER_FEATURES;
/// Where the discard candidates' block starts (`learner::discard_candidates`): after the play candidates.
pub const DCANDS_START: usize =
    CANDS_START + crate::learner::PLAY_SLOTS * crate::learner::CAND_FEATURES;
/// The learner's whole input: the screen, then the learner's block, then the play candidates (`PLAY_SLOTS` tokens),
/// then the discard candidates (`DISCARD_SLOTS` tokens).
pub const POLICY_OBS_LEN: usize =
    DCANDS_START + crate::learner::DISCARD_SLOTS * crate::learner::DCAND_FEATURES;

/// The learner's input layout: the screen's parts, then "learner", "cands" and "dcands".
pub fn policy_layout() -> Vec<(&'static str, usize, usize, usize)> {
    let mut l = obs_layout();
    l.push(("learner", OBS_LEN, 1, LEARNER_FEATURES));
    l.push((
        "cands",
        CANDS_START,
        crate::learner::PLAY_SLOTS,
        crate::learner::CAND_FEATURES,
    ));
    l.push((
        "dcands",
        DCANDS_START,
        crate::learner::DISCARD_SLOTS,
        crate::learner::DCAND_FEATURES,
    ));
    l
}

/// The seed of run `i` of a job with seed base `base` (the baseline job's runs, so other bots can play the
/// very same seeds).
pub fn run_seed(base: u64, i: u64) -> String {
    SeedSampler::new(base.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i).next_seed()
}

/// What one step returned.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepInfo {
    pub reward: f32,
    pub done: bool,
    pub won: bool,
    pub refused: bool,
    /// Antes cleared in the episode that just ended (or so far).
    pub ante: i32,
    /// The move beat a blind.
    pub cleared: bool,
    /// Where the run stands after the move (before a new run starts at its end): blinds beaten so far, 3 an ante
    /// before this one plus this ante's beaten (skipped blinds don't count); 24 at a win. The learner's potential
    /// takes its high-water mark, so an ante sent back (Hieroglyph, Petroglyph) never pays twice (lab #38).
    pub position: i32,
    /// In a round, the share of the blind's target scored so far (0 to 1); 0 elsewhere.
    pub progress: f32,
}

/// `StepInfo::position` of a run.
pub fn position(run: &Run) -> i32 {
    if run.won {
        return 24;
    }
    // Beating a Boss Blind increments `run.ante` inside `end_round()` before `cash_out()`
    // resets `run.slots`. During Boss RoundEval `slots[Boss]` is still Defeated while `ante`
    // is already the next ante, so counting `beaten` would double-count 3 blinds.
    if matches!(run.slots[2], crate::blinds::SlotState::Defeated) {
        return 3 * (run.ante.max(1) - 1);
    }
    let beaten = run
        .slots
        .iter()
        .filter(|s| matches!(s, crate::blinds::SlotState::Defeated))
        .count() as i32;
    3 * (run.ante.max(1) - 1) + beaten
}

/// `StepInfo::progress` of a run: in a round, and in the round a run was lost in (its blind and score survive the
/// loss: B, lab #38, so a near miss and a blowout don't end on the same return).
pub fn progress(run: &Run) -> f32 {
    match (&run.blind, run.phase) {
        (Some(b), Phase::Round | Phase::GameOver) if b.chips > 0.0 => {
            (run.round_chips / b.chips).clamp(0.0, 1.0) as f32
        }
        _ => 0.0,
    }
}

impl Env {
    pub fn new(seed: u64, stake: u8) -> Env {
        let mut seeds = SeedSampler::new(seed);
        let mut cfg = RunConfig::new(&seeds.next_seed());
        cfg.stake = stake;
        Env {
            run: Run::new(cfg),
            seeds,
            stake,
            episodes: 0,
            tally: Tally::default(),
            ended: None,
            high: 0,
            auto: false,
            skips: true,
            full_actions: false,
            reject: None,
            log: Vec::new(),
            ended_log: Vec::new(),
            measure_order: false,
            discards: true,
            is_snapshot: false,
        }
    }

    /// The next seed for a new run, passing over the rejected ones.
    fn next_seed(&mut self) -> String {
        loop {
            let s = self.seeds.next_seed();
            if !self.reject.as_ref().is_some_and(|r| r.contains(&s)) {
                return s;
            }
        }
    }

    /// Pass over these seeds from now on, and start the current run again if it holds one (it hasn't been played).
    pub fn reject_seeds(&mut self, seeds: std::sync::Arc<std::collections::HashSet<String>>) {
        let held = seeds.contains(&self.run.cfg.seed);
        self.reject = Some(seeds);
        if held {
            self.episodes = self.episodes.saturating_sub(1);
            self.reset();
        }
    }

    /// The kinds the learner may choose here: the game's legal kinds less `LEARNER_NEVER` (or `LEARNER_NEVER_FULL`
    /// when `full_actions` is true); with `auto`, less joker moves; without `skips`, less a blind skip.
    pub fn learner_kinds(&self) -> [bool; N_MOVE_KINDS] {
        learner_kinds_full(&self.run, self.auto, self.skips, self.full_actions)
    }

    /// With `auto`: make the moves that hold no decision, in a row, until the learner has one: cash-out; the jokers
    /// into `teacher::joker_order`; the only kind left that takes no choice of argument (Select Blind with skips off,
    /// Leave Shop or Skip Pack with nothing else allowed). Returns how many it made.
    pub fn auto_steps(&mut self) -> usize {
        if !self.auto {
            return 0;
        }
        let mut made = 0;
        while made < AUTO_MAX && self.run.phase != Phase::GameOver && !self.run.won {
            let m = if self.run.phase == Phase::RoundEval {
                Some((MoveKind::CashOut, 0))
            } else if let Some(m) = (self.run.phase != Phase::Round)
                .then(|| crate::teacher::reorder(&self.run))
                .flatten()
                .filter(|m| m.0 == MoveKind::MoveJoker)
            {
                // Between hands only: the order set before a round holds through it. (In a round the exchange
                // evaluation's teacher sets its own per-hand order; reordering back after every move made the two
                // undo each other until the move limit: 88% of its runs.)
                Some(m)
            } else if let Some(idx) = crate::learner::smart_luchador_sale(&self.run) {
                Some((MoveKind::SellJoker, idx as u64))
            } else if let Some(idx) = crate::learner::smart_verdant_sale(&self.run) {
                Some((MoveKind::SellJoker, idx as u64))
            } else if let Some(idx) = crate::learner::smart_diet_cola_sale(&self.run) {
                Some((MoveKind::SellJoker, idx as u64))
            } else if let Some(idx) = crate::learner::dead_rental_perishable_sale(&self.run) {
                Some((MoveKind::SellJoker, idx as u64))
            } else {
                let k = self.learner_kinds();
                let open: Vec<usize> = (0..N_MOVE_KINDS).filter(|&i| k[i]).collect();
                match open.as_slice() {
                    [i] if matches!(
                        MoveKind::from_index(*i as i64),
                        Some(
                            MoveKind::SelectBlind
                                | MoveKind::LeaveShop
                                | MoveKind::PackSkip
                                | MoveKind::CashOut
                        )
                    ) =>
                    {
                        MoveKind::from_index(*i as i64).map(|m| (m, 0))
                    }
                    _ => None,
                }
            };
            let Some((kind, arg)) = m else { break };
            // The engine's own moves count in the run's tally like the learner's (blinds beaten are counted at the
            // cash-out: S, lab #38, the smoke run's report read 0 blinds beaten a run).
            let pending = Tally::before(&self.run, kind, arg);
            if apply(&mut self.run, kind, arg).is_err() {
                break;
            }
            self.tally.after(&self.run, pending, false);
            self.log.push((kind as i64, arg));
            made += 1;
        }
        made
    }

    pub fn reset(&mut self) {
        let mut cfg = RunConfig::new(&self.next_seed());
        cfg.stake = self.stake;
        self.run = Run::new(cfg);
        self.episodes += 1;
        self.tally = Tally::default();
        self.high = 0;
        self.log.clear();
        self.is_snapshot = false;
        self.auto_steps();
    }

    /// Switch this env's stake (1 White .. 8 Gold) and restart on a fresh seed.
    pub fn set_stake(&mut self, stake: u8) {
        self.stake = stake.clamp(1, 8);
        self.reset();
    }

    /// Start a new run on this seed (to play chosen seeds, such as another bot's).
    pub fn start(&mut self, seed: &str) {
        let mut cfg = RunConfig::new(seed);
        cfg.stake = self.stake;
        self.run = Run::new(cfg);
        self.tally = Tally::default();
        self.high = 0;
        self.log.clear();
        self.is_snapshot = false;
        self.auto_steps();
    }

    /// Start an episode from an ante-start snapshot with all hidden state resampled via `fair_copy`.
    pub fn start_snapshot(&mut self, snap: &Run, salt: u64) {
        self.run = crate::observe::fair_copy(snap, salt);
        self.tally = Tally::default();
        self.ended = None;
        self.high = position(&self.run);
        self.log.clear();
        self.is_snapshot = true;
        self.auto_steps();
    }

    /// True if this fresh episode is sitting at the start of Small Blind of an ante in `min_ante..=max_ante`
    /// (before any hand or discard), making it a clean snapshot source.
    pub fn snapshot_ready(&self, min_ante: i32, max_ante: i32) -> bool {
        !self.is_snapshot
            && self.run.phase == Phase::Round
            && !self.run.won
            && self.run.ante >= min_ante
            && self.run.ante <= max_ante
            && self.run.slots[0] == crate::blinds::SlotState::Current
            && self.run.hands_played_round == 0
            && self.run.discards_used_round == 0
    }

    /// Apply a move; at the end of an episode (lost, or won by beating
    /// ante 8) report it and start a new one. A refused move changes nothing.
    pub fn step(&mut self, kind: i64, arg: u64) -> StepInfo {
        let Some(action) = Action::from_raw(kind, arg) else {
            self.tally.refused += 1;
            return StepInfo {
                refused: true,
                ante: self.run.ante,
                position: position(&self.run),
                progress: progress(&self.run),
                ..StepInfo::default()
            };
        };
        let in_round = self.run.phase == Phase::Round;
        let action = if self.auto {
            let (tally, log) = (&mut self.tally, &mut self.log);
            run_auto_premoves(&mut self.run, action, |r, mk, ma| {
                let p = Tally::before(r, mk, ma);
                if apply(r, mk, ma).is_ok() {
                    tally.after(r, p, false);
                    log.push((mk as i64, ma));
                    true
                } else {
                    false
                }
            })
        } else {
            action
        };
        let (k, arg) = action.to_raw();
        if self.measure_order && k == MoveKind::Play && in_round && self.run.jokers.len() >= 2 {
            let (used, best) =
                crate::teacher::order_gap(&self.run, arg, self.log.len() as u64 ^ 0x0A11);
            let needed = self.run.blind.as_ref().map_or(0.0, |b| b.chips) - self.run.round_chips;
            self.tally.order_check(used, best, needed);
        }
        let pending = Tally::before(&self.run, k, arg);
        // Zero-allocation O(1) no-op detection (re-sorting a sorted hand, moving a card/joker onto itself).
        // Avoids allocating two full 3,613-float Screen encodings on every single step!
        let noop_before = if self.auto {
            match action {
                Action::SortRank | Action::SortSuit => Some((
                    self.run.sort_mode,
                    self.run.hand.len(),
                    {
                        let mut h = [0u32; crate::observe::MAX_HAND];
                        let n = self.run.hand.len().min(h.len());
                        h[..n].copy_from_slice(&self.run.hand[..n]);
                        h
                    },
                )),
                _ => None,
            }
        } else {
            None
        };
        let restore_jokers = self.auto
            && matches!(action, Action::SelectBlind | Action::Discard(_) | Action::Play(_))
            && (crate::learner::has_copy_joker(&self.run)
                || crate::learner::has_ceremonial_dagger(&self.run));
        let applied = apply(&mut self.run, k, arg).is_ok();
        let mut refused = !applied;
        if self.auto && !refused {
            match action {
                Action::MoveCard { from, to } | Action::MoveJoker { from, to } if from == to => {
                    refused = true;
                }
                Action::SortRank | Action::SortSuit => {
                    if let Some((old_mode, old_len, old_h)) = noop_before {
                        let n = self.run.hand.len().min(old_h.len());
                        if self.run.sort_mode == old_mode
                            && self.run.hand.len() == old_len
                            && self.run.hand[..n] == old_h[..n]
                        {
                            refused = true;
                        }
                    }
                }
                _ => {}
            }
        }
        self.tally.after(&self.run, pending, refused);
        if applied {
            self.log.push((k as i64, arg));
            if restore_jokers
                && self.run.phase == Phase::Round
                && !self.run.won
                && !self.run.jokers.iter().any(|j| j.face_down)
            {
                for _ in 0..AUTO_MAX {
                    let Some(m) = crate::teacher::reorder(&self.run) else {
                        break;
                    };
                    if m.0 != MoveKind::MoveJoker {
                        break;
                    }
                    let p = Tally::before(&self.run, m.0, m.1);
                    if apply(&mut self.run, m.0, m.1).is_err() {
                        break;
                    }
                    self.tally.after(&self.run, p, false);
                    self.log.push((m.0 as i64, m.1));
                }
            }
        }
        let won = self.run.won;
        let done = won || self.run.phase == Phase::GameOver;
        let info = StepInfo {
            reward: if won { 1.0 } else { 0.0 },
            done,
            won,
            refused,
            ante: self.run.ante,
            cleared: in_round && (won || self.run.phase == Phase::RoundEval),
            position: position(&self.run),
            progress: progress(&self.run),
        };
        self.high = self.high.max(info.position);
        if done {
            self.ended = Some(RunEnd::new(&self.run, std::mem::take(&mut self.tally)));
            self.ended_log = std::mem::take(&mut self.log);
            self.reset();
        }
        self.auto_steps();
        info
    }

    /// The learner's input: the screen (`observe::encode`), then its own block (`LEARNER_FEATURES`).
    pub fn observe(&self, out: &mut Vec<f32>) {
        observe_run(&self.run, self.high, self.discards, out);
    }
}

/// The kinds the learner may choose on `run` directly, without constructing an `Env`.
pub fn learner_kinds_for(run: &Run, auto: bool, skips: bool) -> [bool; N_MOVE_KINDS] {
    learner_kinds_full(run, auto, skips, false)
}

/// Like `learner_kinds_for`, with optional `full_actions` unlocking `BuyAndUse` and `RerollBoss`.
pub fn learner_kinds_full(
    run: &Run,
    auto: bool,
    skips: bool,
    full_actions: bool,
) -> [bool; N_MOVE_KINDS] {
    let mut k = legal_kinds(run);
    if auto {
        if full_actions {
            for m in LEARNER_NEVER_FULL {
                k[m as usize] = false;
            }
        } else {
            for m in LEARNER_NEVER {
                k[m as usize] = false;
            }
        }
        k[MoveKind::MoveJoker as usize] = false;
        // With `auto`, buying/taking a non-Negative joker into a full roster atomically sells the
        // weakest swappable held joker first (recorded as legal SellJoker + Buy/PackChoose in log).
        if run.phase == Phase::Shop && !k[MoveKind::Buy as usize] {
            k[MoveKind::Buy as usize] = run
                .shop
                .as_ref()
                .is_some_and(|s| s.row.iter().any(|r| crate::learner::can_swap_buy_joker(run, r)));
        }
        if run.phase == Phase::Pack && !k[MoveKind::PackChoose as usize] {
            k[MoveKind::PackChoose as usize] = run.pack.as_ref().is_some_and(|p| {
                p.cards
                    .iter()
                    .any(|c| crate::learner::can_swap_pack_joker(run, c))
            });
        }
        // Skipping a Celestial Pack without Red Card is 100% strictly dominated (a free Planet level has zero downside).
        // Skipping a Buffoon Pack without Red Card or Joker Stencil when an open slot (or Negative joker) can take a
        // non-Eternal, non-Rental joker is also strictly dominated (even selling it in Shop yields +$2-$5 free cash).
        if run.phase == Phase::Pack
            && k[MoveKind::PackChoose as usize]
            && !run.has_joker(crate::joker_data::JokerKind::RedCard)
        {
            if let Some(p) = run.pack.as_ref() {
                if p.kind() == crate::content::PackKind::Celestial {
                    k[MoveKind::PackSkip as usize] = false;
                } else if p.kind() == crate::content::PackKind::Buffoon
                    && !run.has_joker(crate::joker_data::JokerKind::JokerStencil)
                {
                    let open_slot = (run.jokers.len() as i32) < run.joker_slots;
                    let has_free_cash_joker = p.cards.iter().any(|c| {
                        matches!(
                            c,
                            crate::packs::PackCard::Joker(j)
                                if !j.eternal
                                    && !j.rental
                                    && (open_slot || j.edition == crate::card::Edition::Negative)
                        )
                    });
                    if has_free_cash_joker {
                        k[MoveKind::PackSkip as usize] = false;
                    }
                }
            }
        }
        // In Shop without Campfire, selling a consumable while a consumable slot is already open and no shop
        // purchase (row item, booster, voucher, or reroll) lies within selling reach is strictly wasteful: keep
        // the Tarot/Planet/Spectral for the next round (or buy/use) instead of dumping it for $1.
        if run.phase == Phase::Shop
            && k[MoveKind::SellConsumable as usize]
            && run.consumables.len() < run.consumable_slots.max(0) as usize
            && !run
                .jokers
                .iter()
                .any(|j| j.kind == crate::joker_data::JokerKind::Campfire && !j.debuffed)
        {
            let spend = run.spendable();
            let sell_sum: i64 = run.consumables.iter().map(|c| c.sell_cost.max(0)).sum();
            let within_reach = |cost: i64| cost > spend && cost <= spend + sell_sum;
            let helps_buy = within_reach(run.reroll_cost)
                || run.shop.as_ref().is_some_and(|sh| {
                    sh.row.iter().any(|r| within_reach(r.cost))
                        || sh.vouchers.iter().any(|v| within_reach(v.cost))
                        || sh
                            .boosters
                            .iter()
                            .any(|b| b.as_ref().is_some_and(|b| within_reach(b.cost)))
                });
            if !helps_buy {
                k[MoveKind::SellConsumable as usize] = false;
            }
        }
    }
    if !skips {
        k[MoveKind::SkipBlind as usize] = false;
    }
    k
}

/// The next zero-decision automatic move on `run` (cash-out, joker reorder between rounds, or a single forced move).
pub fn next_auto_move(run: &Run, skips: bool) -> Option<(MoveKind, u64)> {
    next_auto_move_full(run, skips, false)
}

/// Like `next_auto_move`, respecting `full_actions` (`BuyAndUse` / `RerollBoss`).
pub fn next_auto_move_full(run: &Run, skips: bool, full_actions: bool) -> Option<(MoveKind, u64)> {
    if run.phase == Phase::GameOver || run.won {
        return None;
    }
    if run.phase == Phase::RoundEval {
        return Some((MoveKind::CashOut, 0));
    }
    if let Some(m) = (run.phase != Phase::Round)
        .then(|| crate::teacher::reorder(run))
        .flatten()
        .filter(|m| m.0 == MoveKind::MoveJoker)
    {
        return Some(m);
    }
    if let Some(idx) = crate::learner::smart_diet_cola_sale(run) {
        return Some((MoveKind::SellJoker, idx as u64));
    }
    let k = learner_kinds_full(run, true, skips, full_actions);
    let open: Vec<usize> = (0..N_MOVE_KINDS).filter(|&i| k[i]).collect();
    match open.as_slice() {
        [i] if matches!(
            MoveKind::from_index(*i as i64),
            Some(
                MoveKind::SelectBlind
                    | MoveKind::LeaveShop
                    | MoveKind::PackSkip
                    | MoveKind::CashOut
            )
        ) =>
        {
            MoveKind::from_index(*i as i64).map(|m| (m, 0))
        }
        _ => None,
    }
}

/// Encode the learner's full policy observation for `run` directly into `out`.
pub fn observe_run(run: &Run, high: i32, discards: bool, out: &mut Vec<f32>) {
    let from = out.len();
    encode(&screen(run), out);
    let salt = crate::learner::screen_salt(&out[from..]);
    let start = out.len();
    out.resize(start + LEARNER_FEATURES, 0.0);
    out[start] = (high - position(run)).max(0) as f32 / 3.0;
    let (cap, shop_prev) =
        crate::learner::fast_capacity_with_previews(run, salt, crate::learner::DEALS, true);
    crate::learner::write_capacity(
        &mut out[start + 1..start + 1 + crate::learner::CAPACITY_COLUMNS],
        cap.as_ref(),
    );
    let sp_start = start + 1 + crate::learner::CAPACITY_COLUMNS;
    out[sp_start..sp_start + crate::learner::SHOP_PREVIEW_COLUMNS].copy_from_slice(&shop_prev);
    // Tail of LEARNER_FEATURES: boss-reroll availability + stake rules in force (Red..Gold, 0 on White).
    out[start + LEARNER_CAN_REROLL_BOSS] = f32::from(run.can_reroll_boss());
    for (k, rule) in (2..=8u8).enumerate() {
        out[start + LEARNER_STAKE_START + k] = f32::from(run.cfg.stake >= rule);
    }
    let at = out.len();
    out.resize(
        at + crate::learner::PLAY_SLOTS * crate::learner::CAND_FEATURES,
        0.0,
    );
    let cands = crate::learner::play_candidates(run, salt);
    crate::learner::write_candidates(&mut out[at..], run, &cands);
    let at = out.len();
    out.resize(
        at + crate::learner::DISCARD_SLOTS * crate::learner::DCAND_FEATURES,
        0.0,
    );
    if discards {
        let throws = crate::learner::discard_candidates(run, salt);
        crate::learner::write_discards(&mut out[at..], run, &throws);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The learner's input is the screen then its block; column 0 is the blinds paid for ahead (0 on a fresh run).
    #[test]
    fn the_learner_input_is_the_screen_then_its_block() {
        let e = Env::new(3, 1);
        let mut v = Vec::new();
        e.observe(&mut v);
        assert_eq!(v.len(), POLICY_OBS_LEN);
        let mut s = Vec::new();
        encode(&screen(&e.run), &mut s);
        assert_eq!(&v[..OBS_LEN], &s[..]);
        assert_eq!(v[OBS_LEN], 0.0, "nothing paid ahead on a fresh run");
        assert!(v[OBS_LEN + 1] > 0.0, "the build's capacity is read");
        assert!(
            v[OBS_LEN + 1 + crate::learner::CAPACITY_COLUMNS..]
                .iter()
                .all(|&x| x == 0.0),
            "the rest kept at 0, and no play candidates before a round"
        );
        let mut e = e;
        e.high = 6;
        let mut v = Vec::new();
        e.observe(&mut v);
        assert_eq!(
            v[OBS_LEN], 2.0,
            "six blinds paid ahead of a fresh run: two antes"
        );
        let l = policy_layout();
        assert_eq!(l[l.len() - 3].0, "learner");
        assert_eq!(
            l[l.len() - 2].clone(),
            (
                "cands",
                CANDS_START,
                crate::learner::PLAY_SLOTS,
                crate::learner::CAND_FEATURES
            )
        );
        assert_eq!(
            l.last().map(|p| (p.0, p.1, p.2, p.3)),
            Some((
                "dcands",
                DCANDS_START,
                crate::learner::DISCARD_SLOTS,
                crate::learner::DCAND_FEATURES
            ))
        );
        assert_eq!(
            DCANDS_START + crate::learner::DISCARD_SLOTS * crate::learner::DCAND_FEATURES,
            POLICY_OBS_LEN
        );
        // In a round the candidates' block shows the plays and the free pick.
        let mut e = Env::new(3, 1);
        e.step(MoveKind::SelectBlind as i64, 0);
        assert_eq!(e.run.phase, Phase::Round);
        let mut v = Vec::new();
        e.observe(&mut v);
        let c = &v[CANDS_START..];
        assert_eq!(c[0], 1.0, "a first candidate");
        assert_eq!(
            c[crate::learner::PLAY_CANDS * crate::learner::CAND_FEATURES],
            1.0,
            "the free pick"
        );
        let d = &v[DCANDS_START..];
        assert_eq!(d[0], 1.0, "a first discard candidate");
        assert_eq!(
            d[crate::learner::DISCARD_CANDS * crate::learner::DCAND_FEATURES + 15],
            1.0,
            "the free throw"
        );
        // With the discard candidates off, their part is zeros and the rest of the input is unchanged.
        e.discards = false;
        let mut w = Vec::new();
        e.observe(&mut w);
        assert!(w[DCANDS_START..].iter().all(|&x| x == 0.0));
        assert_eq!(w[..DCANDS_START], v[..DCANDS_START]);
    }

    /// Lab #38: each step reports where the run stands (blinds beaten so far, 24 at a win; skipped blinds never
    /// count) and, in a round, the share of the target scored.
    #[test]
    fn a_step_reports_position_and_progress() {
        let mut e = Env::new(7, 3);
        let mut beaten = 0;
        for k in 0..2000u64 {
            let (kind, arg) = crate::bots::greedy_move(&e.run, k);
            let info = e.step(kind as i64, arg);
            assert!((0.0..=1.0).contains(&info.progress));
            if info.cleared {
                beaten += 1;
            }
            if info.done {
                assert_eq!(info.position, if info.won { 24 } else { beaten });
                if !info.won {
                    assert!(
                        info.progress > 0.0 && info.progress < 1.0,
                        "a loss keeps its round's progress"
                    );
                }
                return;
            }
            assert_eq!(
                info.position, beaten,
                "with no skips, position counts the blinds beaten"
            );
            assert_eq!(info.position, position(&e.run));
        }
    }
}

#[cfg(test)]
mod learner_tests {
    use super::*;

    /// With `auto`, the engine's cash-outs count as blinds beaten in the run's tally (the learner's report).
    #[test]
    fn the_engines_moves_count_in_the_tally() {
        let mut e = Env::new(21, 1);
        e.auto = true;
        e.skips = false;
        e.auto_steps();
        let mut rng = XorShift(8);
        let mut cleared = 0u64;
        for _ in 0..20000 {
            let k = e.learner_kinds();
            let mut m = random_move(&e.run, &mut rng);
            for _ in 0..20 {
                if k[m.0 as usize] {
                    break;
                }
                m = random_move(&e.run, &mut rng);
            }
            if !k[m.0 as usize] {
                continue;
            }
            let info = e.step(m.0 as i64, m.1);
            cleared += u64::from(info.cleared && !info.won);
            if info.done {
                let end = e.ended.take().expect("an ending");
                assert_eq!(
                    end.tally.blinds_beaten, cleared,
                    "cash-outs by the engine are counted"
                );
                if cleared > 0 {
                    return;
                }
                cleared = 0;
            }
        }
        panic!("no random run beat a blind");
    }

    /// A run's log (the learner's moves and the engine's own) replays it from its seed to the same end.
    #[test]
    fn a_runs_log_replays_it() {
        let mut e = Env::new(11, 3);
        e.auto = true;
        e.skips = false;
        e.auto_steps();
        let seed = e.run.cfg.seed.clone();
        let mut rng = XorShift(4);
        for _ in 0..5000 {
            let k = e.learner_kinds();
            let mut m = random_move(&e.run, &mut rng);
            for _ in 0..20 {
                if k[m.0 as usize] {
                    break;
                }
                m = random_move(&e.run, &mut rng);
            }
            if !k[m.0 as usize] {
                continue;
            }
            let ended = e.step(m.0 as i64, m.1);
            if ended.done {
                let mut cfg = RunConfig::new(&seed);
                cfg.stake = 3;
                let mut r = Run::new(cfg);
                for &(kind, arg) in &e.ended_log {
                    apply(&mut r, MoveKind::from_index(kind).unwrap(), arg)
                        .expect("each logged move replays");
                }
                assert!(r.phase == Phase::GameOver || r.won);
                assert_eq!(r.ante, ended.ante);
                return;
            }
        }
        panic!("the run never ended");
    }

    /// Lab #38 (B's rules): a rejected seed is never a training run's.
    #[test]
    fn rejected_seeds_are_never_played() {
        let mut probe = Env::new(5, 1);
        let mut first: Vec<String> = Vec::new();
        for _ in 0..50 {
            first.push(probe.run.cfg.seed.clone());
            probe.reset();
        }
        let banned: std::collections::HashSet<String> = first.iter().step_by(2).cloned().collect();
        let mut e = Env::new(5, 1);
        e.reject_seeds(std::sync::Arc::new(banned.clone()));
        for _ in 0..50 {
            assert!(
                !banned.contains(&e.run.cfg.seed),
                "{} was rejected",
                e.run.cfg.seed
            );
            e.reset();
        }
    }

    /// Lab #38 (B's test 4): the learner's input is the screen's and its own block's only: two fair copies of a
    /// position (the deck's order and every random stream drawn afresh, the screen the same) give the same input,
    /// along a run, in every phase.
    #[test]
    fn fair_copies_give_the_learner_the_same_input() {
        let mut e = Env::new(42, 3);
        e.auto = true;
        e.skips = false;
        e.auto_steps();
        let mut rng = XorShift(9);
        let mut checked = 0;
        let (mut with_plays, mut with_throws) = (0usize, 0usize);
        for step in 0..1200u64 {
            let copy = |salt: u64| {
                let mut c = Env::new(1, 3);
                c.run = crate::observe::fair_copy(&e.run, salt);
                c.high = e.high;
                let mut v = Vec::new();
                c.observe(&mut v);
                v
            };
            let (a, b) = (copy(step * 2 + 1), copy(step * 2 + 2));
            let mut mine = Vec::new();
            e.observe(&mut mine);
            assert_eq!(
                a, b,
                "two fair copies, one screen, at step {step} in {:?}",
                e.run.phase
            );
            assert_eq!(a, mine, "a fair copy shows what the run shows");
            checked += 1;
            // The play and discard candidates' parts are in the comparison (S, lab #38): count the screens that show
            // them, so the test is known to reach them.
            with_plays += usize::from(mine[CANDS_START] == 1.0);
            with_throws += usize::from(mine[DCANDS_START] == 1.0);
            let k = e.learner_kinds();
            let mut m = random_move(&e.run, &mut rng);
            for _ in 0..20 {
                if k[m.0 as usize] {
                    break;
                }
                m = random_move(&e.run, &mut rng);
            }
            if k[m.0 as usize] {
                e.step(m.0 as i64, m.1);
            }
        }
        assert!(checked > 1000);
        assert!(
            with_plays > 50 && with_throws > 20,
            "candidates shown on {with_plays} and {with_throws} screens"
        );
    }

    /// Lab #38 (Stage 0): with `auto`, the learner is never asked for a move with no decision in it: no cash-out
    /// screen, no blind choice with skips off, the jokers always in the teacher's order; and a move that changes
    /// nothing on the screen (B's test 3) is refused.
    #[test]
    fn the_learner_is_only_asked_for_decisions() {
        let mut nulls = 0;
        for seed in 0..6u64 {
            let mut e = Env::new(100 + seed, 3);
            e.auto = true;
            e.skips = false;
            e.auto_steps();
            let mut rng = XorShift(seed + 1);
            for _ in 0..1500 {
                assert_ne!(e.run.phase, Phase::RoundEval, "cash-out is the engine's");
                let open = e.learner_kinds().iter().filter(|&&x| x).count();
                assert!(
                    e.run.phase != Phase::BlindSelect || open > 1,
                    "a blind choice with nothing else to do is the engine's"
                );
                assert!(
                    e.run.phase == Phase::Round || crate::teacher::reorder(&e.run).is_none(),
                    "the jokers are in the teacher's order between hands"
                );
                let k = e.learner_kinds();
                assert!(!k[MoveKind::MoveJoker as usize] && !k[MoveKind::SkipBlind as usize]);
                assert!(LEARNER_NEVER.iter().all(|m| !k[*m as usize]));
                // A card moved onto itself changes nothing: refused.
                if e.run.phase == Phase::Round && e.run.hand.len() > 1 {
                    let mut c = Env {
                        run: e.run.clone(),
                        seeds: SeedSampler::new(1),
                        stake: 3,
                        episodes: 0,
                        tally: Tally::default(),
                        ended: None,
                        high: e.high,
                        auto: true,
                        skips: false,
                        full_actions: false,
                        reject: None,
                        log: Vec::new(),
                        ended_log: Vec::new(),
                        measure_order: false,
                        discards: true,
                        is_snapshot: false,
                    };
                    assert!(
                        c.step(MoveKind::MoveCard as i64, 0).refused,
                        "a card moved onto itself"
                    );
                }
                // Any move refused as null left the run itself as it was, not only the screen (B, lab #38): money,
                // deck, hand order, jokers, consumables and the random streams.
                {
                    let mut c = Env {
                        run: e.run.clone(),
                        seeds: SeedSampler::new(1),
                        stake: 3,
                        episodes: 0,
                        tally: Tally::default(),
                        ended: None,
                        high: e.high,
                        auto: false,
                        skips: false,
                        full_actions: false,
                        reject: None,
                        log: Vec::new(),
                        ended_log: Vec::new(),
                        measure_order: false,
                        discards: true,
                        is_snapshot: false,
                    };
                    let probe = random_move(&e.run, &mut XorShift(rng.0 ^ 0xA5));
                    if k[probe.0 as usize] {
                        let before = format!("{:?}", c.run);
                        let mut s0 = Vec::new();
                        encode(&screen(&c.run), &mut s0);
                        if apply(&mut c.run, probe.0, probe.1).is_ok() {
                            let mut s1 = Vec::new();
                            encode(&screen(&c.run), &mut s1);
                            if s1 == s0 {
                                nulls += 1;
                                assert_eq!(
                                    format!("{:?}", c.run),
                                    before,
                                    "a null move changed the run: {probe:?}"
                                );
                            }
                        }
                    }
                }
                // A random legal move among the learner's kinds.
                let mut m = random_move(&e.run, &mut rng);
                for _ in 0..20 {
                    if k[m.0 as usize] {
                        break;
                    }
                    m = random_move(&e.run, &mut rng);
                }
                if !k[m.0 as usize] {
                    continue;
                }
                e.step(m.0 as i64, m.1);
            }
        }
        eprintln!("null moves met and checked: {nulls}");
    }

    #[test]
    fn boss_blind_clear_does_not_double_count_position() {
        let mut e = Env::new(42, 1);
        e.auto = true;
        e.skips = false;
        e.start("BOSSPOS1");
        let mut expected_pos = 0;
        let mut obs = Vec::new();
        for _ in 0..30 {
            if e.run.phase == Phase::Round {
                if let Some(b) = e.run.blind.as_mut() {
                    b.chips = 1.0;
                }
                let info = e.step(MoveKind::Play as i64, 1);
                expected_pos += 1;
                assert!(info.cleared, "single play must clear 1-chip blind");
                assert_eq!(
                    info.position, expected_pos,
                    "position must increment by +1 per blind cleared (ante {})",
                    e.run.ante
                );
                assert_eq!(e.high, expected_pos, "high-water mark must match position");
                obs.clear();
                e.observe(&mut obs);
                assert_eq!(
                    obs[OBS_LEN], 0.0,
                    "without Hieroglyph/Petroglyph, paid-ahead col0 must stay 0.0 (ante {})",
                    e.run.ante
                );
                if expected_pos == 6 {
                    break;
                }
            } else if e.run.phase == Phase::Shop {
                e.step(MoveKind::LeaveShop as i64, 0);
            } else {
                e.auto_steps();
            }
        }
        assert_eq!(
            expected_pos, 6,
            "cleared two full antes including both bosses"
        );
    }

    #[test]
    fn learner_tail_encodes_stake_and_boss_reroll_and_full_actions_unlocks_moves() {
        // White Stake fresh run: stake rules all 0, can_reroll_boss = 0.
        let white = Env::new(9, 1);
        let mut obs = Vec::new();
        white.observe(&mut obs);
        assert_eq!(obs[OBS_LEN + LEARNER_CAN_REROLL_BOSS], 0.0);
        assert_eq!(
            &obs[OBS_LEN + LEARNER_STAKE_START..OBS_LEN + LEARNER_STAKE_START + 7],
            &[0.0; 7]
        );

        // Gold Stake (8): all 7 stake-rule floats are 1.0; Director's Cut with $10 sets can_reroll_boss = 1.0.
        let mut gold = Env::new(9, 8);
        gold.run.vouchers[crate::content::VoucherKind::DirectorsCut.index()] = true;
        gold.run.money = 15;
        gold.run.phase = Phase::BlindSelect;
        obs.clear();
        gold.observe(&mut obs);
        assert_eq!(obs[OBS_LEN + LEARNER_CAN_REROLL_BOSS], 1.0);
        assert_eq!(
            &obs[OBS_LEN + LEARNER_STAKE_START..OBS_LEN + LEARNER_STAKE_START + 7],
            &[1.0; 7]
        );

        // full_actions=false masks RerollBoss; full_actions=true unlocks it while still masking sorts.
        let k_stage0 = learner_kinds_full(&gold.run, true, false, false);
        let k_full = learner_kinds_full(&gold.run, true, false, true);
        assert!(!k_stage0[MoveKind::RerollBoss as usize]);
        assert!(k_full[MoveKind::RerollBoss as usize]);
        assert!(!k_full[MoveKind::SortRank as usize]);
        assert!(!k_full[MoveKind::SortSuit as usize]);
    }

    #[test]
    fn aura_limits_and_tight_consumable_legality_and_death_reorder() {
        use crate::card::{Edition, Enhancement, Rank};
        use crate::content::ConsumableKind;
        use crate::create::Consumable;
        use crate::shop::{RowItem, RowSlot, Shop};

        // 1. Aura exposes (1, 1) selection limits while still requiring an editionless card.
        assert_eq!(ConsumableKind::Aura.selection_limits(), Some((1, 1)));
        let mut e = Env::new(11, 1);
        e.run.select_blind().unwrap();
        let mk_cons = |kind: ConsumableKind| Consumable {
            kind,
            edition: Edition::None,
            cost: 3,
            sell_cost: 1,
            extra_value: 0,
            sort_id: 0,
        };
        let aura = mk_cons(ConsumableKind::Aura);
        assert!(e
            .run
            .can_use_consumable_any(&aura, crate::consumables::UseFrom::Slots));
        let cid0 = e.run.hand[0];
        assert!(e
            .run
            .can_use_consumable(&aura, &[cid0], crate::consumables::UseFrom::Slots));
        e.run.card_mut(cid0).edition = Edition::Foil;
        assert!(!e
            .run
            .can_use_consumable(&aura, &[cid0], crate::consumables::UseFrom::Slots));

        // 2. MoveCard + Death duplicates a high-rank Steel card onto a lower-rank card.
        let left_id = e.run.hand[0];
        let right_id = e.run.hand[1];
        e.run.card_mut(left_id).rank = Rank::King;
        e.run.card_mut(left_id).enhancement = Enhancement::Steel;
        e.run.card_mut(right_id).rank = Rank::Two;
        e.run.card_mut(right_id).enhancement = Enhancement::None;
        // Move the Steel King from pos 0 to pos 1 so it sits to the right of the Two.
        e.run.move_hand_card(0, 1).unwrap();
        assert_eq!(e.run.hand[1], left_id);
        e.run.consumables.push(mk_cons(ConsumableKind::Death));
        e.run.use_consumable(0, &[0, 1]).unwrap();
        assert_eq!(e.run.card(e.run.hand[0]).enhancement, Enhancement::Steel);
        assert_eq!(e.run.card(e.run.hand[0]).rank, Rank::King);

        // 3. In Shop phase, BuyAndUse is false for targeted Tarots and true for affordable Planets;
        //    UseConsumable is false when only holding a targeted Tarot.
        e.run.phase = Phase::Shop;
        e.run.money = 10;
        e.run.consumables.clear();
        e.run.consumables.push(mk_cons(ConsumableKind::Devil));
        e.run.shop = Some(Shop {
            row: vec![RowSlot {
                item: RowItem::Consumable(mk_cons(ConsumableKind::Chariot)),
                cost: 3,
                couponed: false,
            }],
            vouchers: vec![],
            boosters: vec![None, None],
        });
        let lk = legal_kinds(&e.run);
        assert!(!lk[MoveKind::BuyAndUse as usize]);
        assert!(!lk[MoveKind::UseConsumable as usize]);

        // Add an affordable Planet: BuyAndUse becomes legal.
        e.run.shop.as_mut().unwrap().row.push(RowSlot {
            item: RowItem::Consumable(mk_cons(ConsumableKind::Mercury)),
            cost: 3,
            couponed: false,
        });
        assert!(legal_kinds(&e.run)[MoveKind::BuyAndUse as usize]);
    }

    #[test]
    fn auto_env_reorders_photochad_play_and_log_replays_bit_exact() {
        use crate::card::{Edition, Enhancement, Rank, Seal, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        let mut e = Env::new(91, 1);
        e.auto = true;
        e.start("PHOTOENV1");
        e.step(MoveKind::SelectBlind as i64, 0);
        assert_eq!(e.run.phase, Phase::Round);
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
            let c = e.run.card_mut(e.run.hand[i]);
            c.rank = r;
            c.suit = s;
            c.enhancement = Enhancement::None;
            c.edition = Edition::None;
            c.seal = Seal::None;
        }
        e.run.jokers.push(Joker::new(J::Photograph, 1));
        e.run.jokers.push(Joker::new(J::HangingChad, 2));
        if let Some(b) = e.run.blind.as_mut() {
            b.chips = 1_000_000.0; // stay in Round after play so we inspect exact round_chips
        }
        let baseline_run = e.run.clone();
        let mask = 0b0000_1111u64; // A, A, K, K (Aces leftmost)
        let raw = crate::bots::preview(&baseline_run, mask).score;

        let log_before = e.log.len();
        let info = e.step(MoveKind::Play as i64, mask);
        assert!(!info.refused);
        assert!(
            e.run.round_chips > raw * 3.0,
            "Env auto play must reorder King leftmost for Photochad: raw={raw}, got={}",
            e.run.round_chips
        );
        // Replay emitted moves on baseline_run and verify exact bit-for-bit score match!
        let mut replay = baseline_run;
        for &(mk, marg) in &e.log[log_before..] {
            apply(&mut replay, MoveKind::from_index(mk).unwrap(), marg).unwrap();
        }
        assert!(
            (replay.round_chips - e.run.round_chips).abs() < 1e-9,
            "Replayed MoveCard + Play log must match Env score bit-for-bit"
        );
    }

    #[test]
    fn auto_env_reorients_reverse_death_and_log_replays_bit_exact() {
        use crate::card::{Edition, Enhancement, Rank, Seal, Suit};
        use crate::content::ConsumableKind;

        let mut e = Env::new(93, 1);
        e.auto = true;
        e.start("DEATHENV1");
        e.step(MoveKind::SelectBlind as i64, 0);
        assert_eq!(e.run.phase, Phase::Round);
        // Put a Steel Red-Seal Polychrome King at slot 0 (left) and a plain 2 of Clubs at slot 3 (right).
        let left_id = e.run.hand[0];
        let right_id = e.run.hand[3];
        {
            let c = e.run.card_mut(left_id);
            c.rank = Rank::King;
            c.suit = Suit::Hearts;
            c.enhancement = Enhancement::Steel;
            c.edition = Edition::Polychrome;
            c.seal = Seal::Red;
        }
        {
            let c = e.run.card_mut(right_id);
            c.rank = Rank::Two;
            c.suit = Suit::Clubs;
            c.enhancement = Enhancement::None;
            c.edition = Edition::None;
            c.seal = Seal::None;
        }
        e.run.give_consumable(ConsumableKind::Death);
        let baseline = e.run.clone();
        let log_before = e.log.len();
        // Select both slots (0 and 3): without auto-orientation, Death would destroy the King!
        let mask = (1u64 << 0) | (1u64 << 3);
        let info = e.step(MoveKind::UseConsumable as i64, mask << 8);
        assert!(!info.refused);
        // Both cards must now be Steel Red-Seal Polychrome Kings!
        let n_kings = e
            .run
            .hand
            .iter()
            .filter(|&&id| {
                let c = e.run.card(id);
                c.rank == Rank::King
                    && c.enhancement == Enhancement::Steel
                    && c.edition == Edition::Polychrome
                    && c.seal == Seal::Red
            })
            .count();
        assert_eq!(
            n_kings, 2,
            "Auto-oriented Death must copy the Steel Red-Seal Polychrome King onto the plain 2"
        );
        // Replay emitted MoveCard + UseConsumable on baseline and verify bit-exact match.
        let mut replay = baseline;
        for &(mk, marg) in &e.log[log_before..] {
            apply(&mut replay, MoveKind::from_index(mk).unwrap(), marg).unwrap();
        }
        assert_eq!(
            replay.hand.len(),
            e.run.hand.len(),
            "Replayed Death log must match Env hand length"
        );
        for (&rid, &eid) in replay.hand.iter().zip(e.run.hand.iter()) {
            let rc = replay.card(rid);
            let ec = e.run.card(eid);
            assert_eq!((rc.rank, rc.suit, rc.enhancement, rc.edition, rc.seal),
                       (ec.rank, ec.suit, ec.enhancement, ec.edition, ec.seal));
        }
    }

    #[test]
    fn auto_buy_and_pack_choose_atomically_swap_weakest_joker_and_replay_bit_exact() {
        use crate::content::{PackKind, BOOSTERS};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;
        use crate::packs::{OpenPack, PackCard};
        use crate::shop::{RowItem, RowSlot, Shop};

        // 1. Full-slot Shop Buy: holds 4 Eternal Cavendishes + 1 plain Joker (+4 Mult, sell=$1), money=$4,
        //    Shop offers Hologram ($5) -> affordable only via selling plain Joker ($4+$1=$5) and freeing slot 4!
        let mut e = Env::new(19, 8);
        e.auto = true;
        e.full_actions = true;
        e.run.phase = Phase::Shop;
        e.run.money = 4;
        e.run.joker_slots = 5;
        e.run.jokers.clear();
        for i in 0..4u64 {
            let mut c = Joker::new(J::Cavendish, i + 1);
            c.eternal = true;
            e.run.jokers.push(c);
        }
        let mut weak = Joker::new(J::Joker, 10);
        weak.sell_cost = 1;
        e.run.jokers.push(weak);
        e.run.shop = Some(Shop {
            row: vec![RowSlot {
                item: RowItem::Joker(Joker::new(J::Hologram, 20)),
                cost: 5,
                couponed: false,
            }],
            vouchers: vec![],
            boosters: vec![None, None],
        });

        assert!(e.learner_kinds()[MoveKind::Buy as usize], "Full-slot atomic Buy must be legal");
        let base_shop = e.run.clone();
        let log_before = e.log.len();
        let info = e.step(MoveKind::Buy as i64, 0);
        assert!(!info.refused, "Atomic SwapJoker Buy must succeed");
        assert_eq!(e.run.jokers.len(), 5);
        assert!(e.run.jokers.iter().any(|j| j.kind == J::Hologram));
        assert!(!e.run.jokers.iter().any(|j| j.kind == J::Joker));
        assert_eq!(e.run.money, 0);
        // Verify bit-exact replay from `e.log` on `base_shop`.
        let mut replay = base_shop;
        for &(mk, marg) in &e.log[log_before..] {
            apply(&mut replay, MoveKind::from_index(mk).unwrap(), marg).unwrap();
        }
        assert_eq!(replay.money, e.run.money);
        assert_eq!(
            replay.jokers.iter().map(|j| j.kind).collect::<Vec<_>>(),
            e.run.jokers.iter().map(|j| j.kind).collect::<Vec<_>>()
        );

        // 2. Full-slot Buffoon Pack PackChoose: replace plain Joker with Blueprint in one atomic step!
        e.run.phase = Phase::Pack;
        e.run.jokers.pop();
        let mut dead = Joker::new(J::AbstractJoker, 30);
        dead.perishable = true;
        dead.perish_tally = 0;
        dead.debuffed = true;
        e.run.jokers.push(dead);
        let buffoon_id = BOOSTERS
            .iter()
            .position(|b| b.kind == PackKind::Buffoon)
            .unwrap() as u8;
        e.run.pack = Some(OpenPack {
            booster: buffoon_id,
            cards: vec![PackCard::Joker(Joker::new(J::Blueprint, 31))],
            choices_left: 1,
            return_to: Phase::Shop,
        });
        assert!(e.learner_kinds()[MoveKind::PackChoose as usize], "Full-slot atomic PackChoose must be legal");
        let base_pack = e.run.clone();
        let log_before2 = e.log.len();
        let info2 = e.step(MoveKind::PackChoose as i64, 0);
        assert!(!info2.refused, "Atomic SwapJoker PackChoose must succeed");
        assert!(e.run.jokers.iter().any(|j| j.kind == J::Blueprint));
        assert!(!e.run.jokers.iter().any(|j| j.kind == J::AbstractJoker));
        let mut replay2 = base_pack;
        for &(mk, marg) in &e.log[log_before2..] {
            apply(&mut replay2, MoveKind::from_index(mk).unwrap(), marg).unwrap();
        }
        assert_eq!(
            replay2.jokers.iter().map(|j| j.kind).collect::<Vec<_>>(),
            e.run.jokers.iter().map(|j| j.kind).collect::<Vec<_>>()
        );
    }

    #[test]
    fn auto_blueprint_copies_burglar_on_select_blind_then_restores_cavendish_and_replays() {
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        let mut e = Env::new(77, 1);
        e.auto = true;
        e.run.phase = Phase::BlindSelect;
        e.run.jokers = vec![
            Joker::new(J::Burglar, 1),
            Joker::new(J::Blueprint, 2),
            Joker::new(J::Cavendish, 3),
        ];
        let base = e.run.clone();
        let log_before = e.log.len();
        let base_hands = e.run.hands_per_round;
        let info = e.step(MoveKind::SelectBlind as i64, 0);
        assert!(!info.refused);
        assert_eq!(e.run.phase, Phase::Round);
        // Burglar (+3) copied by Blueprint (+3) = +6 hands!
        assert_eq!(e.run.hands_left, base_hands + 6, "Blueprint must copy Burglar on SelectBlind for +6 hands");
        // Immediately restored to scoring order: Blueprint left of Cavendish!
        let kinds: Vec<J> = e.run.jokers.iter().map(|j| j.kind).collect();
        let bp_i = kinds.iter().position(|&k| k == J::Blueprint).unwrap();
        assert_eq!(kinds.get(bp_i + 1), Some(&J::Cavendish), "Blueprint must restore onto Cavendish after SelectBlind: {kinds:?}");
        // Full replay bit-exact!
        let mut replay = base;
        for &(mk, marg) in &e.log[log_before..] {
            apply(&mut replay, MoveKind::from_index(mk).unwrap(), marg).unwrap();
        }
        assert_eq!(replay.hands_left, e.run.hands_left);
        assert_eq!(
            replay.jokers.iter().map(|j| j.kind).collect::<Vec<_>>(),
            e.run.jokers.iter().map(|j| j.kind).collect::<Vec<_>>()
        );
    }

    #[test]
    fn auto_env_dynamically_retargets_blueprint_before_play_and_replays_bit_exact() {
        use crate::card::{Enhancement, Rank, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        let mut e = Env::new(88, 1);
        e.auto = true;
        let mut con = Joker::new(J::Constellation, 1);
        con.x_mult = 1.1;
        let mut holo = Joker::new(J::Hologram, 2);
        holo.x_mult = 4.5;
        let bp = Joker::new(J::Blueprint, 3);
        e.run.jokers = vec![bp, con, holo];
        apply(&mut e.run, MoveKind::SelectBlind, 0).unwrap();
        e.run.blind.as_mut().unwrap().chips = 1_000_000.0;
        let ranks = [
            Rank::Ace, Rank::Ace, Rank::Ten, Rank::Eight,
            Rank::Six, Rank::Five, Rank::Three, Rank::Two,
        ];
        for (i, &rk) in ranks.iter().enumerate() {
            let c = e.run.card_mut(e.run.hand[i]);
            c.rank = rk;
            c.suit = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][i % 4];
            c.enhancement = Enhancement::None;
        }
        let raw_score = crate::bots::preview(&e.run, 0b11u64).score;
        let base = e.run.clone();
        let log_before = e.log.len();
        let info = e.step(MoveKind::Play as i64, 0b11u64);
        assert!(!info.refused);
        assert!(
            e.run.round_chips > raw_score * 3.5,
            "Auto Play must move Blueprint onto Hologram x4.5 before scoring: raw={raw_score}, got={}",
            e.run.round_chips
        );
        let mut replay = base;
        for &(mk, marg) in &e.log[log_before..] {
            apply(&mut replay, MoveKind::from_index(mk).unwrap(), marg).unwrap();
        }
        assert!((replay.round_chips - e.run.round_chips).abs() < 1e-6);
    }

    #[test]
    fn auto_blueprint_copies_dna_and_mail_in_rebate_and_replays_bit_exact() {
        use crate::card::{Enhancement, Rank, Suit};
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        // 1. Blueprint + DNA on first-hand 1-card Play -> 2 permanent clones added to deck (+2 deck size)!
        let mut e = Env::new(91, 1);
        e.auto = true;
        e.run.jokers = vec![
            Joker::new(J::DNA, 1),
            Joker::new(J::Blueprint, 2),
            Joker::new(J::Cavendish, 3),
        ];
        apply(&mut e.run, MoveKind::SelectBlind, 0).unwrap();
        e.run.blind.as_mut().unwrap().chips = 1_000_000.0;
        let deck_before = e.run.playing_cards.len();
        let base = e.run.clone();
        let log_before = e.log.len();
        let info = e.step(MoveKind::Play as i64, 0b1u64);
        assert!(!info.refused);
        assert_eq!(
            e.run.playing_cards.len(),
            deck_before + 2,
            "Blueprint must copy DNA on first-hand 1-card play for 2 permanent clones"
        );
        let mut replay = base;
        for &(mk, marg) in &e.log[log_before..] {
            apply(&mut replay, MoveKind::from_index(mk).unwrap(), marg).unwrap();
        }
        assert_eq!(replay.playing_cards.len(), e.run.playing_cards.len());

        // 2. Blueprint + Mail-In Rebate on Discard matching rank -> +$10 instead of +$5!
        let mut e2 = Env::new(92, 1);
        e2.auto = true;
        e2.run.jokers = vec![
            Joker::new(J::MailInRebate, 1),
            Joker::new(J::Blueprint, 2),
            Joker::new(J::Cavendish, 3),
        ];
        e2.run.mail_rank = Rank::Ace;
        apply(&mut e2.run, MoveKind::SelectBlind, 0).unwrap();
        {
            let c = e2.run.card_mut(e2.run.hand[0]);
            c.rank = Rank::Ace;
            c.suit = Suit::Spades;
            c.enhancement = Enhancement::None;
        }
        let m_before = e2.run.money;
        let base2 = e2.run.clone();
        let log_before2 = e2.log.len();
        let info2 = e2.step(MoveKind::Discard as i64, 0b1u64);
        assert!(!info2.refused);
        assert_eq!(
            e2.run.money,
            m_before + 10,
            "Blueprint must copy Mail-In Rebate on matching-rank discard for +$10"
        );
        let mut replay2 = base2;
        for &(mk, marg) in &e2.log[log_before2..] {
            apply(&mut replay2, MoveKind::from_index(mk).unwrap(), marg).unwrap();
        }
        assert_eq!(replay2.money, e2.run.money);
    }

    #[test]
    fn shop_sell_consumable_masked_when_open_slot_and_no_reach() {
        use crate::card::Edition;
        use crate::content::ConsumableKind as C;
        use crate::create::Consumable;
        use crate::joker_data::JokerKind as J;
        use crate::jokers::Joker;

        let mk = |kind: C, sort_id: u64| Consumable {
            kind,
            sort_id,
            edition: Edition::None,
            extra_value: 0,
            cost: 3,
            sell_cost: 1,
        };
        let mut e = Env::new(103, 1);
        e.auto = true;
        apply(&mut e.run, MoveKind::SelectBlind, 0).unwrap();
        e.run.round_chips = e.run.blind.as_ref().unwrap().chips + 100.0;
        apply(&mut e.run, MoveKind::Play, 0b1u64).unwrap();
        apply(&mut e.run, MoveKind::CashOut, 0).unwrap();
        assert_eq!(e.run.phase, Phase::Shop);
        e.run.money = 30;
        e.run.consumable_slots = 2;
        e.run.consumables = vec![mk(C::Death, 1)];

        // 1. Open slot + rich (no shop item within $1 sell reach) + no Campfire => SellConsumable masked!
        let k1 = learner_kinds_full(&e.run, true, true, true);
        assert!(
            !k1[MoveKind::SellConsumable as usize],
            "Open-slot rich Shop without Campfire must mask SellConsumable"
        );

        // 2. Full consumable slots => SellConsumable allowed!
        e.run.consumables.push(mk(C::Tower, 2));
        let k2 = learner_kinds_full(&e.run, true, true, true);
        assert!(
            k2[MoveKind::SellConsumable as usize],
            "Full-slot Shop must allow SellConsumable"
        );
        e.run.consumables.pop();

        // 3. Active Campfire => SellConsumable allowed!
        e.run.jokers.push(Joker::new(J::Campfire, 9));
        let k3 = learner_kinds_full(&e.run, true, true, true);
        assert!(
            k3[MoveKind::SellConsumable as usize],
            "Shop with Campfire must allow SellConsumable"
        );
        e.run.jokers.pop();

        // 4. Selling reaches reroll cost ($4 money + $1 sell == $5 reroll) => SellConsumable allowed!
        e.run.money = e.run.reroll_cost - 1;
        let k4 = learner_kinds_full(&e.run, true, true, true);
        assert!(
            k4[MoveKind::SellConsumable as usize],
            "Shop where selling reaches reroll/item cost must allow SellConsumable"
        );
    }
}
