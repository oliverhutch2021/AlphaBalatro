//! The switch for the hand-written strategy rules (`learner::set_rules`): off, the play candidates are the plain
//! legal plays, best score first, and the switch reads back. Its own test binary, since the switch is process-wide.

use bm_core::env::{apply, MoveKind};
use bm_core::learner::{play_candidates, rules_on, set_rules, PLAY_CANDS};
use bm_core::{Phase, Run, RunConfig};

#[test]
fn rules_off_gives_plain_candidates_best_first() {
    assert!(rules_on(), "the rules are on by default");
    set_rules(false);
    assert!(!rules_on());
    let mut checked = 0;
    for i in 0..40 {
        let mut run = Run::new(RunConfig::new(&format!("RULES{i:03}")));
        if apply(&mut run, MoveKind::SelectBlind, 0).is_err() || run.phase != Phase::Round {
            continue;
        }
        let c = play_candidates(&run, 0x5EED + i as u64);
        assert!(!c.is_empty() && c.len() <= PLAY_CANDS);
        for w in c.windows(2) {
            assert!(w[0].score.score >= w[1].score.score, "rules off: best score first");
        }
        checked += 1;
    }
    assert!(checked >= 30, "only {checked} rounds reached");
    set_rules(true);
    assert!(rules_on());
}
