//! PLAN 79.96 STEP 5 (D), A GOAL NOT YET READ DOES NOT ENTER THE CHOICE (SYSTEM_SPEC 11 "The chance of a goal not yet proven is the cohesion of its line"; ledger rows 102, 98, 100). Tests of the piece only (this file names the game: a test source). The step rows of the decision: p and q are had from PROVEN readings only; an unread goal a step serves is listed in the row as an estimate not used, and its chance is not in the outcomes.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::ledger::Worth;
use cs_tactics::limits::Limits;
use cs_tactics::roots::{decide_through, end_maker, Analysis, Doors, Given, Params as RootParams};
use cs_tactics::subgoal::shell::{ByUnits, Gathering};
use cs_tactics::subgoal::{Outlook, Stretching};
use driver::{given, judge, leader_kind, world};

fn worth() -> ByUnits { ByUnits::from_record(include_str!("../../value/tests/fixtures/value.fixture")).expect("the fitted table of layer 3's fixture") }

fn setup() -> (KernelGame, cs_tactics::sheet::base_graph::Static, Worth, u8, Given) {
    let (g, st) = world("chess");
    let leader = leader_kind(&g, "chess");
    let kinds = g.kind_names();
    let worths: Vec<(u8, i64)> = given("chess", "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    (g, st, judge("chess"), leader, Given { leader, worths })
}

/// The decision of a position as the puzzle driver asks it, with `limits`, through the doors `change` gives.
fn decide_with<F: for<'d, 'p> Fn(Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth>>(fen: &str, limits: Limits, change: F) -> (Option<String>, Analysis) {
    let (g, st, j, leader, gv) = setup();
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let asker = g.turn(&s);
    let p = RootParams { k: 3, end_nodes: 200_000, tree_nodes: 4000 };
    let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let stretch = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let an = decide_through(&g, &st, &s, asker, &gv, &p, &j, &worth(), limits, &mut WorkingMemory::new(), Some(&stretch), Gathering::Off, &change);
    let names = g.place_names();
    let step = an.read.plan.as_ref().and_then(|p| p.steps.first()).map(|x| format!("{}{}", names[x.from as usize], names[x.to as usize]));
    (step, an)
}

/// The record the builder of 79.94 found wrong: a step toward an end unread at its asking (chance one half) beat a unit won for certain.
const WWDLO: &str = "r2qkb1r/1b1p1ppp/pQn1pn2/8/Np2PP2/4BN2/PPP3PP/R3KB1R w KQkq - 3 10";

fn inf() -> Limits { Limits { move_seconds: f64::INFINITY, ..Limits::default() } }

#[test]
fn a_goal_not_yet_read_gives_the_row_p_and_q_of_nought_and_is_shown_as_an_estimate_not_used() {
    let (step, an) = decide_with(WWDLO, inf(), |d| d);
    let rows = &an.decision.steps;
    assert!(!rows.is_empty());
    let mut with_unread = 0;
    for r in rows {
        let proven_ours = an.decision.ours.iter().any(|h| h.end && h.outlook == Outlook::Proven && h.step == Some(r.step));
        if !r.unread.is_empty() {
            with_unread += 1;
            assert!(r.unread.iter().all(|(_, c)| *c > 0.0 && *c <= 1.0), "its chance by nearness is shown: {:?}", r.unread);
            if !proven_ours { assert_eq!(r.p, 0.0, "an unread end of ours gives p of nought in {}: {:?}", r.name, r); }
        }
        // the outcomes are the mixture of p, q and the state left: the estimate is in the row and not in them
        if let (Some(o), Some(l)) = (r.outcomes, r.left) { let m = cs_tactics::subgoal::shell::step_outcomes(r.p, r.q, r.ours_first, Some(l)).unwrap(); assert!((m.score() - o.score()).abs() < 1e-12); }
    }
    println!("OBS 79.96 test: {WWDLO} answer {step:?}; {} step rows, {with_unread} with an unread goal shown", rows.len());
    assert!(with_unread > 0, "the record has a step toward an unread end");
}

#[test]
fn a_step_toward_an_unread_end_does_not_beat_a_unit_won_for_certain() {
    // the record's own step is the one the unit won: with the estimate out of the choice it is the answer (79.94's builder: it was not)
    let (step, _an) = decide_with(WWDLO, inf(), |d| d);
    println!("OBS 79.96 test: {WWDLO} the answer is {step:?}");
    assert_eq!(step.as_deref(), Some("b6b7"));
}
