//! PLAN 79.102, THE STANDARD RECORD OF EACH FUNCTIONAL PIECE (SYSTEM_SPEC 11 "Every functional piece of a decision gives a standard output that can be printed"; ledger row 106; piece: tactical reasoner). A test file: it names the game (allowed here).
//! CHECK (i): on record 8jpRQ (`fixtures/record_79_102.json`: that one record of the kept draw, by id) the search record of the gain of worth 9 lists the first steps it tried; with the reading that does not stop at the first settled step (`Limits::whole_reading`, the existing measuring mode) at least two settled, each with its worst net gain, and one is marked returned and the other says why it was not. With the default reading the step that was never settled says that the reading stopped. Also: gathering off makes no record; gathering on moves no answer.
//! PLAN 79.103: these tests ask the searcher that returns the first proof (the assembly `before_79_103`), the reading plan 79.102 recorded; the searcher by bounds is held by `bounds_79_103.rs`.
//! Run: `timeout 900 cargo test --offline --release -p cs_decision --test record_79_102 -- --nocapture`.
#[path = "../examples/puzzle_print.rs"]
mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::roots::{end_maker, Doors, Given, Params};
use cs_tactics::subgoal::record::{DecisionTrace, Fate};
use cs_tactics::subgoal::shell::{Gathering, Rows};
use cs_tactics::subgoal::Stretching;
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{records_of, ruled, worth, GAME};

const REC: &str = include_str!("fixtures/record_79_102.json");

/// The answer the decision gave and its trace, with gathering on or off.
fn ask(lim: Limits, gather: bool) -> (Option<String>, Option<DecisionTrace>) {
    let recs = records_of(REC).unwrap();
    let rec = recs.iter().find(|r| r.id == "8jpRQ").expect("the record");
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let g = ruled();
    let (_, st) = world(GAME);
    let j = judge(GAME);
    let w = worth();
    let game = KernelGame::from_fen(GAME, &rec.fen).unwrap();
    let s = game.initial();
    let asker = g.mover(&s).unwrap();
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    let pictures = |m: &mut WorkingMemory, x: &<puzzle::R as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let mut mem = WorkingMemory::new();
    let mut rows = Rows::default();
    let places = g.place_names();
    let an = cs_tactics::roots::decide_through_assembly(&cs_tactics::assembly::Assembly::named("before_79_103").unwrap(), &g, &st, &s, asker, &gv, &p, &j, &*w, lim, &mut mem, Some(&setup), if gather { Gathering::On(&mut rows) } else { Gathering::Off }, &|d: Doors<puzzle::R, cs_tactics::ledger::Worth>| d);
    let step = an.decision.answer.as_ref().map(|c| format!("{}{}", places[c.step.0 as usize], places[c.step.1 as usize]));
    (step, an.decision.trace)
}

#[test]
fn the_gain_search_lists_two_settled_first_steps_and_marks_which_was_returned() {
    let lim = Limits { whole_reading: true, ..Limits::default() };
    let (_, trace) = ask(lim, true);
    let t = trace.expect("gathering on makes a trace");
    let gain9 = t.searches.iter().find(|s| s.goal.starts_with("Gain(9)")).expect("the search of the gain of worth 9");
    let settled: Vec<_> = gain9.tried.iter().filter(|x| x.became == Fate::Settled).collect();
    for x in &gain9.tried { println!("OBS 79.102 tried {}", x.words()); }
    assert!(settled.len() >= 2, "at least two first steps settled: {}", settled.len());
    assert!(settled.iter().all(|x| x.net.is_some() && !x.worst.is_empty() && x.own_moves.is_some()), "each settled step has its worst net gain");
    assert_eq!(settled.iter().filter(|x| x.returned).count(), 1, "one is marked returned");
    assert_eq!(gain9.returned.as_deref(), settled.iter().find(|x| x.returned).map(|x| x.first_step.as_str()), "the step marked returned is the step given to the decider");
    assert!(settled.iter().filter(|x| !x.returned).all(|x| x.why.contains("another step settled first")), "the others say why they were not returned");
}

#[test]
fn a_step_the_reading_never_settled_says_it_stopped_at_the_first_settled() {
    let (_, trace) = ask(Limits::default(), true);
    let t = trace.expect("a trace");
    let gain9 = t.searches.iter().find(|s| s.goal.starts_with("Gain(9)")).expect("the search of the gain of worth 9");
    let unsettled: Vec<_> = gain9.tried.iter().filter(|x| x.became == Fate::NotRead).collect();
    assert!(!unsettled.is_empty(), "a step the stretch did not settle is listed, not left out");
    assert!(unsettled.iter().all(|x| x.why.contains("stopped when another step settled")), "and says the reading stopped");
    assert!(t.worth_now.outcomes.is_some() && !t.worth_now.counts.is_empty() && !t.proposals.is_empty() && !t.decision.candidates.is_empty());
    println!("{}", cs_rep::serde_json::to_string(&t.to_json()).map(|s| s.len()).unwrap_or(0));
}

#[test]
fn gathering_off_makes_no_record_and_gathering_on_moves_no_answer() {
    let lim = Limits { move_seconds: f64::INFINITY, ..Limits::default() };
    let (off, none) = ask(lim, false);
    let (on, some) = ask(lim, true);
    assert!(none.is_none(), "gathering off: nothing is made");
    assert!(some.is_some());
    assert_eq!(off, on, "the answer is the same with the record on and off");
}
