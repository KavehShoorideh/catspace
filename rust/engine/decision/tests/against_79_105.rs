//! PLAN 79.105, THE OTHER SIDE READ BY THE SAME DECISION, THE ASKER TURNED ROUND; WHAT STANDS AGAINST A STEP IS A DOOR (SYSTEM_SPEC 11 block "The other side is read by the same decision, the asker turned round; what stands against a step is a door"; ledger row 110). A test file: it names the game (allowed here). The piece only: no measure of play.
//! CHECKS: (a) a capture answered by a forced gain of the other side in two of its own moves, which the exchange at once does not see: under `end_and_exchange` the capture is chosen, under `same_decision` it is not, and the record names their step; (b) the turning round: turned twice is the same outcomes, and a win of one is the loss of the other; (c) where no candidate is asked of the door the answer and the record are the same under both kinds; (d) the bound stops an inner reading, and without the bound the same step is still found; (e) the working memory is as it was after the question (`mem.us()` restored), and the door is the eighth of the assembly.
//! Run: `timeout 1800 cargo test --offline --release -p cs_decision --test against_79_105 -- --nocapture`.
#[path = "../examples/puzzle_print.rs"]
mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::assembly::{Assembly, DOORS};
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::roots::{decide_through_assembly, end_maker, Analysis, Given, Params};
use cs_tactics::subgoal::shell::{turned_round, Gathering, Outcomes, Rows, Stop};
use cs_tactics::subgoal::Stretching;
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{ruled, worth, GAME};

/// 8jpRQ of the kept draw: the leading step is proven against every reply, so the door is asked of no candidate (check (c)).
const RECORD: &str = "6k1/pp4pp/8/1qp5/2pPpP1b/7P/PPQKB3/5r2 w - - 0 26";
/// A position made for check (a): white may take the bishop on h3 with the pawn of g2 (a gain of three; the exchange at once sees nothing against it). That leaves f3 without its guard, and the knight of e5 goes to f3 with check on the king and the queen of e1: a forced gain of the queen in two of its own moves. The rook's taking of the pawn on b6 and the queen's taking of the knight keep the guard.
const FORK: &str = "6k1/8/1p6/4n3/8/7b/5PP1/1R2Q1K1 w - - 0 1";

/// What a decision of an assembly gave at a position: the analysis (its decision, its trace), the places' names and the working memory's side after the question.
struct Asked { an: Analysis, places: Vec<String>, us_after: Option<usize>, asker: usize }

impl Asked {
    fn step_name(&self, c: &cs_tactics::roots::Choice) -> String { format!("{}{}", self.places[c.step.0 as usize], self.places[c.step.1 as usize]) }
    fn answer(&self) -> Option<String> { self.an.decision.answer.as_ref().map(|c| self.step_name(c)) }
}

fn ask(fen: &str, assembly: &Assembly, lim: Limits) -> Asked {
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let g = ruled();
    let (_, st) = world(GAME);
    let j = judge(GAME);
    let w = worth();
    let game = KernelGame::from_fen(GAME, fen).unwrap();
    let s = game.initial();
    let asker = g.mover(&s).unwrap();
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    let pictures = |m: &mut WorkingMemory, x: &<puzzle::R as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let mut mem = WorkingMemory::new();
    let mut rows = Rows::default();
    let an = decide_through_assembly(assembly, &g, &st, &s, asker, &gv, &p, &j, &*w, lim, &mut mem, Some(&setup), Gathering::On(&mut rows), &|d| d);
    Asked { an, places: g.place_names().to_vec(), us_after: mem.us(), asker }
}

/// The limits of these tests: the default ones (the positions are small; the clock does not end a reading in them).
fn lim() -> Limits { Limits::default() }


fn row<'a>(r: &'a Asked, step: &str) -> &'a cs_tactics::subgoal::record::CandidateRecord {
    r.an.decision.trace.as_ref().expect("gathering on makes a trace").decision.candidates.iter().find(|c| c.step == step).unwrap_or_else(|| panic!("no candidate {step}"))
}

fn reference() -> Assembly { Assembly::named("before_79_105").unwrap() }

#[test]
fn a_forced_gain_of_the_other_side_in_two_moves_is_seen_by_the_same_decision_and_not_by_the_exchange_at_once() {
    let before = ask(FORK, &reference(), lim());
    let now = ask(FORK, &Assembly::main(), lim());
    println!("OBS 79.105 (a) under end_and_exchange the answer is {:?}; under same_decision {:?}", before.answer(), now.answer());
    assert_eq!(before.answer().as_deref(), Some("g2h3"), "the exchange at once sees nothing against the taking");
    assert_ne!(now.answer().as_deref(), Some("g2h3"), "the same decision sees the fork");
    let r = row(&now, "g2h3");
    let a = r.against.as_ref().expect("the door was asked of the taking");
    println!("OBS 79.105 (a) the record of g2h3: {}", a.words());
    assert_eq!(a.their_step.as_deref(), Some("e5f3"), "the record names their step: the knight to the square that forks");
    assert_eq!(a.kind, "same_decision");
    let (theirs, ours) = (a.theirs.expect("their outcomes"), a.ours.expect("ours, turned"));
    assert!((ours.score() - (1.0 - theirs.score())).abs() < 1e-9, "ours is theirs turned round");
    assert!(r.score.unwrap() < row(&before, "g2h3").score.unwrap(), "the taking is scored lower than the exchange at once scored it");
    // the reference kind's rows name no step of theirs
    assert!(row(&before, "g2h3").against.as_ref().is_none_or(|x| x.their_step.is_none() && x.kind == "end_and_exchange"));
    // the depth: at depth 0 the assembly main asks the reference kind and answers as it does
    let flat = ask(FORK, &Assembly::main(), Limits { against_depth: 0, ..lim() });
    assert_eq!(flat.answer(), before.answer(), "depth 0 is the reference kind");
    assert!(row(&flat, "g2h3").against.as_ref().is_none_or(|x| x.kind == "end_and_exchange"));
}

#[test]
fn turned_round_swaps_a_win_and_a_loss_and_twice_is_the_same() {
    for o in [Outcomes { win: 0.7, draw: 0.1, loss: 0.2 }, Outcomes { win: 0.0, draw: 1.0, loss: 0.0 }, Outcomes { win: 0.25, draw: 0.5, loss: 0.25 }] {
        let t = turned_round(o);
        assert_eq!((t.win, t.draw, t.loss), (o.loss, o.draw, o.win));
        assert_eq!(turned_round(t), o, "turned twice is the same outcomes");
        assert!((t.score() - (1.0 - o.score())).abs() < 1e-12);
    }
}

#[test]
fn where_the_door_is_asked_of_no_candidate_the_answer_and_the_record_are_the_same_under_both_kinds() {
    let (a, b) = (ask(RECORD, &reference(), lim()), ask(RECORD, &Assembly::main(), lim()));
    let (ta, tb) = (a.an.decision.trace.as_ref().unwrap(), b.an.decision.trace.as_ref().unwrap());
    println!("OBS 79.105 (c) answers {:?} and {:?}; readings of the other side {} and {}", a.answer(), b.answer(), ta.decision.their_readings, tb.decision.their_readings);
    assert_eq!(a.answer(), b.answer());
    assert_eq!((ta.decision.their_readings, tb.decision.their_readings), (0, 0), "the leading step is proven against every reply: the door is asked of none");
    assert_eq!(ta.decision.candidates.len(), tb.decision.candidates.len());
    for (x, y) in ta.decision.candidates.iter().zip(&tb.decision.candidates) {
        assert_eq!((&x.step, x.left, x.outcomes, x.p, x.q, x.q_read), (&y.step, y.left, y.outcomes, y.p, y.q, y.q_read));
        assert!(x.against.is_none() && y.against.is_none());
    }
    assert_eq!(ta.decision.chosen, tb.decision.chosen);
    assert_eq!(ta.decision.next_best, tb.decision.next_best);
}

#[test]
fn the_bound_stops_an_inner_reading_and_without_it_the_same_step_is_still_found() {
    let with = ask(FORK, &Assembly::main(), lim());
    let a = row(&with, "g2h3").against.clone().expect("asked");
    println!("OBS 79.105 (d) with the bound: {}", a.words());
    assert!(a.to_beat.is_some(), "the taking leads and has a next best: a bound was given down");
    assert!(a.stopped_by_bound, "a step of the other side is proven to reach it");
    assert_eq!(a.trace.as_ref().map(|t| t.decision.stop.as_str()), Some("beaten_by_bound"));
    // asked of every candidate the door is given no bound, and the same step of theirs is found
    let all = ask(FORK, &Assembly::main(), Limits { against_all: true, ..lim() });
    let b = row(&all, "g2h3").against.clone().expect("asked");
    println!("OBS 79.105 (d) without the bound: {}", b.words());
    assert_eq!(b.to_beat, None);
    assert!(!b.stopped_by_bound);
    assert_eq!(b.their_step, a.their_step, "without the bound the same step is found");
    assert_eq!(Stop::Beaten.word(), "a step of its own is proven to reach the bound to beat");
}

#[test]
fn the_door_is_the_eighth_main_names_same_decision_and_the_working_memory_is_as_it_was() {
    assert_eq!(DOORS.len(), 10, "PLAN 79.116 added the ninth door, `aim`, after `against`; PLAN 79.117 the tenth, `setter`");
    assert_eq!(DOORS[7], "against");
    let (main, before) = (Assembly::main(), reference());
    assert_eq!(main.kind_of("against").unwrap(), "same_decision");
    assert_eq!(before.kind_of("against").unwrap(), "end_and_exchange");
    assert_eq!(main.differing_doors(&before), vec!["against"]);
    assert_eq!(main.with("against", "end_and_exchange").unwrap().differing_doors(&before), Vec::<&str>::new());
    assert!(main.with("against", "nokind").unwrap_err().contains("same_decision"));
    // the decision sets the side the memory is kept for; the inner decision (the other side's) sets it for itself and gives it back
    let r = ask(FORK, &main, lim());
    assert!(r.an.decision.trace.as_ref().unwrap().decision.their_readings > 0, "the door was asked, so an inner decision ran");
    assert_eq!(r.us_after, Some(r.asker), "the working memory is kept for the asker again after the question");
}
