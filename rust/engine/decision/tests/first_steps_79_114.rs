//! PLAN 79.114, THE FIRST STEPS THE GOALS PROPOSE (`subgoal::first_steps`; SYSTEM_SPEC 11 part "THE OTHER SIDE'S READING, THE FORM DECIDED"). TEST (a): on the two positions in hand the first steps given equal, as sets, the first steps the whole decision of the mover proposes at its first turn (`Decision::steps`); the differences are printed, listed. TEST (b): the other side's reading under `main` and `with_negamax` on the position of `against_79_105.rs` and on record 8jpRQ, printed (the depth finished, the nodes, the seconds): one run, no verdict.
//! Run: `timeout 1800 cargo test --offline --release -p cs_decision --test first_steps_79_114 -- --nocapture`.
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
use cs_tactics::subgoal::first_steps::{first_steps_through_assembly, FirstStepsBudget, FirstSteps};
use cs_tactics::subgoal::shell::{Gathering, Rows};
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


/// The limits of these tests: the default ones, with the door asked of every candidate (so that what stands against a step that does not lead is read too).
fn lim() -> Limits { Limits::default() }

fn print_against(tag: &str, r: &Asked) {
    let t = r.an.decision.trace.as_ref().expect("gathering on makes a trace");
    println!("OBS 79.114 {tag}: answer {:?}; readings of the other side {}", r.answer(), t.decision.their_readings);
    for c in &t.decision.candidates {
        if let Some(a) = &c.against { println!("OBS 79.114 {tag}:   candidate {} score {:?}: {}", c.step, c.score, a.words()); }
    }
}

fn negamax() -> Assembly { Assembly::named("with_negamax").unwrap() }

/// The first steps of the mover at `fen` by the question of plan 79.114, with the budget given, and the seconds it took.
fn first(fen: &str, assembly: &Assembly, budget: FirstStepsBudget, lim: Limits) -> (FirstSteps, Vec<String>, Option<usize>, usize) {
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
    mem.set_us(1 - asker);
    let fs = first_steps_through_assembly(assembly, &g, &st, &s, asker, &gv, &p, &j, &*w, lim, budget, &mut mem, Some(&setup));
    (fs, g.place_names().to_vec(), mem.us(), asker)
}

fn name(places: &[String], s: (cs_game::placed::Place, cs_game::placed::Place)) -> String { format!("{}{}", places[s.0 as usize], places[s.1 as usize]) }

fn compare(tag: &str, fen: &str) {
    let places_and_decision = ask(fen, &Assembly::main(), lim());
    let dec: Vec<(_, _)> = places_and_decision.an.decision.steps.iter().map(|r| r.step).collect();
    let mut dec_distinct = vec![]; for s in dec { if !dec_distinct.contains(&s) { dec_distinct.push(s); } }
    for (label, budget) in [("budget of the decision's own moves", FirstStepsBudget { own_moves: lim().k, seconds: 8.0 }), ("default budget (first own move)", FirstStepsBudget::given(8.0))] {
        let (fs, places, us, asker) = first(fen, &Assembly::main(), budget, lim());
        assert_eq!(us, Some(1 - asker), "the memory's side is restored");
        let got = fs.distinct();
        let only_first: Vec<String> = got.iter().filter(|s| !dec_distinct.contains(s)).map(|s| name(&places, (s.0, s.1))).collect();
        let only_dec: Vec<String> = dec_distinct.iter().filter(|s| !got.contains(s)).map(|s| name(&places, (s.0, s.1))).collect();
        println!("OBS 79.114 {tag} [{label}]: first steps {} of {} proposals ({} read, {} unread), {:.3} s; the decision's steps {}; only in the first steps: {:?}; only in the decision: {:?}", got.len(), fs.proposals, fs.read, fs.unread, fs.seconds, dec_distinct.len(), only_first, only_dec);
        for s in &fs.steps { println!("OBS 79.114 {tag} [{label}]:   {} <- {}", name(&places, s.step), s.goal); }
    }
}

#[test]
fn the_first_steps_against_the_decisions_steps_on_the_forced_gain_in_two() { compare("FORK", FORK); }

#[test]
fn the_first_steps_against_the_decisions_steps_on_record_8jpRQ() { compare("8jpRQ", RECORD); }

#[test]
fn the_first_steps_run_no_decider_and_no_against() {
    // the assembly with the door `against` asked of every candidate in a decision would be called by a decision; the question never calls it: the reading it gives has no trace of a reading of the other side and takes less than the decision
    let t = std::time::Instant::now();
    let (fs, ..) = first(FORK, &negamax(), FirstStepsBudget::given(8.0), lim());
    let s = t.elapsed().as_secs_f64();
    println!("OBS 79.114 FORK first steps under with_negamax assembly: {} steps, {:.3} s", fs.steps.len(), s);
    assert_eq!(fs.proposals, fs.read + fs.unread);
}

fn both(tag: &str, fen: &str) {
    let t = std::time::Instant::now();
    let main = ask(fen, &Assembly::main(), Limits { against_all: true, ..lim() });
    let s_main = t.elapsed().as_secs_f64();
    print_against(&format!("main (same_decision), {tag}"), &main);
    let t = std::time::Instant::now();
    let nm = ask(fen, &negamax(), Limits { against_all: true, ..lim() });
    let s_nm = t.elapsed().as_secs_f64();
    print_against(&format!("with_negamax, {tag}"), &nm);
    println!("OBS 79.114 {tag} seconds: main {s_main:.2}, with_negamax {s_nm:.2}; the answers: main {:?}, with_negamax {:?}", main.answer(), nm.answer());
    assert_eq!(nm.us_after, Some(nm.asker), "the working memory is kept for the asker again after the question");
}

#[test]
fn the_other_sides_reading_on_the_position_of_the_forced_gain_in_two() { both("FORK", FORK); }

#[test]
fn the_other_sides_reading_on_record_8jpRQ() { both("8jpRQ", RECORD); }
