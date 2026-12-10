//! PLAN 79.111 PART (C), TEST (b): THE OTHER SIDE'S READING UNDER `with_negamax` AND UNDER `main`, printed on the position of `against_79_105.rs` (a taking answered by a forced gain of the other side in two of its own moves) and on record 8jpRQ. Differences are listed, no verdict: the numbers are one run (directional). The decision, the step it chose and what stood against each step it asked the door of are printed with the kind's own line (`reading`).
//! Run: `timeout 1800 cargo test --offline --release -p cs_decision --test negamax_79_111 -- --nocapture`.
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


/// The limits of these tests: the default ones, with the door asked of every candidate (so that what stands against a step that does not lead is read too).
fn lim() -> Limits { Limits::default() }

fn print_against(tag: &str, r: &Asked) {
    let t = r.an.decision.trace.as_ref().expect("gathering on makes a trace");
    println!("OBS 79.111 {tag}: answer {:?}; readings of the other side {}", r.answer(), t.decision.their_readings);
    for c in &t.decision.candidates {
        if let Some(a) = &c.against { println!("OBS 79.111 {tag}:   candidate {} score {:?}: {}", c.step, c.score, a.words()); }
    }
}

fn negamax() -> Assembly { Assembly::named("with_negamax").unwrap() }

#[test]
fn the_assembly_with_negamax_differs_from_main_in_the_door_against_only() {
    let (main, nm) = (Assembly::main(), negamax());
    assert_eq!(nm.kind_of("against").unwrap(), "negamax");
    assert_eq!(main.differing_doors(&nm), vec!["against"]);
    assert!(main.with("against", "negamax").unwrap().differing_doors(&nm).is_empty());
    assert_eq!(Assembly::names().len(), 7);
}

#[test]
fn the_other_sides_reading_on_the_position_of_the_forced_gain_in_two() {
    let t = std::time::Instant::now();
    let main = ask(FORK, &Assembly::main(), Limits { against_all: true, ..lim() });
    let s_main = t.elapsed().as_secs_f64();
    print_against("main (same_decision), FORK", &main);
    let t = std::time::Instant::now();
    let nm = ask(FORK, &negamax(), Limits { against_all: true, ..lim() });
    let s_nm = t.elapsed().as_secs_f64();
    print_against("with_negamax, FORK", &nm);
    println!("OBS 79.111 FORK seconds: main {s_main:.2}, with_negamax {s_nm:.2}; the answers: main {:?}, with_negamax {:?}", main.answer(), nm.answer());
    let tr = nm.an.decision.trace.as_ref().unwrap();
    assert!(tr.decision.their_readings > 0, "the door was asked");
    assert!(tr.decision.candidates.iter().filter_map(|c| c.against.as_ref()).all(|a| a.kind.starts_with("negamax")));
    assert_eq!(nm.us_after, Some(nm.asker), "the working memory is kept for the asker again after the question");
}

#[test]
fn the_other_sides_reading_on_record_8jpRQ() {
    let t = std::time::Instant::now();
    let main = ask(RECORD, &Assembly::main(), Limits { against_all: true, ..lim() });
    let s_main = t.elapsed().as_secs_f64();
    print_against("main (same_decision), 8jpRQ", &main);
    let t = std::time::Instant::now();
    let nm = ask(RECORD, &negamax(), Limits { against_all: true, ..lim() });
    let s_nm = t.elapsed().as_secs_f64();
    print_against("with_negamax, 8jpRQ", &nm);
    println!("OBS 79.111 8jpRQ seconds: main {s_main:.2}, with_negamax {s_nm:.2}; the answers: main {:?}, with_negamax {:?}", main.answer(), nm.answer());
    assert_eq!(nm.us_after, Some(nm.asker));
}
