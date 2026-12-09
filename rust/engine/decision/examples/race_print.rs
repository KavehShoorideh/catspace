//! PLAN 79.115 STAGE 1 PRINT (SYSTEM_SPEC 11 block "Each side has its own goals, kept and rolled forward ..."; ledger row 114): THE RACE AS A RECORD, a MEASURE, no verdict. For a position: the decision of `main` is asked once; then, for each first step the decision considers, ONE LINE: the step, our goal it brings nearer and `a` (its free distance after the step), the nearest goal of theirs and `b`, who is first, and beside it what the door `against` answered for that step in the SAME decision (read from the decision's record; nothing is called for it).
//! `a` and `b` are LEAST counts of own moves with the other side passing, not proofs (see `cs_tactics::subgoal::race`). The limit of every count is the decision's own `Limits::k`.
//! Run: `timeout 1800 cargo run --offline --release -p cs_decision --example race_print`.
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::assembly::Assembly;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::roots::{decide_through_assembly, end_maker, Analysis, Given, Params};
use cs_tactics::subgoal::race::{races_of_steps, StepRace};
use cs_tactics::subgoal::shell::{Gathering, Rows};
use cs_tactics::subgoal::Stretching;
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{ruled, worth, GAME};

/// 8jpRQ of the kept draw (the position of `first_steps_79_114.rs`).
pub const RECORD: &str = "6k1/pp4pp/8/1qp5/2pPpP1b/7P/PPQKB3/5r2 w - - 0 26";
/// The position of `against_79_105.rs`.
pub const FORK: &str = "6k1/8/1p6/4n3/8/7b/5PP1/1R2Q1K1 w - - 0 1";

/// What one run gave: the decision of `main`, its answer, the races of its steps, the lines, the seconds of each part.
pub struct Printed { pub answer: Option<String>, pub step_names: Vec<String>, pub races: Vec<StepRace>, pub lines: Vec<String>, pub decision_seconds: f64, pub race_seconds: f64 }

/// The decision of `main` at `fen` (the same call as the tests of plans 79.105 and 79.114 make), and, after it, the races of its steps.
pub fn run(tag: &str, fen: &str, with_races: bool) -> Printed {
    let lim = Limits::default();
    let assembly = Assembly::main();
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
    let t = std::time::Instant::now();
    let an: Analysis = decide_through_assembly(&assembly, &g, &st, &s, asker, &gv, &p, &j, &*w, lim, &mut mem, Some(&setup), Gathering::On(&mut rows), &|d| d);
    let decision_seconds = t.elapsed().as_secs_f64();
    let places = g.place_names().to_vec();
    let name = |s: (cs_game::placed::Place, cs_game::placed::Place)| format!("{}{}", places[s.0 as usize], places[s.1 as usize]);
    let answer = an.decision.answer.as_ref().map(|c| name(c.step));
    let mut steps: Vec<(cs_game::placed::Place, cs_game::placed::Place)> = vec![];
    for r in &an.decision.steps { if !steps.contains(&r.step) { steps.push(r.step); } }
    let t = std::time::Instant::now();
    let races = if !with_races { vec![] } else { races_of_steps(&assembly, &g, &st, &s, asker, &gv, &p, &j, &*w, lim, &steps, Some(&setup)) };
    let race_seconds = t.elapsed().as_secs_f64();
    let trace = an.decision.trace.as_ref().expect("gathering on makes a trace");
    let mut lines = vec![];
    for r in &races {
        let nm = name(r.step);
        let against = match trace.decision.candidates.iter().find(|c| c.step == nm).and_then(|c| c.against.as_ref()) { Some(a) => a.words(), None => "the door against was not asked for this step in the decision".into() };
        let ours = match r.nearest_ours { Some(i) => format!("goal [{}] a = {}", r.served[i].goal, r.served[i].d.as_ref().map(|d| d.words()).unwrap_or_else(|e| e.clone())), None => format!("no goal of ours brought nearer ({})", r.why_none) };
        let theirs = match r.nearest_theirs {
            Some(i) => format!("nearest of theirs [{}] ({}) b = {}", r.theirs[i].goal, r.theirs[i].label, r.theirs[i].d.as_ref().map(|d| d.words()).unwrap_or_else(|e| e.clone())),
            None => format!("none of their {} goals found within the limit{}", r.theirs.len(), if r.theirs.iter().any(|d| d.d.is_err()) { " (some could not be counted)" } else { "" }),
        };
        let first = r.race.as_ref().map(|x| x.first.word()).unwrap_or("no race");
        let open = match (&r.race_open, r.nearest_theirs_open) {
            (Some(ro), Some(i)) => format!("without their {} goals that already hold: nearest [{}] b = {} -> {}", r.theirs_holding, r.theirs[i].goal, r.theirs[i].d.as_ref().map(|d| d.words()).unwrap_or_else(|e| e.clone()), ro.first.word()),
            (Some(ro), None) => format!("without their {} goals that already hold: none found within the limit -> {}", r.theirs_holding, ro.first.word()),
            _ => String::new(),
        };
        lines.push(format!("OBS 79.115 {tag}: step {nm} | {ours} | {theirs} ({} goals of theirs counted) | {first} | {open} || against: {against}", r.theirs.len()));
    }
    let step_names = steps.iter().map(|x| name(*x)).collect();
    Printed { answer, step_names, races, lines, decision_seconds, race_seconds }
}

fn main() {
    for (tag, fen) in [("FORK", FORK), ("8jpRQ", RECORD)] {
        let out = run(tag, fen, true);
        println!("OBS 79.115 {tag}: decision of main answered {:?} in {:.2} s; the races of its {} steps took {:.2} s (limit of every count: Limits::k = {} own moves)", out.answer, out.decision_seconds, out.races.len(), out.race_seconds, Limits::default().k);
        for l in &out.lines { println!("{l}"); }
        if let Some(r) = out.races.iter().find_map(|r| r.race.as_ref()) { println!("OBS 79.115 {tag}: the text of a record: {}", r.words()); }
    }
}
