//! PLAN 79.117 STAGE 1 PRINT (SYSTEM_SPEC 11 part "ONE WORKING GOAL, HELD AS A SEQUENCE OF SEGMENTS"; ledger row 115; piece: tactical reasoner, layer 4): THE SEQUENCE THE DOOR `setter` GIVES, a MEASURE, no verdict. This file names the game (a driver).
//! For a position text: the sequence found by the setter of the assembly `sequence` (its top goal, each segment with its goal in words, the units supposed taken away, its state, its first step and its seconds), how the whole is shown, whether it WORKS (`setter::works`) and why not if not, the step the candidate `sequence` plays and its seconds, and the step `main` plays and its seconds. Every line starts `OBS 79.117`; every number has its unit.
//! Run: `timeout 1800 cargo run --offline --release -p cs_decision --example sequence_print` (positions A, A2, B and the two made ones M1, M2), or `... sequence_print -- "<position text>" [--seconds S]`.
//! Beside it: `puzzle_print -- <file> 1 --assembly sequence --timeline 0.1` prints the questions of the same decision in the order they began (the setter's and each segment's reading are told there).
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::assembly::Assembly;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::roots::{Given, Params};
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{ask_full_with, ruled, GAME};

/// Position A (main answers the step from e1 to e5), A2 (A after two plies: the user's example) and B.
pub const A: &str = "6k1/8/1p6/4n3/8/7b/5PP1/1R2Q1K1 w - - 0 1";
pub const A2: &str = "6k1/8/8/1p2Q3/8/7b/5PP1/1R4K1 w - - 0 2";
/// PLAN 79.118: the two made positions of the trace of 79.117 (the unit guarded, and the fork position's neighbour with a pawn more).
pub const M1: &str = "6k1/8/8/1p6/6p1/4Q2b/5P2/1R4K1 w - - 0 1";
pub const M2: &str = "6k1/8/8/1p2Q3/6p1/7b/5PP1/1R4K1 w - - 0 2";
pub const B: &str = "6k1/pp4pp/8/1qp5/2pPpP1b/7P/PPQKB3/5r2 w - - 0 26";

/// What a run printed, for the tests.
pub struct Printed { pub lines: Vec<String>, pub candidate_step: Option<String>, pub main_step: Option<String>, pub sequences: usize, pub worked: bool }

fn setup() -> (puzzle::R, cs_game::graph::Static, Given, Params) {
    let lim = Limits::default();
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let (_, st) = world(GAME);
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    (ruled(), st, gv, p)
}

/// One position: the sequence, whether it works, and the steps of the candidate and of `main`, printed.
pub fn run(tag: &str, fen: &str, seconds: Option<f64>) -> Printed {
    let (g, st, gv, _p) = setup();
    let j = judge(GAME);
    let mut lim = Limits::default();
    if let Some(s) = seconds { lim.move_seconds = s; }
    let rec = puzzle::Record { id: tag.to_string(), fen: fen.to_string(), answer: String::new(), themes: vec![] };
    let places = g.place_names().to_vec();
    let kinds = g.kind_names().to_vec();
    let s = KernelGame::from_fen(GAME, fen).unwrap().initial();
    let mut out = Printed { lines: vec![], candidate_step: None, main_step: None, sequences: 0, worked: false };
    let mut say = |l: String| { println!("{l}"); out.lines.push(l); };
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    say(format!("OBS 79.117 {tag} position: {fen}; the move's seconds {:.1} s; limits k {} own moves", lim.move_seconds, lim.k));
    let candidate = Assembly::named("sequence").expect("the assembly `sequence` is kept");
    let t = std::time::Instant::now();
    let (cand, full) = ask_full_with(&candidate, &g, &st, &j, leader, &gv, &rec, &lim);
    let cand_seconds = t.elapsed().as_secs_f64();
    let mut worked = false;
    let mut sequences = 0usize;
    let mut lines: Vec<String> = vec![];
    if let Some(note) = full.as_ref().and_then(|f| f.decision.sequence.as_ref()) {
        sequences = note.sequences.len();
        worked = note.worked.is_some();
        lines.push(format!("OBS 79.117 {tag} setter {}: {} sequence(s) in {:.3} s (the readings of the segments and of theirs included)", note.setter, note.sequences.len(), note.seconds));
        for (i, q) in note.sequences.iter().enumerate() {
            lines.push(format!("OBS 79.117 {tag} sequence {}: by {}; top goal: {}; shown: {}", i + 1, q.by, q.top_words, q.shown.word()));
            lines.push(format!("OBS 79.117 {tag} sequence {} (79.118): ways tried {} ways; moves of the way played {} moves; the top goal was found asking the nearest end with {} own moves; own moves of the whole sequence {} own moves (less the first step {} own moves)", i + 1, q.ways_tried, q.moves_read, q.end_at.map(|n| n.to_string()).unwrap_or_else(|| "none".into()), q.own_moves_whole(), q.own_moves_whole().max(1) - 1));
            // PLAN 79.119: the way taken (arrival's joint way, its moves) and the units in its way (the segments before the end)
            lines.push(format!("OBS 79.117 {tag} sequence {} (79.119): the way taken [{}] ({} moves); the units in its way [{}]", i + 1, q.way.join(", "), q.way.len(), q.segments.iter().take(q.segments.len().saturating_sub(1)).map(|s| s.words.clone()).collect::<Vec<_>>().join("; ")));
            for (n, seg) in q.segments.iter().enumerate() {
                let away: Vec<String> = seg.supposes.iter().map(|&p| format!("{} on {}", g.kind_at(&s, p).map(|k| kinds[k as usize].clone()).unwrap_or_else(|| "unit".into()), places[p as usize])).collect();
                let first = seg.first.map(|(f, t)| format!("{}{}", places[f as usize], places[t as usize])).unwrap_or_else(|| "none".into());
                lines.push(format!("OBS 79.117 {tag} sequence {} segment {}: {}; units supposed taken away [{}]; state {}; first step {}; own moves {}; {:.3} s", i + 1, n + 1, seg.words, away.join(", "), seg.state.word(), first, seg.own_moves, seg.seconds));
            }
        }
        match &note.theirs { Some(t) => { lines.push(format!("OBS 79.117 {tag} their soonest, read once after the first step: {}", t.words())); lines.push(format!("OBS 79.117 {tag} (79.119) their goals counted at {:?}; left out for no gain {}; not found {}; could not be counted {}", t.open, t.no_gain, t.open.iter().filter(|d| d.upper().is_none()).count(), t.uncounted)); } None => lines.push(format!("OBS 79.117 {tag} their soonest: not read (no sequence had the clauses that come before it)")) }
        match note.worked {
            Some(i) => lines.push(format!("OBS 79.117 {tag} WORKS: sequence {} ({}): the decision plays its first step and asks nothing else", i + 1, note.sequences[i].says())),
            None => { lines.push(format!("OBS 79.117 {tag} does NOT work: {}", if note.why_not.is_empty() { "no sequence was set".to_string() } else { note.why_not.join("; ") })); lines.push(format!("OBS 79.117 {tag} where none works the candidate does what main does (the agenda is the proposers')")); }
        }
    } else {
        lines.push(format!("OBS 79.117 {tag} the setter gave no sequence note (no end is imagined, or the decision had no reading)"));
    }
    for l in lines { say(l); }
    say(format!("OBS 79.117 {tag} candidate `sequence` plays {} in {:.3} s", cand.step.clone().unwrap_or_else(|| "-".into()), cand_seconds));
    let t = std::time::Instant::now();
    let (m, _) = ask_full_with(&Assembly::main(), &g, &st, &j, leader, &gv, &rec, &lim);
    say(format!("OBS 79.117 {tag} `main` plays {} in {:.3} s", m.step.clone().unwrap_or_else(|| "-".into()), t.elapsed().as_secs_f64()));
    out.candidate_step = cand.step;
    out.main_step = m.step;
    out.sequences = sequences;
    out.worked = worked;
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let seconds: Option<f64> = args.iter().position(|a| a == "--seconds").and_then(|i| args.get(i + 1)).and_then(|x| x.parse().ok());
    match args.first().filter(|a| !a.starts_with("--")) {
        Some(fen) => { run("POS", fen, seconds); }
        None => { run("A", A, seconds); run("A2", A2, seconds); run("B", B, seconds); run("M1", M1, seconds); run("M2", M2, seconds); }
    }
}
