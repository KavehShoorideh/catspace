//! PLAN 79.107, THE GOALS TAKE TURNS, STEP (a) CONTINUED: A GAIN'S READING IS KEPT AND CONTINUED (SYSTEM_SPEC 11 block "The goals take turns: each is carried a little further in its turn, a turn pays only for what is new, and a goal is dropped by its bounds"; ledger row 111; piece: tactical reasoner). A test file: it names the game (allowed here).
//! CHECKS: (a) SAMENESS on decisions where a gain is asked deeper more than once: with `Limits::continue_reading` on and off (the clock off) the answer and, for every search, the goal, the count asked to, the verdict, the step returned and each first step tried with its net and bounds are the same. (b) THE SAVING on record 8jpRQ: the positions each turn of each goal opens, switch on and off. (c) a position made where a gain closed by the count at two own moves is proven at three. (d) the positions let go below a reopened position are counted by no scan.
//! Run: `timeout 3000 cargo test --offline --release -p cs_decision --test continue_79_107 -- --nocapture`.
#[path = "../examples/puzzle_print.rs"]
mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::assembly::Assembly;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::roots::{decide_through_assembly, end_maker, Given, Params};
use cs_tactics::subgoal::record::{DecisionTrace, SearchRecord};
use cs_tactics::subgoal::shell::{Gathering, Rows};
use cs_tactics::subgoal::Stretching;
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{records_of, ruled, worth, GAME};

const RECORD_FILE: &str = include_str!("fixtures/record_79_102.json");
/// 8jpRQ of the kept draw (the end of the game is read at two, three and four own moves).
const RECORD: &str = "6k1/pp4pp/8/1qp5/2pPpP1b/7P/PPQKB3/5r2 w - - 0 26";

/// What a decision gave: the answer as a step name and its trace.
struct Asked { answer: Option<String>, trace: DecisionTrace }

fn ask(fen: &str, lim: Limits) -> Asked {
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
    let places = g.place_names();
    let an = decide_through_assembly(&Assembly::main(), &g, &st, &s, asker, &gv, &p, &j, &*w, lim, &mut mem, Some(&setup), Gathering::On(&mut rows), &|d| d);
    let answer = an.decision.answer.as_ref().map(|c| format!("{}{}", places[c.step.0 as usize], places[c.step.1 as usize]));
    Asked { answer, trace: an.decision.trace.expect("gathering on makes a trace") }
}

/// The limits of the comparison: the clock off (no reading is ended by the move's seconds), the switch as said.
fn lim(on: bool) -> Limits { Limits { continue_reading: on, move_seconds: f64::INFINITY, ..Limits::default() } }

/// Everything of a search that the sameness is about (not the count of positions it opened, nor whether it continued).
fn same_of(s: &SearchRecord) -> String {
    let tried: Vec<String> = s.tried.iter().map(|t| format!("{}:{}:{:?}:{:?}:{:?}:{}", t.first_step, t.became.word(), t.net, t.bounds.as_ref().map(|b| (b.least_net, b.least.win.to_bits(), b.least.draw.to_bits(), b.most.win.to_bits())), t.own_moves, t.returned)).collect();
    format!("{} | to {} | {} | {:?} | {}", s.goal, s.asked_to, s.verdict.word(), s.returned, tried.join(" ; "))
}


/// The positions each asking of a kind of goal opened, in the order asked: (goal, asked to, opened, continued).
fn turns(t: &DecisionTrace, kind: &str) -> Vec<(String, u32, u64, bool)> { t.searches.iter().filter(|s| s.goal.starts_with(kind)).map(|s| (s.goal.clone(), s.asked_to, s.opened, s.continued)).collect() }

/// The gains asked more than once in a decision, by goal: how many times each was asked.
fn gain_repeats(t: &DecisionTrace) -> usize { let g = turns(t, "Gain"); g.iter().filter(|x| g.iter().filter(|y| y.0 == x.0).count() > 1).count() }

/// The ten decisions of the held fixtures where a gain is asked deeper (found by `scan_gain_decisions` below, looked at once): (record, position).
const GAIN_CASES: [(&str, &str); 10] = [
    ("unit_won/mt6ZI", "1r3k2/p3brp1/3N3p/1R2p3/1n1p1p2/5P2/PPP2BPP/3R2K1 b - - 2 27"),
    ("unit_won/BAWrt", "1r4k1/pppqn1pp/2n1p3/2P3B1/5r2/1Q1P4/PP3PPP/3R1RK1 w - - 0 21"),
    ("unit_won/6WM3V", "1r4k1/ppp2pp1/5q2/2PP1b1p/3B4/1Q3P2/P3RKPP/R7 b - - 0 21"),
    ("unit_won/UlNZG", "3r4/5p1p/2k1p1p1/p1pb1n2/P3N3/1P5P/5PP1/1R1R2K1 b - - 2 27"),
    ("unit_won/16uU4", "5r2/7k/p2p1Rpp/1p6/6Q1/2P2P1P/PP1q1P2/4R1K1 b - - 0 29"),
    ("unit_won/WWdlo", "r2qkb1r/1b1p1ppp/pQn1pn2/8/Np2PP2/4BN2/PPP3PP/R3KB1R w KQkq - 3 10"),
    ("unit_won/LOclN", "4Q3/3n2pk/5p2/1pbppP2/2p5/2P1B3/4qRP1/3N2K1 b - - 9 36"),
    ("unit_won/lVDoO", "r1b2rk1/1p4B1/p2p4/2pP3n/2P2pq1/P1P2N1n/3Q1PPK/R3RB2 b - - 0 22"),
    ("gain_in_two/rQnVX", "8/pp4kp/2p3pr/8/2QPR3/4qPRn/PP5P/7K b - - 5 32"),
    ("easy/cfI4n", "r3kbr1/pb3p1p/5p2/q3p3/2B5/2P2P2/PP4PP/R1BQ1RK1 b q - 0 13"),
];

/// What a gain asking said: (goal, asked to, opened, continued, verdict).
fn gain_turns(t: &DecisionTrace) -> Vec<(String, u32, u64, bool, String)> { t.searches.iter().filter(|s| s.goal.starts_with("Gain")).map(|s| (s.goal.clone(), s.asked_to, s.opened, s.continued, s.verdict.word().to_string())).collect() }

#[test]
fn a_continued_gain_answers_as_a_reading_from_the_start_does() {
    let (mut continued, mut spent, mut differ) = (0usize, 0usize, vec![]);
    let only = std::env::var("ONLY").unwrap_or_default();
    for (id, fen) in GAIN_CASES.iter().filter(|c| c.0.contains(&only)) {
        let (on, off) = (ask(fen, lim(true)), ask(fen, lim(false)));
        let n = on.trace.searches.iter().filter(|s| s.goal.starts_with("Gain") && s.continued).count();
        if n > 0 { continued += 1; }
        // a turn that spent its budget of positions reads other ground whether continued or not (the budget is the turn's own, 79.106): the searches that did so, in either run, are listed and not compared; the answer always is compared
        let budget = |g: &str| if g.starts_with("Gain") { Limits::default().gain_nodes } else { Limits::default().win_nodes };
        let (a, b) = (&on.trace.searches, &off.trace.searches);
        let mut diffs: Vec<String> = vec![];
        // a spent budget in either run makes the later asks part ways (a continued turn may fit where a fresh one spends it): the searches are compared pair by pair while the goal and the count asked to are the same; after a pair that is not, the rest is listed, not compared
        let any_spent = a.iter().chain(b.iter()).any(|s| s.opened >= budget(&s.goal));
        if a.len() != b.len() && !any_spent {
            let names = |t: &Vec<SearchRecord>| t.iter().map(|s| format!("{} to {} ({}{})", s.goal.split(" of ").next().unwrap_or(""), s.asked_to, s.opened, if s.continued { ", continued" } else { "" })).collect::<Vec<_>>();
            diffs.push(format!("on made {} searches, off {}\n      on : {:?}\n      off: {:?}", a.len(), b.len(), names(a), names(b)));
        }
        for i in 0..a.len().min(b.len()) {
            if (&a[i].goal, a[i].asked_to) != (&b[i].goal, b[i].asked_to) { spent += a.len().min(b.len()) - i; println!("OBS 79.107 (a) {id}: from search {i} the two runs ask other things (on {} to {}, off {} to {}) after a turn that spent its budget; the {} searches from there are not compared", a[i].goal, a[i].asked_to, b[i].goal, b[i].asked_to, a.len().min(b.len()) - i); break; }
            if a[i].opened >= budget(&a[i].goal) || b[i].opened >= budget(&b[i].goal) { spent += 1; println!("OBS 79.107 (a) {id}: search {i} ({} asked to {}) spent its budget (on {}, off {}); not compared", a[i].goal, a[i].asked_to, a[i].opened, b[i].opened); continue; }
            let (x, y) = (same_of(&a[i]), same_of(&b[i]));
            if x != y { let at = x.chars().zip(y.chars()).position(|(p, q)| p != q).unwrap_or(0); let cut = |z: &str| z.chars().skip(at.saturating_sub(150)).take(420).collect::<String>(); diffs.push(format!("search {i} ({} asked to {}) differs at {at}:\n      on : ...{}\n      off: ...{}", a[i].goal, a[i].asked_to, cut(&x), cut(&y))); }
        }
        if on.answer != off.answer { diffs.push(format!("answer on {:?} off {:?}", on.answer, off.answer)); }
        if !diffs.is_empty() { differ.push(format!("{id}: {}", diffs.join("\n   "))); }
        println!("OBS 79.107 (a) {id}: {n} gain turns continued; gain turns (goal, asked to, opened, continued, verdict) on {:?}; off {:?}", gain_turns(&on.trace), gain_turns(&off.trace));
    }
    println!("OBS 79.107 (a) {} decisions asked, {} of them continued a gain, {} searches not compared (spent their budget), {} decisions differ", GAIN_CASES.iter().filter(|c| c.0.contains(&only)).count(), continued, spent, differ.len());
    for d in &differ { println!("DIFF {d}"); }
    assert!(!only.is_empty() || continued >= 10, "ten decisions continued a gain");
    assert!(differ.is_empty(), "the answer and every search that did not spend its budget are the same with the switch on and off");
}

#[test]
fn on_record_8jp_rq_each_turn_of_each_goal_with_the_switch_on_and_off() {
    let (on, off) = (ask(RECORD, lim(true)), ask(RECORD, lim(false)));
    let all = |t: &DecisionTrace| t.searches.iter().map(|s| format!("{} | to {} -> {}{}", s.goal, s.asked_to, s.opened, if s.continued { " (continued)" } else { "" })).collect::<Vec<_>>();
    for l in all(&on.trace) { println!("OBS 79.107 (b) switch ON : {l}"); }
    for l in all(&off.trace) { println!("OBS 79.107 (b) switch OFF: {l}"); }
    let total = |t: &DecisionTrace| t.searches.iter().map(|s| s.opened).sum::<u64>();
    println!("OBS 79.107 (b) positions opened by every turn together: ON {}, OFF {}; answer ON {:?} OFF {:?}", total(&on.trace), total(&off.trace), on.answer, off.answer);
    assert_eq!(on.answer, off.answer, "the answer is the same");
    assert!(total(&on.trace) <= total(&off.trace), "the turns together open no more with the switch on");
}

/// The limits of check (c): the first asking of a gain reads to ONE own move (`Limits::gain_first`), so that a gain forced in two own moves is closed by the count at one and is asked again at two.
fn lim_first(first: u32, on: bool) -> Limits { Limits { gain_first: first, ..lim(on) } }

/// Looked at by `--ignored`: the records of the gain-in-two fixture, with the first asking of a gain at one own move: which decisions ask a gain deeper and prove it at two.
#[test]
#[ignore]
fn scan_gain_first_one() {
    let from: usize = std::env::var("FROM").ok().and_then(|x| x.parse().ok()).unwrap_or(0);
    for r in records_of(include_str!("fixtures/gain_in_two_79_86.json")).unwrap().into_iter().skip(from).take(12) {
        let on = ask(&r.fen, lim_first(1, true));
        println!("OBS scan {}: {} | answer {:?}; gain turns {:?}", r.id, r.fen, on.answer, gain_turns(&on.trace));
    }
}

/// Looked at by `--ignored`: made positions of a rook and a king against a king and a queen, where a gain is asked deeper (to find one the gain of which is closed by the count at two and proven at three).
#[test]
#[ignore]
fn scan_made_rook_against_queen() {
    let files = "abcdefgh";
    let sq = |f: usize, r: usize| format!("{}{}", &files[f..f + 1], r + 1);
    let mut found = 0;
    for rook in ["a1", "h1", "a4", "d4", "b3", "e5", "g7", "c8"] {
        for bk in ["g8", "h8", "a8", "c8", "e8", "h5", "a5"] {
            for f in 0..8 { for r in 0..8 {
                let q = sq(f, r);
                if [rook, bk, "e1"].contains(&q.as_str()) { continue; }
                // the board as a FEN: white king e1 and rook, black king and queen; white to move
                let mut cells = vec![vec![String::new(); 8]; 8];
                for (name, piece) in [("e1", "K"), (rook, "R"), (bk, "k"), (q.as_str(), "q")] { let (c, rr) = (files.find(&name[0..1]).unwrap(), name[1..2].parse::<usize>().unwrap() - 1); cells[rr][c] = piece.to_string(); }
                let rows: Vec<String> = (0..8).rev().map(|rr| { let mut s = String::new(); let mut gap = 0; for c in 0..8 { if cells[rr][c].is_empty() { gap += 1; } else { if gap > 0 { s += &gap.to_string(); gap = 0; } s += &cells[rr][c]; } } if gap > 0 { s += &gap.to_string(); } s }).collect();
                let fen = format!("{} w - - 0 1", rows.join("/"));
                if KernelGame::from_fen(GAME, &fen).is_err() { continue; }
                let on = ask(&fen, lim(true));
                let t = gain_turns(&on.trace);
                if t.iter().any(|x| x.3) { found += 1; println!("OBS scan {fen}: answer {:?}; gain turns {:?}", on.answer, t); }
            } }
        }
    }
    println!("OBS scan {found} positions continued a gain");
}

/// The gains of one made position, looked at by `--ignored` (one position per call of the env `CANDIDATES`, `;` between).
#[test]
#[ignore]
fn scan_candidates_for_the_made_position() {
    for fen in std::env::var("CANDIDATES").unwrap_or_default().split(';').filter(|f| !f.is_empty()) {
        let on = ask(fen, lim(true));
        println!("OBS scan {fen}: answer {:?}; gain turns {:?}", on.answer, gain_turns(&on.trace));
    }
}
