//! PLAN 79.82 STEP 1, THE DIAGNOSIS PRINT (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN" and the blocks on the end picture and the roots; ledger rows 68, 69, 73, 85; piece: tactical reasoner). A printing driver and a test source of the property; it names the game (allowed in an example driver).
//! THE PROPERTY (the whole interface of plan 79.82): for every position where some legal move of ours is declared by the rules an end for us, the first step of the analysis's answer is such a move. The rules are the referee here and only here (`referee`); nothing in the reasoning lists moves and asks the rules.
//! INTERFACE.
//!   cargo run --release -p cs_decision --example end_in_one_print -- <file.json> [count] [--verbose]
//!   `referee(game, state, asker) -> Vec<(Place, Place, String)>`   the steps of ours that the rules declare an end for us (from, to, the move's name).
//!   `diagnose(game, board, judge, leader, given, record, limits) -> Diagnosis`   for one record: the answer (the puzzle print's `ask_full`), whether the first step is an end by the rules, and where it went wrong in the tree's own words: `cause` is one code, `sub` the finer word, `lines` what was read (the root's end, the picture read at the other leader's place, the picture the board has after the ending move, the lacks, the root that answered).
//!   Prints one line a failing record (verbose: its lines), the table of causes as OBS lines with counts and up to three records a cause, and the seconds.
//! The codes of `cause`, in the order they are decided: `right` (not a failure); `no_end_exists` (the rules have no ending step: the record is not of the property); `slow` (the answer came after the seconds a puzzle may take); `picture_not_read` (no imagined end at the other leader's place has a way whose first move is an ending step; `sub` names what the board says of the rows: the picture read on the board as it would stand after the step against the rules' picture there, and the price and lacks the end has); `end_not_first` (the picture is had but another imagined end was made the root's); `root_had_not` (the root's end is that picture; the tree did not have it: the verdict and the deepest defect); `other_root_first` (the root has the ending plan; the answer was a plan of another root); `plan_differs` (the root's plan is a plan of one own move that is not an ending step).
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::{Place, Placed};
use cs_game::Game;
use cs_tactics::endpicture::{imagine_end, Ask, EndAsk, Limits as EndLimits, Target};
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_SECONDS};
use cs_tactics::roots::{win_roots, Given, Params, Why};
use cs_tactics::subgoal::Verdict;
use cs_tactics::surround::{borne_by, leader_dirs, mismatches, read as read_rules, read_rows, Mask};
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{ask_full, records_of, ruled, Record, GAME, R};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// The steps of ours the rules declare an end for us (THE REFEREE: the rules are asked here and nowhere in the reasoning).
pub fn referee(g: &R, s: &<R as Game>::State, asker: usize) -> Vec<(Place, Place, String)> {
    let foe = g.other(asker);
    let mut out = vec![];
    for m in g.moves(s) {
        let a = g.apply(s, &m);
        if let Some(o) = g.outcome(&a) { if o[asker] > o[foe] { let (f, t) = g.move_ends(s, &m); out.push((f, t, g.move_name(s, &m))); } }
    }
    out
}

#[derive(Debug, Clone)]
pub struct Diagnosis { pub phases: [f64; 3], pub opened: Vec<(String, usize)>, pub note: String, pub id: String, pub fen: String, pub answer: String, pub step: Option<String>, pub ok: bool, pub seconds: f64, pub cause: String, pub sub: String, pub lines: Vec<String> }

fn dir_words(st: &cs_tactics::sheet::base_graph::Static, m: Mask) -> String {
    let v: Vec<&str> = (0..st.directions.len()).filter(|d| m >> d & 1 == 1).map(|d| st.directions[d].as_str()).collect();
    if v.is_empty() { "-".into() } else { v.join(",") }
}

/// DIAGNOSE ONE RECORD (see the head).
pub fn diagnose(g: &R, st: &cs_tactics::sheet::base_graph::Static, j: &cs_tactics::ledger::Worth, leader: u8, gv: &Given, rec: &Record, lim: &Limits) -> Diagnosis {
    let mut d = Diagnosis { phases: [0.0; 3], opened: vec![], note: String::new(), id: rec.id.clone(), fen: rec.fen.clone(), answer: rec.answer.clone(), step: None, ok: false, seconds: 0.0, cause: String::new(), sub: String::new(), lines: vec![] };
    let Ok(game) = KernelGame::from_fen(GAME, &rec.fen) else { d.cause = "unread".into(); return d };
    let s = game.initial();
    let Some(asker) = g.mover(&s) else { d.cause = "unread".into(); return d };
    let foe = g.other(asker);
    let places = g.place_names();
    let kinds = g.kind_names();
    let ending = referee(g, &s, asker);
    let ending_names: Vec<String> = ending.iter().map(|x| format!("{}{}", places[x.0 as usize], places[x.1 as usize])).collect();
    let (a, full) = ask_full(g, st, j, leader, gv, rec, lim);
    d.step = a.raw_step.clone();
    d.seconds = a.seconds;
    d.phases = a.phases;
    d.opened = a.opened.clone();
    d.note = a.note.clone();
    d.lines.push(format!("ending steps by the rules: {ending_names:?}; the first step: {:?} (kind {}, verdict {}); {}", a.raw_step, a.kind, a.verdict, a.note));
    if ending.is_empty() { d.cause = "no_end_exists".into(); return d; }
    if a.raw_step.as_ref().is_some_and(|x| ending_names.contains(x)) { d.ok = true; d.cause = "right".into(); return d; }
    if a.late { d.cause = "slow".into(); d.sub = format!("{:.1} s", a.seconds); }
    // the picture of the other leader as the rules have it after an ending step, read on that board by the rows
    let foe_at = g.cells(&s).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2);
    let list = imagine_end(&EndAsk { game: g, board: st, state: &s, asker, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: EndLimits { k: lim.k, nodes: PUZZLE_END_NODES }, judge: j, prior: None, xray: true });
    let mate_moves: Vec<String> = ending.iter().map(|x| x.2.clone()).collect();
    let mut after_lines: Vec<String> = vec![];
    let mut after_mismatch: Vec<String> = vec![];
    for m in g.moves(&s).into_iter().filter(|m| mate_moves.contains(&g.move_name(&s, m))).take(1) {
        let after = g.apply(&s, &m);
        let part = st.position(g, &after);
        if let (Some((at, dirs)), Some(pic)) = (leader_dirs(st, &part, foe, leader), read_rules(g, st, &after, leader)) {
            let borne = borne_by(st, &part, asker, at, true);
            let rows = read_rows(st, &part, foe, dirs, at, at, &borne);
            let mism = mismatches(st, &part, asker, &pic, &rows);
            after_lines.push(format!("after {}: rules' picture: absent[{}] own[{}] free[{}] borne {}; the rows read on that board: absent[{}] own[{}] borne_by[{}] free[{}] borne {}; they differ in: {:?}", g.move_name(&s, &m), dir_words(st, pic.absent), dir_words(st, pic.own), dir_words(st, pic.free), pic.borne, dir_words(st, rows.absent), dir_words(st, rows.own), dir_words(st, rows.borne_by), dir_words(st, rows.free), rows.borne, mism.iter().map(|c| c.word()).collect::<Vec<_>>()));
            after_mismatch = mism.iter().map(|c| c.word().to_string()).collect();
        }
    }
    d.lines.extend(after_lines);
    d.lines.push(format!("imagined ends: made {}, listed {}, left {:?}, unread {:?}", list.made, list.ends.len(), list.left.iter().map(|l| (l.at_name.as_str(), format!("{:?}", l.why))).collect::<Vec<_>>(), list.unread.map(|u| u.word())));
    for e in list.ends.iter().take(8) {
        d.lines.push(format!("  end at {} (step {:?}) price {} lacks {:?} kept {:?} first moves {:?}", e.at_name, e.step.as_ref().map(|x| (&x.from, &x.to)), e.price, e.lacks(), e.kept(), e.first_moves()));
    }
    // the end at the leader's own place that has an ending step among the first moves of its ways
    let had = list.ends.iter().position(|e| e.step.is_none() && Some(e.at) == foe_at && e.price == 1 && e.first_moves().iter().any(|m| mate_moves.contains(m)));
    let here = list.ends.iter().find(|e| e.step.is_none() && Some(e.at) == foe_at);
    let Some(hi) = had else {
        d.cause = if d.cause.is_empty() { "picture_not_read".into() } else { d.cause.clone() + "+picture_not_read" };
        let own = match here {
            None => format!("no end listed at the leader's place ({:?})", list.left.iter().filter(|l| Some(l.at) == foe_at).map(|l| format!("{:?}", l.why)).collect::<Vec<_>>()),
            Some(e) if e.price != 1 => format!("the end at its place is priced {} ({} lacks: {:?})", e.price, e.lack_count, e.lacks()),
            Some(e) => format!("the end at its place has price 1 and its ways start with {:?}, not an ending step; lacks {:?}", e.first_moves(), e.lacks()),
        };
        let board = if after_mismatch.is_empty() { "the rows read after the step agree with the rules".to_string() } else { format!("after the step the rows disagree with the rules: {}", after_mismatch.join(","))};
        d.sub = format!("{board} | {own}");
        return d;
    };
    d.lines.push(format!("the picture is had: end #{hi} of the list"));
    let their = full.as_ref().and_then(|f| f.roots.iter().position(|r| r.why == Why::TheirLeader));
    let Some(f) = full else { d.cause = "root_had_not".into(); d.sub = "no reading".into(); return d };
    let Some(ri) = their else { d.cause = "root_had_not".into(); d.sub = "no root of their leader".into(); return d };
    let root = &f.roots[ri];
    d.lines.push(format!("their-leader root: {} ticked {:?} ends {} notes {:?}", root.label, root.ticked, root.ends.len(), root.notes));
    if hi != 0 { d.cause = "end_not_first".into(); d.sub = format!("the root's end is end 0 ({} at {}, price {}), not end {hi}", list.ends[0].at_name, list.ends[0].step.is_some(), list.ends[0].price); return d; }
    // where the root's end stands among the goals read
    let first_end: usize = f.roots[..ri].iter().map(|r| r.ends.len()).sum();
    let shown = &f.analysis.shown[first_end];
    if std::env::var("END_TREE").ok().as_deref() == Some(rec.id.as_str()) { d.lines.push(cs_tactics::subgoal::render(shown, &places, &kinds, &g.roles(), 12)); }
    d.lines.push(format!("the root's end read: verdict {} plan {:?}", shown.verdict.word(), shown.plan.iter().map(|(a, b)| format!("{}{}", places[*a as usize], places[*b as usize])).collect::<Vec<_>>()));
    let ok_plan = shown.plan.len() == 1 && ending_names.contains(&format!("{}{}", places[shown.plan[0].0 as usize], places[shown.plan[0].1 as usize]));
    if ok_plan {
        // some other root answered first
        let served = f.analysis.plan.as_ref().and_then(|p| p.steps.first()).map(|x| x.serves);
        let who = served.and_then(|e| f.analysis.root_ids.iter().position(|r| *r == e)).map(|i| { let mut acc = 0; for (ri2, r) in f.roots.iter().enumerate() { if i < acc + r.ends.len() { return format!("root {ri2} ({})", r.label); } acc += r.ends.len(); } "?".to_string() }).unwrap_or_else(|| "?".into());
        d.cause = "other_root_first".into();
        d.sub = format!("answered by {who}");
        return d;
    }
    match &shown.verdict {
        Verdict::OneMove { from, to } => { d.cause = "plan_differs".into(); d.sub = format!("the root's plan is {}{}", places[*from as usize], places[*to as usize]); }
        Verdict::No(c) => { d.cause = "root_had_not".into(); d.sub = format!("no: {}", c.words()); }
        Verdict::Needs { own_moves } => { d.cause = "root_had_not".into(); d.sub = format!("needs {own_moves} own moves (plan {:?})", shown.plan.iter().map(|(a, b)| format!("{}{}", places[*a as usize], places[*b as usize])).collect::<Vec<_>>()); }
        v => { d.cause = "root_had_not".into(); d.sub = v.word().to_string(); }
    }
    let _ = kinds;
    d
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let metered = cs_rep::meter::args_on(&args);   // plan 79.90: `--meter` prints the table by layer at the end
    let Some(path) = args.first() else { eprintln!("usage: end_in_one_print <file.json> [count] [--verbose]"); return; };
    let verbose = args.iter().any(|a| a == "--verbose");
    let count: Option<usize> = args.get(1).and_then(|x| x.parse().ok());
    let mut recs = records_of(&std::fs::read_to_string(path).expect("the puzzle file")).expect("records");
    if let Some(n) = count { recs.truncate(n); }
    let lim = Limits::default();
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let t0 = std::time::Instant::now();
    let out: Vec<Diagnosis> = recs.par_iter().map(|r| { let g = ruled(); let (_, st) = world(GAME); diagnose(&g, &st, &judge(GAME), leader, &gv, r, &lim) }).collect();
    if metered { rayon::broadcast(|_| cs_rep::meter::deposit()); }
    let mut by: BTreeMap<String, Vec<&Diagnosis>> = BTreeMap::new();
    for d in &out {
        if d.cause != "right" { println!("{} | {} | {} | answer {} | step {:?} | {:.1} s | {} | {}", d.id, d.fen, d.cause, d.answer, d.step, d.seconds, d.sub, if verbose { "" } else { "" }); if verbose { for l in &d.lines { println!("      {l}"); } } }
        by.entry(d.cause.clone()).or_default().push(d);
    }
    if args.iter().any(|a| a == "--all") { for d in &out { println!("OBS 79.82 record {}: {:.2} s (roots {:.2}, pictures {:.2}, analysis {:.2}); {}; opened {:?}", d.id, d.seconds, d.phases[0], d.phases[1], d.phases[2], d.note, d.opened); } }
    if args.iter().any(|a| a == "--profile") {
        // the three slowest records again, ONE AT A TIME (the parallel seconds above share the cores): where the seconds go (the roots of the end alone, the whole answer)
        let mut order: Vec<&Diagnosis> = out.iter().collect();
        order.sort_by(|a, b| b.seconds.partial_cmp(&a.seconds).unwrap());
        for d in order.iter().take(3) {
            let rec = recs.iter().find(|r| r.id == d.id).unwrap();
            let g = ruled();
            let (_, st) = world(GAME);
            let j = judge(GAME);
            let s = KernelGame::from_fen(GAME, &rec.fen).unwrap().initial();
            let asker = g.mover(&s).unwrap();
            let params = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: cs_tactics::limits::PUZZLE_TREE_NODES };
            let t = std::time::Instant::now();
            let w = win_roots(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &s, asker, &gv, &params, &j);
            let t_win = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let (a, full) = ask_full(&g, &st, &j, leader, &gv, rec, &lim);
            let t_all = t.elapsed().as_secs_f64();
            println!("OBS 79.82 profile {}: the roots of the end alone {:.2} s ({} roots, {} ends); the whole answer {:.2} s, won at the first stage {}, openings {}, the step {:?}", d.id, t_win, w.len(), w.iter().map(|r| r.ends.len()).sum::<usize>(), t_all, full.as_ref().is_some_and(|f| f.won), full.as_ref().map(|f| f.analysis.log.len()).unwrap_or(0), a.raw_step);
        }
    }
    let right = out.iter().filter(|d| d.ok).count();
    println!("OBS 79.82 end in one: asked {}; the first step is an end by the rules {}; no end exists {}", out.len(), right, out.iter().filter(|d| d.cause == "no_end_exists").count());
    for (c, v) in &by { if c != "right" { println!("OBS 79.82 cause {c}: {} records; e.g. {}", v.len(), v.iter().take(3).map(|d| d.id.as_str()).collect::<Vec<_>>().join(", ")); } }
    let mut subs: BTreeMap<String, Vec<&Diagnosis>> = BTreeMap::new();
    for d in out.iter().filter(|d| d.cause != "right" && d.cause != "no_end_exists") { subs.entry(format!("{} :: {}", d.cause, d.sub)).or_default().push(d); }
    for (c, v) in &subs { println!("OBS 79.82 cause detail {c}: {} records; e.g. {}", v.len(), v.iter().take(3).map(|d| d.id.as_str()).collect::<Vec<_>>().join(", ")); }
    let mut secs: Vec<f64> = out.iter().map(|d| d.seconds).collect();
    secs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !secs.is_empty() { println!("OBS 79.82 seconds a record: median {:.2}, most {:.2}; over {PUZZLE_SECONDS} s: {}", secs[secs.len() / 2], secs[secs.len() - 1], out.iter().filter(|d| d.seconds > PUZZLE_SECONDS).count()); }
    println!("OBS 79.82 {:.1} s in all", t0.elapsed().as_secs_f64());
    if metered { cs_rep::meter::print_total(out.len() as u64, None); }
}
