//! PLAN 79.86 STEP 2, THE TABLE OF CAUSES FOR A GAIN FORCED IN TWO OWN MOVES (SYSTEM_SPEC 11 blocks "The roots are made and read stage by stage from the stake down", "The end of the game for us, forced within the limit", "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 91, 90, 85, 68; piece: tactical reasoner). A printing driver and the source of a test: nothing in the reasoning reads it. It names the game (allowed in an example driver). The referee (rules and given worths) is `unit_won_print`'s, reused: it is for the test only.
//! THE PROPERTY (the test is `tests/gain_in_two_79_86.rs`): for every record of the dev set the first step of the answer equals the record's first step or passes the referee of 79.84; no record over `PUZZLE_SECONDS`.
//! INTERFACE.
//!   cargo run --offline --release -p cs_decision --example gain_in_two_print -- <file.json> [count] [--verbose] [--only ID]
//!   `diagnose(game, board, judge, leader, given, record, limits) -> Row`   for one record, in the tree's own words: the stage that answered and the kind of its step; whether the record's first step is among the candidates (the first steps of the ways of the roots of their units, `Seat::their_roots` and the one generator of means); and after the record's step, for each legal reply, whether a gain is kept at the position then (`Seat::gains_on_offer`, the one generator of means toward each, `replies::gain_taken`, the gain at least the worth of the unit the record's line takes and more than what the reply took from us).
//!   Codes of `cause`, in the order they are decided: `right`; `no_unit_in_line` (the record's line takes no unit: not of the property); `step_not_candidate` (no root of a unit of theirs names the record's step among the first steps of its ways); `gain_not_seen_after` (the step is a candidate but after some reply no taking that keeps the gain is seen); `gain_seen_after_every_reply` (the step is a candidate and a kept gain is seen after every reply: the stretch for a root of gain would hold it, the answer was another's).
#![allow(dead_code)]
#[path = "unit_won_print.rs"]
pub mod unit;
use cs_game::kernel::KernelGame;
use cs_game::placed::{Place, Placed};
use cs_game::{Game, Role};
use cs_tactics::ledger::Judge;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_SECONDS, PUZZLE_TREE_NODES};
use cs_tactics::roots::{worths_down, Given, Params, Seat};
use cs_tactics::subgoal::replies::gain_taken;
use cs_tactics::subgoal::{means_lazy, parse, start_of, How};
use rayon::prelude::*;
use std::collections::BTreeMap;
use unit::puzzle::driver::{given, judge, leader_kind, world};
use unit::puzzle::{ask_full, records_of, ruled, Record, GAME, R};

type State = <R as Game>::State;

#[derive(Debug, Clone)]
pub struct Row { pub id: String, pub fen: String, pub answer: String, pub step: Option<String>, pub ok: bool, pub equal: bool, pub seconds: f64, pub cause: String, pub sub: String, pub lines: Vec<String> }

fn text(places: &[String], f: Place, t: Place) -> String { format!("{}{}", places[f as usize], places[t as usize]) }

/// The first steps of the ways of the roots of THEIR units, every given worth: (worth, from, to, the root's label), the one generator of means asked for one own move at the position (our move).
fn candidates(g: &R, st: &cs_tactics::sheet::base_graph::Static, s: &State, asker: Role, gv: &Given, p: &Params, j: &impl Judge) -> Vec<(i64, Place, Place, String)> {
    let mut out = vec![];
    let Some(seat) = Seat::new(g, st, s, asker, gv, p, j) else { return out };
    let Some(mine) = start_of(g, s, asker) else { return out };
    for w in worths_down(gv) {
        for r in seat.their_roots(w) {
            for e in &r.ends {
                for part in parse(g, &e.says).parts.iter() {
                    for m in means_lazy(g, &mine, asker, part, 1, false) {
                        if !matches!(m.how, How::Step) || g.find_step(&mine, m.from, m.stop).is_none() { continue; }
                        if !out.iter().any(|c: &(i64, Place, Place, String)| c.1 == m.from && c.2 == m.stop) { out.push((w, m.from, m.stop, r.label.clone())); }
                    }
                }
            }
        }
    }
    out
}

/// Whether, at position `x` (our move, the reply having taken `lost` from us), a taking that keeps a gain of at least `least` and more than `lost` is seen.
fn gain_seen(g: &R, st: &cs_tactics::sheet::base_graph::Static, x: &State, asker: Role, gv: &Given, p: &Params, j: &impl Judge, least: i64, lost: i64) -> Option<(Place, Place, i64)> {
    let seat = Seat::new(g, st, x, asker, gv, p, j)?;
    let mine = start_of(g, x, asker)?;
    for goal in seat.gains_on_offer(least) {
        for part in parse(g, &goal.says).parts.iter() {
            for m in means_lazy(g, &mine, asker, part, 1, false) {
                if !matches!(m.how, How::Step) { continue; }
                let Some(mv) = g.find_step(&mine, m.from, m.stop) else { continue };
                let after = g.apply(&mine, &mv);
                if let Some(w) = gain_taken(g, j, &mine, &mv, &after, asker) { if w >= least && w - lost > 0 { return Some((m.from, m.stop, w)); } }
            }
        }
    }
    None
}

/// DIAGNOSE ONE RECORD (see the head).
pub fn diagnose(g: &R, st: &cs_tactics::sheet::base_graph::Static, j: &cs_tactics::ledger::Worth, leader: u8, gv: &Given, rec: &Record, solution: &[String], lim: &Limits) -> Row {
    let mut d = Row { id: rec.id.clone(), fen: rec.fen.clone(), answer: rec.answer.clone(), step: None, ok: false, equal: false, seconds: 0.0, cause: String::new(), sub: String::new(), lines: vec![] };
    let Ok(game) = KernelGame::from_fen(GAME, &rec.fen) else { d.cause = "unread".into(); return d };
    let s = game.initial();
    let Some(asker) = g.mover(&s) else { d.cause = "unread".into(); return d };
    let (places, kinds) = (g.place_names(), g.kind_names());
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    let (a, full) = ask_full(g, st, j, leader, gv, rec, lim);
    d.seconds = a.seconds;
    let first: Option<(Place, Place)> = a.raw_step.as_ref().and_then(|t| Some((places.iter().position(|x| x == &t[..2])? as Place, places.iter().position(|x| x == &t[2..4])? as Place)));
    d.step = a.raw_step.clone();
    d.equal = a.raw_step.as_ref().is_some_and(|x| d.answer.len() >= 4 && d.answer[..4] == x[..]);
    let rec_step: Option<(Place, Place)> = places.iter().position(|x| x == &d.answer[..2]).zip(places.iter().position(|x| x == &d.answer[2..4])).map(|(f, t)| (f as Place, t as Place));
    let rec_val = rec_step.and_then(|(f, t)| unit::referee_value(g, &s, f, t, j));
    let step_val = first.and_then(|(f, t)| unit::referee_value(g, &s, f, t, j));
    let passes = d.equal || matches!((rec_val, step_val), (Some(r), Some(v)) if v >= r);
    // the stage that answered and the kind of its step, in the tree's words
    let stage = full.as_ref().and_then(|f| f.roots.first()).map(|r| format!("worth {:?} {}", r.worth, r.label)).unwrap_or_else(|| "no roots".into());
    let kind_of_step = match (first, asker_mine(g, &s, asker)) {
        (Some((f, t)), Some(mine)) => match g.find_step(&mine, f, t) {
            Some(m) => { let after = g.apply(&mine, &m); match gain_taken(g, j, &mine, &m, &after, asker) { Some(w) => format!("a taking of worth {w} whose gain is kept"), None => if g.move_info(&mine, &m).1.is_some() { "a taking whose gain is not kept".to_string() } else { "a step that takes nothing".to_string() } } }
            None => "not legal".into(),
        },
        _ => "none".into(),
    };
    d.lines.push(format!("answer: stage [{stage}]; verdict {}; won said {}; step {:?}: {}; by the referee the record's {:?}, the answer's {:?}", a.verdict, a.won, d.step, kind_of_step, rec_val, step_val));
    if passes { d.ok = a.seconds <= PUZZLE_SECONDS; d.cause = "right".into(); return d; }
    let unit = unit::unit_won(g, &s, rec, solution);
    let Some((uk, _at, _ply)) = unit else { d.cause = "no_unit_in_line".into(); d.sub = "the record's line takes no unit".into(); return d };
    let least = j.worth(&kinds[uk as usize]);
    let cands = candidates(g, st, &s, asker, gv, &p, j);
    d.lines.push(format!("candidates (worth, step, root): {}", cands.iter().map(|c| format!("{} {} [{}]", c.0, text(&places, c.1, c.2), c.3)).collect::<Vec<_>>().join("; ")));
    let Some(rs) = rec_step else { d.cause = "unread".into(); return d };
    let kinds_of_ours = |t: Option<u8>| t.map(|k| j.worth(&kinds[k as usize])).unwrap_or(0);
    // PLAN 79.87: what the record's step leaves the other side to choose from (the tree reads every reply; a step that leaves few is the narrow line the heap reads cheaply)
    if let Some(m1) = g.find_step(&s, rs.0, rs.1) { let a1 = g.apply(&s, &m1); d.lines.push(format!("the record's step {} takes {} and leaves the other side {} legal replies", d.answer, kinds_of_ours(g.move_info(&s, &m1).1), g.moves(&a1).len())); }
    let named = cands.iter().find(|c| c.1 == rs.0 && c.2 == rs.1);
    let Some(nm) = named else { d.cause = "step_not_candidate".into(); d.sub = format!("no root of a unit of theirs names {} among the first steps of its ways; the answer: stage [{stage}], {kind_of_step}", d.answer); return d };
    let Some(m1) = g.find_step(&s, rs.0, rs.1) else { d.cause = "unread".into(); return d };
    let s1 = g.apply(&s, &m1);
    // PLAN 79.87: what the record's own step took counts in the line's gain (the line's gain is what our steps took less what the replies took from us)
    let took0 = kinds_of_ours(g.move_info(&s, &m1).1);
    let (mut seen, mut unseen) = (0usize, vec![]);
    for r in g.moves(&s1) {
        let rname = g.move_name(&s1, &r);
        let s2 = g.apply(&s1, &r);
        let lost = kinds_of_ours(g.move_info(&s1, &r).1);
        if let Some(o) = g.outcome(&s2) { if o[asker] > o[g.other(asker)] { seen += 1; } else { unseen.push(format!("{rname} (the game ends against us)")); } continue; }
        let Some(x) = start_of(g, &s2, asker) else { unseen.push(format!("{rname} (no move for us)")); continue };
        match gain_seen(g, st, &x, asker, gv, &p, j, least, lost - took0) {
            Some((f, t, w)) => { seen += 1; d.lines.push(format!("  after {rname}: a taking {} of worth {w} keeps the gain (our step took {took0}, the reply took {lost} from us)", text(&places, f, t))); }
            None => unseen.push(format!("{rname} (took {lost} from us)")),
        }
    }
    d.lines.push(format!("after the record's step {}: replies with a kept gain seen {seen}, none seen {}: {}", d.answer, unseen.len(), unseen.join(", ")));
    if unseen.is_empty() { d.cause = "gain_seen_after_every_reply".into(); d.sub = format!("the step is named by {} (worth {}); the answer: stage [{stage}], {kind_of_step}", nm.3, nm.0); }
    else { d.cause = "gain_not_seen_after".into(); d.sub = format!("{} of {} replies leave no kept gain seen: {}", unseen.len(), unseen.len() + seen, unseen.iter().take(3).cloned().collect::<Vec<_>>().join(", ")); }
    d
}

fn asker_mine(g: &R, s: &State, asker: Role) -> Option<State> { start_of(g, s, asker) }

/// PLAN 79.86 STEP 5, THE CHANGED RECORDS OF THE ANSWERS FILE, judged by the referee: for each record of fixture `name` whose first step in the answers file `before_path` is not the answer now, the referee's value of the record's step, of the step before and of the step now (the test only).
pub fn changed_records(file: &str, before_path: &str, name: &str, lim: &Limits) -> Vec<String> {
    let before: cs_rep::serde_json::Value = cs_rep::serde_json::from_str(&std::fs::read_to_string(before_path).expect("the answers file")).unwrap();
    let rows = before[name].as_array().expect("the fixture is in the answers file").clone();
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let recs = records_of(file).unwrap();
    recs.par_iter().filter_map(|r| {
        let was = rows.iter().find(|x| x["id"].as_str() == Some(&r.id))?["step"].as_str()?.to_string();
        let g = ruled();
        let (_, st) = world(GAME);
        let j = judge(GAME);
        let now = ask_full(&g, &st, &j, leader, &gv, r, lim).0.raw_step.clone().unwrap_or_else(|| "-".into());
        if now == was { return None; }
        let s = KernelGame::from_fen(GAME, &r.fen).ok()?.initial();
        let places = g.place_names();
        let val = |t: &str| -> Option<i64> { if t.len() < 4 { return None; } let f = places.iter().position(|x| x == &t[..2])? as Place; let to = places.iter().position(|x| x == &t[2..4])? as Place; unit::referee_value(&g, &s, f, to, &j) };
        Some(format!("OBS 79.86 changed record {} ({}): the record's step {} value {:?}; before {} value {:?}; now {} value {:?}", r.id, name, r.answer, val(&r.answer), was, val(&was), now, val(&now)))
    }).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let metered = cs_rep::meter::args_on(&args);   // plan 79.90: `--meter` prints the table by layer at the end
    let Some(path) = args.first() else { eprintln!("usage: gain_in_two_print <file.json> [count] [--verbose] [--only ID]"); return; };
    let verbose = args.iter().any(|a| a == "--verbose");
    let only = args.iter().position(|a| a == "--only").and_then(|i| args.get(i + 1)).cloned();
    let count: Option<usize> = args.get(1).and_then(|x| x.parse().ok());
    let file = std::fs::read_to_string(path).expect("the puzzle file");
    if let Some(i) = args.iter().position(|a| a == "--changed") { for l in changed_records(&file, &args[i + 1], &args[i + 2], &Limits::default()) { println!("{l}"); } return; }
    let mut recs = records_of(&file).expect("records");
    if let Some(id) = &only { recs.retain(|r| &r.id == id); }
    if let Some(n) = count { recs.truncate(n); }
    let lim = Limits::default();
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let t0 = std::time::Instant::now();
    let out: Vec<Row> = recs.par_iter().map(|r| { let g = ruled(); let (_, st) = world(GAME); diagnose(&g, &st, &judge(GAME), leader, &gv, r, &unit::solution_of(&file, &r.id), &lim) }).collect();
    if metered { rayon::broadcast(|_| cs_rep::meter::deposit()); }
    let mut by: BTreeMap<String, Vec<&Row>> = BTreeMap::new();
    for d in &out {
        println!("{} | {} | {} | answer {} | step {:?} | {:.1} s | {}", d.id, d.fen, d.cause, d.answer, d.step, d.seconds, d.sub);
        if verbose || only.is_some() { for l in &d.lines { println!("      {l}"); } }
        by.entry(d.cause.clone()).or_default().push(d);
    }
    let right = out.iter().filter(|d| d.ok).count();
    println!("OBS 79.86 gain in two: asked {}; the first step equals the record or the referee ranks it no lower {} (equal to the record's {})", out.len(), right, out.iter().filter(|d| d.equal).count());
    for (c, v) in &by { println!("OBS 79.86 cause {c}: {} records; e.g. {}", v.len(), v.iter().take(3).map(|d| d.id.as_str()).collect::<Vec<_>>().join(", ")); }
    let mut secs: Vec<f64> = out.iter().map(|d| d.seconds).collect();
    secs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !secs.is_empty() { println!("OBS 79.86 seconds a record (parallel): median {:.2}, most {:.2}; over {PUZZLE_SECONDS} s: {}", secs[secs.len() / 2], secs[secs.len() - 1], out.iter().filter(|d| d.seconds > PUZZLE_SECONDS).count()); }
    println!("OBS 79.86 {:.1} s in all", t0.elapsed().as_secs_f64());
    if metered { cs_rep::meter::print_total(out.len() as u64, None); }
}
