//! PLAN 79.84 STEP 1, THE TABLE OF CAUSES FOR A UNIT WON (SYSTEM_SPEC 11 blocks "THE ANALYSIS CORE, ONE DESIGN", the roots from the stake down, "The heap's key is weighted by the stake", "The reading stops when a root has its answer"; ledger rows 73, 71, 79, 86, 87, 90; piece: tactical reasoner). A printing driver and the source of the property test; it names the game (allowed in an example driver).
//! THE PROPERTY: for every record of the dev set the first step of the analysis's answer equals the record's first step, or is a step the REFEREE ranks no lower than the record's first step. No record takes more than `PUZZLE_SECONDS`.
//! THE REFEREE (the rules and the given worths, here only; the reasoning never asks it anything): `referee_value(game, state, mover, step)` is the material the mover is ahead after the step, by negamax over the line's own length (`REFEREE_PLIES`, the record's line is three plies) with a quiet-ing search of captures at the leaf (a plain exchange count), the worths those of the judge (the GIVEN `worth.json`), a finished game worth plus or minus `REFEREE_END`, as a difference to the position's own material. A step passes where its value is not below the value of the record's first step by the same count.
//! INTERFACE.
//!   cargo run --release -p cs_decision --example unit_won_print -- <file.json> [count] [--verbose] [--only ID]
//!   `diagnose(game, board, judge, leader, given, record, limits) -> Diagnosis`   for one record: the roots (made by `roots::decide`) with the unit the record's line wins, whether a root was made for it, whether it had a plan, which root's plan was answered and why it came first, whether the record's step is among the candidate steps, where the time went.
//!   The codes of `cause`, in the order they are decided: `right`; `no_unit_won` (the record's line takes no unit; not of the property); `end_stage_answered` (the stage of the end of the game for us answered); `unit_root_ticked` (a root for the unit exists and is ticked: `sub` says why); `no_root_for_unit` (no root names the unit: the unit is not at its place or the roots do not reach it); `unit_root_no_plan` (the root has an end and no end of it has a plan); `other_root_answered` (the unit's root has a plan, another root's plan was the answer: `sub` says which and its stake); `answer_not_forcing` (the unit's root's plan is the answer and it fails the referee); `no_answer` (nothing answered).
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_SECONDS, PUZZLE_TREE_NODES};
use cs_tactics::ledger::Judge;
use cs_tactics::roots::{decide, end_maker, roots, win_roots, Given, Params, Why};
use cs_tactics::subgoal::Stretching;
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{records_of, ruled, Record, GAME, R};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// The plies the referee looks along (the length of the records' lines).
pub const REFEREE_PLIES: u32 = 3;
/// The plies of captures the referee follows at the leaf.
pub const REFEREE_QUIET_PLIES: u32 = 8;
/// What a finished game is worth to the referee's count.
pub const REFEREE_END: i64 = 100_000;

type State = <R as Game>::State;

fn material(g: &R, s: &State, side: Role, j: &impl Judge) -> i64 {
    let kinds = g.kind_names();
    g.cells(s).iter().map(|c| { let w = j.worth(&kinds[c.1 as usize]); if c.0 == side { w } else { -w } }).sum()
}

/// The state with a mover: a pass state is passed.
fn mover_state(g: &R, s: &State) -> Option<(State, Role)> { match g.mover(s) { Some(r) => Some((s.clone(), r)), None => { let p = g.pass(s)?; let r = g.mover(&p)?; Some((p, r)) } } }

/// The value of a position for the side to move: material in its favour; a finished game is worth the end.
fn quiet(g: &R, s: &State, j: &impl Judge, mut alpha: i64, beta: i64, left: u32) -> i64 {
    let Some((s, me)) = mover_state(g, s) else { return 0 };
    if let Some(o) = g.outcome(&s) { let foe = g.other(me); return if o[me] > o[foe] { REFEREE_END } else if o[me] < o[foe] { -REFEREE_END } else { 0 }; }
    let stand = material(g, &s, me, j);
    if left == 0 || stand >= beta { return stand; }
    alpha = alpha.max(stand);
    for m in g.moves(&s) {
        if g.move_info(&s, &m).1.is_none() { continue; }
        let v = -quiet(g, &g.apply(&s, &m), j, -beta, -alpha, left - 1);
        if v >= beta { return v; }
        alpha = alpha.max(v);
    }
    alpha
}

fn negamax(g: &R, s: &State, j: &impl Judge, plies: u32, mut alpha: i64, beta: i64) -> i64 {
    if plies == 0 { return quiet(g, s, j, alpha, beta, REFEREE_QUIET_PLIES); }
    let Some((s, me)) = mover_state(g, s) else { return 0 };
    if let Some(o) = g.outcome(&s) { let foe = g.other(me); return if o[me] > o[foe] { REFEREE_END } else if o[me] < o[foe] { -REFEREE_END } else { 0 }; }
    let mut best = -REFEREE_END * 2;
    for m in g.moves(&s) {
        let v = -negamax(g, &g.apply(&s, &m), j, plies - 1, -beta, -alpha);
        best = best.max(v);
        alpha = alpha.max(v);
        if alpha >= beta { break; }
    }
    if best == -REFEREE_END * 2 { 0 } else { best }
}

/// THE REFEREE: the material the mover is ahead after the step `(from, to)`, over the position's own count; None where the step is not legal.
pub fn referee_value(g: &R, s: &State, from: Place, to: Place, j: &impl Judge) -> Option<i64> {
    let me = g.mover(s)?;
    let m = g.find_step(s, from, to)?;
    let a = g.apply(s, &m);
    Some(-negamax(g, &a, j, REFEREE_PLIES - 1, -REFEREE_END * 4, REFEREE_END * 4) - material(g, s, me, j))
}

#[derive(Debug, Clone)]
pub struct Diagnosis { pub id: String, pub fen: String, pub answer: String, pub step: Option<String>, pub ok: bool, pub equal: bool, pub seconds: f64, pub cause: String, pub sub: String, pub lines: Vec<String>, pub phases: [f64; 3], pub openings: usize, pub roots_made: usize, /** over `PUZZLE_SECONDS`: counted beside the cause, not instead of it */ pub slow: bool }

fn text(places: &[String], f: Place, t: Place) -> String { format!("{}{}", places[f as usize], places[t as usize]) }

/// The unit the record's line takes first: (kind, place at the root, ply it is taken at); None where the line takes none.
pub fn unit_won(g: &R, s: &State, rec: &Record, solution: &[String]) -> Option<(Kind, Place, usize)> {
    let places = g.place_names();
    let mut cur = s.clone();
    let mut their_move: Option<(Place, Place)> = None;
    for (i, mv) in solution.iter().enumerate() {
        if mv.len() < 4 { return None; }
        let f = places.iter().position(|p| p == &mv[..2])? as Place;
        let t = places.iter().position(|p| p == &mv[2..4])? as Place;
        let m = g.find_step(&cur, f, t)?;
        let (_, took) = g.move_info(&cur, &m);
        if i % 2 == 0 {
            if let Some(k) = took {
                let at = match their_move { Some((tf, tt)) if tt == t => tf, _ => t };
                return Some((k, at, i));
            }
        } else { their_move = Some((f, t)); }
        cur = g.apply(&cur, &m);
        let _ = rec;
    }
    None
}

pub fn solution_of(path_text: &str, id: &str) -> Vec<String> {
    let v: cs_rep::serde_json::Value = cs_rep::serde_json::from_str(path_text).unwrap();
    v.as_array().unwrap().iter().find(|r| r["id"].as_str() == Some(id)).and_then(|r| r["solution"].as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|y| y.to_string())).collect()).unwrap_or_default()
}

fn why_words(w: &Why, places: &[String], kinds: &[String]) -> String { match w { Why::OwnLeader => "own leader".into(), Why::TheirLeader => "their leader (the end)".into(), Why::OwnUnit { kind, at } => format!("own {} on {}", kinds[*kind as usize], places[*at as usize]), Why::TheirUnit { kind, at } => format!("their {} on {}", kinds[*kind as usize], places[*at as usize]) } }

/// DIAGNOSE ONE RECORD (see the head). `solution` is the record's line.
pub fn diagnose(g: &R, st: &cs_tactics::sheet::base_graph::Static, j: &cs_tactics::ledger::Worth, leader: u8, gv: &Given, rec: &Record, solution: &[String], lim: &Limits) -> Diagnosis {
    let mut d = Diagnosis { id: rec.id.clone(), fen: rec.fen.clone(), answer: rec.answer.clone(), step: None, ok: false, equal: false, seconds: 0.0, cause: String::new(), sub: String::new(), lines: vec![], phases: [0.0; 3], openings: 0, roots_made: 0, slow: false };
    let t0 = std::time::Instant::now();
    let Ok(game) = KernelGame::from_fen(GAME, &rec.fen) else { d.cause = "unread".into(); return d };
    let s = game.initial();
    let Some(asker) = g.mover(&s) else { d.cause = "unread".into(); return d };
    let (places, kinds) = (g.place_names(), g.kind_names());
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    // the time of the makers, apart (a measure beside: the roots are made again inside the staged analysis)
    let t_win = std::time::Instant::now();
    let _ = win_roots(&mut cs_rep::working::WorkingMemory::new(), g, st, &s, asker, gv, &p, j);
    d.phases[0] = t_win.elapsed().as_secs_f64();
    let t_roots = std::time::Instant::now();
    let all_roots = roots(&mut cs_rep::working::WorkingMemory::new(), g, st, &s, asker, gv, &p, j);
    d.phases[1] = t_roots.elapsed().as_secs_f64();
    d.roots_made = all_roots.len();
    let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &State| picture_asks(m, g, st, j, asker, leader, x).1;
    let end_at = end_maker(g, st, asker, leader, &p, j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let t_an = std::time::Instant::now();
    let staged = decide(g, st, &s, asker, gv, &p, j, &*puzzle::worth(), *lim, &mut WorkingMemory::new(), Some(&setup));
    d.phases[2] = t_an.elapsed().as_secs_f64();
    // the seconds are the reasoning's own (the staged analysis); the makers timed apart above are a measure beside, not part of them
    d.seconds = d.phases[2];
    let _ = t0;
    let an = &staged.read;
    d.openings = an.log.len();
    let first = an.plan.as_ref().and_then(|p| p.steps.first()).map(|x| (x.from, x.to));
    let first_text = first.map(|(f, t)| text(&places, f, t));
    d.step = first_text.clone();
    d.equal = first_text.as_ref().is_some_and(|x| d.answer.len() >= 4 && d.answer[..4] == x[..]);
    // the referee
    let rec_val = if d.answer.len() >= 4 { let f = places.iter().position(|p| p == &d.answer[..2]); let t = places.iter().position(|p| p == &d.answer[2..4]); match (f, t) { (Some(f), Some(t)) => referee_value(g, &s, f as Place, t as Place, j), _ => None } } else { None };
    let step_val = first.and_then(|(f, t)| referee_value(g, &s, f, t, j));
    let passes = d.equal || matches!((rec_val, step_val), (Some(r), Some(v)) if v >= r);
    d.lines.push(format!("record step {} value by the referee {:?}; answer step {:?} value {:?}; kind {}", d.answer, rec_val, first_text, step_val, an.shown.iter().find(|t| !t.plan.is_empty()).map(|t| t.verdict.word()).unwrap_or("-")));
    let unit = unit_won(g, &s, rec, solution);
    // the roots, in the tree's words
    let mut by_end: Vec<(usize, usize)> = vec![];
    for (i, r) in staged.roots.iter().enumerate() { for e in 0..r.ends.len() { by_end.push((i, e)); } }
    for (i, r) in staged.roots.iter().enumerate() {
        let shown = if r.ends.is_empty() { "-".to_string() } else { staged.shown(i).iter().map(|t| format!("{}{}", t.verdict.word(), t.verdict.cost().map(|c| format!("({c})")).unwrap_or_default())).collect::<Vec<_>>().join(",") };
        d.lines.push(format!("  root {i} [worth {:?}] {} | {} ends | {} | {}", r.worth, r.label, r.ends.len(), r.ticked.clone().unwrap_or_else(|| shown), r.notes.join("; ")));
    }
    let serves = an.plan.as_ref().and_then(|p| p.steps.first()).map(|x| x.serves);
    let answered: Option<(usize, usize)> = serves.and_then(|sv| an.root_ids.iter().position(|e| *e == sv)).and_then(|k| by_end.get(k).copied());
    let unit_root = unit.and_then(|(k, at, _)| staged.roots.iter().position(|r| matches!(&r.why, Why::TheirUnit { kind, at: a } if *kind == k && *a == at)));
    d.lines.push(format!("unit won: {}; its root: {:?}; answered root: {:?}; won said {}", unit.map(|(k, at, i)| format!("{} on {} taken at ply {}", kinds[k as usize], places[at as usize], i)).unwrap_or_else(|| "none".into()), unit_root, answered.map(|(i, e)| format!("{} end {e}", why_words(&staged.roots[i].why, &places, &kinds))), an.won.is_some()));
    if let Some(ans) = &first { let in_steps = an.steps.contains(ans); let in_plans = an.plans.iter().any(|pl| pl.first() == Some(ans)); d.lines.push(format!("answer step among the arena's first steps {in_steps}, among the plans' first steps {in_plans}")); }
    if let Some(rec_step) = places.iter().position(|p| p == &d.answer[..2]).zip(places.iter().position(|p| p == &d.answer[2..4])) { let rs = (rec_step.0 as Place, rec_step.1 as Place); d.lines.push(format!("record step among the arena's first steps {}; among the plans' first steps {}", an.steps.contains(&rs), an.plans.iter().any(|pl| pl.first() == Some(&rs)))); }
    let mut opened: BTreeMap<String, usize> = BTreeMap::new();
    for l in &an.log { *opened.entry(format!("{}", l.what.word())).or_default() += 1; }
    d.lines.push(format!("openings {} {:?}; stopped {}; roots made {} (the maker of the roots {:.2} s, of the end alone {:.2} s; the staged analysis {:.2} s)", an.log.len(), opened, an.stats.stopped, d.roots_made, d.phases[1], d.phases[0], d.phases[2]));
    // the cause
    let sub_of_root = |i: usize| -> String { let r = &staged.roots[i]; format!("{} [worth {:?}]", r.label, r.worth) };
    d.slow = d.seconds > PUZZLE_SECONDS;
    if passes { d.ok = !d.slow; d.cause = "right".into(); return d; }
    if an.won.is_some() { d.cause = "end_stage_answered".into(); d.sub = format!("the end of the game said; step {:?}", d.step); return d; }
    let Some((k, at, ply)) = unit else { d.cause = "no_unit_won".into(); d.sub = "the record's line takes no unit".into(); return d };
    let _ = ply;
    match unit_root {
        None => {
            let full = all_roots.iter().find(|r| matches!(&r.why, Why::TheirUnit { kind, at: a } if *kind == k && *a == at));
            match full {
                None => { d.cause = "no_root_for_unit".into(); d.sub = format!("no root names the {} of the line at {}", kinds[k as usize], places[at as usize]); }
                Some(r) => { d.cause = "earlier_stage_answered".into(); d.sub = format!("the unit's root {} [worth {:?}] ticked {:?} was not made: the answer came from {}", r.label, r.worth, r.ticked, answered.map(|(a, _)| sub_of_root(a)).unwrap_or_else(|| "no root".into())); }
            }
        }
        Some(i) => {
            let r = &staged.roots[i];
            if let Some(t) = &r.ticked { d.cause = "unit_root_ticked".into(); d.sub = t.clone(); }
            else if !staged.shown(i).iter().any(|t| t.verdict.said() || matches!(t.verdict, cs_tactics::subgoal::Verdict::Drop { .. } | cs_tactics::subgoal::Verdict::Hold { .. }) ) { d.cause = "unit_root_no_plan".into(); d.sub = format!("{}: verdicts {:?}", sub_of_root(i), staged.shown(i).iter().map(|t| t.verdict.word()).collect::<Vec<_>>()); }
            else { match answered { Some((a, _)) if a != i => { d.cause = "other_root_answered".into(); d.sub = format!("answered: {}; the unit's root: {}", sub_of_root(a), sub_of_root(i)); } Some(_) => { d.cause = "answer_not_forcing".into(); d.sub = sub_of_root(i); } None => { d.cause = "no_answer".into(); d.sub = sub_of_root(i); } } }
        }
    }
    d
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let metered = cs_rep::meter::args_on(&args);   // plan 79.90: `--meter` prints the table by layer at the end
    let Some(path) = args.first() else { eprintln!("usage: unit_won_print <file.json> [count] [--verbose] [--only ID]"); return; };
    let verbose = args.iter().any(|a| a == "--verbose");
    let only = args.iter().position(|a| a == "--only").and_then(|i| args.get(i + 1)).cloned();
    let count: Option<usize> = args.get(1).and_then(|x| x.parse().ok());
    let file = std::fs::read_to_string(path).expect("the puzzle file");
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
    let out: Vec<Diagnosis> = recs.par_iter().map(|r| { let g = ruled(); let (_, st) = world(GAME); diagnose(&g, &st, &judge(GAME), leader, &gv, r, &solution_of(&file, &r.id), &lim) }).collect();
    if metered { rayon::broadcast(|_| cs_rep::meter::deposit()); }
    let mut by: BTreeMap<String, Vec<&Diagnosis>> = BTreeMap::new();
    for d in &out {
        println!("{} | {} | {} | answer {} | step {:?} | {:.1} s | {}", d.id, d.fen, d.cause, d.answer, d.step, d.seconds, d.sub);
        if verbose || only.is_some() { for l in &d.lines { println!("      {l}"); } }
        by.entry(d.cause.clone()).or_default().push(d);
    }
    let right = out.iter().filter(|d| d.ok).count();
    println!("OBS 79.84 over {PUZZLE_SECONDS} s: {} records (their cause is counted below as well: the time is not a cause that hides one)", out.iter().filter(|d| d.slow).count());
    println!("OBS 79.84 unit won: asked {}; the first step equals the record or the referee ranks it no lower {} (equal to the record's {})", out.len(), right, out.iter().filter(|d| d.equal).count());
    for (c, v) in &by { println!("OBS 79.84 cause {c}: {} records; e.g. {}", v.len(), v.iter().take(3).map(|d| d.id.as_str()).collect::<Vec<_>>().join(", ")); }
    let mut secs: Vec<f64> = out.iter().map(|d| d.seconds).collect();
    secs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !secs.is_empty() {
        println!("OBS 79.84 seconds a record (parallel): median {:.2}, most {:.2}; over {PUZZLE_SECONDS} s: {}", secs[secs.len() / 2], secs[secs.len() - 1], out.iter().filter(|d| d.seconds > PUZZLE_SECONDS).count());
        let sum = |i: usize| out.iter().map(|d| d.phases[i]).sum::<f64>();
        println!("OBS 79.84 where the time goes (sums over records, parallel): the roots of the end alone {:.1} s, all the roots made {:.1} s, the staged analysis {:.1} s", sum(0), sum(1), sum(2));
        println!("OBS 79.84 roots made: {} in all; openings: {} in all", out.iter().map(|d| d.roots_made).sum::<usize>(), out.iter().map(|d| d.openings).sum::<usize>());
    }
    let mut slow: Vec<&Diagnosis> = out.iter().collect();
    slow.sort_by(|a, b| b.seconds.partial_cmp(&a.seconds).unwrap());
    for d in slow.iter().take(8) { println!("OBS 79.84 slowest: {} {:.2} s (parallel) cause {} (roots {:.2} s, analysis {:.2} s)", d.id, d.seconds, d.cause, d.phases[1], d.phases[2]); }
    println!("OBS 79.84 {:.1} s in all", t0.elapsed().as_secs_f64());
    if metered { cs_rep::meter::print_total(out.len() as u64, None); }
}
