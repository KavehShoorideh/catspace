//! PLAN 79.83 STEP 1, THE TABLE OF CAUSES (SYSTEM_SPEC 11 blocks "The end of the game for us, forced within the limit, is answered before every other root", "A technique is a stretch of moves that ends nearer the goal", "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 90, 85, 83, 68; piece: tactical reasoner). A printing driver and the source of the property test; it names the game (allowed in an example driver).
//! THE PROPERTY: for every position where the rules, as referee, say our side has an end forced within two own moves, the first step of the analysis's answer is a step after which the end is forced in one more own move against every legal reply (or an end in one). The rules are the referee here and only here (`referee_two`); the reasoning never asks them what forces.
//! INTERFACE.
//!   cargo run --release -p cs_decision --example end_in_two_print -- <file.json> [count] [--verbose] [--only ID]
//!   `referee_two(game, state, asker) -> Vec<(Place, Place, String)>`   the steps of ours after which the rules declare an end for us at once, or after which EVERY legal reply leaves a step of ours that ends it.
//!   `diagnose(game, board, judge, leader, given, record, limits) -> Diagnosis`   for one record: the stage-1 answer (the roots of the end of the game for us, asked with the stretch), whether its first step is a forcing step, and where it went wrong in the stretch's own words (`cause`, `sub`, `lines`).
//!   The codes of `cause`, in the order they are decided: `right`; `no_forcing_exists` (the rules have none: not of the property); `slow`; `not_asked` (no root of the end had an end to ask); `step_not_candidate` (a forcing step is among the root position's candidates of no picture; `sub`: how many pictures were opened, whether the budget was spent); `step_refused` (it is a candidate and was refused: the reason); `reply_not_read` (a reply's position was not opened: the heap did not reach it, the budget was spent, or the position was dead at once); `floor_not_seen` (every reply was read, and after some reply no candidate step of the position is an end); `answer_not_taken` (the stretch has a settled strategy and the answer is another).
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::{Place, Placed};
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_SECONDS, PUZZLE_TREE_NODES};
use cs_tactics::roots::{end_maker, read_end, Given, Params};
use cs_tactics::subgoal::{PosTrace, StretchTrace, Stretching};
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{records_of, ruled, Record, GAME, R};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// The steps of ours after which the rules declare our end at once, or after which every legal reply leaves a step of ours that ends it (THE REFEREE).
pub fn referee_two(g: &R, s: &<R as Game>::State, asker: usize) -> Vec<(Place, Place, String)> {
    let foe = g.other(asker);
    let ours = |o: &[i64]| o[asker] > o[foe];
    let mut out = vec![];
    for m in g.moves(s) {
        let a = g.apply(s, &m);
        let (f, t) = g.move_ends(s, &m);
        if let Some(o) = g.outcome(&a) { if ours(&o) { out.push((f, t, g.move_name(s, &m))); } continue; }
        let reps = g.moves(&a);
        if reps.is_empty() { continue; }
        let mut all = true;
        for r in reps {
            let b = g.apply(&a, &r);
            if let Some(o) = g.outcome(&b) { if !ours(&o) { all = false; break; } continue; }
            let Some(sb) = (if g.mover(&b) == Some(asker) { Some(b.clone()) } else { g.pass(&b) }) else { all = false; break };
            if !g.moves(&sb).iter().any(|m2| g.outcome(&g.apply(&sb, m2)).is_some_and(|o| ours(&o))) { all = false; break; }
        }
        if all { out.push((f, t, g.move_name(s, &m))); }
    }
    out
}

#[derive(Debug, Clone)]
pub struct Diagnosis { pub id: String, pub fen: String, pub answer: String, pub step: Option<String>, pub ok: bool, pub seconds: f64, pub phases: [f64; 3], pub cause: String, pub sub: String, pub lines: Vec<String>, pub won: bool, pub forcing: Vec<String> }

fn words_of(p: &PosTrace, places: &[String], depth: usize, out: &mut Vec<String>) {
    let pad = "  ".repeat(depth + 2);
    out.push(format!("{pad}position own {} value {} status {} expanded {} ({} steps)", p.own, p.value, p.status, p.expanded, p.moves.len()));
    for m in &p.moves {
        out.push(format!("{pad}  step {}{} {}{}{} {}", places[m.from as usize], places[m.to as usize], if m.keep { "keep " } else { "" }, if m.win { "ENDS " } else { "" }, m.refused.map(|r| format!("refused: {r}")).unwrap_or_default(), m.status));
        if depth < 1 { for r in &m.replies { match &r.child { Some(c) => { out.push(format!("{pad}    reply {}:", r.name)); words_of(c, places, depth + 2, out); } None => out.push(format!("{pad}    reply {}: the rules end it {:?}", r.name, r.ended)) } } }
    }
}

/// The stage-1 reading of one record as the print has it: the roots of the end of the game for us and ONE analysis of their ends, the stretch asked of the first (the pictures of the position).
pub fn stage_one(g: &R, st: &cs_tactics::sheet::base_graph::Static, j: &cs_tactics::ledger::Worth, leader: u8, gv: &Given, s: &<R as Game>::State, asker: usize, lim: &Limits, phases: &mut [f64; 3]) -> (Vec<cs_tactics::roots::Root>, Option<cs_tactics::subgoal::Analysis>) {
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    let pic_time = std::cell::Cell::new(0.0f64);
    let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &<R as Game>::State| { let t = std::time::Instant::now(); let v = picture_asks(m, g, st, j, asker, leader, x).1; pic_time.set(pic_time.get() + t.elapsed().as_secs_f64()); v };
    let end_at = end_maker(g, st, asker, leader, &p, j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let t = std::time::Instant::now();
    let (win, an) = read_end(g, st, s, asker, gv, &p, j, *lim, &mut WorkingMemory::new(), Some(&setup));
    let all = t.elapsed().as_secs_f64();
    phases[0] = 0.0;
    phases[2] = all - pic_time.get();
    phases[1] = pic_time.get();
    (win, an)
}

fn classify(forcing: &[String], tr: &StretchTrace, places: &[String], lines: &mut Vec<String>) -> (String, String) {
    // the best occurrence of a forcing step at the root position of any picture
    let mut best: Option<(u8, String)> = None;
    let mut cands = 0usize;
    let mut upd = |rank: u8, sub: String, best: &mut Option<(u8, String)>| if best.as_ref().is_none_or(|b| rank > b.0) { *best = Some((rank, sub)); };
    for pic in &tr.pictures {
        let Some(root) = &pic.root else { continue };
        for m in &root.moves {
            let name = format!("{}{}", places[m.from as usize], places[m.to as usize]);
            if !forcing.contains(&name) { continue; }
            cands += 1;
            if let Some(r) = m.refused { upd(1, format!("step_refused::{name} in picture {}: {r}", pic.name), &mut best); continue; }
            if m.win { upd(9, format!("answer_not_taken::{name} ends at once"), &mut best); continue; }
            let mut worst: Option<(u8, String)> = None;
            for r in &m.replies {
                let Some(c) = &r.child else { continue };
                let (rank, sub) = if c.status == "Dead" && !c.expanded { (3, format!("reply_not_read::reply {} dead at once (value {}, own {})", r.name, c.value, c.own)) } else if !c.expanded { (3, format!("reply_not_read::reply {} not opened (status {}, value {}; {} of {} positions used)", r.name, c.status, c.value, tr.used, tr.budget)) } else if !c.moves.iter().any(|x| x.win) { (4, format!("floor_not_seen::reply {} opened, {} candidate steps, none ends it (value {})", r.name, c.moves.len(), c.value)) } else { (8, "answer_not_taken::all replies end".to_string()) };
                if worst.as_ref().is_none_or(|w| rank < w.0) { worst = Some((rank, sub)); }
            }
            if let Some((rank, sub)) = worst { upd(rank, format!("{sub} [step {name}, picture {}]", pic.name), &mut best); }
        }
    }
    let opened = tr.pictures.iter().filter(|p| p.root.is_some()).count();
    lines.push(format!("stretch: {} pictures, {} opened, {} of {} positions used, depth {}; a forcing step is a candidate in {} picture roots", tr.pictures.len(), opened, tr.used, tr.budget, tr.depth, cands));
    match best {
        None => ("step_not_candidate".into(), format!("{opened} of {} pictures opened, {} of {} positions used", tr.pictures.len(), tr.used, tr.budget)),
        Some((_, s)) => { let (c, r) = s.split_once("::").unwrap(); (c.to_string(), r.to_string()) }
    }
}

/// DIAGNOSE ONE RECORD (see the head).
pub fn diagnose(g: &R, st: &cs_tactics::sheet::base_graph::Static, j: &cs_tactics::ledger::Worth, leader: u8, gv: &Given, rec: &Record, lim: &Limits) -> Diagnosis {
    let mut d = Diagnosis { id: rec.id.clone(), fen: rec.fen.clone(), answer: rec.answer.clone(), step: None, ok: false, seconds: 0.0, phases: [0.0; 3], cause: String::new(), sub: String::new(), lines: vec![], won: false, forcing: vec![] };
    let t0 = std::time::Instant::now();
    let Ok(game) = KernelGame::from_fen(GAME, &rec.fen) else { d.cause = "unread".into(); return d };
    let s = game.initial();
    let Some(asker) = g.mover(&s) else { d.cause = "unread".into(); return d };
    let places = g.place_names();
    let forcing: Vec<String> = referee_two(g, &s, asker).into_iter().map(|x| format!("{}{}", places[x.0 as usize], places[x.1 as usize])).collect();
    d.forcing = forcing.clone();
    let (_roots, an) = stage_one(g, st, j, leader, gv, &s, asker, lim, &mut d.phases);
    d.seconds = t0.elapsed().as_secs_f64();
    let Some(an) = an else {
        d.cause = if forcing.is_empty() { "no_forcing_exists".into() } else { "not_asked".into() };
        // why no end is imagined: what the imagination listed and what it left, in its own words
        let foe = g.other(asker);
        let list = cs_tactics::endpicture::imagine_end(&cs_tactics::endpicture::EndAsk { game: g, board: st, state: &s, asker, target: cs_tactics::endpicture::Target { side: foe, kind: leader, ask: cs_tactics::endpicture::Ask::Ended }, limits: cs_tactics::endpicture::Limits { k: lim.k, nodes: PUZZLE_END_NODES }, judge: j, prior: None, xray: true });
        d.sub = format!("imagined ends: made {}, listed {}, left {:?}, unread {:?}", list.made, list.ends.len(), list.left.iter().map(|l| (l.at_name.as_str(), format!("{:?}", l.why))).collect::<Vec<_>>(), list.unread.map(|u| u.word()));
        for l in list.left.iter() {
            let ask = cs_tactics::endpicture::EndAsk { game: g, board: st, state: &s, asker, target: cs_tactics::endpicture::Target { side: foe, kind: leader, ask: cs_tactics::endpicture::Ask::Ended }, limits: cs_tactics::endpicture::Limits { k: 0, nodes: 0 }, judge: j, prior: None, xray: true };
            for pn in cs_tactics::endpicture::picture_at(&ask, l.at) { d.lines.push(format!("  picture {} line {:?}: unmet rows {:?}", l.at_name, pn.line, pn.need.unmet.iter().map(|x| format!("{}({})", x.relation, x.args.iter().map(|a| format!("{a:?}")).collect::<Vec<_>>().join(","))).collect::<Vec<_>>())); }
        }
        for e in list.ends.iter().take(6) { d.lines.push(format!("  end at {} price {} lacks {:?} first moves {:?}", e.at_name, e.price, e.lacks(), e.first_moves())); }
        return d;
    };
    d.won = an.won.is_some();
    let first = an.plan.as_ref().and_then(|p| p.steps.first()).map(|x| format!("{}{}", places[x.from as usize], places[x.to as usize]));
    d.step = first.clone();
    let mut opened: BTreeMap<String, usize> = BTreeMap::new();
    for l in &an.log { *opened.entry(l.what.word()).or_default() += 1; }
    d.lines.push(format!("forcing steps by the rules: {forcing:?}; the stage-1 answer {:?}; won {}; verdict {}; openings {} {:?}", first, d.won, an.shown.first().map(|t| t.verdict.word()).unwrap_or("-"), an.log.len(), opened));
    if forcing.is_empty() { d.cause = "no_forcing_exists".into(); return d; }
    let coincides = first.as_ref().is_some_and(|x| forcing.contains(x));
    if coincides && d.won { d.ok = true; d.cause = "right".into(); return d; }
    if d.seconds > PUZZLE_SECONDS { d.cause = "slow".into(); d.sub = format!("{:.1} s", d.seconds); return d; }
    match &an.trace {
        None => { d.cause = "step_not_candidate".into(); d.sub = "no stretch was asked".into(); }
        Some(tr) => {
            let (c, sub) = classify(&forcing, tr, &places, &mut d.lines);
            d.cause = c;
            d.sub = if coincides { format!("(the step coincides, the end is not said) {sub}") } else { sub };
            for pic in tr.pictures.iter().filter(|p| p.root.as_ref().is_some_and(|r| r.moves.iter().any(|m| forcing.contains(&format!("{}{}", places[m.from as usize], places[m.to as usize]))))).take(2) {
                d.lines.push(format!("  picture {} ({})", pic.name, pic.state));
                if let Some(r) = &pic.root { words_of(r, &places, 0, &mut d.lines); }
            }
        }
    }
    if d.cause == "step_not_candidate" && std::env::var("PICTURES").is_ok() {
        // the pictures of the position as the stretch has them: which have a distance at the root, and the first steps each names (those of the forcing steps' units)
        let (pics, asks) = picture_asks(&mut cs_rep::working::WorkingMemory::new(), g, st, j, asker, leader, &s);
        let all = cs_tactics::drive::pictures(&mut cs_rep::working::WorkingMemory::new(), g, st, j, asker, leader, &s);
        d.lines.push(format!("pictures made {}, with a distance at the root {}", all.len(), asks.len()));
        let froms: Vec<String> = forcing.iter().map(|f| f[..2].to_string()).collect();
        for (a, pic) in asks.iter().zip(pics.iter()) {
            if let cs_tactics::subgoal::Read::Goal { steps, maker, .. } = (a.reader)(&mut cs_rep::working::WorkingMemory::new(), &s) {
                let words: Vec<String> = steps.iter().map(|x| format!("{}{}", places[x.0 as usize], places[x.1 as usize])).collect();
                let mine: Vec<&String> = words.iter().filter(|w| froms.contains(&w[..2].to_string())).collect();
                d.lines.push(format!("  picture {} maker {:?} steps {} (of the forcing units: {:?}) rows {}", places[pic.place as usize], maker, words.len(), mine, if maker.iter().any(|m| m.0 == "total" && m.1 <= 2) { format!("{:?}", a.goal.says) } else { String::new() }));
            }
        }
        for f in &forcing {
            let from = places.iter().position(|p| p == &f[..2]).unwrap() as Place;
            if let Some(k) = g.kind_at(&s, from) { d.lines.push(format!("  reach_from of the forcing unit on {}: {:?}", &f[..2], g.reach_from(&s, asker, k, from).iter().map(|p| places[*p as usize].clone()).collect::<Vec<_>>())); }
        }
        let missing: Vec<String> = all.iter().filter(|p| !asks.iter().any(|a| a.place == p.place)).map(|p| places[p.place as usize].clone()).collect();
        d.lines.push(format!("  pictures with no distance at the root: {missing:?}"));
    }
    d
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let metered = cs_rep::meter::args_on(&args);   // plan 79.90: `--meter` prints the table by layer at the end
    let Some(path) = args.first() else { eprintln!("usage: end_in_two_print <file.json> [count] [--verbose] [--only ID]"); return; };
    let verbose = args.iter().any(|a| a == "--verbose");
    let only = args.iter().position(|a| a == "--only").and_then(|i| args.get(i + 1)).cloned();
    let count: Option<usize> = args.get(1).and_then(|x| x.parse().ok());
    let mut recs = records_of(&std::fs::read_to_string(path).expect("the puzzle file")).expect("records");
    if let Some(id) = &only { recs.retain(|r| &r.id == id); }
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
        if d.cause != "right" { println!("{} | {} | {} | answer {} | step {:?} | {:.1} s | {}", d.id, d.fen, d.cause, d.answer, d.step, d.seconds, d.sub); if verbose { for l in &d.lines { println!("      {l}"); } } }
        by.entry(d.cause.clone()).or_default().push(d);
    }
    let right = out.iter().filter(|d| d.ok).count();
    let none = out.iter().filter(|d| d.cause == "no_forcing_exists").count();
    println!("OBS 79.83 end in two: asked {}; the first step is a forcing step by the rules {}; no forcing step exists {}; won said {}", out.len(), right, none, out.iter().filter(|d| d.won).count());
    for (c, v) in &by { if c != "right" { println!("OBS 79.83 cause {c}: {} records; e.g. {}", v.len(), v.iter().take(3).map(|d| d.id.as_str()).collect::<Vec<_>>().join(", ")); } }
    let mut secs: Vec<f64> = out.iter().map(|d| d.seconds).collect();
    secs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !secs.is_empty() {
        println!("OBS 79.83 seconds a record (parallel): median {:.2}, most {:.2}; over {PUZZLE_SECONDS} s: {}", secs[secs.len() / 2], secs[secs.len() - 1], out.iter().filter(|d| d.seconds > PUZZLE_SECONDS).count());
        let sum = |i: usize| out.iter().map(|d| d.phases[i]).sum::<f64>();
        println!("OBS 79.83 where the time goes (sums over records, parallel): roots of the end {:.1} s, pictures {:.1} s, analysis {:.1} s", sum(0), sum(1), sum(2));
    }
    let mut slow: Vec<&Diagnosis> = out.iter().collect();
    slow.sort_by(|a, b| b.seconds.partial_cmp(&a.seconds).unwrap());
    for d in slow.iter().take(8) { println!("OBS 79.83 slowest: {} {:.2} s (parallel) cause {}", d.id, d.seconds, d.cause); }
    println!("OBS 79.83 {:.1} s in all", t0.elapsed().as_secs_f64());
    if metered { cs_rep::meter::print_total(out.len() as u64, None); }
}
