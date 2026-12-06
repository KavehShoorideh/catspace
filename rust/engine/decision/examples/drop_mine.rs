//! PLAN 79.76 STEP 4, THE BINARY OF THE MINER IN SLEEP (SYSTEM_SPEC 11 block "A technique is a stretch of moves that ends nearer the goal"; ledger rows 83, 35). This file names the game and its units (a driver, like subgoal_drive_print); the reasoning it drives (cs_tactics::subgoal::drop, the one graph) names none.
//! A SAMPLE of positions of a set of units is made by the rules as 79.68's generator makes them (random places, the winning side to move, a position the rules already end refused). For each position: the FLOOR (the end of their leader, or the driving goal, had whole within the limit by the tree), else every candidate measure
//! of the library (October's three combinators over the numbers the position offers) is asked of ONE graph of the position (`Probe`): the fewest own moves, up to the depth, of a drop with the target the measure's own value there.
//!   cargo run --release -p cs_decision --example drop_mine -- --units queen,rook --n 60 --seed 76 --k 3 --depth 2 --out <file> [--atoms unmet,parts,own_needed,region,dist] [--ranks 3] [--budget 4000]
//! Output: one JSON line a position (its text, its class, its numbers, the answer of every candidate) to `--out`; OBS lines to stdout. The decisions (the first composition with no failure) are the script's (`discovery/drop_79_76_measure.py`).
#![allow(dead_code)]
#[path = "../../tactics/examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::rules::Ruled;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::serde_json::json;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::{held_goal, hold_picture, picture_asks, picture_reader};
use cs_tactics::limits::{DEFAULT_NODES, END_NODES, STRETCH_NODES};
use cs_tactics::subgoal::{analyse, Answer, HOPEFUL_PRIORITY, Limits, Measure, Probe};
use driver::{judge, leader_kind, letter, world, GAME, ROOT};
#[path = "subgoal_drive_print.rs"]
mod line;
use cs_tactics::subgoal::Technique;
use rayon::prelude::*;
use std::io::Write;

type R = Ruled<KernelGame>;

fn ruled() -> R { Ruled::open(KernelGame::new(GAME, 518).unwrap(), GAME, std::path::Path::new(ROOT), "learned/chess/graph_vocabulary.json").unwrap() }

struct Rng(u64);
impl Rng { fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 } fn below(&mut self, n: u64) -> usize { (self.next() % n) as usize } }

/// The position text for our leader, our units and their lone leader on the places given (place = file * 8 + rank, the kernel's numbering), we to move.
fn text(units: &[char], a: usize, us: &[usize], l: usize) -> String {
    let mut b = [' '; 64];
    b[a] = 'K'; b[l] = 'k';
    for (c, &p) in units.iter().zip(us) { b[p] = *c; }
    let mut out = String::new();
    for rank in (0..8).rev() {
        let mut gap = 0;
        for file in 0..8 {
            let c = b[file * 8 + rank];
            if c == ' ' { gap += 1; } else { if gap > 0 { out.push_str(&gap.to_string()); gap = 0; } out.push(c); }
        }
        if gap > 0 { out.push_str(&gap.to_string()); }
        if rank > 0 { out.push('/'); }
    }
    out + " w - - 0 1"
}

fn start(rng: &mut Rng, units: &[char]) -> Option<String> {
    let (a, first, l) = (rng.below(64), rng.below(64), rng.below(64));
    let mut us = vec![first];
    for _ in 1..units.len() { us.push(rng.below(64)); }
    let mut all = vec![a, l];
    all.extend(&us);
    for i in 0..all.len() { for j in i + 1..all.len() { if all[i] == all[j] { return None; } } }
    let t = text(units, a, &us, l);
    let g = KernelGame::from_fen(GAME, &t).ok()?;
    if g.outcome(&g.initial()).is_some() { return None; }
    Some(t)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let units: Vec<String> = flag("--units").unwrap_or("queen".into()).split(',').map(|x| x.to_string()).collect();
    let n: usize = flag("--n").and_then(|x| x.parse().ok()).unwrap_or(60);
    let seed: u64 = flag("--seed").and_then(|x| x.parse().ok()).unwrap_or(76);
    let k: u32 = flag("--k").and_then(|x| x.parse().ok()).unwrap_or(3);
    let depth: u32 = flag("--depth").and_then(|x| x.parse().ok()).unwrap_or(2);
    let budget: u64 = flag("--budget").and_then(|x| x.parse().ok()).unwrap_or(STRETCH_NODES);
    let ranks: usize = flag("--ranks").and_then(|x| x.parse().ok()).unwrap_or(3);
    let atoms: Vec<String> = flag("--atoms").unwrap_or("unmet,parts,own_needed,region,dist,ours,farthest,total".into()).split(',').map(|x| x.to_string()).collect();
    let out_path = flag("--out").expect("--out <file>");
    let letters: Vec<char> = units.iter().map(|u| letter(u)).collect();
    let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let mut starts: Vec<String> = vec![];
    let mut tried = 0usize;
    while starts.len() < n && tried < n * 400 { tried += 1; if let Some(t) = start(&mut rng, &letters) { starts.push(t); } }
    let mut library: Vec<Measure> = vec![];
    for r in 1..=ranks { library.extend(Measure::candidates(r, &atoms)); }
    println!("OBS 79.76 miner: units {units:?}, {} positions (seed {seed}), k {k}, depth {depth}, atoms {atoms:?}, {} candidates (rank 1 {}, ranks up to {ranks}), the budget of {budget} positions expanded a position", starts.len(), library.len(), Measure::candidates(1, &atoms).len());
    // PLAN 79.77 STEP 6: THE TEST AS A CHAIN. `--chain N`: for every candidate measure and every depth up to `--depth`, the line is PLAYED from the position (the held picture, the drop of that measure and depth at every own move, the other side by the wake's plain search, at most N own moves) and the answer is whether it reaches the FLOOR (the rules declare our win, or the end is had whole within the limit by the tree) or where it stops; one position of the sample is one line a measure and depth, all in one run. The old test (one drop from the position) stays below as the default.
    if let Some(cap) = flag("--chain").and_then(|x| x.parse::<usize>().ok()) {
        let t0 = std::time::Instant::now();
        let jobs: Vec<(String, Measure, u32)> = starts.iter().flat_map(|t| library.iter().flat_map(move |m| (1..=depth).map(move |d| (t.clone(), m.clone(), d)))).collect();
        println!("OBS 79.77 chain: {} lines to play ({} positions x {} candidates x depths 1..{depth}), at most {cap} own moves a line", jobs.len(), starts.len(), library.len());
        let res: Vec<(String, String, u32, String, usize)> = jobs.par_iter().map(|(t, m, d)| {
            let g = line::ruled();
            let (_, st) = world(GAME);
            let j = judge(GAME);
            let leader = leader_kind(&KernelGame::new(GAME, 518).unwrap(), GAME);
            let s = KernelGame::from_fen(GAME, t).unwrap().initial();
            let units_key: Vec<String> = { let kn = g.kind_names(); let mut v: Vec<String> = g.cells(&s).into_iter().map(|c| kn[c.1 as usize].clone()).collect(); v.sort(); v };
            let tech = Some(Technique { goal_kind: "drive".into(), units: units_key, measure: m.clone(), depth: *d, standing: "chain".into() });
            let lim = Limits { k, stretch_depth: *d, stretch_nodes: flag("--drop-nodes").and_then(|x| x.parse().ok()).unwrap_or(STRETCH_NODES), ..Limits::default() };
            let p = line::play(&g, &st, t, k, leader, &j, cap, line::Opp::Nodes(cs_tactics::limits::OPPONENT_NODES), false, &lim, &tech, None);
            let word = match &p.stop { line::Stop::Ended => "ended".to_string(), _ if p.ends > 0 => "floor".to_string(), line::Stop::NoPlan(w) => format!("noplan: {}", w.chars().take(40).collect::<String>()), other => format!("{other:?}").chars().take(40).collect() };
            (t.clone(), m.term(), *d, word, p.moves)
        }).collect();
        let mut f = std::fs::File::create(&out_path).expect("the output file");
        let mut by: std::collections::BTreeMap<String, Vec<(String, String, usize)>> = Default::default();
        for (t, term, d, w, mv) in &res { by.entry(t.clone()).or_default().push((format!("{term}@d{d}"), w.clone(), *mv)); }
        for (t, answers) in &by { writeln!(f, "{}", json!({"text": t, "class": "chain", "answers": answers.iter().map(|a| json!([a.0, a.1, a.2])).collect::<Vec<_>>()})).unwrap(); }
        let reached = |w: &str| w == "ended" || w == "floor";
        let mut per: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
        for (_, term, d, w, _) in &res { let e = per.entry(format!("{term}@d{d}")).or_default(); if reached(w) { e.0 += 1; } else { e.1 += 1; } }
        for (k2, (ok, no)) in &per { println!("OBS 79.77 chain: {k2}: reach the floor from {ok} of {} positions, do not reach it from {no}", ok + no); }
        println!("OBS 79.77 chain: {:.1} s (parallel over the lines); rows in {out_path}", t0.elapsed().as_secs_f64());
        return;
    }
    let t0 = std::time::Instant::now();
    let rows: Vec<String> = starts.par_iter().map(|t| {
        let g = ruled();
        let (_, st) = world(GAME);
        let j = judge(GAME);
        let leader = leader_kind(&KernelGame::new(GAME, 518).unwrap(), GAME);
        let s = KernelGame::from_fen(GAME, t).unwrap().initial();
        let t1 = std::time::Instant::now();
        let units_key: Vec<String> = { let kn = g.kind_names(); let mut v: Vec<String> = g.cells(&s).into_iter().map(|c| kn[c.1 as usize].clone()).collect(); v.sort(); v };
        let mut mem0 = WorkingMemory::new();
        let (pics, asks) = picture_asks(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, &s);
        let held = match hold_picture(&pics, &asks, "probe", &mut mem0) { Ok(h) => h, Err(why) => return json!({"text": t, "class": "nogoal", "why": why, "units_key": units_key}).to_string() };
        let (goal, note) = match held_goal(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, &s, k, END_NODES, &held) { Ok(x) => x, Err(why) => return json!({"text": t, "class": "nogoal", "why": why, "units_key": units_key}).to_string() };
        let an = analyse(&g, &st, &s, 0, &[goal.clone()], &HOPEFUL_PRIORITY, &j, Limits::new(k, DEFAULT_NODES), &mut WorkingMemory::new(), None);
        if an.shown[0].verdict.said() { return json!({"text": t, "class": "floor", "note": note, "cost": an.shown[0].verdict.cost(), "units_key": units_key}).to_string(); }
        let reader = picture_reader(&g, &st, &j, 0, leader, held.picture.clone());
        let mut mem = WorkingMemory::new();
        let mut probe = Probe::new(&g, &st, &j, 0, &s, &goal, Some(reader), Limits::new(k, DEFAULT_NODES), &mut mem, budget);
        let names = probe.atoms();
        let numbers = probe.root_numbers();
        let mut answers: Vec<serde_json_like::Pair> = vec![];
        for m in &library {
            let a = probe.ask(m, depth);
            let word = match a { Answer::Drop(j) => format!("{j}"), Answer::None => if probe.spent() { "spent".into() } else { "none".into() }, Answer::Unreadable => "unreadable".into() };
            answers.push((m.term(), word));
        }
        let stats = probe.stats();
        json!({"text": t, "class": "ask", "units_key": units_key, "driving": note.starts_with("DRIVING"), "atoms": names, "numbers": numbers.map(|n| json!({"unmet": n.unmet, "parts": n.parts, "own_needed": n.own_needed, "maker": n.maker})), "answers": answers, "expanded": stats.expanded, "nodes": stats.nodes, "own_candidates": stats.own_candidates, "keeps": stats.keeps, "secs": t1.elapsed().as_secs_f64()}).to_string()
    }).collect();
    let mut f = std::fs::File::create(&out_path).expect("the output file");
    for r in &rows { writeln!(f, "{r}").unwrap(); }
    let (mut floor, mut nogoal, mut ask) = (0, 0, 0);
    for r in &rows { if r.contains("\"class\":\"floor\"") { floor += 1; } else if r.contains("\"class\":\"nogoal\"") { nogoal += 1; } else { ask += 1; } }
    println!("OBS 79.76 miner: {} positions: at the floor {floor}, no goal read {nogoal}, asked {ask}; {:.1} s (parallel over the positions); rows in {out_path}", rows.len(), t0.elapsed().as_secs_f64());
}

mod serde_json_like { pub type Pair = (String, String); }
