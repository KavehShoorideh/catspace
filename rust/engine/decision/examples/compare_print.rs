//! PLAN 79.104, THE COMPARISON OF TWO ASSEMBLIES (SYSTEM_SPEC 11 block "The pieces of a decision are building blocks: kinds behind doors, an assembly that names one kind for each door, and one comparison of two assemblies", (d) and (e); ledger rows 108, 107, 96; piece: tactical reasoner, layer 4, the measuring side). A printing driver, a MEASURE: nothing in the reasoning reads it. It names the game (allowed in an example driver).
//! INTERFACE.
//!   cargo run --offline --release -p cs_decision --example compare_print -- <set file> <first> <count> <assembly A> <assembly B> [--seconds N] [--many-doors]
//!   cargo run --offline --release -p cs_decision --example compare_print -- cards          prints `docs/KINDS.md` (the table of the kinds, made from their cards)
//!   Each position of `first .. first + count` of the set file is asked of both assemblies (`puzzle_print::ask_full_with`, the one door; the positions in parallel, the two assemblies one after the other on a position). An assembly is a kept name (`main`, `before_79_103`) or a name followed by changes, `main+searcher=first_proof`.
//!   It prints one line for each position where the first step differs (the id, both steps, which of them equals the set's answer, the seconds and the items opened of each) and OBS summary lines: positions; right with A, with B; right with both, only A, only B, neither; median seconds of each; median items opened of each.
//!   RULE (SYSTEM_SPEC 11 (d)): ONE DOOR CHANGED AT A TIME against a named base. It refuses, with the reason, two assemblies that differ in more than one door unless `--many-doors` is given.
//!   `--seconds N` sets the seconds one move may use (`Limits::move_seconds`); the default is the limit's.
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::Game;
use cs_game::placed::Placed;
use cs_tactics::assembly::{cards_doc, Assembly};
use cs_tactics::limits::Limits;
use cs_tactics::roots::Given;
use puzzle::driver::{given, judge, leader_kind, world, GAME};
use puzzle::{ask_full_with, records_of, ruled, Answered};
use rayon::prelude::*;

/// The assembly a command-line word names: a kept name, or a kept name with changes, `main+searcher=first_proof` (each change one door).
fn assembly_of(word: &str) -> Result<Assembly, String> {
    let mut parts = word.split('+');
    let mut a = Assembly::named_or_err(parts.next().unwrap_or(""))?;
    for change in parts {
        let (door, kind) = change.split_once('=').ok_or_else(|| format!("a change is <door>=<kind>, not `{change}`"))?;
        a = a.with(door, kind)?;
    }
    Ok(a)
}

fn items_of(a: &Answered) -> usize { a.opened.iter().map(|(_, n)| *n).sum() }

fn median(mut v: Vec<f64>) -> f64 { if v.is_empty() { return 0.0; } v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|x| x.as_str()) == Some("cards") { print!("{}", cards_doc()); return; }
    if args.len() < 5 { eprintln!("usage: compare_print <set file> <first> <count> <assembly A> <assembly B> [--seconds N] [--many-doors]   |   compare_print cards"); return; }
    let flag = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let (first, count): (usize, usize) = (args[1].parse().expect("first"), args[2].parse().expect("count"));
    let (a, b) = match (assembly_of(&args[3]), assembly_of(&args[4])) { (Ok(a), Ok(b)) => (a, b), (Err(e), _) | (_, Err(e)) => { eprintln!("{e}"); return; } };
    let differ = a.differing_doors(&b);
    if differ.len() > 1 && !args.iter().any(|x| x == "--many-doors") {
        eprintln!("refused: `{}` and `{}` differ in {} doors ({}); the rule is one door changed at a time against a named base (SYSTEM_SPEC 11 (d)); give --many-doors to compare them anyway", a.name(), b.name(), differ.len(), differ.join(", "));
        return;
    }
    let text = std::fs::read_to_string(&args[0]).expect("the set file");
    let recs: Vec<puzzle::Record> = records_of(&text).expect("records").into_iter().skip(first).take(count).collect();
    let mut lim = Limits::default();
    if let Some(x) = flag("--seconds").and_then(|x| x.parse::<f64>().ok()) { lim.move_seconds = x; }
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    println!("OBS compare: A {}; B {}; differing doors: {}; the set {}, positions {} to {}; limits {:?}", a.describe(), b.describe(), if differ.is_empty() { "none".to_string() } else { differ.join(", ") }, args[0], first, first + recs.len(), lim);
    let t0 = std::time::Instant::now();
    let out: Vec<(Answered, Answered)> = recs.par_iter().map(|r| {
        let ask = |x: &Assembly| { let g = ruled(); let (_, st) = world(GAME); ask_full_with(x, &g, &st, &judge(GAME), leader, &gv, r, &lim).0 };
        (ask(&a), ask(&b))
    }).collect();
    let step = |x: &Answered| x.step.clone().unwrap_or_else(|| "-".into());
    let (mut both, mut only_a, mut only_b, mut neither) = (0usize, 0usize, 0usize, 0usize);
    for (r, (x, y)) in recs.iter().zip(out.iter()) {
        match (x.right, y.right) { (true, true) => both += 1, (true, false) => only_a += 1, (false, true) => only_b += 1, (false, false) => neither += 1 }
        if step(x) != step(y) {
            let who = match (x.right, y.right) { (true, true) => "both", (true, false) => "A", (false, true) => "B", (false, false) => "neither" };
            println!("{} | A {} | B {} | answer {} | equals the answer: {} | A {:.2} s, {} items | B {:.2} s, {} items", r.id, step(x), step(y), r.answer, who, x.seconds, items_of(x), y.seconds, items_of(y));
        }
    }
    println!("OBS compare: positions {}", out.len());
    println!("OBS compare: right with A {}, right with B {}", out.iter().filter(|p| p.0.right).count(), out.iter().filter(|p| p.1.right).count());
    println!("OBS compare: right with both {both}, only A {only_a}, only B {only_b}, neither {neither}");
    println!("OBS compare: median seconds, A {:.2}, B {:.2}", median(out.iter().map(|p| p.0.seconds).collect()), median(out.iter().map(|p| p.1.seconds).collect()));
    println!("OBS compare: median items opened, A {:.0}, B {:.0}", median(out.iter().map(|p| items_of(&p.0) as f64).collect()), median(out.iter().map(|p| items_of(&p.1) as f64).collect()));
    println!("OBS compare: {:.1} s in all (parallel over the positions)", t0.elapsed().as_secs_f64());
}
