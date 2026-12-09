//! PLAN 79.81 STEP 4, THE PRINT THAT ASKS THE CORE SIMPLE PUZZLES (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 71, 79, 83, 85; piece: tactical reasoner). A printing driver, a MEASURE: nothing in the reasoning reads the answer. It names the game (allowed in an example driver).
//! INTERFACE.
//!   cargo run --release -p cs_decision --example puzzle_print -- <file.json> [count] [--k N] [--seconds S] [--verbose]
//!   The file is a JSON list of records {id, fen, answer, themes, ...} (other keys are ignored): `fen` the position (the side to move is the solver), `answer` the first move as the from-place then the to-place (a fifth letter, a promotion, is not compared: a step is a from-place and a to-place).
//!   `ask_record(game, board, judge, record, limits, k) -> Answered`   for one record: the roots of the solver (`roots::roots`, both sides from the stake down), ALL their ends as the roots of ONE `subgoal::analyse` with the stretch as the walk's driver gives it (the pictures of the position); the first step of the answer is the plan's (a whole plan, the stretch's first step, or the hold's), its kind is the verdict's.
//!   Prints one line a record (the first step, the answer, whether they are equal, the kind of the verdict, the seconds) and OBS lines: asked, first step right, right and asked by kind of verdict, none, the seconds at the median and the most. A puzzle that took more than `limits::PUZZLE_SECONDS` counts as none. All cores (one puzzle a worker).
#![allow(dead_code)]
#[path = "../../tactics/examples/endpicture_print.rs"]
pub mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::rules::Ruled;
use cs_game::Game;
use cs_rep::serde_json::Value;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_SECONDS, PUZZLE_TREE_NODES};
use cs_tactics::assembly::Assembly;
use cs_tactics::roots::{decide_through_assembly, end_maker, Given, Params};
use cs_tactics::subgoal::shell::Gathering;
use cs_tactics::subgoal::{analyse, Goal, Stretching, Verdict, HOPEFUL_PRIORITY};
pub use driver::GAME;
use driver::{given, judge, leader_kind, world, ROOT};
use rayon::prelude::*;
use std::collections::BTreeMap;

pub type R = Ruled<KernelGame>;

/// PLAN 79.104: the assembly a print asks (`--assembly <name>` and `--with <door>=<kind>`; the default is `main`, what a decision runs). A process-wide choice of the driver, set once by `main` (or by a test) before the readings: it keeps the arguments of `ask_record` as they were; `ask_full_with` takes an assembly said, for a caller that compares two (`compare_print`).
static ASSEMBLY: std::sync::Mutex<Option<Assembly>> = std::sync::Mutex::new(None);
pub fn set_assembly(a: Assembly) { *ASSEMBLY.lock().unwrap() = Some(a); }
pub fn assembly() -> Assembly { ASSEMBLY.lock().unwrap().clone().unwrap_or_else(Assembly::main) }
/// The assembly the arguments name: `--assembly <name>` (default `main`), then each `--with <door>=<kind>` in order. An error says what is wrong and lists the names known.
pub fn assembly_from_args(args: &[String]) -> Result<Assembly, String> {
    let mut a = match args.iter().position(|x| x == "--assembly").and_then(|i| args.get(i + 1)) { Some(n) => Assembly::named_or_err(n)?, None => Assembly::main() };
    for (i, x) in args.iter().enumerate() {
        if x == "--with" {
            let spec = args.get(i + 1).ok_or("--with takes <door>=<kind>")?;
            let (door, kind) = spec.split_once('=').ok_or_else(|| format!("--with takes <door>=<kind>, not `{spec}`"))?;
            a = a.with(door, kind)?;
        }
    }
    Ok(a)
}

/// PLAN 79.93: the worth the assembly names (on main `by_units`, made by `Assembly::worth_of`), its table the one fitted on game results that layer 3's fixture holds (the stored head of plan 78.59, read here, never written).
pub fn worth_for(a: &Assembly) -> Box<dyn cs_tactics::subgoal::shell::Worth<R>> { a.worth_of::<R>(include_str!("../../value/tests/fixtures/value.fixture")).expect("the fitted table of layer 3's fixture") }
pub fn worth() -> Box<dyn cs_tactics::subgoal::shell::Worth<R>> { worth_for(&assembly()) }

pub fn ruled() -> R { Ruled::open(KernelGame::new(GAME, 518).unwrap(), GAME, std::path::Path::new(ROOT), "learned/chess/graph_vocabulary.json").unwrap() }

/// One record of a puzzle file.
#[derive(Debug, Clone)]
pub struct Record { pub id: String, pub fen: String, pub answer: String, pub themes: Vec<String> }

pub fn records_of(text: &str) -> Result<Vec<Record>, String> {
    let v: Value = cs_rep::serde_json::from_str(text).map_err(|e| e.to_string())?;
    let list = v.as_array().ok_or("the file is not a list of records")?;
    list.iter().map(|r| {
        let s = |k: &str| r.get(k).and_then(|x| x.as_str()).map(|x| x.to_string()).ok_or(format!("a record has no `{k}`"));
        Ok(Record { id: s("id")?, fen: s("fen")?, answer: s("answer")?, themes: r.get("themes").and_then(|t| t.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|y| y.to_string())).collect()).unwrap_or_default() })
    }).collect()
}

/// What the core said of one record: the first step as names (None: no answer), the kind of the answer (`plan`, `stretch`, `hold`, `none`), the verdict's word, whether the first step equals the answer, the seconds.
#[derive(Debug, Clone)]
pub struct Answered { pub id: String, pub step: Option<String>, /** the first step before a late answer was counted as none (PLAN 79.82: the property is judged on it; the seconds are a measure beside) */ pub raw_step: Option<String>, /** PLAN 79.85: the kind of the verdict before a late answer was counted as none, and whether the end of the game was had in one own move (`Analysis::won`): what the differential print writes */ pub raw_kind: &'static str, pub won: bool, /** PLAN 79.82: where the seconds went: the roots, the pictures, the analysis */ pub phases: [f64; 3], /** the openings of the heap by kind */ pub opened: Vec<(String, usize)>, pub kind: &'static str, pub verdict: String, pub right: bool, pub seconds: f64, pub late: bool, pub note: String, /** 2026-12-06: why the decider stopped (`proven`, `nothing_left`, `clock`; `-` where nothing was read) */ pub stop: &'static str }

/// The step as the file writes a move: the from-place then the to-place.
fn step_text(places: &[String], from: u16, to: u16) -> String { format!("{}{}", places[from as usize], places[to as usize]) }

/// What the reading made, for a caller that prints it (PLAN 79.82): the roots and the analysis of their ends (the ends flattened in the order of the roots).
pub struct Full { pub decision: cs_tactics::roots::Decision, pub roots: Vec<cs_tactics::roots::Root>, pub ends: Vec<Goal>, pub analysis: cs_tactics::subgoal::Analysis, /** the end of the game for us was had in one own move at the first stage */ pub won: bool }

/// ASK ONE RECORD (see the head). The answer is read after the analysis, never inside it.
pub fn ask_record(g: &R, st: &cs_tactics::sheet::base_graph::Static, j: &cs_tactics::ledger::Worth, leader: u8, gv: &Given, rec: &Record, lim: &Limits) -> Answered { ask_full(g, st, j, leader, gv, rec, lim).0 }

/// The same, with what the reading made (None where there was no reading).
pub fn ask_full(g: &R, st: &cs_tactics::sheet::base_graph::Static, j: &cs_tactics::ledger::Worth, leader: u8, gv: &Given, rec: &Record, lim: &Limits) -> (Answered, Option<Full>) { ask_full_with(&assembly(), g, st, j, leader, gv, rec, lim) }

/// The same through the assembly said (PLAN 79.104).
#[allow(clippy::too_many_arguments)]
pub fn ask_full_with(assembly: &Assembly, g: &R, st: &cs_tactics::sheet::base_graph::Static, j: &cs_tactics::ledger::Worth, leader: u8, gv: &Given, rec: &Record, lim: &Limits) -> (Answered, Option<Full>) {
    let t0 = std::time::Instant::now();
    let blank = |note: String| (Answered { id: rec.id.clone(), step: None, raw_step: None, raw_kind: "none", won: false, phases: [0.0; 3], opened: vec![], kind: "none", verdict: "-".into(), right: false, seconds: t0.elapsed().as_secs_f64(), late: false, note, stop: "-" }, None);
    let Ok(game) = KernelGame::from_fen(GAME, &rec.fen) else { return blank("the position could not be read".into()) };
    let s = game.initial();
    let Some(asker) = g.mover(&s) else { return blank("the game is over".into()) };
    let places = g.place_names();
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    // PLAN 79.82: the roots of the end of the game for us first; where one has it in one own move nothing else is made or read (`roots::decide`), otherwise all the roots, all their ends the roots of ONE analysis with the stretch as the walk's driver gives it
    let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &<R as Game>::State| picture_asks(m, g, st, j, asker, leader, x).1;
    let end_at = end_maker(g, st, asker, leader, &p, j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let mut mem = WorkingMemory::new();
    let t_an = std::time::Instant::now();
    let staged = decide_through_assembly(assembly, g, st, &s, asker, gv, &p, j, &*worth_for(assembly), *lim, &mut mem, Some(&setup), Gathering::Off, &|d| d);
    let d_an = t_an.elapsed().as_secs_f64();
    let (rs, an, decision) = (staged.roots, staged.read, staged.decision);
    let ends: Vec<Goal> = rs.iter().flat_map(|r| r.ends.iter().cloned()).collect();
    if ends.is_empty() { return blank(format!("no root has an end to ask ({} roots, all ticked)", rs.len())); }
    let (d_roots, d_pics) = (0.0, 0.0);
    let mut opened: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for l in &an.log { *opened.entry(l.what.word()).or_default() += 1; }
    let seconds = t0.elapsed().as_secs_f64();
    let late = seconds > PUZZLE_SECONDS;
    // the root whose plan is the analysis's: the first with a plan; its verdict gives the kind
    let first = an.plan.as_ref().and_then(|p| p.steps.first()).map(|x| (x.from, x.to));
    let from_shown = an.shown.iter().find(|t| !t.plan.is_empty());
    let verdict = from_shown.map(|t| t.verdict.word().to_string()).unwrap_or_else(|| an.shown.first().map(|t| t.verdict.word().to_string()).unwrap_or_else(|| "-".into()));
    let kind: &'static str = match (first, from_shown.map(|t| &t.verdict)) { (None, _) => "none", (_, Some(Verdict::Drop { .. })) => "stretch", (_, Some(Verdict::Hold { .. })) => "hold", _ => "plan" };
    let text = first.map(|(f, t)| step_text(&places, f, t));
    let raw_step = text.clone();
    let raw_kind = kind;
    let (kind, text) = if late { ("none", None) } else { (kind, text) };
    // the answer is compared here, after the reading: from-place and to-place (a promotion letter is not compared)
    let right = text.as_ref().is_some_and(|x| rec.answer.len() >= 4 && rec.answer[..4] == x[..]);
    let a = Answered { id: rec.id.clone(), step: text, raw_step, raw_kind, won: an.won.is_some(), phases: [d_roots, d_pics, d_an], opened: opened.into_iter().collect(), kind, verdict, right, seconds, late, note: format!("{} roots, {} ends, {} openings, stopped {}", rs.len(), ends.len(), an.log.len(), an.stats.stopped), stop: match decision.stop { cs_tactics::subgoal::shell::Stop::Certain => "proven", cs_tactics::subgoal::shell::Stop::NothingCouldChange => "nothing_left", cs_tactics::subgoal::shell::Stop::Clock => "clock", cs_tactics::subgoal::shell::Stop::Beaten => "beaten_by_bound" } };
    let won = an.won.is_some();
    (a, Some(Full { decision, roots: rs, ends, analysis: an, won }))
}

/// The OBS lines of a list of answers.
pub fn summary(out: &[Answered]) -> Vec<String> {
    let mut lines = vec![];
    let right = out.iter().filter(|a| a.right).count();
    lines.push(format!("OBS 79.81 puzzles: asked {}; first step right {}; none {}", out.len(), right, out.iter().filter(|a| a.kind == "none").count()));
    let mut by: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for a in out { let e = by.entry(a.kind).or_default(); e.0 += 1; if a.right { e.1 += 1; } }
    for (k, (n, r)) in &by { lines.push(format!("OBS 79.81 puzzles: verdict kind {k}: asked {n}, right {r}")); }
    let mut secs: Vec<f64> = out.iter().map(|a| a.seconds).collect();
    secs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !secs.is_empty() { lines.push(format!("OBS 79.81 puzzles: seconds a puzzle: median {:.2}, most {:.2}; over the limit of {PUZZLE_SECONDS} s: {}", secs[secs.len() / 2], secs[secs.len() - 1], out.iter().filter(|a| a.late).count())); }
    // 2026-12-06 (Kaveh's go: how often each kind of stop is right): the records by why the decider stopped
    let mut st: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for a in out { let e = st.entry(a.stop).or_default(); e.0 += 1; if a.right { e.1 += 1; } }
    for (k, (n, r)) in &st { lines.push(format!("OBS puzzles: stop {k}: records {n}, first step right {r}")); }
    lines
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let metered = cs_rep::meter::args_on(&args);   // plan 79.90: `--meter` prints the table by layer at the end
    let Some(path) = args.first() else { eprintln!("usage: puzzle_print <file.json> [count] [--k N] [--verbose]"); return; };
    let flag = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    // PLAN 79.104: `--assembly <name>` and `--with <door>=<kind>` (the default is `main`, what a decision runs)
    match assembly_from_args(&args) { Ok(a) => set_assembly(a), Err(e) => { eprintln!("{e}"); return; } }
    let count: Option<usize> = args.get(1).and_then(|x| x.parse().ok());
    let k: u32 = flag("--k").and_then(|x| x.parse().ok()).unwrap_or(Limits::default().k);
    let text = std::fs::read_to_string(path).expect("the puzzle file");
    let mut recs = records_of(&text).expect("records");
    if let Some(n) = count { recs.truncate(n); }
    let mut lim = Limits { k, ..Limits::default() };
    // `--lines on|off` sets `Limits::lines_first` for a measure of the two side by side; the default is the limit's
    // 2026-12-06 (the time curve): `--seconds N` sets the seconds one move may use (`Limits::move_seconds`); the default is the limit's
    if let Some(x) = flag("--seconds").and_then(|x| x.parse::<f64>().ok()) { lim.move_seconds = x; }
    if let Some(x) = flag("--lines") { lim.lines_first = x == "on"; }
    // PLAN 79.98: `--aside on|off` sets `Limits::aside_between`; the default is the limit's
    if let Some(x) = flag("--aside") { lim.aside_between = x == "on"; }
    // PLAN 79.99: `--weight on|off` sets `Limits::weight_orders` (the weight of a line is the chance of an unread position of a stretch); the default is the limit's
    if let Some(x) = flag("--weight") { lim.weight_orders = x == "on"; }
    let t0 = std::time::Instant::now();
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    println!("OBS given: leader kind {}; the answer is compared after the reading; assembly {}; limits {:?}", kinds[leader as usize], assembly().describe(), lim);
    // 2026-12-09: `--timeline [seconds]` prints the questions of each record in the order they began, each with the second it began and the seconds it took; a question shorter than the grain (0.1 s unless given) is counted, not listed
    let grain: Option<f64> = args.iter().position(|a| a == "--timeline").map(|i| args.get(i + 1).and_then(|x| x.parse().ok()).unwrap_or(0.1));
    if grain.is_some() { cs_rep::meter::timeline_on(true); }
    let both: Vec<(Answered, Vec<cs_rep::meter::Event>)> = recs.par_iter().map(|r| { let g = ruled(); let (_, st) = world(GAME); let _ = cs_rep::meter::timeline_take(); let a = ask_record(&g, &st, &judge(GAME), leader, &gv, r, &lim); (a, cs_rep::meter::timeline_take()) }).collect();
    if let Some(grain) = grain {
        for (a, events) in &both {
            println!("OBS timeline {}: {} questions in all; listed: those of at least {grain} s, in the order they began", a.id, events.len());
            let mut short: (usize, f64) = (0, 0.0);
            let flush = |short: &mut (usize, f64)| { if short.0 > 0 { println!("OBS timeline {}:            ... {} shorter questions", a.id, short.0); *short = (0, 0.0); } };
            for e in events {
                if e.seconds < grain { short.0 += 1; continue; }
                flush(&mut short);
                println!("OBS timeline {}: at {:7.3} s, took {:6.3} s, layer {}: {}{} [{}]", a.id, e.began_s, e.seconds, e.layer, "    ".repeat(e.depth as usize), e.words, e.point);
            }
            flush(&mut short);
        }
    }
    let out: Vec<Answered> = both.into_iter().map(|x| x.0).collect();
    if metered { rayon::broadcast(|_| cs_rep::meter::deposit()); }
    for (r, a) in recs.iter().zip(out.iter()) {
        println!("{} | step {} | answer {} | {} | kind {} (verdict {}) | {:.2} s | {} | stop {} | themes {:?}", a.id, a.step.clone().unwrap_or_else(|| "-".into()), r.answer, if a.right { "EQUAL" } else { "differs" }, a.kind, a.verdict, a.seconds, a.note, a.stop, r.themes);
    }
    for l in summary(&out) { println!("{l}"); }
    println!("OBS 79.81 puzzles: {:.1} s in all (parallel over the puzzles)", t0.elapsed().as_secs_f64());
    if metered { cs_rep::meter::print_total(recs.len() as u64, None); }
}
