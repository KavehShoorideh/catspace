//! PLAN 79.79 STEP 1 AND 2, THE PRINT OF WHAT THE ENTRIES OF THE ANALYSIS READ (SYSTEM_SPEC 11 block "THE ANALYSIS CORE, ONE DESIGN", the row of the memory and the paragraph EVERY NODE IS AN ENTRY; ledger rows 77, 78, 86). This file names the game (a driver; the reasoning it drives names none).
//! For each of the two fixtures of 79.78 (the corner start of the long-moving unit, and the position after its first move and a reply) the position is analysed once into an empty memory, as 79.78's tests do; then, for each KIND of entry (root, picture, goal = part or removal, means, defect):
//! how many there are, how many ROWS each reads at the median and at the most (a row read = a row of the position, as layer 1 gives them, that unifies with a literal of the entry's pattern), the literals of its pattern, and for each legal own move how many entries it marks (`would_mark`), and the five widest entries with what they read.
//!   cargo run --release -p cs_decision --example reads_print
//! Every number is an OBS line.
#![allow(dead_code)]
#[path = "../../tactics/examples/endpicture_print.rs"]
mod driver;
use cs_game::graph::Static;
use cs_game::graph_facts::FactReader;
use cs_game::keeper::GraphKeeper;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::fact::Fact;
use cs_rep::statement::{unifies, Says};
use cs_rep::working::{EntryId, WorkingMemory};
use cs_tactics::drive::{held_goal, hold_picture, picture_asks};
use cs_tactics::limits::{Limits, END_NODES};
use cs_tactics::subgoal::{analyse, change_of, Stretching, HOPEFUL_PRIORITY};
use driver::{judge, leader_kind, world};
use std::cell::RefCell;
use std::collections::BTreeMap;

const CORNER: &str = "7K/8/8/3k4/8/8/8/R7 w - - 0 1";
const SECOND: &str = "7K/8/8/2k5/R7/8/8/8 w - - 0 1";

fn median(v: &mut Vec<usize>) -> usize { v.sort(); if v.is_empty() { 0 } else { v[v.len() / 2] } }

/// The kind of an entry as the plan counts them: root, picture, goal (a part or a removal), means, defect.
fn class_of(mem: &WorkingMemory, id: EntryId) -> String {
    let e = mem.get(id).unwrap();
    if e.kind != "goal" { return e.kind.clone(); }
    let outcome_kind = match &e.statement.says { Says::Lower { term, .. } => cs_rep::serde_json::from_str::<cs_rep::serde_json::Value>(term).ok().and_then(|v| v.get("outcome").and_then(|o| o.get("kind")).and_then(|k| k.as_str()).map(|s| s.to_string())), _ => None };
    match outcome_kind.as_deref() { Some("root") => "root".into(), Some("picture") => "picture".into(), Some(_) => "goal".into(), None => "goal(unsettled)".into() }
}

fn rows_read(mem: &WorkingMemory, id: EntryId, facts: &[Fact]) -> usize {
    let pat = &mem.get(id).unwrap().statement.pattern;
    facts.iter().filter(|f| pat.iter().any(|l| l.relation != "with" && unifies(l, f))).count()
}

fn lits_of(mem: &WorkingMemory, id: EntryId) -> usize { mem.get(id).unwrap().statement.pattern.iter().filter(|l| l.relation != "with").count() }

fn report(label: &str, fen: &str) {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let mut mem = WorkingMemory::new();
    let (pics, asks) = picture_asks(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, &s);
    let held = hold_picture(&pics, &asks, "drive", &mut mem).expect("a held picture");
    let (goal, _) = held_goal(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, &s, 3, END_NODES, &held).expect("a goal toward the held picture");
    let cell = RefCell::new(Some(asks));
    let pictures = |_m: &mut cs_rep::working::WorkingMemory, _x: &<KernelGame as Game>::State| cell.borrow_mut().take().unwrap_or_default();
    let setup = Stretching { key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: None, gain_at: None };
    let lim = Limits { k: 3, nodes: 500, stretch_depth: 2, stretch_nodes: 600, ..Limits::default() };
    let a = analyse(&g, &st, &s, 0, &[goal], &HOPEFUL_PRIORITY, &j, lim, &mut mem, Some(&setup));
    // PLAN 79.79 step 4: the positions of the stretch read from the memory beside a fresh reading of each
    println!("OBS 79.79 {label}: stretch positions: the memory was asked for the means of {} goals at positions of the stretch; read {} lists, held {} from the node above (a fresh reading of each position reads {})", a.read.pos_asked, a.read.pos_read, a.read.pos_held, a.read.pos_asked);
    println!("OBS 79.79 {label}: the arena's goals: asked {}, lists read {}, held {}; means read {}, held {}; marked entries read again {}", a.read.asked, a.read.lists, a.read.held, a.read.means_read, a.read.means_held, a.read.reread);
    let facts = { let keeper = GraphKeeper::new(&st, &g, &s); FactReader::new(st.board(), None).facts(keeper.live()) };
    let ids = mem.by_owner("tactics");
    println!("OBS 79.79 {label}: position {fen}; {} rows in the position; {} entries of the analysis ({} goals opened, verdict {})", facts.len(), ids.len(), a.goals.len(), a.shown[0].verdict.word());
    // every wide call that remains, with its cause and the kind of entry that made it
    let mut wide_by: BTreeMap<(String, String), usize> = BTreeMap::new();
    for (_, kind, causes) in mem.wide_entries() { for c in causes { *wide_by.entry((kind.clone(), c)).or_insert(0) += 1; } }
    if wide_by.is_empty() { println!("OBS 79.79 {label}: wide calls: none"); }
    for ((kind, cause), n) in &wide_by { println!("OBS 79.79 {label}: wide calls: {n} entries of kind {kind} asked a whole side or relation; cause: {cause}"); }
    let mut by: BTreeMap<String, Vec<EntryId>> = BTreeMap::new();
    for &id in &ids { by.entry(class_of(&mem, id)).or_default().push(id); }
    for (k, v) in &by {
        let mut rows: Vec<usize> = v.iter().map(|&i| rows_read(&mem, i, &facts)).collect();
        let mut lits: Vec<usize> = v.iter().map(|&i| lits_of(&mem, i)).collect();
        let most = rows.iter().max().copied().unwrap_or(0);
        let lmost = lits.iter().max().copied().unwrap_or(0);
        println!("OBS 79.79 {label}: kind {k}: {} entries; rows read: median {}, most {}; pattern literals: median {}, most {}", v.len(), median(&mut rows), most, median(&mut lits), lmost);
    }
    // the five widest
    let mut all: Vec<(usize, EntryId)> = ids.iter().map(|&i| (rows_read(&mem, i, &facts), i)).collect();
    all.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    for (n, id) in all.iter().take(5) {
        let e = mem.get(*id).unwrap();
        let mut rel: BTreeMap<String, usize> = BTreeMap::new();
        for l in e.statement.pattern.iter().filter(|l| l.relation != "with") { *rel.entry(l.relation.to_string()).or_insert(0) += 1; }
        let head: String = e.statement.id.chars().take(90).collect();
        println!("OBS 79.79 {label}: widest: entry {id} kind {} reads {n} rows by {} literals {:?}; {head}", class_of(&mem, *id), lits_of(&mem, *id), rel);
    }
    // what each legal own move marks
    let moves = g.moves(&s);
    let mut totals: Vec<usize> = vec![];
    let mut per_kind: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for m in &moves {
        let s1 = g.apply(&s, m);
        let c = change_of(&g, &st, &s, &s1);
        let marked = mem.would_mark(&c);
        totals.push(marked.len());
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for id in &marked { *counts.entry(class_of(&mem, *id)).or_insert(0) += 1; }
        for k in by.keys() { per_kind.entry(k.clone()).or_default().push(*counts.get(k).unwrap_or(&0)); }
    }
    let n = ids.len().max(1);
    let (mn, mx) = (totals.iter().min().copied().unwrap_or(0), totals.iter().max().copied().unwrap_or(0));
    let mut t2 = totals.clone();
    let med = median(&mut t2);
    let sum: usize = totals.iter().sum();
    println!("OBS 79.79 {label}: {} legal own moves; entries marked by a move: least {mn}, median {med}, most {mx} of {n}; summed over the moves {sum} ({:.1} percent of entries a move)", moves.len(), 100.0 * sum as f64 / (n * moves.len().max(1)) as f64);
    for (k, v) in per_kind.iter_mut() { let s: usize = v.iter().sum(); let mx = v.iter().max().copied().unwrap_or(0); println!("OBS 79.79 {label}: kind {k}: marked by a move, summed {s}, most in one move {mx} (of {} entries)", by[k].len()); }
}

fn main() {
    let _: Option<&Static> = None;
    report("corner start", CORNER);
    report("second position", SECOND);
}
