//! PLAN 79.116 PRINT (SYSTEM_SPEC 11 block "Each side has its own goals, kept and rolled forward ..."; ledger row 114; piece: tactical reasoner, layer 4): THE INSTANCE FOR EACH SIDE, a MEASURE, no verdict, no decision reads it.
//! For a position and a line of moves, at each position of the line and for each side, in this order:
//!   (0) THE MEASURE, before any instance is asked: how many proposals of the proposers' list (`Proposer::top` through `Assembly::build`) are the same as at the position before (same aim, side, proposer, target; and, beside it, how many also have the same gain and key), in proposals.
//!   (c) THE INSTANCE: the goals found again and made anew, the seconds with the instance and the seconds made fresh, and whether the instance's list EQUALS the list made fresh (aim, side, proposer, target, gain, key); a difference is printed in full.
//! Run: `timeout 1800 cargo run --offline --release -p cs_decision --example instance_print` (both positions), or `... instance_print -- legal "<position text>"` (the legal moves of a position, from the rules), or `... instance_print -- line "<position text>" move move ...`.
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::assembly::Assembly;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::roots::{Given, Params};
use cs_tactics::subgoal::aim::{Aim, AlwaysToWin};
use cs_tactics::subgoal::instance::{fresh, Listing, Instances, Item};
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{ruled, worth, GAME};

/// Position A (the position of `against_79_105.rs`) and the line of four plies from it, chosen from the legal moves the rules gave (`legal`).
pub const A: &str = "6k1/8/1p6/4n3/8/7b/5PP1/1R2Q1K1 w - - 0 1";
pub const LINE_A: [&str; 4] = ["e1e5", "b6b5", "e5e8", "g8g7"];
/// Position B (record 8jpRQ of the kept draw) and its line of four plies.
pub const B: &str = "6k1/pp4pp/8/1qp5/2pPpP1b/7P/PPQKB3/5r2 w - - 0 26";
pub const LINE_B: [&str; 4] = ["e2c4", "b5c4", "c2c4", "g8f8"];

/// What a run of a line printed, for the tests: for each position and side, the lists, the counts and whether they were equal.
pub struct Printed { pub lines: Vec<String>, pub rows: Vec<Row> }
pub struct Row { pub ply: usize, pub side: usize, pub same_goal: Option<usize>, pub same_value: Option<usize>, pub total: usize, pub found_again: usize, pub made_anew: usize, pub seconds_instance: f64, pub seconds_fresh: f64, pub equal: bool }

pub fn setup() -> (puzzle::R, cs_game::graph::Static, Given, Params, Limits) {
    let lim = Limits::default();
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let g = ruled();
    let (_, st) = world(GAME);
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    (g, st, gv, p, lim)
}

/// The names of the legal moves of a position after the moves given are played (from the rules; the notation of the prints: place and place).
pub fn legal(fen: &str, played: &[&str]) -> Vec<String> {
    let (g, _, _, _, _) = setup();
    let mut s = KernelGame::from_fen(GAME, fen).unwrap().initial();
    let places = g.place_names().to_vec();
    for name in played {
        let at = |n: &str| places.iter().position(|x| x == n).unwrap() as cs_game::placed::Place;
        let m = g.find_step(&s, at(&name[0..2]), at(&name[2..4])).unwrap_or_else(|| panic!("{name} is not legal"));
        s = g.apply(&s, &m);
    }
    g.moves(&s).iter().map(|m| g.move_name(&s, m)).collect()
}

fn same_value(a: &Item, b: &Item) -> bool { a == b }

/// The line of moves from `fen`, the measure and the instance at each position, printed.
/// Mode `list`: the print says every proposal of each list.
static LIST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn run(tag: &str, fen: &str, line: &[&str]) -> Printed {
    let (g, st, gv, p, lim) = setup();
    let j = judge(GAME);
    let w = worth();
    let assembly = Assembly::main();
    let aim = AlwaysToWin;
    let mut s = KernelGame::from_fen(GAME, fen).unwrap().initial();
    let places = g.place_names().to_vec();
    let sides: Vec<usize> = (0..g.roles().len()).collect();
    if LIST.load(std::sync::atomic::Ordering::Relaxed) { println!("OBS 79.116 {tag} kinds by number: {}", g.kind_names().iter().enumerate().map(|(i, n)| format!("{i}={n}")).collect::<Vec<_>>().join(" ")); }
    let mut inst = Instances::of(&sides, &aim);
    let mut out = Printed { lines: vec![], rows: vec![] };
    let mut before: Option<<puzzle::R as Game>::State> = None;
    let mut prev: Vec<Option<Vec<Item>>> = vec![None; sides.len()];
    let mut ply = 0usize;
    loop {
        // the instances are rolled by the move that brought the line here (no position before at the first)
        let rolled = inst.roll(&g, &st, before.as_ref(), &s);
        for &side in &sides {
            // the instance's list, timed
            let t = std::time::Instant::now();
            let goals: Listing = inst.get(side).unwrap().goals(&assembly, &g, &st, &s, &gv, &p, &j, &*w, lim);
            let seconds_instance = t.elapsed().as_secs_f64();
            // the list made fresh, timed alone (the instance's own call made its list in its own time below)
            let t = std::time::Instant::now();
            let fresh_list = fresh(&assembly, &g, &st, &s, side, aim.of(side), &gv, &p, &j, &*w, lim);
            let seconds_fresh = t.elapsed().as_secs_f64();
            // (0) the measure: against the position before
            let (same_goal, same_val) = match &prev[side] {
                Some(pl) => (Some(fresh_list.iter().filter(|r| pl.iter().any(|q| q.same_goal(r))).count()), Some(fresh_list.iter().filter(|r| pl.iter().any(|q| same_value(q, r))).count())),
                None => (None, None),
            };
            let measure = match (same_goal, same_val) {
                (Some(a), Some(b)) => format!("{a} of {} proposals are the same goal as at the position before ({} of the position before), {b} of them with the same gain and key", fresh_list.len(), prev[side].as_ref().map(|x| x.len()).unwrap_or(0)),
                _ => format!("{} proposals; no position before", fresh_list.len()),
            };
            println!("OBS 79.116 {tag} ply {ply} side {side} measure: {measure}");
            out.lines.push(format!("measure {tag} {ply} {side} {measure}"));
            // mode `list`: every proposal of the list made fresh, in the list's order
            if LIST.load(std::sync::atomic::Ordering::Relaxed) { for (i, r) in fresh_list.iter().enumerate() { println!("OBS 79.116 {tag} ply {ply} side {side} goal {}: {}", i + 1, r.words()); } }
            // the first proposal that is the same goal and not the same value, said in full (what moved: gain or key)
            if let Some(pl) = &prev[side] {
                if let Some((r, q)) = fresh_list.iter().find_map(|r| pl.iter().find(|q| q.same_goal(r) && *q != r).map(|q| (r, q))) {
                    println!("OBS 79.116 {tag} ply {ply} side {side} measure, first same goal with another value: before {} ; now {}", q.words(), r.words());
                }
            }
            // (c) the instance
            let equal = goals.proposals == fresh_list;
            let r = rolled.iter().find(|(s2, _)| *s2 == side).map(|(_, r)| *r).unwrap_or_default();
            println!("OBS 79.116 {tag} ply {ply} side {side} instance: rolled by the move: {} proposals marked, {} standing; goals found again {} proposals, made anew {} proposals; seconds with the instance {:.4} s; seconds made fresh {:.4} s; the instance's list {} the list made fresh", r.marked, r.kept, goals.found_again, goals.made_anew, seconds_instance, seconds_fresh, if equal { "EQUALS" } else { "DIFFERS FROM" });
            if !equal {
                println!("OBS 79.116 {tag} ply {ply} side {side} DIFFERENCE in full: instance has {} proposals, fresh has {}", goals.proposals.len(), fresh_list.len());
                for r in &goals.proposals { if !fresh_list.contains(r) { println!("OBS 79.116 {tag} ply {ply} side {side}   only in the instance: {}", r.words()); } }
                for r in &fresh_list { if !goals.proposals.contains(r) { println!("OBS 79.116 {tag} ply {ply} side {side}   only in the fresh list: {}", r.words()); } }
                if goals.proposals.len() == fresh_list.len() && goals.proposals.iter().all(|x| fresh_list.contains(x)) { println!("OBS 79.116 {tag} ply {ply} side {side}   the same proposals in a different order"); }
            }
            out.rows.push(Row { ply, side, same_goal, same_value: same_val, total: fresh_list.len(), found_again: goals.found_again, made_anew: goals.made_anew, seconds_instance, seconds_fresh, equal });
            prev[side] = Some(fresh_list);
        }
        if ply >= line.len() { break; }
        let name = line[ply];
        let (from, to) = (name.get(0..2).unwrap(), name.get(2..4).unwrap());
        let at = |n: &str| places.iter().position(|x| x == n).unwrap_or_else(|| panic!("no place {n}")) as cs_game::placed::Place;
        let m = g.find_step(&s, at(from), at(to)).unwrap_or_else(|| panic!("{name} is not legal at ply {ply}"));
        let next = g.apply(&s, &m);
        before = Some(s);
        s = next;
        ply += 1;
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|x| x.as_str()) {
        Some("legal") => { let played: Vec<&str> = args[2..].iter().map(|x| x.as_str()).collect(); println!("{}", legal(&args[1], &played).join(" ")); }
        Some("list") => { LIST.store(true, std::sync::atomic::Ordering::Relaxed); let line: Vec<&str> = args[2..].iter().map(|x| x.as_str()).collect(); run("LIST", &args[1], &line); }
        Some("line") => { let line: Vec<&str> = args[2..].iter().map(|x| x.as_str()).collect(); run("LINE", &args[1], &line); }
        _ => {
            run("A", A, &LINE_A);
            run("B", B, &LINE_B);
        }
    }
}
