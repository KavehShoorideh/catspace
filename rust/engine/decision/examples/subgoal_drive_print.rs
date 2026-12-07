//! PLAN 79.72 PART F, THE PRINT OF THE DRIVING GOAL PLAYED DOWN A LINE (SYSTEM_SPEC 11 blocks "Driving a unit is a goal over its region", "The progress of a subgoal is read from the form of the goal"; ledger rows 74, 75, 76; piece: tactical reasoner). TO BE TRIED: it may fail, and a failure with its line printed is a result.
//! This file names the game and the units of the smallest set (the leader and one long-moving unit against a lone leader); the reasoning it drives (cs_tactics::plantree, drive, subgoal) names none. It lives in the decision crate's examples because the other side is played by the wake's plain search
//! (`cs_decision::decide`, no prior, a small fixed budget in seconds), the engine's own search as the opponent of a test and never inside the reasoning. No table of the ending and no outside engine. The game is `Ruled` (layer 2 reads the draw count from the description).
//!   cargo run --release -p cs_decision --example subgoal_drive_print -- drive "<position text>" <k> [--moves N] [--seconds S]    one start played down: at every own move the goal (end or driving), its formula, progress, slack, the joint plan with the chain to the step, the reply and its kind, the spirals dropped
//!   cargo run --release -p cs_decision --example subgoal_drive_print -- run <starts> <seed> <k> [unit ...]                          the random starts of 79.68 (the same generator) played down, counted
//!   cargo run --release -p cs_decision --example subgoal_drive_print -- region "<position text>" <place> <steps>                     the region of the unit on the place (its owner to move)
//! Every number is an OBS line.
#![allow(dead_code)]
#[path = "../../tactics/examples/endpicture_print.rs"]
mod driver;
use cs_decision::{decide, decide_nodes};
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::rules::{Ruled, StateText};
use cs_game::Game;
use cs_tactics::drive::{best_key, held_after, held_goal, hold_picture, picture_asks};
use cs_tactics::limits::{Limits, END_NODES, LINE_MOVES, OPPONENT_NODES, PRINT_OPENINGS, WALK_NODES};
use cs_tactics::plantree::{plan_tree_stretch, plan_tree_through, render as render_plan, OurNode, Params};
use cs_tactics::subgoal::shell::{label_in_game, Gathering, Proposed, Row, Sink};
use cs_tactics::subgoal::{Opening, Stretching, Technique};
use cs_rep::working::WorkingMemory;
use cs_tactics::subgoal::change_of;
use cs_tactics::region::region;
use driver::{judge, leader_kind, letter, world, GAME, ROOT};
use rayon::prelude::*;
use std::collections::BTreeMap;

pub type R = Ruled<KernelGame>;

pub fn ruled() -> R { Ruled::open(KernelGame::new(GAME, 518).unwrap(), GAME, std::path::Path::new(ROOT), "learned/chess/graph_vocabulary.json").unwrap() }

/// The position text of the game for the asker's leader, the unit and the lone leader on the places given (place = file * 8 + rank, the kernel's numbering), the asker (the first side) to move.
fn text(unit: char, a: usize, u: usize, l: usize) -> String {
    let mut b = [' '; 64];
    b[a] = 'K'; b[u] = unit; b[l] = 'k';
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

struct Rng(u64);
impl Rng { fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 } fn below(&mut self, n: u64) -> usize { (self.next() % n) as usize } }

fn start(rng: &mut Rng, unit: char) -> Option<String> {
    let (a, u, l) = (rng.below(64), rng.below(64), rng.below(64));
    if a == u || a == l || u == l { return None; }
    let t = text(unit, a, u, l);
    let g = KernelGame::from_fen(GAME, &t).ok()?;
    if g.outcome(&g.initial()).is_some() { return None; }
    Some(t)
}

/// PLAN 79.87: how the other side's plain search is bounded in a played line: by positions (the default, `OPPONENT_NODES`: one start played twice gives one line) or by seconds (`--seconds S`: the line follows the machine's speed).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Opp { Nodes(u64), Seconds(f64) }

impl Opp {
    /// The bound a driver takes from its flags: `--seconds S` if given, else `--opp-nodes N` if given, else `OPPONENT_NODES`.
    pub fn from_flags(flag: &dyn Fn(&str) -> Option<String>) -> Opp {
        match (flag("--seconds").and_then(|x| x.parse().ok()), flag("--opp-nodes").and_then(|x| x.parse().ok())) { (Some(s), _) => Opp::Seconds(s), (None, Some(n)) => Opp::Nodes(n), _ => Opp::Nodes(OPPONENT_NODES) }
    }
    /// The move of the other side at `s`, with the positions it read and the seconds it took.
    pub fn reply(&self, g: &R, s: &<R as Game>::State, j: &cs_tactics::ledger::Worth) -> Option<(cs_decision::Choice<<R as Game>::Move>, f64)> {
        let t0 = std::time::Instant::now();
        let c = match *self { Opp::Nodes(n) => decide_nodes(g, s, n, j), Opp::Seconds(x) => decide(g, s, x, j, false) }?;
        Some((c, t0.elapsed().as_secs_f64()))
    }
    pub fn words(&self) -> String { match self { Opp::Nodes(n) => format!("{n} positions"), Opp::Seconds(x) => format!("{x} s") } }
}

/// How a line stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stop { Ended, OtherEnd(String), NoPlan(String), Dead, Budget, Limit, NoReply, NotBuilt(String), Spiral }

pub struct Played { pub stop: Stop, pub moves: usize, pub log: Vec<String>, pub drives: usize, pub ends: usize, pub drops: usize, pub silent: usize, pub reads: Vec<(Vec<String>, bool)> }

/// PLAN 79.91: THE DRIVER'S SINK (the one writer of rows is the layer's `Sink`; the file is the driver's): each row is one JSON line with the own move it belongs to.
pub struct FileSink { file: std::fs::File, own_move: usize }
impl FileSink {
    pub fn open(path: &std::path::Path) -> FileSink { FileSink { file: std::fs::OpenOptions::new().create(true).append(true).open(path).expect("the rows file"), own_move: 0 } }
}
impl Sink for FileSink {
    fn write(&mut self, row: Row) { use std::io::Write; writeln!(self.file, "{{\"own_move\":{},\"row\":{}}}", self.own_move, row.line()).unwrap(); }
}

/// What a played line leaves for the in-game label: the positions in the order reached (the position before each own move, the position after our step, and so on), and the proposals of each own move with the index of its position.
#[derive(Default)]
pub struct Trail {
    pub positions: Vec<<R as Game>::State>, pub proposed: Vec<(usize, Vec<Proposed>)>,
    /// PLAN 79.100 (a), REPLAY: where this is not empty the line is not chosen by the engine: our step and the other side's reply at own move `i` are `script[i]` (the names the file of a held line holds), whatever the walk says; the walk is still asked at every own move (and the position after the last step too). Empty: the line is played as always.
    pub script: Vec<(String, Option<String>)>,
    /// PLAN 79.100 (a): ask every own move's walk a second time on a copy of the memory with `Limits::weight_orders` the other way round, and keep, per own move, whether the two chose the same stretch (`Compared`)
    pub compare_weight: bool,
    pub compared: Vec<Compared>,
}

/// One own move asked with the weight of a line as the limit has it and the other way round (PLAN 79.100 (a)): `first` is the stretch (or the leaf) the walk chose with `weight_orders` = `on_first`, `second` the other; `same` where they are one (the step, the own moves, the picture, the worst value).
#[derive(Debug, Clone)]
pub struct Compared { pub own_move: usize, pub on_first: bool, pub first: String, pub second: String, pub same: bool }

/// The choice a walk made at its root, in words for a comparison: the first step, the own moves, and the stretch settled (picture, first step, own moves, worst value) or the leaf that ended the line.
pub fn choice_words(n: &OurNode) -> String {
    format!("step {} | own {:?} | {} | {}", n.step_name.clone().unwrap_or_else(|| "-".into()), n.own_needed, match &n.settled { Some(sd) => format!("stretch picture {} first {} own {} worst {}", sd.picture, sd.first, sd.own_moves, sd.worst), None => "no stretch".to_string() }, n.leaf.clone().unwrap_or_else(|| "-".into()))
}

/// One start played down: the asker's step is the first step of the stretch (or the plan) of the goal of the root of the plan tree; the other side answers by the plain search. PLAN 79.78: every picture of the position is a goal of the one heap; the picture held is the picture of the step last played; `lim` is the caller's numbers (limits.rs, or a flag that defaults to it). PLAN 79.91: `rows`: where the gatherer is on, the rows (one SIMULATION row for each proposal the searcher answered, and when the line has been played the IN-GAME rows, `shell::label_in_game`) are written as JSON lines to the file; with none, gathering is off and nothing is written.
pub fn play(g: &R, st: &cs_tactics::sheet::base_graph::Static, text_: &str, k: u32, leader: u8, j: &cs_tactics::ledger::Worth, max_moves: usize, opp: Opp, verbose: bool, lim: &Limits, tech: &Option<Technique>, rows: Option<&std::path::Path>) -> Played {
    let mut sink = rows.map(FileSink::open);
    let mut trail = Trail::default();
    let played = play_line(g, st, text_, k, leader, j, max_moves, opp, verbose, lim, tech, sink.as_mut(), &mut trail);
    if let Some(sink) = sink.as_mut() {
        // the in-game label: what became of each proposal in the moves actually played
        for (at, proposed) in &trail.proposed {
            sink.own_move = at / 2 + 1;
            for row in label_in_game(g, st, proposed, &trail.positions[at + 1..]) { sink.write(row); }
        }
    }
    played
}

#[allow(clippy::too_many_arguments)]
fn play_line(g: &R, st: &cs_tactics::sheet::base_graph::Static, text_: &str, k: u32, leader: u8, j: &cs_tactics::ledger::Worth, max_moves: usize, opp: Opp, verbose: bool, lim: &Limits, tech: &Option<Technique>, mut sink: Option<&mut FileSink>, trail: &mut Trail) -> Played {
    let mut s = KernelGame::from_fen(GAME, text_).unwrap().initial();
    let mut log: Vec<String> = vec![];
    let (mut drives, mut ends) = (0usize, 0usize);
    let (mut drops, mut silent) = (0usize, 0usize);
    let mut reads: Vec<(Vec<String>, bool)> = vec![];
    let mut mem = WorkingMemory::new();
    let pl = g.place_names();
    let say = |log: &mut Vec<String>, line: String| { if verbose { println!("{line}"); } log.push(line); };
    for i in 0..max_moves {
        if let Some(o) = g.outcome(&s) {
            let won = o[0] > o[1];
            say(&mut log, format!("END: the rules declare the end at {}: goal values {:?}", g.state_text(&s), o));
            return Played { stop: if won { Stop::Ended } else { Stop::OtherEnd(format!("{o:?}")) }, moves: i, log, drives, ends, drops, silent, reads };
        }
        trail.positions.push(s.clone());
        let show = |x: &<R as Game>::State| g.state_text(x);
        let sm0 = if g.mover(&s) == Some(0) { s.clone() } else { g.pass(&s).unwrap() };
        say(&mut log, format!("\n=== OWN MOVE {} (position {}; the game's count: {:?} moves left before it draws)", i + 1, g.state_text(&s), g.moves_before_draw(&s)));
        let t0 = std::time::Instant::now();
        // EVERY PICTURE a goal of the one heap (PLAN 79.78); the picture held is the picture of the step last played (kept in the memory), the nearest where none is
        let (pics, asks0) = picture_asks(&mut cs_rep::working::WorkingMemory::new(), g, st, j, 0, leader, &sm0);
        let best_before = mem.target_of(&best_key("drive")).and_then(|v| v.first().copied());
        let held = match hold_picture(&pics, &asks0, "drive", &mut mem) {
            Ok(h) => h,
            Err(why) => { say(&mut log, format!("STOP at own move {}: NO PLAN: {why}", i + 1)); return Played { stop: Stop::NoPlan(format!("NO PLAN: {why}")), moves: i, log, drives, ends, drops, silent: 1, reads }; }
        };
        for c in &held.changes { say(&mut log, format!("OBS 79.78 own move {}: {c}", i + 1)); }
        say(&mut log, format!("OBS 79.78 own move {}: HELD picture {} ours {} farthest {} total {}; best total reached {}; {} pictures have a distance, the nearest {} {}", i + 1, pl[held.picture.place as usize], held.far.ours, held.far.farthest, held.far.total, held.best, held.all.len(), pl[held.all[0].0 as usize], held.all[0].1.total));
        let totals: std::collections::BTreeMap<String, u32> = held.all.iter().map(|(p, f)| (pl[*p as usize].clone(), f.total)).collect();
        let cell = std::cell::RefCell::new(Some(asks0));
        let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &<R as Game>::State| cell.borrow_mut().take().unwrap_or_else(|| picture_asks(m, g, st, j, 0, leader, x).1);
        let make = |m: &mut cs_rep::working::WorkingMemory, x: &<R as Game>::State, left: u32| held_goal(m, g, st, j, 0, leader, x, left, END_NODES, &held);
        let setup = Stretching { key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), technique: tech.clone(), measure: None, pictures: &pictures, show: Some(&show), end_at: None, gain_at: None };
        let gathering = match sink.as_deref_mut() { Some(sk) => { sk.own_move = i + 1; Gathering::On(sk) } None => Gathering::Off };
        let mem_before = if trail.compare_weight { Some(mem.clone()) } else { None };
        let t = plan_tree_through(g, st, &s, 0, Some(leader), Params { k, read_nodes: lim.nodes, nodes: WALK_NODES }, j, &show, &mut mem, &make, Some(&setup), *lim, gathering, &|d| d);
        if let Some(mut mem2) = mem_before {
            // the same own move asked again with the weight the other way round, on the memory as it was before the first walk (the line is not touched)
            let cell2 = std::cell::RefCell::new(Some(picture_asks(&mut cs_rep::working::WorkingMemory::new(), g, st, j, 0, leader, &sm0).1));
            let pictures2 = |m: &mut cs_rep::working::WorkingMemory, x: &<R as Game>::State| cell2.borrow_mut().take().unwrap_or_else(|| picture_asks(m, g, st, j, 0, leader, x).1);
            let setup2 = Stretching { key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), technique: tech.clone(), measure: None, pictures: &pictures2, show: Some(&show), end_at: None, gain_at: None };
            let lim2 = Limits { weight_orders: !lim.weight_orders, ..*lim };
            let t2 = plan_tree_through(g, st, &s, 0, Some(leader), Params { k, read_nodes: lim.nodes, nodes: WALK_NODES }, j, &show, &mut mem2, &make, Some(&setup2), lim2, Gathering::Off, &|d| d);
            let (a, b) = (choice_words(&t.root), choice_words(&t2.root));
            trail.compared.push(Compared { own_move: i + 1, on_first: lim.weight_orders, same: a == b, first: a, second: b });
        }
        if sink.is_some() { trail.proposed.push((trail.positions.len() - 1, t.proposed.clone())); }
        let secs = t0.elapsed().as_secs_f64();
        // what the heap opened, by picture
        let mut by: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut defects = 0usize;
        for l in &t.root.openings { match l.what { Opening::Defect(_) => defects += 1, Opening::Picture => by.entry(l.picture.clone()).or_default().0 += 1, Opening::Position => by.entry(l.picture.clone()).or_default().1 += 1 } }
        say(&mut log, format!("OBS 79.78 own move {}: the heap opened {} items: {} defects, {} pictures, {} positions; by picture (pictures opened/positions opened): {}", i + 1, t.root.openings.len(), defects, by.values().map(|v| v.0).sum::<usize>(), by.values().map(|v| v.1).sum::<usize>(), by.iter().map(|(p, v)| format!("{p} {}/{}", v.0, v.1)).collect::<Vec<_>>().join(", ")));
        say(&mut log, format!("OBS 79.78 own move {}: seconds {:.2}", i + 1, secs));
        say(&mut log, format!("OBS 79.81 own move {}: verdict kind {}; {} openings of the heap",i + 1, if t.root.verdict.is_empty() { "-" } else { t.root.verdict.as_str() }, t.root.openings.len()));
        if let Some(sd) = &t.root.settled {
            let place = pl.iter().position(|x| *x == sd.picture).map(|x| x as u16);
            let tot = totals.get(&sd.picture).copied();
            let held_now = pl[held.picture.place as usize].as_str();
            let cause = if sd.picture == held_now { "the picture held settled".to_string() } else { match (tot, best_before) { (Some(x), Some(b)) if (x as i64) < b => format!("another picture's total, {x}, is below the best total reached on the line, {b}: the key opened it first"), _ => format!("the picture held ({held_now}) was not the one whose stretch settled first: the heap left it for a better item") } };
            say(&mut log, format!("OBS 79.78 own move {}: STRETCH settled for picture {} (held {}), {} own moves, {} pictures opened before it; cause of the picture: {cause}", i + 1, sd.picture, pl[held.picture.place as usize], sd.own_moves, sd.pictures_opened));
            if let Some(pc) = place { held_after(&mut mem, "drive", pc, sd.worst_total); }
        }
        say(&mut log, format!("OBS 79.78 own move {}: {} outcomes of goals opened (kept in memory; the rows written are the gatherer's); target of the drop after it {:?}", i + 1, t.outcomes.len(), mem.target_of("drive")));
        if let Some(l) = t.root.drop_text.lines().next() { say(&mut log, format!("OBS 79.78 own move {}: {l}", i + 1)); }
        if let Some((r, last)) = &t.root.drop_read { drops += 1; reads.push((r.clone(), last.as_ref().is_some_and(|l| l == r))); } else if t.root.drop_text.starts_with("DROP SILENT") { silent += 1; }
        if verbose { print!("{}", render_plan(&t)); }
        let n: &OurNode = &t.root;
        if n.end_note.starts_with("DRIVING") { drives += 1; } else if !n.end_note.is_empty() { ends += 1; }
        let replaying = i < trail.script.len();
        if !trail.script.is_empty() && !replaying { return Played { stop: Stop::Limit, moves: i, log, drives, ends, drops, silent, reads }; }
        if let Some(l) = n.leaf.as_ref().filter(|_| !replaying) {
            let why = l.clone();
            say(&mut log, format!("STOP at own move {}: {why}", i + 1));
            let stop = if why.starts_with("NO PLAN") { Stop::NoPlan(why) } else if why.starts_with("DEAD") { Stop::Dead } else if why.starts_with("BUDGET") { Stop::Budget } else if why.starts_with("SPIRAL") { Stop::Spiral } else { Stop::NotBuilt(why) };
            return Played { stop, moves: i, log, drives, ends, drops, silent, reads };
        }
        let Some(name) = (if replaying { Some(trail.script[i].0.clone()) } else { n.step_name.clone() }) else { say(&mut log, "STOP: no step".into()); return Played { stop: Stop::NotBuilt("no step".into()), moves: i, log, drives, ends, drops, silent, reads } };
        let sm = if g.mover(&s) == Some(0) { s.clone() } else { g.pass(&s).unwrap() };
        let Some(m) = g.find_move(&sm, &name) else { say(&mut log, format!("STOP: the step {name} is not a legal move")); return Played { stop: Stop::NotBuilt("illegal step".into()), moves: i, log, drives, ends, drops, silent, reads } };
        let s1 = g.apply(&sm, &m);
        trail.positions.push(s1.clone());
        say(&mut log, format!("PLAYED {name}; position {}", g.state_text(&s1)));
        if let Some(o) = g.outcome(&s1) {
            let won = o[0] > o[1];
            say(&mut log, format!("END: the rules declare the end: goal values {:?}", o));
            return Played { stop: if won { Stop::Ended } else { Stop::OtherEnd(format!("{o:?}")) }, moves: i + 1, log, drives, ends, drops, silent, reads };
        }
        let replied = if replaying {
            let Some(r) = trail.script[i].1.clone() else { return Played { stop: Stop::Ended, moves: i + 1, log, drives, ends, drops, silent, reads } };
            let Some(mv) = g.find_move(&s1, &r) else { say(&mut log, format!("STOP: the scripted reply {r} is not a legal move")); return Played { stop: Stop::NotBuilt("illegal reply".into()), moves: i + 1, log, drives, ends, drops, silent, reads } };
            Some((mv, 0usize, 0.0f64))
        } else { opp.reply(g, &s1, j).map(|(c, secs)| (c.mv, c.nodes as usize, secs)) };
        let Some((cmv, cnodes, reply_secs)) = replied else { return Played { stop: Stop::NoReply, moves: i + 1, log, drives, ends, drops, silent, reads } };
        let rname = g.move_name(&s1, &cmv);
        let desc = n.replies.iter().find(|r| r.rep.name == rname).map(|r| { let lab: Vec<String> = r.rep.labels.iter().map(|(l, w)| format!("kind {}: {} [{}]", l.kind(), l.word(), w)).collect(); format!("{}{}", r.rep.class.word(), if lab.is_empty() { String::new() } else { format!("; {}", lab.join("; ")) }) }).unwrap_or_else(|| "not among the replies classified".into());
        say(&mut log, format!("THE OTHER SIDE PLAYED {rname} (the wake's plain search, {}): {desc}", opp.words()));
        say(&mut log, format!("OBS 79.87 own move {}: the other side read {} positions in {:.3} s", i + 1, cnodes, reply_secs));
        let s2 = g.apply(&s1, &cmv);
        // the line played is a path of the memory: our move, the other side's move
        mem.step(change_of(g, st, &sm, &s1));
        if let Some(v) = n.step_visit.clone() { mem.visit(v); }
        mem.step(change_of(g, st, &s1, &s2));
        s = s2;
    }
    Played { stop: Stop::Limit, moves: max_moves, log, drives, ends, drops, silent, reads }
}

/// PLAN 79.88 STEP 1, THE TWELVE LINES: starts of the 60-start game test (`run 60 72 3`, read from the copy of its OBS lines), six of each unit: the two longest, the two shortest over two own moves, one of median length, and one more (the queen: a line between the median and the longest; the rook: one that ends in a spiral, the only unit that has one).
/// Interface: `LINES` is the list (unit, start, why); `line_of` plays one start as the game test does (k 3, the other side bounded by `OPPONENT_NODES`) and returns its record, one line of JSON with every own step and the reply after it, and the seconds; `lines write|check <file> [times]` plays all twelve one after another on one core.
pub const LINES: [(&str, &str, &str); 12] = [
    ("queen", "8/8/8/8/8/7K/5Q2/3k4 w - - 0 1", "the longest, 30 own moves"),
    ("queen", "4Q3/8/1K3k2/8/8/8/8/8 w - - 0 1", "the second longest, 27 own moves"),
    ("queen", "8/8/8/7Q/8/3K4/5k2/8 w - - 0 1", "the shortest over two own moves, 3"),
    ("queen", "4K1k1/8/8/8/8/8/8/3Q4 w - - 0 1", "the second shortest over two own moves, 4"),
    ("queen", "5k2/8/8/4Q3/8/2K5/8/8 w - - 0 1", "median length, 11 own moves"),
    ("queen", "2k5/6KQ/8/8/8/8/8/8 w - - 0 1", "between the median and the longest, 21 own moves"),
    ("rook", "8/1k6/3R4/8/8/8/K7/8 w - - 0 1", "the longest, 48 own moves"),
    ("rook", "k7/8/1R6/8/1K6/8/8/8 w - - 0 1", "the second longest, 48 own moves"),
    ("rook", "8/8/8/8/8/6RK/8/7k w - - 0 1", "the shortest over two own moves, 3"),
    ("rook", "8/8/8/4K3/4R3/8/8/1k6 w - - 0 1", "the second shortest over two own moves, 8"),
    ("rook", "8/K7/8/8/8/5R2/k7/8 w - - 0 1", "ends in a spiral (the game test stops it)"),
    ("rook", "8/8/8/8/8/4K3/k7/5R2 w - - 0 1", "median length, 16 own moves"),
];

/// One start played down as the game test plays it; the record is one line of JSON: the unit, the start, why it is in the list, how the line stopped, the own moves made, and the steps (our step, then the reply, in the order played).
pub fn line_of(unit: &str, start: &str, why: &str) -> (String, f64, f64) { line_of_clock(unit, start, why, false) }

/// PLAN 79.95 (D): the same with the clock of the move OFF (`Limits::move_seconds` unbounded: the held file does not depend on the machine) where `clock_off` is true.
/// PLAN 79.100 (3): the carrier of the flag `--weight on|off` of `lines` to `line_of_clock` (which takes no flags): 0 = not given (the default of `Limits::weight_orders` is read, as the walk of the game asks), 1 = on, 2 = off. The split of 2026-12-06 (the walk asked with the weight off) is gone.
pub static LINES_WEIGHT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
pub fn line_of_clock(unit: &str, start: &str, why: &str, clock_off: bool) -> (String, f64, f64) {
    let g = ruled();
    let (_, st) = world(GAME);
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let k = 3u32;
    let (mut lim, tech) = limit_args(&|_| None, k);
    match LINES_WEIGHT.load(std::sync::atomic::Ordering::Relaxed) { 1 => lim.weight_orders = true, 2 => lim.weight_orders = false, _ => {} }
    if clock_off { lim.move_seconds = f64::INFINITY; }
    let t0 = std::time::Instant::now();
    let p = play(&g, &st, start, k, leader, &judge(GAME), 2 * LINE_MOVES, Opp::Nodes(OPPONENT_NODES), false, &lim, &tech, None);
    let secs = t0.elapsed().as_secs_f64();
    let mut steps: Vec<String> = vec![];
    for l in &p.log {
        if let Some(r) = l.strip_prefix("PLAYED ") { steps.push(r.split(';').next().unwrap_or("").to_string()); }
        else if let Some(r) = l.strip_prefix("THE OTHER SIDE PLAYED ") { if let Some(last) = steps.last_mut() { last.push(' '); last.push_str(r.split(' ').next().unwrap_or("")); } }
    }
    // the seconds of the walk itself (the own moves' readings), apart from the other side's plain search, from the OBS lines the play kept
    let own: f64 = p.log.iter().filter(|l| l.starts_with("OBS 79.78 own move ") && l.contains(": seconds ")).filter_map(|l| l.rsplit(' ').next().and_then(|x| x.parse::<f64>().ok())).sum();
    let stop = match &p.stop { Stop::NoPlan(w) => format!("NoPlan: {w}"), s => format!("{s:?}") };
    (format!("{{\"unit\": \"{unit}\", \"start\": \"{start}\", \"why\": \"{why}\", \"stop\": \"{stop}\", \"own_moves\": {}, \"steps\": \"{}\"}}", p.moves, steps.join(", ")), secs, own)
}

/// The numbers of this driver: `Limits::default()` (limits.rs) with a flag that sets each (`--drop D` the own moves of a stretch, `--drop-nodes N` the positions of the search, `--read-nodes N` the goals of the arena), and `--technique <file>` (a mined technique, a file under artifacts).
fn limit_args(flag: &dyn Fn(&str) -> Option<String>, k: u32) -> (Limits, Option<Technique>) {
    let d = Limits::default();
    let num = |f: &str| flag(f).and_then(|x| x.parse::<u64>().ok());
    let lim = Limits { k, nodes: num("--read-nodes").unwrap_or(d.nodes), stretch_depth: num("--drop").map(|x| x as u32).unwrap_or(d.stretch_depth), stretch_nodes: num("--drop-nodes").unwrap_or(d.stretch_nodes), weight_orders: flag("--weight").map_or(d.weight_orders, |x| x == "on"), ..d };   // `--weight on|off` sets `Limits::weight_orders` (79.99); not given: the default of the limit is read (PLAN 79.100 (3): the walk compares the stretches it settles, so the order of the reading no longer chooses and nothing here forces it off)
    let tech = flag("--technique").map(|p| Technique::read(std::path::Path::new(&p)).expect("a technique file"));
    (lim, tech)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let metered = cs_rep::meter::args_on(&args);   // plan 79.90: `--meter` prints the table by layer at the end
    let (mut analysed, mut played) = (0u64, None::<u64>);   // the positions analysed and the own moves played, for the meter's last line
    let (_, st) = world(GAME);
    let g = ruled();
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let j = judge(GAME);
    let flag = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    println!("OBS given: leader kind {} (rules/given/{GAME}/royal.json, origin GIVEN); the other side answers by cs_decision::decide, no prior; no table of the ending, no outside engine; the draw count is read from the description by layer 2", g.kind_names()[leader as usize]);
    match args.first().map(|s| s.as_str()) {
        Some("region") => {
            let s = KernelGame::from_fen(GAME, &args[1]).unwrap().initial();
            let places = g.place_names();
            let at = places.iter().position(|p| *p == args[2]).expect("a place") as u16;
            let steps: u32 = args[3].parse().unwrap();
            let r = region(&g, &s, at, steps, &j);
            println!("region of the unit on {} at {}, {steps} step(s): {} places {:?}", args[2], args[1], r.len(), r.iter().map(|p| places[*p as usize].as_str()).collect::<Vec<_>>());
        }
        Some("drive") => {
            let k: u32 = args[2].parse().unwrap();
            let moves: usize = flag("--moves").and_then(|x| x.parse().ok()).unwrap_or(LINE_MOVES);
            let opp = Opp::from_flags(&flag);
            let (lim, tech) = limit_args(&flag, k);
            let rows = flag("--rows").map(std::path::PathBuf::from);
            println!("position {} k {k} own moves an end; the other side {} a move; limits {:?}; technique {:?}", args[1], opp.words(), lim, tech.as_ref().map(|t| t.measure.term()));
            let p = play(&g, &st, &args[1], k, leader, &j, moves, opp, true, &lim, &tech, rows.as_deref());
            println!("\nSTOP {:?} after {} own moves; goals: the driving goal {} times, an end {} times", p.stop, p.moves, p.drives, p.ends);
            analysed += p.moves as u64; played = Some(p.moves as u64);
        }
        Some("items") => {
            // PLAN 79.78 step 2: the first openings the heap gives at a position (kind, picture, own moves made, distance, the key's ratio), nothing played
            let k: u32 = args[2].parse().unwrap();
            let (lim, tech) = limit_args(&flag, k);
            let n: usize = flag("--items").and_then(|x| x.parse().ok()).unwrap_or(PRINT_OPENINGS);
            let s = KernelGame::from_fen(GAME, &args[1]).unwrap().initial();
            let sm = if g.mover(&s) == Some(0) { s.clone() } else { g.pass(&s).unwrap() };
            let show = |x: &<R as Game>::State| g.state_text(x);
            let (pics, asks0) = picture_asks(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, &sm);
            let mut mem = WorkingMemory::new();
            let held = hold_picture(&pics, &asks0, "drive", &mut mem).expect("a held picture");
            let cell = std::cell::RefCell::new(Some(asks0));
            let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &<R as Game>::State| cell.borrow_mut().take().unwrap_or_else(|| picture_asks(m, &g, &st, &j, 0, leader, x).1);
            let make = |m: &mut cs_rep::working::WorkingMemory, x: &<R as Game>::State, left: u32| held_goal(m, &g, &st, &j, 0, leader, x, left, END_NODES, &held);
            let setup = Stretching { key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), technique: tech.clone(), measure: None, pictures: &pictures, show: Some(&show), end_at: None, gain_at: None };
            let t0 = std::time::Instant::now();
            let t = plan_tree_stretch(&g, &st, &s, 0, Some(leader), Params { k, read_nodes: lim.nodes, nodes: WALK_NODES }, &j, &show, &mut mem, &make, Some(&setup), lim);
            println!("OBS 79.78 items: position {}; {} openings in all, {:.2} s; limits {:?}", args[1], t.root.openings.len(), t0.elapsed().as_secs_f64(), lim);
            let keyr = |l: &cs_tactics::subgoal::ReadLog| format!("{:.4}", l.chance / (l.made + l.distance).max(1) as f64);
            println!("OBS 79.78 items: order | kind | picture | made | distance | chance | key = chance / (made + distance)");
            for l in t.root.openings.iter().take(n) { println!("OBS 79.78 item {:>3} | {} | {} | {} | {} | {} | {}", l.order, l.what.word(), if l.picture.is_empty() { "-".to_string() } else { l.picture.clone() }, l.made, l.distance, l.chance, keyr(l)); }
            let pics_in_first: std::collections::BTreeSet<&str> = t.root.openings.iter().take(n).filter(|l| !l.picture.is_empty()).map(|l| l.picture.as_str()).collect();
            println!("OBS 79.78 items: the first {n} openings hold items of {} pictures: {:?}", pics_in_first.len(), pics_in_first);
            // the same table for the openings of a picture or a position only (the defects of the whole-plan reading come first where they are nearer)
            let stretch: Vec<&cs_tactics::subgoal::ReadLog> = t.root.openings.iter().filter(|l| !matches!(l.what, Opening::Defect(_))).collect();
            let pics_stretch: std::collections::BTreeSet<&str> = stretch.iter().take(n).map(|l| l.picture.as_str()).collect();
            println!("OBS 79.78 items: of the {} openings, {} are of a picture or a position; the first {} of those hold items of {} pictures: {:?}", t.root.openings.len(), stretch.len(), stretch.len().min(n), pics_stretch.len(), pics_stretch);
            for l in stretch.iter().take(n) { println!("OBS 79.78 stretch item {:>3} | {} | {} | {} | {} | {} | {}", l.order, l.what.word(), l.picture, l.made, l.distance, l.chance, keyr(l)); }
            println!("{}", t.root.drop_text.lines().next().unwrap_or(""));
        }
        Some("lines") => {
            // PLAN 79.88: `lines write|check <file> [times file] [--only i,j]`: the twelve starts of `LINES` played one after another on one core; `write` writes the records, `check` compares each to the file's record and prints the differences; the seconds of each and the sum are OBS lines
            let (Some(mode), Some(path)) = (args.get(1), args.get(2)) else { eprintln!("usage: lines write|check <file> [--only i,j]"); return };
            let only: Option<Vec<usize>> = flag("--only").map(|x| x.split(',').filter_map(|y| y.parse().ok()).collect());
            let was: Vec<String> = if mode == "check" || mode == "compare" { std::fs::read_to_string(path).expect("the lines file").lines().map(|l| l.to_string()).collect() } else { vec![] };
            let (mut out, mut sum, mut own_sum, mut differ) = (vec![], 0.0f64, 0.0f64, 0usize);
            // PLAN 79.100 (a): `lines compare <file> [--only i,j]`: the lines of the file are REPLAYED (its own steps and replies, as played on the branch that wrote it) and at every own move the walk is asked twice, with the weight of a line on and off, on the memory the line has made; prints whether the two chose the same stretch (first step, own moves, picture, worst value) and, where not, both
            if mode == "compare" {
                let (mut asked, mut unlike) = (0usize, 0usize);
                for (i, (_, start, _)) in LINES.iter().enumerate() {
                    if only.as_ref().is_some_and(|o| !o.contains(&i)) { continue; }
                    let Some(rec) = was.get(i) else { continue };
                    let steps = rec.split("\"steps\": \"").nth(1).and_then(|r| r.strip_suffix("\"}")).unwrap_or("");
                    let script: Vec<(String, Option<String>)> = steps.split(", ").filter(|x| !x.is_empty()).map(|x| { let mut it = x.split(' '); (it.next().unwrap_or("").to_string(), it.next().map(|y| y.to_string())) }).collect();
                    let (lim, tech) = limit_args(&flag, 3);
                    let mut trail = Trail { script: script.clone(), compare_weight: true, ..Trail::default() };
                    let t0 = std::time::Instant::now();
                    let _ = play_line(&g, &st, start, 3, leader, &j, 2 * LINE_MOVES, Opp::Nodes(OPPONENT_NODES), false, &lim, &tech, None, &mut trail);
                    let secs = t0.elapsed().as_secs_f64();
                    let bad: Vec<&Compared> = trail.compared.iter().filter(|c| !c.same).collect();
                    println!("OBS 79.100 compare line {i} {start}: {} own-move positions asked with the weight on and off, {} differ, {secs:.2} s", trail.compared.len(), bad.len());
                    for c in &bad { println!("DIFFERS line {i} own move {}:\n  weight {} chose {}\n  weight {} chose {}", c.own_move, if c.on_first { "on" } else { "off" }, c.first, if c.on_first { "off" } else { "on" }, c.second); }
                    asked += trail.compared.len(); unlike += bad.len();
                }
                println!("OBS 79.100 compare: {asked} own-move positions of the held lines asked with the weight on and off, {unlike} differ");
                return;
            }
            for (i, (unit, start, why)) in LINES.iter().enumerate() {
                if only.as_ref().is_some_and(|o| !o.contains(&i)) { continue; }
                match flag("--weight").as_deref() { Some("on") => LINES_WEIGHT.store(1, std::sync::atomic::Ordering::Relaxed), Some("off") => LINES_WEIGHT.store(2, std::sync::atomic::Ordering::Relaxed), _ => {} }
                let (rec, secs, own) = line_of_clock(unit, start, why, flag("--clock").is_some_and(|c| c == "off"));
                sum += secs; own_sum += own;
                let own_moves: u64 = rec.split("\"own_moves\": ").nth(1).and_then(|r| r.split(',').next()).and_then(|r| r.trim().parse().ok()).unwrap_or(0);
                analysed += own_moves; *played.get_or_insert(0) += own_moves;
                println!("OBS 79.88 line {i} {unit} {start}: {} own moves, {secs:.2} s of the line, {own:.2} s of them the walk (the own moves' readings)", rec.split("\"own_moves\": ").nth(1).and_then(|r| r.split(',').next()).unwrap_or("?"));
                if mode == "check" && was.get(i).map(|w| *w != rec).unwrap_or(true) { differ += 1; println!("DIFFERS line {i}:\n  was {}\n  now {rec}", was.get(i).cloned().unwrap_or_default()); }
                out.push(rec);
            }
            println!("OBS 79.88 lines: {} played, the seconds of them one after another {sum:.2}, the walk's {own_sum:.2}{}", out.len(), if mode == "check" { format!("; lines that differ from the file {differ}") } else { String::new() });
            if mode == "write" { std::fs::write(path, out.join("\n") + "\n").unwrap(); println!("OBS 79.88 lines written to {path}"); }
        }
        Some("starts") => {
            // PLAN 79.88: the starts `run` plays, one text a line (the same generator), nothing played
            let n: usize = args[1].parse().unwrap();
            let seed: u64 = args[2].parse().unwrap();
            let unit = args.get(3).cloned().unwrap_or_else(|| "rook".into());
            let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
            let (mut got, mut tried) = (0usize, 0usize);
            while got < n && tried < n * 200 { tried += 1; if let Some(t) = start(&mut rng, letter(&unit)) { got += 1; println!("{unit} {t}"); } }
        }
        Some("run") => {
            let n: usize = args[1].parse().unwrap();
            let seed: u64 = args[2].parse().unwrap();
            let k: u32 = args[3].parse().unwrap();
            let named: Vec<String> = args.iter().skip(4).take_while(|a| !a.starts_with("--")).cloned().collect();
            let units: Vec<String> = if !named.is_empty() { named } else { vec!["queen".into(), "rook".into()] };
            let moves: usize = flag("--moves").and_then(|x| x.parse().ok()).unwrap_or(2 * LINE_MOVES);
            let opp = Opp::from_flags(&flag);
            let (lim, tech) = limit_args(&flag, k);
            for unit in units {
                let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
                let mut starts: Vec<String> = vec![];
                let mut tried = 0usize;
                while starts.len() < n && tried < n * 200 { tried += 1; if let Some(t) = start(&mut rng, letter(&unit)) { starts.push(t); } }
                let t0 = std::time::Instant::now();
                let res: Vec<(String, Played)> = starts.par_iter().map(|t| { let g = ruled(); let (_, st) = world(GAME); (t.clone(), play(&g, &st, t, k, leader, &judge(GAME), moves, opp, false, &lim, &tech, None)) }).collect();
                if metered { rayon::broadcast(|_| cs_rep::meter::deposit()); }
                let (mut ended, mut other, mut limit, mut dead, mut budget, mut noreply, mut nobuilt, mut spiral) = (0, 0, 0, 0, 0, 0, 0, 0);
                let mut noplan: BTreeMap<String, usize> = BTreeMap::new();
                let mut lengths: Vec<usize> = vec![];
                let (mut drives, mut ends) = (0usize, 0usize);
                let (mut drops_n, mut silent_n) = (0usize, 0usize);
                let mut all_reads: Vec<(Vec<String>, bool)> = vec![];
                for (t, p) in &res {
                    analysed += p.moves as u64; *played.get_or_insert(0) += p.moves as u64;
                    drives += p.drives; ends += p.ends; drops_n += p.drops; silent_n += p.silent; all_reads.extend(p.reads.iter().cloned());
                    match &p.stop {
                        Stop::Ended => { ended += 1; lengths.push(p.moves); println!("OBS 79.76 {unit}: start {t} reached the end in {} own moves", p.moves); }
                        Stop::OtherEnd(o) => { other += 1; println!("OBS 79.76 {unit}: start {t} ended without a win after {} own moves ({o})", p.moves); }
                        Stop::NoPlan(w) => { *noplan.entry(w.chars().take(110).collect()).or_insert(0) += 1; }
                        Stop::Dead => dead += 1,
                        Stop::Budget => budget += 1,
                        Stop::Limit => limit += 1,
                        Stop::NoReply => noreply += 1,
                        Stop::NotBuilt(_) => nobuilt += 1,
                        Stop::Spiral => spiral += 1,
                    }
                }
                lengths.sort();
                let np: usize = noplan.values().sum();
                println!("OBS 79.76 {unit}: starts {} (seed {seed}, k {k}); the rules declare the end {ended}; over without a win {other}; NO PLAN {np}; DEAD {dead}; budget {budget}; spiral {spiral}; not built {nobuilt}; move limit {limit} ({moves} own moves); no reply {noreply}; goals made: driving {drives}, end {ends}; {:.1} s (parallel over the starts)", res.len(), t0.elapsed().as_secs_f64());
                if !lengths.is_empty() { println!("OBS 79.76 {unit}: own moves to the end: min {}, median {}, max {}", lengths[0], lengths[lengths.len() / 2], lengths[lengths.len() - 1]); }
                for (w, c) in &noplan { println!("OBS 79.76 {unit}: NO PLAN stop: {c} x {w}"); }
                if lim.stretch_depth > 0 {
                    println!("OBS 79.76 {unit}: drops found {drops_n}, drops silent {silent_n} (own moves asked of the drop over all the lines)");
                    let mut sets: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
                    for (r, same) in &all_reads { let e = sets.entry(r.join(" ; ")).or_insert((0, 0, r.len())); e.0 += 1; if *same { e.1 += 1; } }
                    let mut v: Vec<(&String, &(usize, usize, usize))> = sets.iter().collect();
                    v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0).then(a.0.cmp(b.0)));
                    println!("OBS 79.76 {unit}: READ SETS (free of place): {} drops, {} distinct read sets, {} drops whose last position gives the same read set (it can be made again)", all_reads.len(), sets.len(), all_reads.iter().filter(|x| x.1).count());
                    for (k, (c, same, rows)) in v.iter().take(5).map(|(k, v)| (k, v)) { println!("OBS 79.76 {unit}: read set x{c} ({same} of them marked: same set at the last position; {rows} rows): {}", k.chars().take(700).collect::<String>()); }
                }
            }
        }
        _ => eprintln!("usage: subgoal_drive_print [--meter] drive \"<position>\" <k> [--moves N] [--seconds S] | run <starts> <seed> <k> [unit...] | region \"<position>\" <place> <steps>"),
    }
    if metered { cs_rep::meter::print_total(analysed, played); }
}
