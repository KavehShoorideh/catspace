//! PLAN 79.97 (SYSTEM_SPEC 11 "lower layers as fast as they can be", section 12; ledger row 88; LAYER 2, piece: rules, `GraphKeeper::make`). THIS TEXT IS THE INTERFACE, written before the body. A test file: it names the games on purpose.
//! TAKES  the kernel of a game and its graph vocabulary (`variants_common`), the held lines of `decision/tests/fixtures/lines_79_88.txt` (the start and the moves of both sides, read as text), and seeded random walks with undo in between.
//! (a) EQUAL GRAPHS: at every position walked, the graph the keeper holds after `make` (the tempo and every unit with its three slots, layer 1's `LiveGraph`) equals the graph `GraphKeeper::new` gives for the same state; after `undo` it equals the graph before the make.
//!     On the held lines and on every fortieth random position the graph written through the door (`PositionPart::definitions`) is compared too. RETURNS OBS lines: positions compared, the count that differ, the seeds. The test fails on a difference.
//! (A) THE TIMING (`#[ignore]`, run by hand): where the own time of one `make` goes, by phase, on the positions the walks make: every move of every position of the held lines (endgames, few units) and of seeded random games from the standard start (many units); phases are clocked by a replica of the body
//!     that only reads the keeper, so it changes nothing; the sum is printed next to the clock of the real call.
//!     `cargo test --offline --release -p cs_game --test keeper_79_97 -- --ignored --nocapture timing`
mod variants_common;
use cs_game::graph::Static;
use cs_game::keeper::GraphKeeper;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::relations::UnitRelations;
use cs_game::rng::Rng;
use cs_game::rules::{Ruled, Rules, StateText};
use cs_game::Game;
use cs_rep::live::{Edit, LiveUnit};
use cs_rep::names::{Place, Role};
use std::time::{Duration, Instant};
use variants_common::{kernel, rules_root};

type R = Ruled<KernelGame>;

fn open(game: &str) -> R { Ruled::open_variant(kernel(game), game, &rules_root(), "learned/chess/graph_vocabulary.json", None, None).unwrap() }

/// The held lines: (start text, the moves of both sides in order).
fn held_lines() -> Vec<(String, Vec<String>)> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../decision/tests/fixtures/lines_79_88.txt");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let field = |line: &str, key: &str| -> String { let k = format!("\"{key}\": \""); let a = line.find(&k).unwrap() + k.len(); let b = line[a..].find('"').unwrap(); line[a..a + b].to_string() };
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| (field(l, "start"), field(l, "steps").split_whitespace().map(|m| m.trim_matches(',').to_string()).collect())).collect()
}

type Snap = (Option<Role>, Vec<LiveUnit>);
fn snap(k: &GraphKeeper) -> Snap { (k.live().tempo(), k.live().units().to_vec()) }

#[derive(Default)]
struct Tally { made: usize, undone: usize, compared: usize, deep: usize, differ: usize, first: Vec<String> }
impl Tally {
    fn note(&mut self, why: String) { self.differ += 1; if self.first.len() < 4 { self.first.push(why); } }
}

/// The keeper after a make against the graph made afresh; `deep` also through the door.
fn against_fresh(st: &Static, g: &R, k: &GraphKeeper, s: &<R as Game>::State, deep: bool, t: &mut Tally, what: &str) {
    let fresh = GraphKeeper::new(st, g, s);
    t.compared += 1;
    if snap(k) != snap(&fresh) { t.note(format!("{what}: the units or the tempo differ from the fresh graph")); }
    if deep {
        t.deep += 1;
        if k.part(st).definitions(st.board()) != fresh.part(st).definitions(st.board()) { t.note(format!("{what}: the graph through the door differs from the fresh graph")); }
    }
}

/// Make then undo then make again at every position of a line, each compared.
fn along(st: &Static, g: &R, start: &<R as Game>::State, moves: &[String], t: &mut Tally, what: &str) {
    let mut s = start.clone();
    let mut k = GraphKeeper::new(st, g, &s);
    for (i, name) in moves.iter().enumerate() {
        let Some(m) = g.find_move(&s, name) else { break };
        let after = g.apply(&s, &m);
        let before = snap(&k);
        k.make(st, g, &after);
        t.made += 1;
        against_fresh(st, g, &k, &after, true, t, &format!("{what} ply {i} {name}"));
        assert!(k.undo());
        t.undone += 1;
        t.compared += 1;
        if snap(&k) != before { t.note(format!("{what} ply {i} {name}: the undo does not give the graph before")); }
        k.make(st, g, &after);
        t.made += 1;
        against_fresh(st, g, &k, &after, false, t, &format!("{what} ply {i} {name} again"));
        s = after;
    }
}

/// A seeded walk with undo in between, from `root`, until `target` makes: a stack of (state, graph before).
fn walk(st: &Static, g: &R, root: &<R as Game>::State, rng: &mut Rng, target: usize, t: &mut Tally, what: &str) {
    const DEEPEST: usize = 70;
    let mut k = GraphKeeper::new(st, g, root);
    let mut cur = root.clone();
    let mut stack: Vec<(<R as Game>::State, Snap)> = vec![];
    while t.made < target {
        let moves = if g.outcome(&cur).is_none() { g.moves(&cur) } else { vec![] };
        let can_down = !moves.is_empty() && stack.len() < DEEPEST;
        if !stack.is_empty() && (!can_down || rng.below(4) == 0) {
            let (prev, was) = stack.pop().unwrap();
            assert!(k.undo());
            t.undone += 1;
            t.compared += 1;
            if snap(&k) != was { t.note(format!("{what}: an undo at depth {} does not give the graph before", stack.len())); }
            cur = prev;
        } else if can_down {
            let m = &moves[rng.below(moves.len())];
            let next = g.apply(&cur, m);
            let was = snap(&k);
            k.make(st, g, &next);
            t.made += 1;
            against_fresh(st, g, &k, &next, t.made % 40 == 0, t, &format!("{what} make {}", t.made));
            stack.push((std::mem::replace(&mut cur, next), was));
        } else { return; }
    }
}

fn gate(game: &str, seeds: &[u64], per_seed: usize, with_lines: bool) {
    let g = open(game);
    let st = g.board().unwrap();
    let mut t = Tally::default();
    if with_lines {
        for (li, (start, moves)) in held_lines().iter().enumerate() {
            let s = g.read_state_text(start).unwrap();
            along(&st, &g, &s, moves, &mut t, &format!("{game} line {li}"));
        }
        println!("OBS 79.97 {game} held lines: {} makes, {} undos, {} graphs compared ({} through the door), {} differ", t.made, t.undone, t.compared, t.deep, t.differ);
    }
    for &seed in seeds {
        let mut rng = Rng::new(seed);
        let mut u = Tally::default();
        let mut roots = vec![g.initial()];
        if with_lines { for (start, _) in held_lines() { roots.push(g.read_state_text(&start).unwrap()); } }
        let mut r = 0;
        while u.made < per_seed {
            let before = u.made;
            walk(&st, &g, &roots[r % roots.len()], &mut rng, per_seed.min(before + 2500), &mut u, &format!("{game} seed {seed} root {}", r % roots.len()));
            r += 1;
            if r > 10_000 { break; }
        }
        println!("OBS 79.97 {game} random walk seed {seed}: {} makes, {} undos, {} graphs compared ({} through the door), {} differ", u.made, u.undone, u.compared, u.deep, u.differ);
        t.made += u.made; t.undone += u.undone; t.compared += u.compared; t.deep += u.deep; t.differ += u.differ; t.first.extend(u.first);
    }
    println!("OBS 79.97 {game} in all: {} makes, {} undos, {} graphs compared, {} differ", t.made, t.undone, t.compared, t.differ);
    for f in &t.first { println!("FINDING 79.97 {f}"); }
    assert_eq!(t.differ, 0, "{:?}", t.first);
    assert!(t.made >= per_seed * seeds.len());
}

#[test] fn chess_the_kept_graph_after_make_and_undo_is_the_fresh_graph() { gate("chess", &[7971, 7972, 7973], 7000, true); }
#[test] fn atomic_the_kept_graph_after_make_and_undo_is_the_fresh_graph() { gate("atomic", &[7974], 4000, false); }
#[test] fn antichess_the_kept_graph_after_make_and_undo_is_the_fresh_graph() { gate("antichess", &[7975], 4000, false); }

// ------------------------------------------------------------------------------------------------------------------------------ (A) the timing

#[derive(Default)]
struct Phases { cells: Duration, sort: Duration, diff: Duration, find: Duration, rules: Duration, clones: Duration, shut: Duration, livemake: Duration, liveundo: Duration, whole_replica: Duration, real_make: Duration, real_undo: Duration, calls: usize, cells_n: usize, asked_n: usize, mover_n: usize }

fn phased(k: &GraphKeeper, st: &Static, g: &R, after: &<R as Game>::State, p: &mut Phases) {
    let t0 = Instant::now();
    let mover = g.mover(after);
    let a = Instant::now();
    let mut cells = g.cells(after);
    p.cells += a.elapsed();
    let a = Instant::now();
    cells.sort_by_key(|(o, kd, pl)| (*o, *kd, *pl));
    p.sort += a.elapsed();
    let a = Instant::now();
    let before: Vec<(usize, u8, Place)> = k.live().units().iter().map(|u| u.key()).collect();
    let removed: Vec<_> = before.iter().filter(|key| cells.binary_search(key).is_err()).copied().collect();
    let added: Vec<_> = cells.iter().filter(|key| before.binary_search(key).is_err()).copied().collect();
    let changed: Vec<Place> = removed.iter().chain(added.iter()).map(|key| key.2).collect();
    p.diff += a.elapsed();
    let mut rewrite = vec![];
    let mut bears_of: Vec<((usize, u8, Place), Vec<Place>)> = Vec::with_capacity(cells.len());
    for &(owner, kind, at) in &cells {
        let key = (owner, kind, at);
        let a = Instant::now();
        let old = k.live().units().binary_search_by_key(&key, |u| u.key()).ok().map(|i| &k.live().units()[i]);
        let again = match old { None => true, Some(u) => changed.iter().any(|&c| st.share_line(at, c) || u.bears().contains(&c) || u.reach().contains(&c)) };
        p.find += a.elapsed();
        if again {
            p.asked_n += 1;
            let a = Instant::now();
            let (bears, moves) = (g.bearing_from(after, owner, kind, at), g.reach_from(after, owner, kind, at));
            p.rules += a.elapsed();
            let a = Instant::now();
            bears_of.push((key, bears.clone()));
            p.clones += a.elapsed();
            rewrite.push((key, [bears, moves]));
        } else {
            let a = Instant::now();
            let u = old.unwrap();
            bears_of.push((key, u.bears().clone()));
            p.clones += a.elapsed();
        }
    }
    let mut shuts = vec![];
    let a = Instant::now();
    if let Some(m) = mover { for (key, bears) in &bears_of { if key.0 == m { p.mover_n += 1; shuts.push((*key, st.shut_places(g, after, key.2, bears))); } } }
    p.shut += a.elapsed();
    p.cells_n += cells.len();
    let edit = Edit { tempo: mover, removed, added, rewrite, clear_last: true, last: shuts };
    p.whole_replica += t0.elapsed();
    let mut lg = k.live().clone();
    let a = Instant::now();
    lg.make(edit);
    p.livemake += a.elapsed();
    let a = Instant::now();
    lg.undo();
    p.liveundo += a.elapsed();
}

fn clock(game: &str, label: &str, states: &[<R as Game>::State], reps: usize) {
    let g = open(game);
    let st = g.board().unwrap();
    let mut p = Phases::default();
    for s in states {
        let mut k = GraphKeeper::new(&st, &g, s);
        let kids: Vec<_> = g.moves(s).iter().map(|m| g.apply(s, m)).collect();
        for _ in 0..reps {
            for after in &kids {
                phased(&k, &st, &g, after, &mut p);
                let a = Instant::now();
                k.make(&st, &g, after);
                p.real_make += a.elapsed();
                let a = Instant::now();
                k.undo();
                p.real_undo += a.elapsed();
                p.calls += 1;
            }
        }
    }
    let n = p.calls as f64;
    let us = |d: Duration| d.as_secs_f64() * 1e6 / n;
    println!("OBS 79.97 A {label}: {} makes ({} units a make, {:.1} asked again of the rules, {:.1} units of the mover); microseconds a call: the real make {:.3}, its undo {:.3}; the replica's phases: cells (the rules') {:.3}, the sort {:.3}, the lists of keys and what changed {:.3}, the search for each unit and the test {:.3}, bearing and reach asked (the rules') {:.3}, bearing lists copied {:.3}, shut_places {:.3}; layer 1's make of the edit {:.3} and its undo {:.3}; the load is the machine's",
        p.calls, p.cells_n as f64 / n, p.asked_n as f64 / n, p.mover_n as f64 / n, us(p.real_make), us(p.real_undo), us(p.cells), us(p.sort), us(p.diff), us(p.find), us(p.rules), us(p.clones), us(p.shut), us(p.livemake), us(p.liveundo));
}

#[test]
#[ignore]
fn timing_where_the_own_time_of_one_make_goes() {
    let g = open("chess");
    let mut lines: Vec<<R as Game>::State> = vec![];
    for (start, moves) in held_lines() {
        let mut s = g.read_state_text(&start).unwrap();
        lines.push(s.clone());
        for name in &moves { let Some(m) = g.find_move(&s, name) else { break }; s = g.apply(&s, &m); lines.push(s.clone()); }
    }
    let mut mid: Vec<<R as Game>::State> = vec![];
    let mut rng = Rng::new(797);
    for _ in 0..30 {
        let mut s = g.initial();
        for ply in 0..60 {
            let mv = g.moves(&s);
            if mv.is_empty() || g.outcome(&s).is_some() { break; }
            s = g.apply(&s, &mv[rng.below(mv.len())]);
            if ply >= 8 && ply % 4 == 0 { mid.push(s.clone()); }
        }
    }
    println!("OBS 79.97 A positions: {} of the held lines, {} of seeded random games from the standard start (seed 797)", lines.len(), mid.len());
    clock("chess", "held lines", &lines, 20);
    clock("chess", "random games", &mid, 5);
}
