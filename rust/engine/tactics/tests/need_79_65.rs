//! PLAN 79.65 (SYSTEM_SPEC 11 block "A need is the rows a frame still lacks"; ledger rows 65, 50, 14; piece: the fact engine's frames and the means-ends reading over them): THE GATE OF PARTS A, B, C AND D, AND THE HARNESS OF PART E.
//! THE GATE (fast, not ignored): the need record is written and read back identical and is well formed on every hand case (A); arrival agrees with the Lean `reachPrice` as written here from its definition over a sample of positions, with the old word (`regress.reach_price`, answers kept in
//! fixtures/reach_old_79_65.jsonl) at price nought, says "no way within k" only where a brute force over every sequence of k own moves finds none, and a game with no pass says "not said" (B); the need asked as a goal gives each of the three answers on the hand cases and an order never changes an answer read
//! in full (C); `ask` answers as before at a fixed count of nodes (the same golden hash as 79.64's) (C); the hand cases (D).
//! THE HARNESS (ignored; driven by catspace/incubator/analyst/discovery/need_79_65_measure.py over human games in a process pool): part E, needs read in hindsight. THIS IS A STAND-IN FOR THE IMAGINING, said so in every line it prints; it is never given to the wake.
//! Environment: NEED_GAMES (a file, a game a line: `<number><TAB><moves by the outside library's names>`), NEED_OUT, NEED_FROM (first sampled ply), NEED_STEP, NEED_NODES (the proof's budget), NEED_ASK (the budget of part C), NEED_DEPTH (plies of the proof), NEED_BACK (the plies earlier, comma separated).
//! This file may name the game: it is a test source.
use cs_game::graph::Static;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::rules::{Ruled, StateText};
use cs_game::Game;
use cs_rep::history::Seen;
use cs_rep::lemma::Lit;
use cs_rep::names::Names;
use cs_rep::serde_json::{json, Value};
use cs_tactics::arrival::{arrive, exchange, Arrival, Roll, Said};
use cs_tactics::exact::Ctx;
use cs_tactics::ledger::{Count, Worth};
use cs_tactics::meansends::{ask, Goal, Question};
use cs_tactics::need::Need;
use cs_tactics::needask::{ask_need, ask_need_both, NeedAsk, Verdict};
use cs_tactics::proof::{self, Amounts, Body, Proved};
use cs_value::readings::Readings;
use cs_value::simple::Material;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

type R = Ruled<KernelGame>;

fn root_dir() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..") }
fn rules_root() -> PathBuf { root_dir().join("rules") }
fn open() -> R { Ruled::open(KernelGame::new("chess", 518).unwrap(), "chess", &rules_root(), "learned/chess/graph_vocabulary.json").unwrap() }
fn fixture(name: &str) -> String { std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap() }
fn env_u(k: &str, d: u64) -> u64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

/// The judge: the given table of worths (nine, five, three, three, one), by the game's own words for the kinds.
fn judge() -> Worth {
    let table: HashMap<String, i64> = [("pawn", 1), ("knight", 3), ("bishop", 3), ("rook", 5), ("queen", 9), ("king", 1000)].iter().map(|(k, v)| (k.to_string(), *v)).collect();
    Worth { name: "given".into(), table, ours_first: false }
}

struct Case { name: String, fen: String, k: u32, depth: i32, expect: String, need: Need }

fn cases() -> Vec<Case> {
    let v: Value = cs_rep::serde_json::from_str(&fixture("needs_79_65.json")).unwrap();
    v.as_array().unwrap().iter().map(|c| Case {
        name: c["name"].as_str().unwrap().into(), fen: c["fen"].as_str().unwrap().into(), k: c["k"].as_u64().unwrap() as u32, depth: c["depth"].as_i64().unwrap() as i32,
        expect: c["expect"].as_str().unwrap().into(), need: Need::from_json(&c["need"]).unwrap(),
    }).collect()
}

fn positions_fixture() -> Vec<String> {
    let mut out = vec![];
    let mut game = String::new();
    for line in fixture("goals.fixture").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] { "game" => game = f[1].to_string(), "pos" if game == "chess" => out.push(f[2].to_string()), _ => {} }
    }
    out
}

fn place_of(g: &R, name: &str) -> u16 { g.place_names().iter().position(|p| p == name).unwrap() as u16 }

fn row_for(g: &R, side: usize, target: &str) -> Lit { Lit::pos("bear", &[&g.roles()[side], "?k", "?p", target]) }

// ------------------------------------------------------------------------------------------------------------------------------ part A

#[test]
fn a_need_is_written_and_read_back_identical_and_is_well_formed_on_the_hand_cases() {
    let g = open();
    let st = g.board().unwrap();
    for c in cases() {
        let again = Need::from_json(&c.need.to_json()).unwrap();
        assert_eq!(again, c.need, "{}: written and read back", c.name);
        let s = g.read_state_text(&c.fen).unwrap();
        let ck = c.need.holding(&g, &st, &s);
        assert!(ck.well_formed(), "{}: the met rows hold and the unmet do not: {ck:?}", c.name);
        println!("OBS 79.65 A {}: need of {} rows met and {} unmet, well formed at the position", c.name, c.need.met.len(), c.need.unmet.len());
    }
    // a need that is not well formed says which row: the first case with its unmet row made a met one
    let c = &cases()[0];
    let s = g.read_state_text(&c.fen).unwrap();
    let mut bad = c.need.clone();
    bad.met.push(bad.unmet[0].clone());
    let ck = bad.holding(&g, &st, &s);
    assert!(!ck.well_formed() && ck.met_hold.iter().filter(|b| !**b).count() == 1);
    // a served statement goes through the record
    let mut served = c.need.clone();
    served.served = Some(c.need.whole_statement());
    assert_eq!(Need::from_json(&served.to_json()).unwrap(), served);
}

// ------------------------------------------------------------------------------------------------------------------------------ part B

fn words(a: &Arrival) -> String {
    match &a.said {
        Said::Ways(w) => w.iter().take(4).map(|x| format!("{} {} -> {} in {} (price {}): {}", x.kind, x.from, x.lands, x.moves.len(), x.price, x.moves.join(" "))).collect::<Vec<_>>().join(" | "),
        Said::NoWay => "no way".into(),
        Said::NotSaid(w) => format!("not said: {w}"),
    }
}

#[test]
fn arrival_on_the_hand_cases() {
    let g = open();
    let st = g.board().unwrap();
    let j = judge();
    for c in cases() {
        let s = g.read_state_text(&c.fen).unwrap();
        let side = c.need.role(&g).unwrap();
        let a = arrive(&g, &st, &s, side, &c.need.unmet[0], c.k, &j, Roll::any());
        println!("OBS 79.65 B {}: k {} -> {} ({} positions read)", c.name, c.k, words(&a), a.nodes);
        match c.name.as_str() {
            "skewer_one_move" => { let w = &a.ways()[0]; assert_eq!((w.moves.len(), w.price, w.moves[0].as_str()), (1, 0, "a8g8")); }
            "skewer_two_moves" => { let w = &a.ways()[0]; assert_eq!((w.moves.len(), w.price), (2, 0)); assert!(a.first_moves().contains(&"b7b8".to_string())); }
            "place_must_be_empty" => { assert!(a.first_moves().iter().any(|m| m == "e2e3") && a.first_moves().iter().any(|m| m == "e2e4")); }
            "no_way" => assert_eq!(a.said, Said::NoWay),
            "priced_landing" => { let w = &a.ways()[0]; assert_eq!(w.lands, "e5"); assert_eq!(w.price, 5, "the pawn takes the rook and nothing takes the pawn: the other side wins the rook, five by the given worths"); }
            _ => {}
        }
    }
}

/// The Lean `Ideas.Reach.reachPrice` as its definition reads, over the game's own moves: the side bears on the target already (price nought); else over the side's moves on the passed position, the least of the price where a move lands bearing (the exchange there) and a safe landing followed by a reach
/// within k - 1.
fn lean_reach<G: Game + Placed>(g: &G, s: &G::State, side: usize, target: u16, k: u32, j: &Worth, kinds: &[String]) -> Option<i64> {
    if g.strikes_place(s, side, target) { return Some(0); }
    if k == 0 { return None; }
    let p = if g.mover(s) == Some(side) { s.clone() } else { g.pass(s)? };
    let mut best: Option<i64> = None;
    let mut up = |x: Option<i64>| { if let Some(v) = x { best = Some(best.map_or(v, |b| b.min(v))); } };
    for m in g.moves(&p) {
        let q = g.apply(&p, &m);
        let (_, to) = g.move_ends(&p, &m);
        let price = || exchange(g, &q, to, j, kinds);
        let here = if g.strikes_place(&q, side, target) { Some(price()) } else { None };
        let deeper = if g.outcome(&q).is_none() && price() == 0 { g.pass(&q).and_then(|q2| lean_reach(g, &q2, side, target, k - 1, j, kinds)) } else { None };
        up(here);
        up(deeper);
    }
    best
}

#[test]
fn arrival_agrees_with_the_lean_definition_on_a_sample_of_positions() {
    let g = open();
    let st = g.board().unwrap();
    let j = judge();
    let kinds = g.kind_names();
    let (mut n, mut hit, mut zero) = (0, 0, 0);
    for fen in positions_fixture().iter().take(50) {
        let s = g.read_state_text(fen).unwrap();
        let Some(me) = g.mover(&s) else { continue };
        let foe = 1 - me;
        let targets: Vec<String> = g.cells(&s).into_iter().filter(|c| c.0 == foe).map(|c| g.place_names()[c.2 as usize].clone()).take(3).collect();
        for t in targets {
            let want = lean_reach(&g, &s, me, place_of(&g, &t), 2, &j, &kinds);
            let a = arrive(&g, &st, &s, me, &row_for(&g, me, &t), 2, &j, Roll::any());
            let got = a.ways().iter().map(|w| w.price).min();
            n += 1;
            assert_eq!(got, want, "arrival and the Lean definition differ at {fen} on {t}: {}", words(&a));
            if want.is_some() { hit += 1; }
            if want == Some(0) { zero += 1; }
        }
    }
    println!("OBS 79.65 B agreement with Lean reachPrice as written from its definition: {n} (position, target) pairs at k 2, equal in all; a way exists in {hit}, at price nought in {zero}");
    assert!(n >= 80 && hit >= 20);
}

#[test]
fn arrival_agrees_with_the_old_word_at_price_nought() {
    let g = open();
    let st = g.board().unwrap();
    let j = judge();
    let (mut n, mut both_none, mut zero_ok, mut zero_old, mut other_old, mut other_ok) = (0, 0, 0, 0, 0, 0);
    let mut bad: Vec<String> = vec![];
    for line in fixture("reach_old_79_65.jsonl").lines() {
        let v: Value = cs_rep::serde_json::from_str(line).unwrap();
        let s = g.read_state_text(v["fen"].as_str().unwrap()).unwrap();
        let me = g.mover(&s).unwrap();
        let (sq, target, k) = (v["sq"].as_str().unwrap(), v["target"].as_str().unwrap(), v["k"].as_u64().unwrap() as u32);
        // the old word rolls one unit by its quiet moves and reads no other: pairs where some unit already bears on the target are another question (arrival's row is held by any unit)
        if arrive(&g, &st, &s, me, &row_for(&g, me, target), 0, &j, Roll::any()).ways().iter().any(|w| w.moves.is_empty()) { continue; }
        let a = arrive(&g, &st, &s, me, &row_for(&g, me, target), k, &j, Roll::one(place_of(&g, sq)).quiet());
        n += 1;
        let min0 = a.ways().iter().filter(|w| w.price == 0).map(|w| w.moves.len()).min();
        match v["old"].as_object() {
            None => { if matches!(a.said, Said::NoWay) { both_none += 1; } else { bad.push(format!("old none, ours {} at {} {sq}->{target}", words(&a), v["fen"])); } }
            Some(o) if o["material"].as_i64().unwrap() == 0 => {
                zero_old += 1;
                let tempi = o["tempi"].as_u64().unwrap() as usize;
                if min0 == Some(tempi) { zero_ok += 1; } else { bad.push(format!("old price 0 in {tempi}, ours {} at {} {sq}->{target}", words(&a), v["fen"])); }
            }
            Some(_) => { other_old += 1; if !a.ways().is_empty() { other_ok += 1; } else { bad.push(format!("old priced, ours none at {} {sq}->{target}", v["fen"])); } }
        }
    }
    println!("OBS 79.65 B agreement with the old word (regress.reach_price: one unit rolls, by its quiet moves, priced by the given worths): {n} (unit, target) pairs at k 2; the old word finds no way and arrival finds none in {both_none}; the old word finds a way at price nought and arrival finds the same fewest moves at price nought in {zero_ok} of {zero_old}; the old word finds a priced way and arrival finds a way in {other_ok} of {other_old}");
    for b in bad.iter().take(6) { println!("  differs: {b}"); }
    assert!(bad.is_empty(), "{} differ, first: {:?}", bad.len(), bad.first());
    assert!(zero_old >= 10);
}

/// Every sequence of at most k own moves (the other side passing), whether the unit row ever holds: a brute force that reads no price and no safety.
fn brute_reaches<G: Game + Placed>(g: &G, s: &G::State, side: usize, row: (usize, u8, u16), k: u32) -> bool {
    if g.cells(s).iter().any(|c| (c.0, c.1, c.2) == row) { return true; }
    if k == 0 { return false; }
    let p = if g.mover(s) == Some(side) { s.clone() } else { match g.pass(s) { Some(p) => p, None => return false } };
    for m in g.moves(&p) {
        let q = g.apply(&p, &m);
        if g.cells(&q).iter().any(|c| (c.0, c.1, c.2) == row) { return true; }
        if g.outcome(&q).is_none() { if let Some(q2) = g.pass(&q) { if brute_reaches(g, &q2, side, row, k - 1) { return true; } } }
    }
    false
}

#[test]
fn no_way_within_k_is_checked_against_every_sequence_of_k_own_moves() {
    let g = open();
    let st = g.board().unwrap();
    let j = judge();
    let kinds = g.kind_names();
    // positions where the other side has only a far king, so no landing is priced: the brute force and arrival must say the same
    let small = [("skewer_one_move", 1u32), ("skewer_two_moves", 1), ("skewer_two_moves", 2), ("no_way", 1), ("no_way", 2), ("no_way", 3), ("place_must_be_empty", 1)];
    let mut said = 0;
    for (name, k) in small {
        let c = cases().into_iter().find(|c| c.name == name).unwrap();
        let s = g.read_state_text(&c.fen).unwrap();
        let side = c.need.role(&g).unwrap();
        let row = &c.need.unmet[0];
        if row.neg { continue; }
        let (kind, place) = (kinds.iter().position(|x| x.as_str() == row.args[1].text()).unwrap() as u8, place_of(&g, &row.args[2].text()));
        let a = arrive(&g, &st, &s, side, row, k, &j, Roll::any());
        let brute = brute_reaches(&g, &s, side, (side, kind, place), k);
        assert_eq!(!a.ways().is_empty(), brute, "{name} at k {k}: arrival says {} and the brute force over every sequence says {brute}", words(&a));
        if !brute { assert_eq!(a.said, Said::NoWay); said += 1; }
    }
    println!("OBS 79.65 B no way within k: {said} cases said so by arrival and confirmed against every sequence of k own moves");
    assert!(said >= 3);
}

#[test]
fn a_game_with_no_pass_says_not_said() {
    // a state of the other side to move, in a game that cannot pass: the layer says so and names no way
    struct NoPass<'a>(&'a R);
    let g = open();
    let _ = NoPass(&g);
    let st = g.board().unwrap();
    let s = g.read_state_text("R7/8/8/8/6k1/8/1K6/6r1 b - - 0 1").unwrap();
    let side = 0usize;
    // the kernel has a pass, so here the answer is said; the "not said" branch is exercised by a wrapper that hides it
    let a = arrive(&g, &st, &s, side, &Lit::pos("unit", &["white", "rook", "g8"]), 1, &judge(), Roll::any());
    assert!(matches!(a.said, Said::Ways(_)));
    let hidden = Hidden(&g);
    let a = arrive(&hidden, &st, &s, side, &Lit::pos("unit", &["white", "rook", "g8"]), 1, &judge(), Roll::any());
    println!("OBS 79.65 B a game with no pass: {}", words(&a));
    assert!(matches!(a.said, Said::NotSaid(_)));
}

/// The game with its pass taken away.
struct Hidden<'a>(&'a R);
macro_rules! forward {
    ($($f:ident ( $($a:ident : $t:ty),* ) -> $r:ty),* $(,)?) => { $( fn $f(&self, $($a: $t),*) -> $r { self.0.$f($($a),*) } )* };
}
impl<'a> Game for Hidden<'a> {
    type State = <R as Game>::State;
    type Move = <R as Game>::Move;
    forward!(name() -> String, roles() -> Vec<String>, initial() -> Self::State, mover(s: &Self::State) -> Option<usize>, moves(s: &Self::State) -> Vec<Self::Move>, apply(s: &Self::State, m: &Self::Move) -> Self::State,
             outcome(s: &Self::State) -> Option<Vec<i64>>, move_name(s: &Self::State, m: &Self::Move) -> String, key(s: &Self::State) -> u64, units(s: &Self::State) -> Vec<(usize, String)>);
    fn pass(&self, _s: &Self::State) -> Option<Self::State> { None }
}
impl<'a> Placed for Hidden<'a> {
    forward!(place_names() -> std::borrow::Cow<'_, [String]>, kind_names() -> Vec<String>, cells(s: &Self::State) -> Vec<(usize, u8, u16)>, bearing_from(s: &Self::State, o: usize, k: u8, at: u16) -> Vec<u16>, reach_from(s: &Self::State, o: usize, k: u8, at: u16) -> Vec<u16>,
             move_ends(s: &Self::State, m: &Self::Move) -> (u16, u16), kind_at(s: &Self::State, at: u16) -> Option<u8>, find_step(s: &Self::State, f: u16, t: u16) -> Option<Self::Move>, why_not(s: &Self::State, f: u16, t: u16) -> (cs_game::placed::NoStep, Vec<u16>),
             move_info(s: &Self::State, m: &Self::Move) -> (u8, Option<u8>), strikes_place(s: &Self::State, o: usize, at: u16) -> bool, without(s: &Self::State, at: u16) -> Option<Self::State>, relocate(s: &Self::State, f: u16, t: u16) -> Option<Self::State>);
}

// ------------------------------------------------------------------------------------------------------------------------------ part C

fn asked<'a>(g: &'a R, st: &'a Static, s: &'a <R as Game>::State, c: &'a Case, j: &'a Worth, ordered: bool, nodes: u64) -> NeedAsk<'a, R, Worth> {
    NeedAsk { game: g, board: st, state: s, need: &c.need, side: c.need.role(g).unwrap(), k: c.k, nodes, depth: c.depth, judge: j, history: Arc::new(Seen::new()), ordered }
}

#[test]
fn the_need_as_a_goal_gives_each_answer_on_the_hand_cases_and_an_order_never_changes_an_answer() {
    let g = open();
    let st = g.board().unwrap();
    let j = judge();
    let (mut with, mut without) = (0u64, 0u64);
    for c in cases() {
        let s = g.read_state_text(&c.fen).unwrap();
        let (a, b, same) = ask_need_both(&asked(&g, &st, &s, &c, &j, true, 50_000));
        println!("OBS 79.65 C {}: {} ({}); nodes {} with the order of arrival, {} without; same answers: {same}; order offered: {:?}", c.name, a.verdict.word(), a.cause, a.nodes, b.nodes, a.order);
        assert!(same, "{}: the order changed an answer", c.name);
        assert_eq!(a.verdict.word(), b.verdict.word(), "{}: the verdict with and without the order", c.name);
        if c.expect != "any" { assert_eq!(a.verdict.word(), c.expect, "{}", c.name); }
        with += a.nodes; without += b.nodes;
        if let Verdict::IfLeftAlone { stop, way, .. } = &a.verdict { println!("   stops at: {:?}; the way: {:?}", stop, way.as_ref().map(|w| w.moves.clone())); }
    }
    println!("OBS 79.65 C hand cases: nodes of the reading, {with} with the order of arrival and {without} without it");
}

#[test]
fn an_order_never_changes_an_answer_over_a_sample_of_positions() {
    let g = open();
    let st = g.board().unwrap();
    let j = judge();
    let (mut n, mut same_n, mut cut, mut with, mut without) = (0, 0, 0, 0u64, 0u64);
    let mut verdicts: HashMap<&str, usize> = HashMap::new();
    for fen in positions_fixture().iter().take(40) {
        let s = g.read_state_text(fen).unwrap();
        let Some(me) = g.mover(&s) else { continue };
        let foe = 1 - me;
        let targets: Vec<String> = g.cells(&s).into_iter().filter(|c| c.0 == foe).map(|c| g.place_names()[c.2 as usize].clone()).take(2).collect();
        for t in targets {
            let need = Need { id: "t".into(), side: g.roles()[me].clone(), open: vec![], rises: None, frame: None, served: None, outcome: None, met: vec![], unmet: vec![row_for(&g, me, &t)], read: vec![] };
            let c = Case { name: format!("{fen} {t}"), fen: fen.clone(), k: 2, depth: 3, expect: "any".into(), need };
            let (a, b, same) = ask_need_both(&asked(&g, &st, &s, &c, &j, true, 4_000));
            n += 1;
            if a.verdict.word() == "gap" || b.verdict.word() == "gap" { cut += 1; continue; }
            assert!(same, "{}: the order changed an answer", c.name);
            assert_eq!(a.verdict.word(), b.verdict.word());
            same_n += 1;
            with += a.nodes; without += b.nodes;
            *verdicts.entry(a.verdict.word()).or_default() += 1;
        }
    }
    println!("OBS 79.65 C order over {n} asks at 4000 nodes and 3 plies: {same_n} read in full with the same answers with and without the order, {cut} cut (gaps, not counted); nodes {with} with, {without} without; verdicts {verdicts:?}");
    assert!(same_n >= 40);
}

// the old goals and patterns answer as before (the order is off the path with nothing preferred)

fn ask_digest(g: &R, st: &Static, take: usize) -> String {
    use cs_rep::statement::{Holder, Says, Standing, Statement};
    let mut out = String::new();
    let pat = Statement { id: "g".into(), pattern: vec![Lit::pos("unit", &["?a", "?k", "?p"])], says: Says::Holds, standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
    for fen in positions_fixture().iter().take(take) {
        let s = g.read_state_text(fen).unwrap();
        let me = g.mover(&s).unwrap();
        let goals = [Goal::Gain, Goal::End, Goal::Holds(pat.clone())];
        let r = ask(&Question { game: g, board: st, state: &s, judge: &Count, side: me, goals: &goals, nodes: 3_000, seconds: None, max_depth: 4, history: Arc::new(Seen::new()) });
        out.push_str(&format!("{:?}|{}|{}|{}\n", r.answers, r.nodes, r.makes, r.matches));
    }
    out
}
fn fnv(s: &str) -> u64 { let mut h = 0xcbf29ce484222325u64; for b in s.bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } h }
/// The digest printed by 79.64's test on main's sources (the same text and the same positions).
const GOLDEN_ASK: u64 = 2053918273404780371;

#[test]
fn ask_answers_as_before_at_a_fixed_node_count() {
    let g = open();
    let st = g.board().unwrap();
    let h = fnv(&ask_digest(&g, &st, 60));
    println!("OBS 79.65 ask digest over 60 positions at 3000 nodes: {h} (79.64's golden {GOLDEN_ASK})");
    assert_eq!(h, GOLDEN_ASK);
}

// ------------------------------------------------------------------------------------------------------------------------------ part E harness

fn record() -> Value {
    let text = std::fs::read_to_string(rules_root().join("given/chess/worth.json")).unwrap();
    let mut v: Value = cs_rep::serde_json::from_str(&text).unwrap();
    let own = [("queen", "q"), ("rook", "r"), ("bishop", "b"), ("knight", "n"), ("pawn", "p"), ("king", "k")];
    let kv = v["heads"]["odds_effect"]["kind_values"].as_object_mut().unwrap();
    for (word, letter) in own { if let Some(x) = kv.remove(word) { kv.insert(letter.to_string(), x); } }
    v
}
fn readings() -> Readings<R> {
    let mut r = Readings::new();
    r.add("material", Material::from_record_text("given", &record().to_string()).unwrap()).unwrap();
    r
}
fn amounts() -> Vec<f64> {
    let mut w: Vec<i64> = record()["heads"]["odds_effect"]["kind_values"].as_object().unwrap().values().map(|x| x.as_i64().unwrap()).filter(|x| *x > 0).collect();
    w.sort();
    w.dedup();
    w.into_iter().map(|x| x as f64).collect()
}
fn games_of(path: &str) -> Vec<(u64, Vec<String>)> {
    std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| { let (a, b) = l.split_once('\t').unwrap(); (a.parse().unwrap(), b.split_whitespace().map(|s| s.to_string()).collect()) }).collect()
}
fn walk(g: &R, moves: &[String]) -> Vec<<R as Game>::State> {
    let mut s = g.initial();
    let mut out = vec![s.clone()];
    for nm in moves {
        if g.outcome(&s).is_some() { break; }
        let Some(m) = g.find_move(&s, nm) else { break };
        s = g.apply(&s, &m);
        out.push(s.clone());
    }
    out
}

/// What a frame lacks at an earlier position of the same game with the same side to move: the concrete rows of the frame's support, owned by the asker, that hold at the frame's position, split by whether they hold at the earlier one. A STAND-IN FOR THE IMAGINING.
fn hindsight(g: &R, st: &Static, rows: &[Vec<String>], later: &<R as Game>::State, earlier: &<R as Game>::State, side: usize, id: &str, outcome: String) -> Need {
    let probe = Need { id: id.into(), side: g.roles()[side].clone(), open: vec![], rises: None, frame: None, served: None, outcome: None, met: vec![], unmet: vec![], read: vec![] };
    let lits: Vec<Lit> = rows.iter().filter(|r| r.len() >= 2 && r[1] == g.roles()[side] && r[1..].iter().all(|a| !a.starts_with('?')) && matches!(r[0].as_str(), "unit" | "bear" | "may_move"))
        .map(|r| Lit::pos(&r[0], &r[1..].iter().map(|x| x.as_str()).collect::<Vec<_>>())).collect();
    let mut asking = probe.clone();
    asking.met = lits.clone();
    let now = asking.holding(g, st, later);
    let then = asking.holding(g, st, earlier);
    let (mut met, mut unmet) = (vec![], vec![]);
    for (i, l) in lits.iter().enumerate() {
        if !now.met_hold[i] { continue; }                          // only rows the frame has at its own position
        if then.met_hold[i] { met.push(l.clone()); } else { unmet.push(l.clone()); }
    }
    let read = lits.iter().map(|l| l.relation.to_string()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    Need { id: id.into(), side: g.roles()[side].clone(), open: vec![], rises: None, frame: None, served: None, outcome: Some(outcome), met, unmet, read }
}

fn verdict_json(v: &Verdict) -> Value {
    match v {
        Verdict::ByForce { line, plies } => json!({"kind": "by_force", "line": line, "plies": plies}),
        Verdict::IfLeftAlone { way, stop, line } => json!({"kind": "if_left_alone", "way": way.as_ref().map(|w| w.moves.clone()), "stop": stop, "line": line}),
        Verdict::CannotArrive { k, depth } => json!({"kind": "cannot_arrive", "k": k, "depth": depth}),
        Verdict::Gap { why } => json!({"kind": "gap", "why": why}),
    }
}

#[test]
#[ignore]
fn harness() {
    let games = games_of(&std::env::var("NEED_GAMES").expect("NEED_GAMES"));
    let out_path = std::env::var("NEED_OUT").expect("NEED_OUT");
    let (from, step) = (env_u("NEED_FROM", 8) as usize, env_u("NEED_STEP", 8) as usize);
    let (nodes, ask_nodes, depth) = (env_u("NEED_NODES", 20_000), env_u("NEED_ASK", 20_000), env_u("NEED_DEPTH", 4) as i32);
    let back: Vec<usize> = std::env::var("NEED_BACK").unwrap_or_else(|_| "2,4,6".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let g = open();
    let st = g.board().unwrap();
    let names = Names::new(g.place_names().into_owned(), g.kind_names(), g.roles());
    let rd = readings();
    let am = amounts();
    let ctx = Ctx::new(&g, &st, &names);
    let jg = judge();
    let mut out: Vec<String> = vec![];
    for (gid, moves) in &games {
        let states = walk(&g, moves);
        for t in (from..states.len().saturating_sub(1)).step_by(step.max(1)) {
            let s = &states[t];
            let Some(me) = g.mover(s) else { continue };
            let root = Amounts { readings: &rd, name: "material", side: me }.value(&g, s).unwrap();
            let set = proof::Settings { game: &g, board: &st, state: s, judge: &Count, side: me, amounts: am.clone(), root_value: root, read: &rd, name: "material", nodes, tree_nodes: nodes, max_depth: depth, history: Arc::new(Seen::new()) };
            out.push(json!({"t": "pos", "g": gid, "ply": t}).to_string());
            let Proved::Reached { amount, plies, tree, .. } = proof::prove(&set) else { continue };
            let ex = ctx.read(&tree);
            let first = match &tree.body { Body::Own { name, .. } => name.clone(), _ => String::new() };
            out.push(json!({"t": "frame", "g": gid, "ply": t, "amount": amount, "plies": plies, "support_rows": ex.support.rows.len(), "first": first}).to_string());
            for &d in &back {
                if t < d { continue; }
                let earlier = &states[t - d];
                if g.mover(earlier) != Some(me) { continue; }
                let id = format!("g{gid}p{t}b{d}");
                let need = hindsight(&g, &st, &ex.support.rows.iter().cloned().collect::<Vec<_>>(), s, earlier, me, &id, format!("amount {amount} within {plies} plies at ply {t}"));
                let row = json!({"t": "need", "g": gid, "ply": t, "back": d, "side": me, "n_met": need.met.len(), "n_unmet": need.unmet.len(), "state": g.state_text(earlier), "state_later": g.state_text(s)});
                let mut row = row;
                if need.unmet.is_empty() { out.push(row.to_string()); continue; }
                let k = (d / 2) as u32;
                let nasked = NeedAsk { game: &g, board: &st, state: earlier, need: &need, side: me, k, nodes: ask_nodes, depth: d as i32, judge: &jg, history: Arc::new(Seen::new()), ordered: true };
                let (a, b, same) = ask_need_both(&nasked);
                let played = moves[t - d].clone();
                let n_legal = g.moves(earlier).len();
                // arrival per row, and for the rows at once (the joint ways: the first move statistics rest on these)
                let said_of = |ar: &Arrival| match &ar.said { Said::Ways(_) => "ways", Said::NoWay => "no_way", Said::NotSaid(_) => "not_said" };
                let mut per_row = vec![];
                for (i, ar) in a.arrivals.iter().enumerate() {
                    let best = ar.ways().first();
                    per_row.push(json!({"row": cs_tactics::need::row_words(&need.unmet[i]), "said": said_of(ar), "n_ways": ar.ways().len(), "moves": best.map(|w| w.moves.len()), "price": best.map(|w| w.price), "nodes": ar.nodes}));
                }
                let jw: Vec<&cs_tactics::arrival::Way> = a.joint.ways().iter().filter(|w| !w.moves.is_empty()).collect();
                let all_first = a.joint.first_moves();
                let cheapest = jw.first().and_then(|w| w.moves.first().cloned());
                row["joint"] = json!({"said": said_of(&a.joint), "n_ways": jw.len(), "moves": jw.first().map(|w| w.moves.len()), "price": jw.first().map(|w| w.price), "held_already": a.joint.ways().iter().any(|w| w.moves.is_empty())});
                row["k"] = json!(k);
                row["rows"] = Value::Array(need.unmet.iter().map(|l| json!(cs_tactics::need::row_words(l))).collect());
                row["arrival"] = Value::Array(per_row);
                row["cheapest_first"] = json!(cheapest);
                row["all_first"] = json!(all_first);
                row["played"] = json!(played);
                row["n_legal"] = json!(n_legal);
                row["verdict"] = verdict_json(&a.verdict);
                row["cause"] = json!(a.cause);
                row["nodes_ordered"] = json!(a.nodes);
                row["nodes_plain"] = json!(b.nodes);
                row["same"] = json!(same);
                row["met"] = Value::Array(need.met.iter().map(|l| json!(cs_tactics::need::row_words(l))).collect());
                out.push(row.to_string());
            }
        }
    }
    std::fs::write(out_path, out.join("\n") + "\n").unwrap();
}

/// The hand cases written as one file for the print script (the same cases, asked through the engine).
#[test]
#[ignore]
fn hand_cases_to_file() {
    let g = open();
    let st = g.board().unwrap();
    let j = judge();
    let mut out = vec![];
    for c in cases() {
        let s = g.read_state_text(&c.fen).unwrap();
        let side = c.need.role(&g).unwrap();
        let (a, b, same) = ask_need_both(&asked(&g, &st, &s, &c, &j, true, 50_000));
        let arrivals: Vec<Value> = c.need.unmet.iter().map(|r| {
            let ar = arrive(&g, &st, &s, side, r, c.k, &j, Roll::any());
            let ways: Vec<Value> = ar.ways().iter().take(6).map(|w| json!({"kind": w.kind, "from": w.from, "lands": w.lands, "moves": w.moves, "price": w.price, "one_unit": w.one_unit, "read": w.read})).collect();
            json!({"row": cs_tactics::need::row_words(r), "said": words(&ar), "ways": ways, "n_ways": ar.ways().len(), "nodes": ar.nodes})
        }).collect();
        out.push(json!({"name": c.name, "text": c.name, "fen": c.fen, "k": c.k, "depth": c.depth, "outcome": c.need.outcome, "met": c.need.met.iter().map(cs_tactics::need::row_words).collect::<Vec<_>>(),
            "unmet": c.need.unmet.iter().map(cs_tactics::need::row_words).collect::<Vec<_>>(), "arrivals": arrivals, "verdict": verdict_json(&a.verdict), "cause": a.cause,
            "nodes_ordered": a.nodes, "nodes_plain": b.nodes, "same": same}).to_string());
    }
    std::fs::write(std::env::var("NEED_OUT").expect("NEED_OUT"), out.join("\n") + "\n").unwrap();
}
