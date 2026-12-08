//! PLAN 79.108, THE DOOR `priority` MADE REAL: THE ORDER OF THE TURNS ON ONE SCALE (SYSTEM_SPEC 11 blocks "The goals take turns", step (b), and "The order of the reading is the expected change of the game's score"; ledger rows 111, 105, 108).
//! CHECKS (the piece only, no measure of play): (a) the order of two keys under each kind (the reference divides by the moves and an item has gain one; the kind used is the product, the fewer moves first between equals), the stake an item carries, the certainty door read; (b) the assemblies: `main` keeps `gain_chance_over_moves`, `with_stake_times_weight` differs from it in the door `priority` only; (c) a position with goals of different kinds whose turns come in a different order under the two kinds, the turns printed; (d) record 8jpRQ under both, the turns with their keys, the positions opened, the step chosen, printed.
//! Run: `timeout 1800 cargo test --offline --release -p cs_decision --test order_79_108 -- --nocapture`.
#[path = "../examples/puzzle_print.rs"]
mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::assembly::Assembly;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::order::{expected, ByMeanShift, NotCounted, Order, StakeTimesWeight};
use cs_tactics::roots::{decide_through_assembly, end_maker, Analysis, Given, Params};
use cs_tactics::subgoal::shell::{Gathering, KindStanding, Outcomes, Rows};
use cs_tactics::subgoal::{GainChanceOverMoves, Hopeful, Key, Priority, Stretching};
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{ruled, worth, GAME};

/// Record 8jpRQ of the kept draw.
const RECORD: &str = "6k1/pp4pp/8/1qp5/2pPpP1b/7P/PPQKB3/5r2 w - - 0 26";
/// The position made for check (c) of 79.105: a capture answered by a fork; goals of several kinds stand in it.
const FORK: &str = "6k1/8/1p6/4n3/8/7b/5PP1/1R2Q1K1 w - - 0 1";

/// What a decision of an assembly gave at a position: the analysis (its decision, its trace), the places' names and the working memory's side after the question.
struct Asked { an: Analysis, places: Vec<String>, us_after: Option<usize>, asker: usize }

impl Asked {
    fn step_name(&self, c: &cs_tactics::roots::Choice) -> String { format!("{}{}", self.places[c.step.0 as usize], self.places[c.step.1 as usize]) }
    fn answer(&self) -> Option<String> { self.an.decision.answer.as_ref().map(|c| self.step_name(c)) }
}

fn ask(fen: &str, assembly: &Assembly, lim: Limits) -> Asked {
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let g = ruled();
    let (_, st) = world(GAME);
    let j = judge(GAME);
    let w = worth();
    let game = KernelGame::from_fen(GAME, fen).unwrap();
    let s = game.initial();
    let asker = g.mover(&s).unwrap();
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    let pictures = |m: &mut WorkingMemory, x: &<puzzle::R as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let mut mem = WorkingMemory::new();
    let mut rows = Rows::default();
    let an = decide_through_assembly(assembly, &g, &st, &s, asker, &gv, &p, &j, &*w, lim, &mut mem, Some(&setup), Gathering::On(&mut rows), &|d| d);
    Asked { an, places: g.place_names().to_vec(), us_after: mem.us(), asker }
}


fn lim() -> Limits { Limits::default() }

/// The turns of a decision, in order: the goal, how far it was asked, and how many positions it opened.
fn turns(r: &Asked) -> Vec<String> {
    let t = r.an.decision.trace.as_ref().expect("gathering on makes a trace");
    t.searches.iter().map(|s| format!("{} to {} own moves, {} positions opened", s.goal, s.asked_to, s.opened)).collect()
}

/// The proposals with their keys, as the agenda held them, in the order they were read (the number the order is by).
fn proposals(r: &Asked) -> Vec<String> {
    let mut rows: Vec<_> = r.an.decision.proposals.iter().collect();
    rows.sort_by_key(|p| p.read.unwrap_or(usize::MAX));
    rows.iter().map(|p| format!("{} {:?} of {} near {} | key {} | read as {}", p.by, p.aim, if p.ours { "ours" } else { "theirs" }, p.near, p.key.map_or("-".to_string(), |k| format!("{k:.4}")), p.read.map_or("not read".to_string(), |n| n.to_string()))).collect()
}

fn show(name: &str, r: &Asked) {
    println!("OBS 79.108 {name}: the step chosen {:?}", r.answer());
    for (i, p) in proposals(r).iter().enumerate() { println!("OBS 79.108 {name}: proposal {}: {p}", i + 1); }
    for (i, t) in turns(r).iter().enumerate() { println!("OBS 79.108 {name}: turn {}: {t}", i + 1); }
}

fn key(order: Order, stake: f64, weight: f64, moves: u32) -> Key { Key { gain: stake, chance: weight, moves, within: 0, order, certainty: 1.0 } }

#[test]
fn the_two_orders_differ_as_the_plan_says() {
    let (old, new) = (Order::GainChanceOverMoves, Order::StakeTimesWeight);
    // a forced line of five single moves (weight one) against a nearer line of one move behind a reply out of three, the same stake
    let (far, near) = (0.4, 0.4 / 3.0);
    assert!(key(old, 0.4, 1.0, 5) < key(old, 0.4, 1.0 / 3.0, 1), "the reference divides by the moves: the far forced line stands behind (0.08 against 0.133)");
    assert!(key(new, 0.4, 1.0, 5) > key(new, 0.4, 1.0 / 3.0, 1), "the kind used does not: the more certain far line is first ({far} against {near})");
    // between equals the fewer moves first (a proven end in one before a proven end in five)
    assert!(key(new, 0.5, 1.0, 1) > key(new, 0.5, 1.0, 5));
    // a dead key is nought: it is below any key that can add something, and equal moves leave dead keys equal
    assert!(key(new, 0.5, 0.0, 1) < key(new, 0.01, 0.01, 9));
    assert!(key(new, 0.0, 1.0, 1) < key(new, 0.01, 0.01, 9));
    // the number printed is the one the order is by
    assert!((key(new, 0.5, 0.5, 3).shown() - expected(0.5, 0.5, 1.0)).abs() < 1e-12);
    assert!((key(old, 0.5, 0.5, 2).shown() - 0.125).abs() < 1e-12);
}

#[test]
fn an_item_carries_the_stake_of_its_goal_and_the_certainty_door_is_read() {
    let used = StakeTimesWeight { chance: &Hopeful, certainty: &NotCounted, worth: "w" };
    let reference = GainChanceOverMoves { chance: &Hopeful };
    let item = Key::of(1.0, 0.5, 3);
    assert_eq!(used.carry(Key { order: Order::StakeTimesWeight, ..item }, 0.3).gain, 0.3, "the item carries the stake");
    assert_eq!(reference.carry(item, 0.3).gain, 1.0, "the reference leaves an item at gain one");
    assert_eq!(used.order(), Order::StakeTimesWeight);
    assert_eq!(reference.order(), Order::GainChanceOverMoves);
    // a goal not yet read: the stake, the weight, the single moves; with a counted certainty the product moves
    let k = used.goal_key(0.6, 0.5, 2, 3);
    assert_eq!((k.gain, k.chance, k.moves, k.certainty), (0.6, 0.5, 3, 1.0));
    let o = |w: f64| Outcomes { win: w, draw: 0.0, loss: 1.0 - w };
    let table = ByMeanShift::from_rows("w", vec![(2, o(0.5), o(0.1))]);
    let counted = StakeTimesWeight { chance: &Hopeful, certainty: &table, worth: "w" };
    let c = counted.goal_key(0.6, 0.5, 2, 3);
    assert!((c.certainty - 0.6).abs() < 1e-9, "one less the mean shift of 0.4");
    assert!((c.shown() - 0.6 * 0.5 * 0.6).abs() < 1e-9);
    assert!(c < k, "a goal less certain of its end is later");
    assert_eq!(reference.goal_key(0.6, 0.5, 2, 3).shown(), 0.6 * 0.5 / 3.0, "the reference's key is as it was");
}

#[test]
fn main_keeps_the_reference_and_with_stake_times_weight_differs_in_the_door_priority_only() {
    let (main, with) = (Assembly::main(), Assembly::named("with_stake_times_weight").expect("kept"));
    assert_eq!(main.kind_of("priority").unwrap(), "gain_chance_over_moves");
    assert_eq!(with.kind_of("priority").unwrap(), "stake_times_weight");
    assert_eq!(main.differing_doors(&with), vec!["priority"]);
    assert_eq!(main.with("priority", "stake_times_weight").unwrap().differing_doors(&with), Vec::<&str>::new());
    let cards = cs_tactics::assembly::all_cards();
    let standing = |n: &str| cards.iter().find(|c| c.door == "priority" && c.name == n).map(|c| c.standing);
    assert_eq!(standing("stake_times_weight"), Some(KindStanding::Candidate));
    assert_eq!(standing("gain_chance_over_moves"), Some(KindStanding::Used));
    assert_eq!(with.priority("w").order(), Order::StakeTimesWeight);
    assert_eq!(main.priority("w").order(), Order::GainChanceOverMoves);
}

#[test]
fn a_position_with_goals_of_different_kinds_takes_its_turns_in_another_order_under_the_other_kind() {
    for (name, fen) in [("the fork position", FORK), ("record 8jpRQ", RECORD)] {
        let (a, b) = (ask(fen, &Assembly::named("with_stake_times_weight").unwrap(), lim()), ask(fen, &Assembly::main(), lim()));
        show(&format!("(c) {name} with_stake_times_weight"), &a);
        show(&format!("(c) {name} main"), &b);
    }
    let (a, b) = (ask(RECORD, &Assembly::named("with_stake_times_weight").unwrap(), lim()), ask(RECORD, &Assembly::main(), lim()));
    let kinds = |r: &Asked| -> std::collections::BTreeSet<String> { turns(r).iter().map(|t| t.split(" of ").next().unwrap_or("").to_string()).collect() };
    assert!(kinds(&a).len() > 1 && kinds(&b).len() > 1, "goals of different kinds are read");
    assert_ne!(turns(&a), turns(&b), "the order of the turns differs between the two kinds");
    let first = |r: &Asked| turns(r).first().cloned().unwrap();
    assert_ne!(first(&a), first(&b), "the first turn goes to another goal: the one whose expected change is greatest, not the nearest");
}

#[test]
fn record_8jpRQ_under_both_assemblies_the_turns_the_positions_and_the_step() {
    let (a, b) = (ask(RECORD, &Assembly::named("with_stake_times_weight").unwrap(), lim()), ask(RECORD, &Assembly::main(), lim()));
    show("(d) with_stake_times_weight", &a);
    show("(d) main", &b);
    assert_eq!(a.answer().as_deref(), Some("e2c4"));
    assert_eq!(b.answer().as_deref(), Some("e2c4"));
}
