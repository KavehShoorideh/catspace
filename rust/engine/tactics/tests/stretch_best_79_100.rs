//! PLAN 79.100 STEP 1 (SYSTEM_SPEC 11 "The weight of a line", "Progress is a rank on the goal", "No depth number bounds a reading"; SYSTEM_SPEC 12 the walk; ledger rows 104, 103, 98). Tests of the piece only; this file names the game (a test source).
//! THE PIECE: a stretch asked with a measure and a target (not forced) keeps reading after the first stretch settles and keeps the BEST by `order_key` (stretch.rs: lower worst value, then fewer own moves, then the earlier first step in the rules' order), so the order of the reading (the weight of a line on or off) does not choose.
//! THE POSITION: the diagnosis of 79.99 (own move 30 of the held lines 6 and 7, the long-moving unit and the two leaders): with the weight off the first stretch to settle had worst value (4, 1), with it on (4, 2), both meeting the target (5, 1).
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::{held_goal, hold_picture, picture_asks};
use cs_tactics::limits::{Limits, END_NODES};
use cs_tactics::subgoal::{analyse, Drop, Stretching, Value, HOPEFUL_PRIORITY};
use driver::{judge, leader_kind, world};
use std::cell::RefCell;

const DIAGNOSIS: &str = "8/8/8/8/8/3K4/R7/2k5 w - - 0 1";

/// The stretch the walk asks at `fen` (k 3, the default budgets), with the weight of a line on or off: (first step, worst value, own moves, positions opened on the stretch).
fn stretch(fen: &str, weight: bool) -> ((u16, u16), Value, u32, u64) {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let mut mem = WorkingMemory::new();
    let (pics, asks) = picture_asks(&mut WorkingMemory::new(), &g, &st, &j, 0, leader, &s);
    let held = hold_picture(&pics, &asks, "drive", &mut mem).expect("a held picture");
    let (goal, _) = held_goal(&mut WorkingMemory::new(), &g, &st, &j, 0, leader, &s, 3, END_NODES, &held).expect("a goal toward the held picture");
    let cell = RefCell::new(Some(asks));
    let pictures = |_m: &mut WorkingMemory, _x: &<KernelGame as Game>::State| cell.borrow_mut().take().unwrap_or_default();
    let setup = Stretching { key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: None, gain_at: None };
    let lim = Limits { k: 3, weight_orders: weight, ..Limits::default() };
    let a = analyse(&g, &st, &s, 0, &[goal], &HOPEFUL_PRIORITY, &j, lim, &mut mem, Some(&setup));
    match a.stretches.into_iter().next().flatten() {
        Some(Drop::Found(f)) => (f.first, f.worst.clone(), f.own_moves, f.stats.expanded),
        other => panic!("a stretch was settled at {fen}: {:?}", other.map(|d| format!("{d:?}").chars().take(200).collect::<String>())),
    }
}

/// THE ORDER DOES NOT CHOOSE: the same first step, worst value and own moves with the weight on and off; and the worst value is the lower of the two the diagnosis printed.
#[test]
fn the_order_of_the_reading_does_not_choose() {
    let (on, off) = (stretch(DIAGNOSIS, true), stretch(DIAGNOSIS, false));
    println!("OBS 79.100 diagnosis {DIAGNOSIS}: weight on first {:?} worst {} own {} expanded {}; weight off first {:?} worst {} own {} expanded {}", on.0, on.1.words(), on.2, on.3, off.0, off.1.words(), off.2, off.3);
    assert_eq!((on.0, &on.1, on.2), (off.0, &off.1, off.2), "the same stretch with the weight on and off");
    assert_eq!(on.1, Value::At(vec![4, 1]), "the worst value is the lower of (4, 1) and (4, 2)");
}

/// (f) THE EXPLANATION: where several stretches settled and met the target, the answer lists every one (`Found::compared`) with its worst value, own moves and place in the rules' order, the chosen one marked and first, the list in the order of `order_key`.
#[test]
fn the_stretches_compared_are_listed_with_the_chosen_one_marked() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    let s = KernelGame::from_fen("chess", "7K/8/8/3k4/8/8/8/R7 w - - 0 1").unwrap().initial();
    let mut mem = WorkingMemory::new();
    let (pics, asks) = picture_asks(&mut WorkingMemory::new(), &g, &st, &j, 0, leader, &s);
    let held = hold_picture(&pics, &asks, "drive", &mut mem).expect("a held picture");
    let (goal, _) = held_goal(&mut WorkingMemory::new(), &g, &st, &j, 0, leader, &s, 3, END_NODES, &held).expect("a goal toward the held picture");
    let cell = RefCell::new(Some(asks));
    let pictures = |_m: &mut WorkingMemory, _x: &<KernelGame as Game>::State| cell.borrow_mut().take().unwrap_or_default();
    let setup = Stretching { key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: None, gain_at: None };
    let a = analyse(&g, &st, &s, 0, &[goal], &HOPEFUL_PRIORITY, &j, Limits { k: 3, ..Limits::default() }, &mut mem, Some(&setup));
    let Some(Some(Drop::Found(f))) = a.stretches.first() else { panic!("a stretch was settled") };
    for c in &f.compared { println!("OBS 79.100 compared {} toward {}: worst {} own {} rules {} chosen {}", c.name, c.picture, c.worst.words(), c.own_moves, c.rules, c.chosen); }
    assert!(f.compared.len() >= 2, "two stretches settled");
    assert_eq!(f.compared.iter().filter(|c| c.chosen).count(), 1);
    assert!(f.compared[0].chosen && f.compared[0].first == f.first && f.compared[0].worst == f.worst);
    assert!(f.compared.windows(2).all(|w| (&w[0].worst, w[0].own_moves, w[0].rules) <= (&w[1].worst, w[1].own_moves, w[1].rules)), "in the order of order_key");
}
