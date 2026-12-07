//! PLAN 79.100 STEP 2 (SYSTEM_SPEC 11 "No depth number bounds a reading"; SYSTEM_SPEC 12 the walk; ledger rows 98, 103, 104). Tests of the piece only; this file names the game (a test source).
//! THE PIECE: where the stretch of the first asking's own moves does not settle and a line was left unread by that limit, the walk asks it again one own move wider (`plantree.rs`, `our_turn`), until one settles or the budget, the clock or the game's own count ends it; a `NO PLAN` says how far it was asked.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::{held_goal, hold_picture, picture_asks};
use cs_tactics::limits::{Limits, END_NODES, WALK_NODES};
use cs_tactics::plantree::{plan_tree_stretch, Params, Tree};
use cs_tactics::subgoal::Stretching;
use driver::{judge, leader_kind, world};
use std::cell::RefCell;

/// A position (the second shortest of the held lines over two own moves) where no stretch of ONE own move settles and one of two does.
const TWO_AWAY: &str = "8/8/8/4K3/4R3/8/8/1k6 w - - 0 1";

/// The walk's root at `fen`, the stretch asked from `first` own moves, the budget of positions `nodes`.
fn walk(fen: &str, first: u32, nodes: u64) -> Tree {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let mut mem = WorkingMemory::new();
    let (pics, asks) = picture_asks(&mut WorkingMemory::new(), &g, &st, &j, 0, leader, &s);
    let held = hold_picture(&pics, &asks, "drive", &mut mem).expect("a held picture");
    let cell = RefCell::new(Some(asks));
    let pictures = |m: &mut WorkingMemory, x: &<KernelGame as Game>::State| cell.borrow_mut().take().unwrap_or_else(|| picture_asks(m, &g, &st, &j, 0, leader, x).1);
    let make = |m: &mut WorkingMemory, x: &<KernelGame as Game>::State, left: u32| held_goal(m, &g, &st, &j, 0, leader, x, left, END_NODES, &held);
    let setup = Stretching { key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: None, gain_at: None };
    let lim = Limits { k: 3, stretch_depth: first, stretch_nodes: nodes, ..Limits::default() };
    plan_tree_stretch(&g, &st, &s, 0, Some(leader), Params { k: 3, read_nodes: lim.nodes, nodes: WALK_NODES }, &j, &|_| String::new(), &mut mem, &make, Some(&setup), lim)
}

/// Asked from one own move, nothing settles; the walk asks one wider and the stretch of two own moves settles: the same stretch as the one asked from two own moves at once, and the extra asking is counted.
#[test]
fn nothing_settles_at_one_so_it_is_asked_one_wider() {
    let (wide, direct) = (walk(TWO_AWAY, 1, Limits::default().stretch_nodes), walk(TWO_AWAY, 2, Limits::default().stretch_nodes));
    let (a, b) = (wide.root.settled.as_ref().expect("a stretch settled after the widening"), direct.root.settled.as_ref().expect("a stretch settled at two"));
    println!("OBS 79.100 widening {TWO_AWAY}: asked from 1: first {} own {} worst {} widened {} analyses {}; asked at 2: first {} own {} worst {} widened {} analyses {}", a.first, a.own_moves, a.worst, wide.totals.widened, wide.totals.analyses, b.first, b.own_moves, b.worst, direct.totals.widened, direct.totals.analyses);
    assert_eq!((&a.first, a.own_moves, &a.worst), (&b.first, b.own_moves, &b.worst), "widened to two is the stretch asked at two");
    assert_eq!(wide.totals.widened, 1, "one extra asking, one own move wider");
    assert_eq!(direct.totals.widened, 0, "a stretch that settles at the first asking is not asked again");
    assert!(wide.root.leaf.is_none());
}

/// Where the budget of positions ends the reading, the walk does not ask wider (the same budget would be spent again) and the leaf is a NO PLAN of the one asking.
#[test]
fn a_spent_budget_is_not_widened() {
    let t = walk(TWO_AWAY, 1, 3);
    println!("OBS 79.100 budget of 3 positions: widened {} leaf {:?}", t.totals.widened, t.root.leaf);
    assert_eq!(t.totals.widened, 0);
    assert!(t.root.leaf.as_deref().is_some_and(|l| l.starts_with("NO PLAN")) || t.root.settled.is_none());
}
