//! PLAN 79.81 (SYSTEM_SPEC 11 blocks "all open defects in one heap" (the stop), "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 71, 79, 83, 85). Tests of the piece only. This file names the game and its units (a test source, not a layer crate).
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::{held_goal, hold_picture, picture_asks};
use cs_tactics::limits::{Limits, END_NODES};
use cs_tactics::subgoal::{analyse, Analysis, Stretching, HOPEFUL_PRIORITY};
use driver::{judge, leader_kind, world};
use std::cell::RefCell;

/// The position the line comes to after the first step and the reply of the corner start.
const SECOND: &str = "7K/8/8/2k5/R7/8/8/8 w - - 0 1";

fn ask(fen: &str) -> Analysis {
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
    // PLAN 79.100 (3): asked as the walk asks, with the default of every limit (the weight of a line on): the walk keeps the best stretch it settles, so the order of the reading no longer chooses and nothing here forces the weight off
    let lim = Limits { k: 3, nodes: 500, ..Limits::default() };
    analyse(&g, &st, &s, 0, &[goal], &HOPEFUL_PRIORITY, &j, lim, &mut mem, Some(&setup))
}

/// STEP 1: on the position after the first step of the corner start the heap opens fewer items than on main (322 there, counted by the same print before the change: OBS below), and the root's answer and its first step are the same (the drop, step 63 to 55, two own moves).
#[test]
fn the_reading_stops_when_the_root_has_its_answer() {
    const OPENINGS_ON_MAIN: usize = 322;
    let a = ask(SECOND);
    let defects = a.log.iter().filter(|l| matches!(l.what, cs_tactics::subgoal::Opening::Defect(_))).count();
    println!("OBS 79.81 stop {SECOND}: openings on main {OPENINGS_ON_MAIN}, now {} ({} defects); left in heap {}, stopped {}; verdict {:?}", a.log.len(), defects, a.left_in_heap, a.stats.stopped, a.shown[0].verdict);
    // PLAN 79.100 (follow-up): the count "fewer openings than on main" tested the stop at the FIRST settled stretch, which plan 79.100 removes by design (the walk keeps reading and takes the best settled stretch by `order_key`), so the count is no longer held; what is held now is that the stretch chosen is the best by `order_key` among those settled (listed in `Found::compared`, the chosen one first and alone marked), and the openings are printed above.
    let Some(Some(cs_tactics::subgoal::Drop::Found(f))) = a.stretches.first() else { panic!("a stretch was settled") };
    assert!(!f.compared.is_empty() && f.compared[0].chosen && f.compared.iter().filter(|c| c.chosen).count() == 1, "the chosen stretch is the first of those compared");
    assert!(f.compared.windows(2).all(|w| (&w[0].worst, w[0].own_moves, w[0].rules) <= (&w[1].worst, w[1].own_moves, w[1].rules)), "the chosen stretch is the best by order_key");
    // 79.100 READ: `stopped > 0` and `left_in_heap > 0` held the same stop at the first settled stretch; since plan 79.100 a stretch that is not forced is read to its end within its budget (here: stopped 0, left 0, printed above), so the two are no longer held. The answer below is held as it was.
    // PLAN 79.82: the first step was (63, 55) on main; the end picture is now read with the place beyond the target closed by the run-on of the bearer also where another unit bears on it now, so the picture the stretch is held toward differs and the king's step is the diagonal one (nearer the other leader by the board's own distance); the drop is of the same two own moves
    assert_eq!(a.shown[0].verdict, cs_tactics::subgoal::Verdict::Drop { first: (63, 54), own_moves: 2 }, "the answer is the one of 79.82 (see the note above)");
    assert_eq!(a.plan.as_ref().map(|p| (p.steps[0].from, p.steps[0].to)), Some((63, 54)));
}

/// The corner start itself, where the answer is one own move: the stop does not change it.
#[test]
fn a_one_move_answer_is_the_same() {
    let a = ask("7K/8/8/3k4/8/8/8/R7 w - - 0 1");
    // PLAN 79.100 (3): the walk keeps the best of the stretches it settles (`order_key`: the lower worst value, then the fewer own moves, then the earlier first step in the rules' moves). Two settled stretches stand here, both of ONE own move and both with worst value (8, 3) (the OBS print of 2026-12-06): the first step (0, 3) (a1 to a4, toward the picture f8: the first to settle on main) and (0, 16) (a1 to c1, toward the picture h6). They are equal in the first two keys; the rules list the step (0, 16) at place 1 of their moves and (0, 3) at place 9, so the third key takes (0, 16). The answer is still a drop of one own move.
    assert_eq!(a.shown[0].verdict, cs_tactics::subgoal::Verdict::Drop { first: (0, 16), own_moves: 1 });
}
