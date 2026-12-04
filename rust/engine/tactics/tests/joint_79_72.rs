//! PLAN 79.72 (SYSTEM_SPEC 11 blocks "Driving a unit is a goal over its region", "The progress of a subgoal is read from the form of the goal"; ledger rows 74, 75, 76; piece: tactical reasoner). This file names the game and its units (a driver of the tests, not a layer crate).
//! (C) a step onto a place the other side bears on is not refused: the defect is handed to the tree's removal and the removal's steps join the plan.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::Lit;
use cs_tactics::joint::joint_plans;
use cs_tactics::subgoal::{play_plan, Goal};
use driver::{judge, world};

/// A knight can reach the only stop from which it bears on the target; a bishop of the other side bears on that stop and nothing of ours does yet: the stop is lost by the exchange. A rook of ours can come to bear on the stop first.
const LOST_STOP: &str = "7k/1b6/8/4p3/8/2N5/8/R5K1 w - - 0 1";

#[test]
fn c_a_step_onto_a_place_the_other_side_bears_on_is_planned_with_a_second_bearer_first() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let s = KernelGame::from_fen("chess", LOST_STOP).unwrap().initial();
    let asker = g.turn(&s);
    let lacks = vec![Goal::new(asker, Lit::pos("bear", &[g.roles()[asker].as_str(), "?k0", "?p0", "e7"]))];
    let out = joint_plans(&g, &st, &s, asker, &lacks, &[], &[], &j, 3, 8, 20_000);
    println!("OBS 79.72 C: {} assignments, {} plans, refused: {:?}", out.assignments, out.plans.len(), out.rejected.iter().map(|r| r.why.clone()).collect::<Vec<_>>());
    let p = out.plans.first().expect("a joint plan with a removal");
    for (i, st) in p.steps.iter().enumerate() { println!("OBS 79.72 C step {}: {} removes {:?} met {:?}", i + 1, st.name, st.removes.as_ref().map(|r| r.1.word()), st.met.iter().map(|m| m.0.word()).collect::<Vec<_>>()); }
    assert_eq!(p.steps.len(), 2, "the second bearer first, then the stop");
    assert!(p.steps[0].removes.is_some(), "the first step is a removal of the lost stop");
    assert!(p.steps[1].removes.is_none());
    let steps: Vec<(u16, u16)> = p.steps.iter().map(|x| (x.from, x.to)).collect();
    assert!(play_plan(&g, &s, asker, &steps).is_some(), "every step playable on the board the ones before it leave");
    assert_eq!(p.cost, 2);
}
