//! PLAN 79.77 STEP 3 (SYSTEM_SPEC 11 blocks "The number that must fall is the distance to the nearest imagined end" and "THE ANALYSIS CORE, ONE DESIGN", table row "The walk down a line"; ledger rows 84, 81): THE WALK SEES A LOOP OF TWO POSITIONS. The position after our step is a visit of the line as well as the one before it; where the first step of the plan brings the line round to a position met before, the next best way is asked and the same step is not played again. This file names the game (a driver of the tests). Loose, as the phase allows.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::goal_at;
use cs_tactics::plantree::{plan_tree_with, Deciding, Params};
use cs_tactics::subgoal::change_of;
use driver::{judge, leader_kind, world};

#[test]
fn a_line_that_comes_round_asks_the_next_best_step() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    let s = KernelGame::from_fen("chess", "7k/8/8/8/8/3Q4/8/R3K3 w - - 0 1").unwrap().initial();
    let side = g.turn(&s);
    let make = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State, left: u32| goal_at(m, &g, &st, &j, side, leader, x, left, 200_000);
    let p = Params { k: 3, read_nodes: 4000, nodes: 1 };
    let mut mem = WorkingMemory::new();
    let (worth_, gv_, rp_) = driver::deciding_parts(&g, "chess", leader, 3);
    let deciding = Deciding { worth: &worth_, given: &gv_, roots: rp_ };
    let t1 = plan_tree_with(&g, &st, &s, side, Some(leader), p, &j, &|_| String::new(), &mut mem, &make, &deciding);
    let first = t1.root.step_name.clone().expect("a first step");
    let v = t1.root.step_visit.clone().expect("the visit of the position after our step");
    // the line is played: our step is a step of the memory and the position after it a visit
    let m = g.find_move(&s, &first).unwrap();
    let s1 = g.apply(&s, &m);
    mem.step(change_of(&g, &st, &s, &s1));
    mem.visit(v);
    // the same two positions coming round: the walk is asked at the same position again; the same step comes round, the next best is taken (or the line ends with the loop said)
    let (worth_, gv_, rp_) = driver::deciding_parts(&g, "chess", leader, 3);
    let deciding = Deciding { worth: &worth_, given: &gv_, roots: rp_ };
    let t2 = plan_tree_with(&g, &st, &s, side, Some(leader), p, &j, &|_| String::new(), &mut mem, &make, &deciding);
    println!("OBS 79.77 3 first step {first}; asked again with the position after it met: step {:?}, leaf {:?}, spirals {:?}", t2.root.step_name, t2.root.leaf, t2.root.spirals);
    assert!(!t2.root.spirals.is_empty(), "the memory says the first step comes round");
    assert!(t2.root.step_name.as_deref() != Some(first.as_str()), "the same step is not played again");
}
