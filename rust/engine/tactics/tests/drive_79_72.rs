//! PLAN 79.72 PARTS D to F (SYSTEM_SPEC 11 blocks "Driving a unit is a goal over its region", "The progress of a subgoal is read from the form of the goal", "Layers 0 and 2 opened for two small additions"; ledger rows 74, 75, 76; piece: tactical reasoner). This file names the game and its units
//! (a driver of the tests, not a layer crate).
//! (D) the region of several kinds of unit, printed and compared with the board read by hand.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::region::{region, step_distance};
use driver::{judge, world};

fn names(g: &KernelGame, v: &[u16]) -> Vec<String> { let p = g.place_names(); let mut o: Vec<String> = v.iter().map(|&x| p[x as usize].clone()).collect(); o.sort(); o }
fn at(g: &KernelGame, n: &str) -> u16 { g.place_names().iter().position(|p| p == n).unwrap() as u16 }

/// The region of the unit on `place` at the position, as place names.
fn reg(text: &str, place: &str, steps: u32) -> Vec<String> {
    let (g, _) = world("chess");
    let j = judge("chess");
    let s = KernelGame::from_fen("chess", text).unwrap().initial();
    let r = region(&g, &s, at(&g, place), steps, &j);
    println!("OBS 79.72 D region of the unit on {place} at {text}, {steps} step(s): {} places {:?}", r.len(), names(&g, &r));
    names(&g, &r)
}

const POS_B: &str = "8/8/8/3k4/R7/8/8/4K3 b - - 0 1";
const POS_W: &str = "8/8/8/3k4/R7/8/8/4K3 w - - 0 1";

#[test]
fn d_the_region_of_the_leader_leaves_out_the_places_the_other_side_bears_on() {
    // the lone leader on d5: the rook on a4 bears on the whole fourth line; the five places above and beside it are its region
    assert_eq!(reg(POS_B, "d5", 1), vec!["c5", "c6", "d6", "e5", "e6"]);
    // two steps: from there it goes on; every place stays off the fourth line or beyond the leader's reach of the rook
    let two = reg(POS_B, "d5", 2);
    assert!(two.len() > 5 && !two.iter().any(|p| p.ends_with('4')));
}

#[test]
fn d_the_region_of_a_long_moving_unit_stops_where_the_other_side_wins_the_exchange() {
    let r = reg(POS_W, "a4", 1);
    // the places next to the other leader on the fourth line are lost, the rest of the line and the file are not
    for p in ["c4", "d4", "e4"] { assert!(!r.contains(&p.to_string()), "{p} is borne on by the other leader: lost"); }
    for p in ["b4", "f4", "g4", "h4", "a1", "a8"] { assert!(r.contains(&p.to_string()), "{p} is safe for the rook"); }
}

#[test]
fn d_regions_of_other_kinds_are_read_the_same_way() {
    // a bishop, a knight and a queen on the same board: only the rules' answers are used
    let b = reg("8/8/8/3k4/8/8/P7/B3K3 w - - 0 1", "a1", 1);
    assert!(b.contains(&"b2".to_string()) && b.contains(&"c3".to_string()) && !b.contains(&"d4".to_string()) && !b.contains(&"e5".to_string()), "the bishop is lost on the places next to the other leader that nothing of ours guards: {b:?}");
    let n = reg("8/6k1/8/8/8/2N5/8/4K3 w - - 0 1", "c3", 1);
    assert!(n.len() >= 6, "a knight in the open has most of its eight places: {n:?}");
    let q = reg("8/6k1/8/8/8/8/2Q5/4K3 w - - 0 1", "c2", 1);
    assert!(q.len() > 10);
    let (g, _) = world("chess");
    let s = KernelGame::from_fen("chess", POS_B).unwrap().initial();
    let d = step_distance(&g, &s, at(&g, "d5"), &[at(&g, "d8")]);
    println!("OBS 79.72 D distance of the unit steps from d8: d6 {:?}, h1 {:?}", d[at(&g, "d6") as usize], d[at(&g, "h1") as usize]);
    assert_eq!(d[at(&g, "d6") as usize], Some(2));
}
