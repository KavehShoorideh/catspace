//! PLAN 79.77 STEP 1 (SYSTEM_SPEC 11 block "The number that must fall is the distance to the nearest imagined end"; ledger rows 84, 83): the pictures and their distance in moves. This file names the game and its units (a driver of the tests, not a layer crate). Loose, as the phase allows.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::drive::{driven, picture_far, pictures};
use driver::{judge, leader_kind, world};

/// The least total over the pictures of a position, and the picture.
fn nearest(g: &KernelGame, st: &cs_tactics::sheet::base_graph::Static, s: &<KernelGame as Game>::State) -> Option<(u32, u32, u32, String)> {
    let j = judge("chess");
    let leader = leader_kind(g, "chess");
    let d = driven(g, &j, 0, leader, s)?;
    let places = g.place_names();
    pictures(&mut cs_rep::working::WorkingMemory::new(), g, st, &j, 0, leader, s).iter().filter_map(|p| picture_far(&mut cs_rep::working::WorkingMemory::new(), g, st, &j, 0, leader, p, s, &d).map(|f| (f.total, f.ours, f.farthest, places[p.place as usize].clone()))).min()
}

fn after(g: &KernelGame, s: &<KernelGame as Game>::State, from: &str, to: &str) -> <KernelGame as Game>::State {
    let pl = g.place_names();
    let (f, t) = (pl.iter().position(|p| p == from).unwrap() as u16, pl.iter().position(|p| p == to).unwrap() as u16);
    g.apply(s, &g.find_step(s, f, t).expect("a legal step"))
}

/// The corner start of the long-moving unit: the moves that shut the other leader in lower the distance to the nearest picture; the far bearing move of 79.76 does not; the total is the sum of its two parts.
#[test]
fn the_shutting_moves_lower_the_total_and_the_far_bearing_move_does_not() {
    let (g, st) = world("chess");
    let s = KernelGame::from_fen("chess", "7K/8/8/3k4/8/8/8/R7 w - - 0 1").unwrap().initial();
    let n0 = nearest(&g, &st, &s).expect("a picture has a distance");
    assert_eq!(n0.0, n0.1 + n0.2);
    let rank = nearest(&g, &st, &after(&g, &s, "a1", "a4")).expect("a distance");
    let file = nearest(&g, &st, &after(&g, &s, "a1", "c1")).expect("a distance");
    let far = nearest(&g, &st, &after(&g, &s, "a1", "a5")).expect("a distance");
    println!("OBS 79.77 test: nearest total at the start {}, after the line shut on the fourth rank {}, on the third file from the left {}, after the far bearing move {}", n0.0, rank.0, file.0, far.0);
    assert!(rank.0 < n0.0, "a move that shuts the leader in lowers the total");
    assert!(file.0 < n0.0, "a move that shuts the leader in lowers the total");
    assert!(far.0 >= n0.0, "a move that bears from afar lowers nothing");
}
