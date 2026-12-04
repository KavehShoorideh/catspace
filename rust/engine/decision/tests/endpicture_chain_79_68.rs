//! PLAN 79.68 PART F (SYSTEM_SPEC 11 block "An imagination layer: the leader imagined in its most likely end"; ledger rows 68, 67, 66, 65; piece: tactical reasoner): THE TEST OF THE CHAIN OF IMAGINED GOALS, loose (development mode). This file may name the game.
//! One start of the smallest set that the chain reaches (the leader already near an edge) and one it does not (the leader in the open, rook): the chain ends in the rules' end in the first, and says STUCK with its picture in the second. The rate over many starts is the print driver's
//! (examples/endpicture_chain_print.rs), a measure and not a test.
#[path = "../../tactics/examples/endpicture_print.rs"]
mod driver;
use cs_decision::decide;
use cs_game::kernel::KernelGame;
use cs_game::Game;
use cs_tactics::endchain::{run_chain, ChainParams, Stop};
use cs_tactics::endpicture::{Ask, Limits, Target};
use driver::{judge, leader_kind, world};

fn chain(fen: &str, k: u32) -> cs_tactics::endchain::Chain<<KernelGame as Game>::State> {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let p = ChainParams { limits: Limits { k, nodes: 400_000 }, ask_nodes: 5_000, ask_depth: 4, max_moves: 20, target: Target { side: 1, kind: leader, ask: Ask::Ended }, xray: true };
    let mut reply = |gg: &KernelGame, s: &<KernelGame as Game>::State| decide(gg, s, 0.05, &j, false).map(|c| c.mv);
    run_chain(&g, &st, &s, 0, &p, &j, &mut reply)
}

#[test]
fn the_chain_reaches_the_end_where_the_leader_is_at_an_edge_and_says_stuck_where_it_does_not() {
    let c = chain("8/3Q4/8/8/8/k7/8/4K3 w - - 0 1", 3);
    println!("OBS 79.68 F test: the queen start: {:?} after {} moves of the asker", c.stop, c.steps.len());
    assert_eq!(c.stop, Stop::Ended);
    assert!(c.steps.len() <= 6);
    let c = chain("8/8/8/5RK1/8/8/7k/8 w - - 0 1", 3);
    println!("OBS 79.68 F test: the rook start: {:?} after {} moves of the asker; ends listed at the last step {}", c.stop, c.steps.len(), c.steps.last().map(|s| s.ends.len()).unwrap_or(0));
    assert_eq!(c.stop, Stop::Stuck, "no end within the moves asked: the chain stops and says so");
}
