//! PLAN 79.74 PARTS B, C (SYSTEM_SPEC 11 blocks "THE ANALYSIS CORE, ONE DESIGN", "One tree and not a second planner; a working memory"; ledger rows 77 to 82; piece: tactical reasoner). This file may name the game; the layers do not.
//! THE FIXTURE OF THE DAY: a goal that is no because a unit of the other side stands on a place; the other side then moves that unit; the goal comes back through the entries that fell, and the count of entries read again
//! is printed beside the count a fresh analysis makes. Loose: one position, counts printed as OBS lines. Untested (debt): the two-step means are not kept in the memory; a line deeper than two plies; the verdict entries' marks.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::Lit;
use cs_rep::working::WorkingMemory;
use cs_tactics::analysis::change_of;
use cs_tactics::subgoal::{expand_ends, FewestOwnMoves, Goal, Limits, Mode};
use driver::{judge, world};

/// Three units of ours could stand on e5: a rook whose rank is shut by a black pawn, two bishops whose diagonals are shut by pawns of our own. One own move is allowed: every means has a defect that needs more.
const POS: &str = "7k/8/7p/R1p5/5P2/2P3B1/1B6/6K1 w - - 0 1";

fn place(g: &KernelGame, name: &str) -> u16 { g.place_names().iter().position(|p| p == name).expect("a place") as u16 }

fn play(g: &KernelGame, s: &<KernelGame as Game>::State, from: &str, to: &str) -> <KernelGame as Game>::State {
    let s = if g.mover(s).is_some() { s.clone() } else { g.pass(s).unwrap() };
    let m = g.find_step(&s, place(g, from), place(g, to)).expect("a legal step");
    g.apply(&s, &m)
}

#[test]
fn the_goal_comes_back_through_the_entries_that_fell_and_the_reread_count_is_beside_a_fresh_analysis() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let s0 = KernelGame::from_fen("chess", POS).unwrap().initial();
    // two goals in the one analysis: the first is shut by the black pawn, the second is a bishop's step that the pawn's move does not touch
    let goal = Goal::new(0, Lit::pos("unit", &["white", "?k", "e5"]));
    let other = Goal::new(0, Lit::pos("unit", &["white", "bishop", "f2"]));
    let lim = Limits { k: 1, nodes: 5000 };
    let mut mem = WorkingMemory::new();
    let f0 = expand_ends(&g, &st, &s0, &[vec![goal.clone()], vec![other.clone()]], Mode::BestFirst, &FewestOwnMoves, &j, lim, &mut mem);
    let v0 = f0.ends[0][0].verdict.clone();
    println!("OBS 79.74 B before: a unit of ours on e5 in one own move: {} ({:?}); entries held {}; read: {:?}", v0.word(), v0.cost(), mem.len(), f0.read);
    // our move (the king steps, nothing the goal reads), then the other side moves the pawn off the rank
    let s1 = play(&g, &s0, "g1", "g2");
    let s2 = play(&g, &s1, "c5", "c4");
    mem.step(change_of(&g, &st, &s0, &s1));
    let after_ours = mem.marked_ids().len();
    mem.step(change_of(&g, &st, &s1, &s2));
    let marked = mem.marked_ids();
    let by = |kind: &str| marked.iter().filter(|id| mem.get(**id).is_some_and(|e| e.kind == kind)).count();
    println!("OBS 79.74 C after our step {after_ours} entries marked; after the other side's step {} marked (goal {}, means {}, defect {}, verdict {}) of {} held", marked.len(), by("goal"), by("means"), by("defect"), by("verdict"), mem.len());
    let f2 = expand_ends(&g, &st, &s2, &[vec![goal.clone()], vec![other.clone()]], Mode::BestFirst, &FewestOwnMoves, &j, lim, &mut mem);
    let mut fresh = WorkingMemory::new();
    let f3 = expand_ends(&g, &st, &s2, &[vec![goal.clone()], vec![other.clone()]], Mode::BestFirst, &FewestOwnMoves, &j, lim, &mut fresh);
    println!("OBS 79.74 C after: verdict with the memory {} ({:?}), fresh {} ({:?})", f2.ends[0][0].verdict.word(), f2.ends[0][0].verdict.cost(), f3.ends[0][0].verdict.word(), f3.ends[0][0].verdict.cost());
    println!("OBS 79.74 C the second goal: with the memory {} ({:?}), fresh {} ({:?})", f2.ends[1][0].verdict.word(), f2.ends[1][0].verdict.cost(), f3.ends[1][0].verdict.word(), f3.ends[1][0].verdict.cost());
    println!("OBS 79.74 C read again with the memory: {:?}", f2.read);
    println!("OBS 79.74 C read by a fresh analysis:   {:?}", f3.read);
    assert_eq!(f2.ends[0][0].verdict, f3.ends[0][0].verdict, "the same verdict with and without the memory");
    assert_eq!(f2.ends[1][0].verdict, f3.ends[1][0].verdict);
    assert_ne!(f0.ends[0][0].verdict, f2.ends[0][0].verdict, "the goal changed with the pawn's move");
    assert!(f2.read.means_read < f3.read.means_read, "fewer means read again than a fresh analysis reads");
}
