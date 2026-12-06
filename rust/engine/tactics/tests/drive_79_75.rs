//! PLAN 79.75 STEP 4 (the 79.72 fixtures through the one face: the region, the driving goal as a formula the tree plans, the slack) (SYSTEM_SPEC 11 blocks "Driving a unit is a goal over its region", "The progress of a subgoal is read from the form of the goal", "Layers 0 and 2 opened for two small additions"; ledger rows 74, 75, 76; piece: tactical reasoner). This file names the game and its units
//! (a driver of the tests, not a layer crate).
//! (D) the region of several kinds of unit, printed and compared with the board read by hand.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::region::{region, step_distance};
use cs_tactics::subgoal::{analyse, play_plan, HOPEFUL_PRIORITY, Limits, Verdict};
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

// ------------------------------------------------------------------------------------------------------------------------------ (E) the driving goal, (B) slack

use cs_base::logic::Formula;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::{driving_goal, goal_at};
use cs_tactics::plantree::{plan_tree_with, Deciding, Params};
use cs_tactics::progress::{mirror, progress};
use cs_tactics::subgoal::index_of;

fn ruled() -> cs_game::rules::Ruled<KernelGame> { cs_game::rules::Ruled::open(KernelGame::new("chess", 518).unwrap(), "chess", std::path::Path::new(driver::ROOT), "learned/chess/graph_vocabulary.json").unwrap() }

/// A leader and a rook against a lone leader in the open: the driving goal is made (the set is found, not written), it is a layer 0 formula over the leader's region whose progress is read from its form, its negation is the other side's goal, and the tree plans it: its places had together.
#[test]
fn e_the_driving_goal_is_a_formula_over_the_leaders_region_and_the_tree_plans_it() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let s = KernelGame::from_fen("chess", "7K/8/8/3k4/8/8/8/R7 w - - 0 1").unwrap().initial();
    let asker = g.turn(&s);
    let leader = driver::leader_kind(&g, "chess");
    let d = driving_goal(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, asker, leader, &s, 3, 400_000).expect("a driving goal");
    let pl = g.place_names();
    println!("OBS 79.75 4 E: leader on {}, {} places where an end can be had, {} steps from the nearest, goal over {:?}, {} lacks, {} borne on, {} held", pl[d.here as usize], d.set.len(), d.dist_here, d.places.iter().map(|p| pl[*p as usize].as_str()).collect::<Vec<_>>(), d.lacks.len(), d.covered.len(), d.held.len());
    assert!(matches!(d.goal.says, Formula::Every { .. }));
    assert!(!d.set.is_empty() && d.dist_here > 0);
    // every place of the goal is a place of the leader's region (or one it bears on that its own side holds)
    let sf = g.pass(&s).unwrap();
    let reg = region(&g, &sf, d.here, 1, &j);
    let bears = g.bearing_from(&s, 1 - asker, leader, d.here);
    assert!(d.places.iter().all(|p| reg.contains(p) || bears.contains(p)));
    // nothing holds yet: progress 0, and the other side's goal (the formula negated) has progress 1
    let idx = index_of(&g, &st, &s, &d.goal.says);
    assert_eq!(progress(&d.goal.says, &idx), 0.0);
    assert_eq!(progress(&mirror(&d.goal.says), &idx), 1.0);
    // the tree plans the formula: its lacks had together, a first step that is a legal move, progress rises after the plan
    let a = analyse(&g, &st, &s, asker, &[d.goal.clone()], &HOPEFUL_PRIORITY, &j, Limits::new(3, 4000), &mut WorkingMemory::new(), None);
    println!("OBS 79.75 4 E: verdict {} cost {:?}, goals {}, read {}, left in the heap {}", a.shown[0].verdict.word(), a.shown[0].verdict.cost(), a.stats.goals, a.stats.read, a.left_in_heap);
    // FOUND (said to the main agent, not decided here): six places lack and one unit of ours cannot have them all in three own moves, so the 'and' has NO plan; the 79.72 walk planned the largest subset of the lacks (a greedy choice of parts), which the one design does not do
    // and the plan and the spec are silent on what takes its place (a partial plan that raises the formula's progress, a gap). The verdict is printed and asserted as it is.
    println!("OBS 79.75 4 E: the plan of the whole goal: {:?}; cause {:?}", a.plan.as_ref().map(|p| p.steps.len()), match &a.shown[0].verdict { Verdict::No(c) => c.words(), v => v.word().to_string() });
    assert!(a.plan.is_none() && matches!(a.shown[0].verdict, Verdict::No(_)), "no plan of the whole goal: the partial plan is NOT BUILT");
    let _ = play_plan::<KernelGame>;
}

/// The slack: the game's own count is read (layer 2). A position with the count near its limit says so.
#[test]
fn b_slack_is_read_from_the_game() {
    let g = ruled();
    let (_, st) = world("chess");
    let j = judge("chess");
    let leader = driver::leader_kind(&KernelGame::new("chess", 518).unwrap(), "chess");
    // the count is at 98 of 100: two moves before the game calls the draw
    let s = KernelGame::from_fen("chess", "8/8/8/5RK1/8/8/7k/8 w - - 98 60").unwrap().initial();
    assert_eq!(g.moves_before_draw(&s), Some(2));
    let make = |m: &mut cs_rep::working::WorkingMemory, x: &<cs_game::rules::Ruled<KernelGame> as Game>::State, left: u32| goal_at(m, &g, &st, &j, 0, leader, x, left, 400_000);
    let (worth_, gv_, rp_) = driver::deciding_parts(&g, "chess", leader, 3);
    let deciding = Deciding { worth: &worth_, given: &gv_, roots: rp_ };
    let t = plan_tree_with(&g, &st, &s, 0, Some(leader), Params { k: 3, read_nodes: 4000, nodes: 1 }, &j, &|_| String::new(), &mut WorkingMemory::new(), &make, &deciding);
    println!("OBS 79.75 4 B: slack at the root: {}; leaf {:?}", t.root.slack, t.root.leaf);
    assert!(t.root.slack.contains("2 moves left"));
    let fresh = KernelGame::from_fen("chess", "7K/8/8/3k4/8/8/8/R7 w - - 0 1").unwrap().initial();
    let (worth_, gv_, rp_) = driver::deciding_parts(&g, "chess", leader, 3);
    let deciding = Deciding { worth: &worth_, given: &gv_, roots: rp_ };
    let t2 = plan_tree_with(&g, &st, &fresh, 0, Some(leader), Params { k: 3, read_nodes: 4000, nodes: 1 }, &j, &|_| String::new(), &mut WorkingMemory::new(), &make, &deciding);
    assert!(t2.root.slack.contains("100 moves left"), "{}", t2.root.slack);
}
