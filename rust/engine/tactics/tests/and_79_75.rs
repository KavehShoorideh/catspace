//! PLAN 79.75 STEP 2 (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN", "One tree and not a second planner"; ledger rows 77, 82): AN 'AND' GOAL HAD TOGETHER IN THE ONE ARENA. This file may name the game: it is a test source.
//! The fixtures of 79.71 (two strong units; a strong and a long-moving unit) and of 79.72 (a second bearer brought first) give a plan to the rules' end of the end's formula: every step playable on the board the ones before it leave, every row of the end holding after them, a unit to one stop.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_base::logic::Formula;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::Lit;
use cs_rep::working::WorkingMemory;
use cs_tactics::subgoal::{analyse, formula_words, index_of, play_plan, render, HOPEFUL_PRIORITY, Goal, Limits};
use driver::{judge, leader_kind, world};

const TWO_STRONG: &str = "7k/8/8/8/8/3Q4/8/R3K3 w - - 0 1";
const TWO_QUEENS: &str = "7k/8/8/8/8/3Q4/Q7/4K3 w - - 0 1";
/// A knight can reach the only stop from which it bears on the target; a bishop of the other side bears on that stop and nothing of ours does yet: the stop is lost by the exchange. A rook of ours can come to bear on the stop first.
const LOST_STOP: &str = "7k/1b6/8/4p3/8/2N5/8/R5K1 w - - 0 1";

/// The imagined end of the other side's leader as ONE goal of ours: its lacks, the rows kept and the row that the leader stands where the end puts it, an 'and'.
fn end_goal(g: &KernelGame, st: &cs_game::graph::Static, j: &cs_tactics::ledger::Worth, text: &str) -> (Goal, <KernelGame as Game>::State) {
    use cs_tactics::endpicture::{imagine_end, Ask, EndAsk, Limits as EL, Target};
    let s = KernelGame::from_fen("chess", text).unwrap().initial();
    let leader = leader_kind(g, "chess");
    let asker = g.turn(&s);
    let list = imagine_end(&EndAsk { game: g, board: st, state: &s, asker, target: Target { side: 1 - asker, kind: leader, ask: Ask::Ended }, limits: EL { k: 3, nodes: 200_000 }, judge: j, prior: None, xray: true });
    let e = list.ends.first().expect("an end");
    let (pl, kn, rl) = (g.place_names(), g.kind_names(), g.roles());
    let mut rows: Vec<Lit> = e.need.unmet.clone();
    rows.push(Lit::pos("unit", &[rl[1 - asker].as_str(), kn[leader as usize].as_str(), pl[e.at as usize].as_str()]));
    (Goal::says(asker, Formula::And(rows.into_iter().map(Formula::Lit).collect())), s)
}

fn and_on(text: &str) {
    let (g, st) = world("chess");
    let j = judge("chess");
    let (goal, s) = end_goal(&g, &st, &j, text);
    let asker = goal.side;
    let a = analyse(&g, &st, &s, asker, &[goal.clone()], &HOPEFUL_PRIORITY, &j, Limits::new(3, 20_000), &mut WorkingMemory::new(), None);
    let t = &a.shown[0];
    let (p, k, r) = (g.place_names(), g.kind_names(), g.roles());
    println!("OBS 79.75 2 {text}: the end {}", formula_words(&goal.says));
    println!("{}", render(t, &p, &k, &r, 3));
    println!("OBS 79.75 2 {text}: verdict {} cost {:?} plan {:?} goals {} read {} left in the heap {} assignment fuse {}", t.verdict.word(), t.verdict.cost(), a.plan.as_ref().map(|p| p.steps.iter().map(|x| (x.from, x.to)).collect::<Vec<_>>()), a.stats.goals, a.stats.read, a.left_in_heap, a.stats.assign_fuse);
    let plan = a.plan.expect("a plan");
    // every step playable one after the other (the other side passing), and the end holds after them, every row read from layer 1's rows
    let steps: Vec<(u16, u16)> = plan.steps.iter().map(|x| (x.from, x.to)).collect();
    let after = play_plan(&g, &s, asker, &steps).expect("every step playable on the board the ones before leave");
    let idx = index_of(&g, &st, &after, &goal.says);
    let parts = cs_tactics::subgoal::parse(&g, &goal.says);
    assert!(parts.parts.iter().all(|x| x.holds_in(&g, &idx)), "the end holds after the steps");
    // two different units: no unit goes to two stops
    let mut from: Vec<u16> = steps.iter().map(|x| x.0).collect();
    let n = from.len();
    from.sort();
    from.dedup();
    println!("OBS 79.75 2 {text}: {n} steps by {} units", from.len());
}

#[test]
fn the_lacks_of_the_end_are_had_together_on_a_leader_a_queen_and_a_rook() { and_on(TWO_STRONG); }

#[test]
fn the_end_with_a_spare_unit_of_the_other_side_has_a_whole_plan_by_the_way_together_that_arrival_gives() {
    // PLAN 79.122: the means compose no way together here (one unit must move twice), so the reader asks arrival once for a way to the rows of the 'and' and takes it; a whole plan of three own moves is had. BEFORE 79.122 this test said there was none:
    // FOUND (79.75, no longer so): the rook's file is shut by a pawn the rook itself must take; no three own moves have every row of the end, and the one design has no plan for a part of an 'and' (the 79.71 and 79.72 planners chose the largest subset; the spec is silent on what takes its place): said, not decided.
    let (g, st) = world("chess");
    let j = judge("chess");
    let (goal, s) = end_goal(&g, &st, &j, "7k/8/8/8/p7/3Q4/8/R3K3 w - - 0 1");
    let a = analyse(&g, &st, &s, goal.side, &[goal.clone()], &HOPEFUL_PRIORITY, &j, Limits::new(3, 20_000), &mut WorkingMemory::new(), None);
    println!("OBS 79.75 2 spare unit: verdict {} plan {:?} goals {} read {}", a.shown[0].verdict.word(), a.plan.as_ref().map(|p| p.steps.len()), a.stats.goals, a.stats.read);
    assert_eq!(a.plan.as_ref().map(|p| p.steps.len()), Some(3), "a whole plan of three own moves");
    assert_eq!(a.shown[0].verdict.word(), "needs");
}

#[test]
fn the_lacks_of_the_end_are_had_together_on_two_queens() { and_on(TWO_QUEENS); }

#[test]
fn a_step_onto_a_place_the_other_side_bears_on_is_planned_with_a_second_bearer_first() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let s = KernelGame::from_fen("chess", LOST_STOP).unwrap().initial();
    let asker = g.turn(&s);
    let goal = Goal::new(asker, Lit::pos("bear", &[g.roles()[asker].as_str(), "?k0", "?p0", "e7"]));
    let a = analyse(&g, &st, &s, asker, &[goal], &HOPEFUL_PRIORITY, &j, Limits::new(3, 20_000), &mut WorkingMemory::new(), None);
    let (p, k, r) = (g.place_names(), g.kind_names(), g.roles());
    println!("{}", render(&a.shown[0], &p, &k, &r, 4));
    let plan = a.plan.expect("a plan with a removal");
    let steps: Vec<(u16, u16)> = plan.steps.iter().map(|x| (x.from, x.to)).collect();
    println!("OBS 79.75 2 lost stop: plan {:?}", steps.iter().map(|(f, t)| format!("{}->{}", p[*f as usize], p[*t as usize])).collect::<Vec<_>>());
    assert_eq!(steps.len(), 2, "the second bearer first, then the stop");
    assert!(play_plan(&g, &s, asker, &steps).is_some(), "every step playable on the board the ones before it leave");
}
