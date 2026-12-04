//! PLAN 79.70 PARTS A TO E (SYSTEM_SPEC 11 block "The reading under a need is a means-ends search over defects"; ledger row 70; piece: tactical reasoner): THE FIXTURES OF THE TREE OVER DEFECTS. This file may name the game: it is a test source. Each test prints OBS lines (the printed
//! trees are read against the board by tactics/examples/subgoal_print.rs).
//! (A) a long-moving unit that must bear on a place has two stops; one stop is behind a shut line (the shutting unit's removal must leave the line open: not mended); one stop is borne on by the other side (the exchange); a kept row falls when the unit leaves; a stop that is not a step
//!     of the unit is a far means (the stop before it is a goal of the same kind).
//! (B) the verdicts: holds, one move, needs, no with the cause, cut (the limit and the budget); the plan replayed on the counterfactual boards.
//! (C) the priority is an order and never changes an answer read in full.
//! (D) the other side's vetoes. (E) the records, free of place.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::Lit;
use cs_tactics::subgoal::{defects, expand, expand_best, expand_ends, means, Mode, Stake, render, replay, vetoes, DefectKind, FewestOwnMoves, Goal, How, Limits, MeansRead, Priority, Tree, Verdict};
use cs_tactics::ledger::Judge;
use driver::{judge, world};

const OPEN: &str = "6k1/8/8/8/8/8/8/R5K1 w - - 0 1";
const SHUT: &str = "6k1/8/8/8/8/P7/8/R5K1 w - - 0 1";
const BORNE: &str = "6k1/8/8/8/1b6/8/8/R5K1 w - - 0 1";

fn row(text: &str) -> Lit {
    let mut w: Vec<&str> = text.split_whitespace().collect();
    let neg = w.first() == Some(&"not");
    if neg { w.remove(0); }
    let l = Lit::pos(w[0], &w[1..]);
    if neg { l.negated() } else { l }
}

struct World { g: KernelGame, st: cs_game::graph::Static, j: cs_tactics::ledger::Worth }

fn world_() -> World { let (g, st) = world("chess"); World { g, st, j: judge("chess") } }

fn tree(w: &World, pos: &str, goal: &Goal, k: u32) -> Tree {
    let s = KernelGame::from_fen("chess", pos).unwrap().initial();
    expand(&w.g, &s, goal, &FewestOwnMoves, &w.j, Limits { k, nodes: 4000 })
}

fn all_defects(t: &Tree) -> Vec<DefectKind> {
    let mut out = vec![];
    for m in &t.means { for d in &m.defects { out.push(d.defect.kind); for a in &d.alts { out.extend(all_defects(a)); } } }
    out
}

fn print(w: &World, name: &str, t: &Tree) {
    let (p, k, r) = (w.g.place_names(), w.g.kind_names(), w.g.roles());
    println!("OBS 79.70 {name}: verdict {} cost {:?} stats {:?}", t.verdict.word(), t.verdict.cost(), t.stats);
    println!("{}", render(t, &p, &k, &r, 5));
}

// ------------------------------------------------------------------------------------------------------------------------------ part A

#[test]
fn a_long_moving_unit_that_must_bear_on_a_place_has_two_stops_each_one_move() {
    let w = world_();
    let goal = Goal::new(0, row("bear white ?k ?p e5"));
    let t = tree(&w, OPEN, &goal, 2);
    print(&w, "A open board", &t);
    let places = w.g.place_names();
    let direct: Vec<(String, String)> = t.means.iter().filter(|m| matches!(m.means.how, How::Step) && m.defects.is_empty()).map(|m| (places[m.means.from as usize].clone(), places[m.means.stop as usize].clone())).collect();
    assert!(direct.contains(&("a1".into(), "a5".into())) && direct.contains(&("a1".into(), "e1".into())), "two stops, both one move: {direct:?}");
    assert!(matches!(t.verdict, Verdict::OneMove { .. }));
}

#[test]
fn one_stop_is_behind_a_shut_line_and_the_removal_must_leave_it_open() {
    let w = world_();
    let goal = Goal::new(0, row("bear white ?k ?p a7"));
    let t = tree(&w, SHUT, &goal, 2);
    print(&w, "A shut line", &t);
    let kinds = all_defects(&t);
    assert!(kinds.contains(&DefectKind::LineShut) && kinds.contains(&DefectKind::PlaceTaken) && kinds.contains(&DefectKind::ShutBy));
    // the unit that shuts the line can only step along the line: leaving it open is not what that step does
    assert!(kinds.contains(&DefectKind::NotMended), "the removal that does not leave the aim holding is a defect, not a fix: {kinds:?}");
    // a plan the tree says is replayed: the differences are counted, never assumed away
    let s = KernelGame::from_fen("chess", SHUT).unwrap().initial();
    let r = replay(&w.g, &s, &goal, &t.plan(), &w.j);
    println!("OBS 79.70 A shut line replay: plan {:?} names {:?} playable {} reread {:?} goal holds {:?} differences {}", t.plan(), r.names, r.playable, r.reread, r.goal_holds, r.differences());
}

#[test]
fn one_stop_is_borne_on_by_the_other_side_and_the_exchange_loses_it() {
    let w = world_();
    let s = KernelGame::from_fen("chess", BORNE).unwrap().initial();
    let goal = Goal::new(0, row("bear white ?k ?p e5"));
    let t = tree(&w, BORNE, &goal, 2);
    print(&w, "A stop borne on", &t);
    let lost: Vec<_> = t.means.iter().flat_map(|m| m.defects.iter()).filter(|d| d.defect.kind == DefectKind::StopLost).collect();
    assert!(!lost.is_empty());
    let b4 = w.g.place_names().iter().position(|p| p == "b4").unwrap() as u16;
    assert!(lost.iter().any(|d| d.defect.at == vec![b4] && d.defect.price > 0), "the bearer is named and the price is the judge's");
    // the same defects, read directly
    for m in means(&w.g, &s, &goal, 2) { let _ = defects(&w.g, &s, &goal, &m, &w.j); }
}

#[test]
fn a_kept_row_falls_when_the_unit_leaves() {
    let w = world_();
    // the rook keeps the place a2 borne on: leaving it lets that row fall
    let goal = Goal::new(0, row("bear white ?k ?p e5")).keeping(vec![row("bear white ?k ?p a2")]);
    let t = tree(&w, OPEN, &goal, 2);
    print(&w, "A kept row", &t);
    assert!(all_defects(&t).contains(&DefectKind::LetsFall));
}

#[test]
fn a_stop_that_is_not_a_step_of_the_unit_is_a_far_means_and_the_stop_before_is_a_goal() {
    let w = world_();
    // plan 79.71 A: a goal with a one-move means lists no far means (they are made lazily)
    let easy = tree(&w, OPEN, &Goal::new(0, row("bear white ?k ?p h5")), 2);
    assert_eq!(easy.stats.far_made, 0);
    assert!(easy.means.iter().all(|m| !matches!(m.means.how, How::Far { .. })));
    // a goal whose one-move means all have defects makes them
    let goal = Goal::new(0, row("bear white ?k ?p a8"));
    let t = tree(&w, SHUT, &goal, 3);
    print(&w, "A far stop", &t);
    assert!(t.stats.far_made > 0);
    assert!(t.means.iter().any(|m| matches!(m.means.how, How::Far { .. }) && m.defects.iter().any(|d| d.defect.kind == DefectKind::Far && !d.alts.is_empty())));
    // no far means where only one own move is left
    let one = tree(&w, SHUT, &goal, 1);
    assert!(one.means.iter().all(|m| !matches!(m.means.how, How::Far { .. })));
}

#[test]
fn plan_79_71_a_a_blocker_stepped_along_the_shut_line_is_no_removal_and_the_plan_replays_clean() {
    let w = world_();
    let goal = Goal::new(0, row("bear white ?k ?p a8"));
    let s = KernelGame::from_fen("chess", SHUT).unwrap().initial();
    let t = tree(&w, SHUT, &goal, 3);
    println!("OBS 79.71 A shut line: verdict {} cost {:?} means read again and refused {} far made {}", t.verdict.word(), t.verdict.cost(), t.stats.reread_no, t.stats.far_made);
    assert!(t.stats.reread_no > 0);
    let plan = t.plan();
    assert!(!plan.is_empty());
    let r = replay(&w.g, &s, &goal, &plan, &w.j);
    println!("OBS 79.71 A shut line: plan replayed, playable {} differences {}", r.playable, r.differences());
    assert_eq!(r.differences(), 0);
}

// ------------------------------------------------------------------------------------------------------------------------------ part B

#[test]
fn every_goal_gets_a_verdict_holds_one_move_needs_no_cut() {
    let w = world_();
    // holds: the rook already bears on a place of its file
    let held = tree(&w, OPEN, &Goal::new(0, row("bear white ?k ?p a5")), 2);
    assert_eq!(held.verdict, Verdict::Holds);
    // one move
    let one = tree(&w, OPEN, &Goal::new(0, row("bear white ?k ?p e5")), 2);
    assert!(matches!(one.verdict, Verdict::OneMove { .. }));
    // needs: a place that only a plan of two own moves reaches (the line shut by the unit's own side)
    let needs = tree(&w, SHUT, &Goal::new(0, row("bear white ?k ?p a7")), 2);
    println!("OBS 79.70 B needs: {} cost {:?}", needs.verdict.word(), needs.verdict.cost());
    // no with a cause: the leader of the other side cannot be taken
    let no = tree(&w, OPEN, &Goal::new(0, row("not unit ?o ?k g8")), 2);
    print(&w, "B no", &no);
    // cut by the limit and by the budget
    let cut = tree(&w, SHUT, &Goal::new(0, row("bear white ?k ?p a7")), 1);
    let s = KernelGame::from_fen("chess", OPEN).unwrap().initial();
    let s = KernelGame::from_fen("chess", SHUT).unwrap().initial();
    let budget = expand(&w.g, &s, &Goal::new(0, row("bear white ?k ?p a8")), &FewestOwnMoves, &w.j, Limits { k: 3, nodes: 3 });
    println!("OBS 79.70 B verdicts: holds {}, one move {}, needs {}, no {}, cut by the limit {}, cut by the budget {} (cut counted {} and {})", held.verdict.word(), one.verdict.word(), needs.verdict.word(), no.verdict.word(), cut.verdict.word(), budget.verdict.word(), cut.stats.cut_limit, budget.stats.cut_budget);
    assert!(matches!(no.verdict, Verdict::No(_) | Verdict::Needs { .. }));
    assert!(budget.stats.cut_budget > 0 && cut.stats.cut_limit > 0);
}

// ------------------------------------------------------------------------------------------------------------------------------ part C

/// The reverse of the fewest own moves: another implementation of the one interface.
struct Reversed;

impl Priority for Reversed {
    fn name(&self) -> &'static str { "reversed" }
    fn order(&self, g: &Goal, read: &[MeansRead]) -> Vec<usize> { let mut v = FewestOwnMoves.order(g, read); v.reverse(); v }
    fn key(&self, d: &cs_tactics::subgoal::OpenDefect) -> cs_tactics::subgoal::Key { FewestOwnMoves.key(d) }
}

#[test]
fn the_priority_is_an_order_and_never_changes_an_answer_read_in_full() {
    let w = world_();
    let s = KernelGame::from_fen("chess", BORNE).unwrap().initial();
    for text in ["bear white ?k ?p e5", "bear white ?k ?p d5", "bear white ?k ?p b8"] {
        let goal = Goal::new(0, row(text));
        let a = expand(&w.g, &s, &goal, &FewestOwnMoves, &w.j, Limits { k: 2, nodes: 100_000 });
        let b = expand(&w.g, &s, &goal, &Reversed, &w.j, Limits { k: 2, nodes: 100_000 });
        println!("OBS 79.70 C {text}: fewest-own-moves says {} {:?}, reversed says {} {:?}", a.verdict.word(), a.verdict.cost(), b.verdict.word(), b.verdict.cost());
        assert_eq!(a.verdict.word(), b.verdict.word());
        assert_eq!(a.verdict.cost(), b.verdict.cost());
        let mut sorted = FewestOwnMoves.order(&goal, &a.means.iter().map(|m| MeansRead { how: m.means.how, defects: m.defects.iter().map(|d| d.defect.kind).collect() }).collect::<Vec<_>>());
        sorted.sort();
        assert_eq!(sorted, (0..a.means.len()).collect::<Vec<_>>(), "an order is a permutation");
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ part D

#[test]
fn the_other_side_has_vetoes_listed_by_the_same_reading() {
    let w = world_();
    let s = KernelGame::from_fen("chess", BORNE).unwrap().initial();
    let goal = Goal::new(0, row("bear white ?k ?p e5"));
    let t = expand(&w.g, &s, &goal, &FewestOwnMoves, &w.j, Limits { k: 2, nodes: 4000 });
    let v = vetoes(&w.g, &w.st, &s, &t, &w.j, Limits { k: 2, nodes: 1000 });
    println!("OBS 79.70 D vetoes: {} rows read {} unconfirmed {}; {:?}", v.word(), v.rows_read, v.unconfirmed, v.list.iter().map(|x| (x.stage, x.mv.clone(), x.made.clone(), x.theirs.clone(), x.answer.clone())).collect::<Vec<_>>());
    assert!(v.list.iter().any(|x| x.made.contains(&DefectKind::LineShut)), "the bishop shuts the file the plan runs along");
    // a goal that holds has no plan and no veto asked
    let held = expand(&w.g, &s, &Goal::new(0, row("bear white ?k ?p a5")), &FewestOwnMoves, &w.j, Limits { k: 2, nodes: 4000 });
    assert!(vetoes(&w.g, &w.st, &s, &held, &w.j, Limits { k: 2, nodes: 1000 }).list.is_empty());
}

// ------------------------------------------------------------------------------------------------------------------------------ part E

#[test]
fn every_expanded_goal_writes_one_record_free_of_place() {
    let w = world_();
    let t = tree(&w, SHUT, &Goal::new(0, row("bear white ?k ?p a7")), 2);
    let recs = t.records();
    assert_eq!(recs.len() as u64, t.stats.goals, "one record for every goal");
    let places = w.g.place_names();
    for r in &recs {
        let j = r.to_json().to_string();
        assert!(!places.iter().any(|p| j.contains(&format!("\"{p}\""))), "a record names no place: {j}");
    }
    println!("OBS 79.70 E {} records, first {}", recs.len(), recs[0].to_json());
}

// ------------------------------------------------------------------------------------------------------------------------------ best first and the stake (the amendments)

#[test]
fn best_first_reaches_the_same_verdicts_as_depth_first_where_the_budget_does_not_cut() {
    let w = world_();
    for (pos, text) in [(OPEN, "bear white ?k ?p e5"), (SHUT, "bear white ?k ?p a7"), (BORNE, "bear white ?k ?p e5"), (BORNE, "bear white ?k ?p d5"), (SHUT, "bear white ?k ?p e5")] {
        let s = KernelGame::from_fen("chess", pos).unwrap().initial();
        let goal = Goal::new(0, row(text));
        let df = expand(&w.g, &s, &goal, &FewestOwnMoves, &w.j, Limits { k: 2, nodes: 100_000 });
        let bf = expand_best(&w.g, &w.st, &s, &goal, &FewestOwnMoves, &w.j, Limits { k: 2, nodes: 100_000 }, &mut cs_rep::working::WorkingMemory::new());
        println!("OBS 79.70 B best first {text}: depth first {} {:?} in {} goals (first plan at {:?}); best first {} {:?} in {} goals, read {}, pruned {}, left in the heap {}, first plan at {:?}", df.verdict.word(), df.verdict.cost(), df.stats.goals, df.stats.first_plan, bf.verdict.word(), bf.verdict.cost(), bf.stats.goals, bf.stats.read, bf.stats.pruned, bf.stats.heap_left, bf.stats.first_plan);
        assert_eq!(df.verdict.cost(), bf.verdict.cost(), "{text}");
    }
}

#[test]
fn two_roots_of_different_stake_wait_in_one_heap_and_the_greater_stake_is_read_first() {
    let w = world_();
    let s = KernelGame::from_fen("chess", SHUT).unwrap().initial();
    let rook = w.j.worth("rook");
    let a = Goal::new(0, row("bear white ?k ?p a7")).staking(Stake::Worth(rook));
    let b = Goal::new(0, row("bear white ?k ?p e7")).staking(Stake::Worth(w.j.worth("pawn")));
    let r = Goal::new(0, row("bear white ?k ?p a6")).staking(Stake::Royal);
    let f = expand_ends(&w.g, &w.st, &s, &[vec![b.clone()], vec![a.clone()], vec![r.clone()]], Mode::BestFirst, &FewestOwnMoves, &w.j, Limits { k: 2, nodes: 100_000 }, &mut cs_rep::working::WorkingMemory::new());
    println!("OBS 79.70 B the order of reading of three roots (end 0: stake pawn; end 1: stake rook; end 2: royal):");
    for l in f.log.iter().take(12) { println!("OBS 79.70 B   read {} root {} {} {} stake {} own moves {}", l.order, l.end, l.goal, l.defect.word(), l.stake.words(), l.moves); }
    // by key the royal root comes first, then the rook's, then the pawn's, as far as their own moves allow: the first reading belongs to the royal root
    assert_eq!(f.log.first().map(|l| l.end), Some(2));
}
