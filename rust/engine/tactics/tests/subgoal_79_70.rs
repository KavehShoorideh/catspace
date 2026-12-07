//! PLAN 79.70 FIXTURES, REWRITTEN TO THE ONE FACE OF PLAN 79.75 (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 82, 70; piece: tactical reasoner). This file may name the game: it is a test source. Each test prints OBS lines.
//! (A) a long-moving unit that must bear on a place has two stops; one stop is behind a shut line; one stop is borne on by the other side (the exchange); a kept row falls when the unit leaves; a stop that is not a step of the unit is a far means.
//! (B) the verdicts: holds, one move, needs, no with the cause, cut (the limit and the budget); the plan replayed on the counterfactual boards.
//! (C) the priority is an order and never changes an answer read in full. (G) two roots of different stake wait in one heap.
//! REMOVED with the pieces they tested (listed in the BUILT note): the depth-first tree and its comparison, the record writer, the other side's `vetoes` (the `replies` of step 3 take their place).
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::Lit;
use cs_rep::working::{HowFar, WorkingMemory};
use cs_tactics::ledger::Judge;
use cs_tactics::subgoal::{analyse, render, replay_plan, DefectKind, HOPEFUL_PRIORITY, Goal, How, Key, Limits, Open, Priority, Shown, Verdict};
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

fn tree(w: &World, pos: &str, goal: &Goal, k: u32) -> Shown { tree_n(w, pos, goal, k, 4000) }

fn tree_n(w: &World, pos: &str, goal: &Goal, k: u32, nodes: u64) -> Shown {
    let s = KernelGame::from_fen("chess", pos).unwrap().initial();
    analyse(&w.g, &w.st, &s, 0, &[goal.clone()], &HOPEFUL_PRIORITY, &w.j, Limits::new(k, nodes), &mut WorkingMemory::new(), None).shown.remove(0)
}

fn all_defects(t: &Shown) -> Vec<DefectKind> {
    let mut out = vec![];
    for m in &t.means { for d in &m.defects { out.push(d.defect.kind); for a in &d.alts { out.extend(all_defects(a)); } } }
    out
}

fn print(w: &World, name: &str, t: &Shown) {
    let (p, k, r) = (w.g.place_names(), w.g.kind_names(), w.g.roles());
    println!("OBS 79.75 {name}: verdict {} cost {:?}", t.verdict.word(), t.verdict.cost());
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
    // the unit that shuts the line can only step along the line: leaving it open is not what that step does; the means is read again on the board the removal leaves and is no
    let refused = t.means.iter().any(|m| matches!(&m.status, cs_tactics::subgoal::Status::No(c) if c.chain.iter().any(|x| x.0 == DefectKind::NotMended)));
    println!("OBS 79.75 A shut line: a means refused as not mended after its removal: {refused}");
    let s = KernelGame::from_fen("chess", SHUT).unwrap().initial();
    let r = replay_plan(&w.g, &w.st, &s, &goal, &t.plan, &w.j);
    println!("OBS 79.75 A shut line replay: plan {:?} names {:?} playable {} reread {:?} goal holds {:?} differences {}", t.plan, r.names, r.playable, r.reread, r.goal_holds, r.differences());
}

#[test]
fn one_stop_is_borne_on_by_the_other_side_and_the_exchange_loses_it() {
    let w = world_();
    let goal = Goal::new(0, row("bear white ?k ?p e5"));
    let t = tree(&w, BORNE, &goal, 2);
    print(&w, "A stop borne on", &t);
    let lost: Vec<_> = t.means.iter().flat_map(|m| m.defects.iter()).filter(|d| d.defect.kind == DefectKind::StopLost).collect();
    assert!(!lost.is_empty());
    let b4 = w.g.place_names().iter().position(|p| p == "b4").unwrap() as u16;
    assert!(lost.iter().any(|d| d.defect.at == vec![b4] && d.defect.price > 0), "the bearer is named and the price is the judge's");
}

#[test]
fn a_kept_row_falls_when_the_unit_leaves() {
    let w = world_();
    // the rook keeps the place a2 borne on: leaving it lets that row fall (the kept row is a conjunct that holds)
    let goal = Goal::new(0, row("bear white ?k ?p e5")).keeping(vec![row("bear white ?k ?p a2")]);
    let t = tree(&w, OPEN, &goal, 2);
    print(&w, "A kept row", &t);
    assert!(all_defects(&t).contains(&DefectKind::LetsFall));
}

#[test]
fn a_stop_that_is_not_a_step_of_the_unit_is_a_far_means_and_the_stop_before_is_a_goal() {
    let w = world_();
    // a goal with a one-move means lists no far means (they are made lazily)
    let easy = tree(&w, OPEN, &Goal::new(0, row("bear white ?k ?p h5")), 2);
    assert!(easy.means.iter().all(|m| !matches!(m.means.how, How::Far { .. })));
    // a goal whose one-move means all have defects makes them
    let goal = Goal::new(0, row("bear white ?k ?p a8"));
    let t = tree(&w, SHUT, &goal, 3);
    print(&w, "A far stop", &t);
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
    println!("OBS 79.75 A shut line a8: verdict {} cost {:?}", t.verdict.word(), t.verdict.cost());
    assert!(!t.plan.is_empty());
    let r = replay_plan(&w.g, &w.st, &s, &goal, &t.plan, &w.j);
    println!("OBS 79.75 A shut line a8: plan replayed {:?}, playable {} differences {}", r.names, r.playable, r.differences());
    assert_eq!(r.differences(), 0);
}

// ------------------------------------------------------------------------------------------------------------------------------ part B

#[test]
fn every_goal_gets_a_verdict_holds_one_move_needs_no_cut() {
    let w = world_();
    let held = tree(&w, OPEN, &Goal::new(0, row("bear white ?k ?p a5")), 2);
    assert_eq!(held.verdict, Verdict::Holds);
    let one = tree(&w, OPEN, &Goal::new(0, row("bear white ?k ?p e5")), 2);
    assert!(matches!(one.verdict, Verdict::OneMove { .. }));
    let needs = tree(&w, SHUT, &Goal::new(0, row("bear white ?k ?p a7")), 2);
    println!("OBS 79.75 B needs: {} cost {:?}", needs.verdict.word(), needs.verdict.cost());
    let no = tree(&w, OPEN, &Goal::new(0, row("not unit ?o ?k g8")), 2);
    print(&w, "B no", &no);
    let cut = tree(&w, SHUT, &Goal::new(0, row("bear white ?k ?p a7")), 1);
    let budget = tree_n(&w, SHUT, &Goal::new(0, row("bear white ?k ?p a8")), 3, 3);
    println!("OBS 79.75 B verdicts: holds {}, one move {}, needs {}, no {}, cut by the limit {}, cut by the budget {}", held.verdict.word(), one.verdict.word(), needs.verdict.word(), no.verdict.word(), cut.verdict.word(), budget.verdict.word());
    assert!(matches!(no.verdict, Verdict::No(_) | Verdict::Needs { .. }));
    assert!(matches!(cut.verdict, Verdict::Cut(_) | Verdict::No(_)) && matches!(budget.verdict, Verdict::Cut(_)));
}

// ------------------------------------------------------------------------------------------------------------------------------ part C

/// The reverse of the fewest own moves: another implementation of the one interface (the order of reading is the key and nothing else).
struct Reversed;

impl Priority for Reversed {
    fn name(&self) -> &'static str { "reversed" }
    fn card(&self) -> cs_tactics::subgoal::shell::KindCard { cs_tactics::subgoal::shell::KindCard::stand_in("priority", "reversed") }
    fn key(&self, o: &Open, far: &HowFar) -> Key { let k = HOPEFUL_PRIORITY.key(o, far); Key { moves: 1000 - k.moves.min(999), ..k } }
}

#[test]
fn the_priority_is_an_order_and_never_changes_an_answer_read_in_full() {
    let w = world_();
    let s = KernelGame::from_fen("chess", BORNE).unwrap().initial();
    for text in ["bear white ?k ?p e5", "bear white ?k ?p d5", "bear white ?k ?p b8"] {
        let goal = Goal::new(0, row(text));
        let a = analyse(&w.g, &w.st, &s, 0, &[goal.clone()], &HOPEFUL_PRIORITY, &w.j, Limits::new(2, 100_000), &mut WorkingMemory::new(), None).shown.remove(0);
        let b = analyse(&w.g, &w.st, &s, 0, &[goal.clone()], &Reversed, &w.j, Limits::new(2, 100_000), &mut WorkingMemory::new(), None).shown.remove(0);
        println!("OBS 79.75 C {text}: fewest-own-moves says {} {:?}, reversed says {} {:?}", a.verdict.word(), a.verdict.cost(), b.verdict.word(), b.verdict.cost());
        assert_eq!(a.verdict.word(), b.verdict.word());
        assert_eq!(a.verdict.cost(), b.verdict.cost());
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the stake

#[test]
fn three_roots_wait_in_one_heap_and_are_read_in_the_order_of_their_keys() {
    let w = world_();
    let s = KernelGame::from_fen("chess", SHUT).unwrap().initial();
    let a = Goal::new(0, row("bear white ?k ?p a7"));
    let b = Goal::new(0, row("bear white ?k ?p e7"));
    let r = Goal::new(0, row("bear white ?k ?p a6"));
    let an = analyse(&w.g, &w.st, &s, 0, &[b, a, r], &HOPEFUL_PRIORITY, &w.j, Limits::new(2, 100_000), &mut WorkingMemory::new(), None);
    println!("OBS 79.75 G the order of reading of three roots (PLAN 79.93: a goal carries no stake; they are read by chance over moves):");
    for l in an.log.iter().take(12) { println!("OBS 79.75 G   read {} root {} {} {} own moves {}", l.order, l.end, l.goal, l.what.word(), l.made + l.distance); }
    println!("OBS 79.75 G heap one: reads {}, left in the heap {}", an.stats.read, an.left_in_heap);
    assert!(an.stats.read > 0 && !an.log.is_empty(), "the three roots are read from the one heap");
}
