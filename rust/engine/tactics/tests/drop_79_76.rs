//! PLAN 79.76 STEPS 1 TO 3 (SYSTEM_SPEC 11 block "A technique is a stretch of moves that ends nearer the goal"; ledger rows 83, 35): the counts, the measure terms, the drop on the corner start of the long-moving unit, the target in the memory. This file names the game and its units (a driver of the tests, not a layer crate). Loose, as the phase allows.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_base::logic::{Formula, FactIndex};
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::{parts_count, WorkingMemory};
use cs_tactics::drive::{drop_reader, held_goal, hold_picture};
use cs_tactics::subgoal::{analyse_with, FewestOwnMoves, Drop, DropWith, Limits, Measure, Value, Verdict};
use driver::{judge, leader_kind, world};

#[test]
fn the_counts_are_read_from_the_form() {
    use cs_base::logic::{Fact, Lit};
    let idx = FactIndex::new(&[Fact::new("red", &["a"]), Fact::new("red", &["b"])]);
    let l = |x: &str| Formula::Lit(Lit::pos("red", &[x]));
    assert_eq!(parts_count(&Formula::And(vec![l("a"), l("c"), l("b"), l("d")]), &idx), (2, 4));
    assert_eq!(parts_count(&l("a"), &idx), (0, 1));
}

#[test]
fn a_measure_is_a_term_and_an_order() {
    let m = Measure::parse("(lex unmet own_needed)").unwrap();
    assert_eq!(m.term(), "(lex unmet own_needed)");
    assert_eq!(Measure::parse("(sum region dist)").unwrap().atoms, vec!["region", "dist"]);
    assert!(Measure::parse("(sum a)").is_err());
    assert!(Value::Floor < Value::At(vec![0]) && Value::At(vec![1, 9]) < Value::At(vec![2, 0]) && Value::At(vec![9]) < Value::Unknown);
    let atoms: Vec<String> = ["a", "b", "c"].iter().map(|x| x.to_string()).collect();
    assert_eq!(Measure::candidates(1, &atoms).len(), 3 + 3 + 3);
    assert_eq!(Measure::candidates(2, &atoms).len(), 6);
    assert_eq!(Measure::candidates(3, &atoms).len(), 6);
}

#[test]
fn the_target_is_the_memorys_and_is_undone_by_back() {
    use cs_rep::statement::Change;
    let mut m = WorkingMemory::new();
    assert_eq!(m.target_of("root"), None);
    m.set_target("root", vec![6, 4]);
    m.step(Change::default());
    m.set_target("root", vec![4, 4]);
    assert_eq!(m.target_of("root"), Some(vec![4, 4]));
    m.back();
    assert_eq!(m.target_of("root"), Some(vec![6, 4]), "back restores the target the node before it had");
}

/// The corner start of the long-moving unit: the whole driving goal has no plan within three own moves (79.75: NO PLAN at the first own move); now the goal asks for a drop, finds one, and the strategy is right on the board: our step is legal, every legal reply of the other side is in it, and the value is below the target after each.
#[test]
fn the_corner_start_finds_a_drop_and_the_first_own_move_is_no_longer_no_plan() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    let s = KernelGame::from_fen("chess", "7K/8/8/3k4/8/8/8/R7 w - - 0 1").unwrap().initial();
    let mut mem = WorkingMemory::new();
    let held = hold_picture(&g, &st, &j, 0, leader, &s, "drive", &mut mem, None).expect("a held picture");
    let (goal, _) = held_goal(&g, &st, &j, 0, leader, &s, 3, 400_000, &held).expect("a goal toward the held picture");
    let reader = |_root: &<KernelGame as Game>::State| drop_reader(&g, &st, &j, 0, leader, &held, 3, 400_000);
    let setup = DropWith { depth: 1, technique: None, key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), nodes: 6000, reader: Some(&reader), show: None };
    let a = analyse_with(&g, &st, &s, 0, &[goal.clone()], &FewestOwnMoves, &j, Limits { k: 3, nodes: 4000 }, &mut mem, Some(&setup));
    println!("OBS 79.76 2: verdict {} ; steps of the tree's means {}", a.shown[0].verdict.word(), a.steps.len());
    let Verdict::Drop { first, own_moves } = a.shown[0].verdict.clone() else { panic!("a drop was expected: {:?}", a.shown[0].verdict) };
    assert_eq!(own_moves, 1);
    assert_eq!(a.plan.as_ref().map(|p| p.steps.len()), Some(1));
    // our step is legal and the strategy has every legal reply
    let m = g.find_step(&s, first.0, first.1).expect("the first step is a legal move");
    let s1 = g.apply(&s, &m);
    let Some(Some(Drop::Found(f))) = a.drops.first() else { panic!("found") };
    assert_eq!(f.strat.replies.len(), g.moves(&s1).len(), "every legal reply of the other side is covered");
    assert!(f.strat.replies.iter().all(|r| r.value < f.target), "the value falls below the target after every reply");
    assert!(mem.target_of("drive").is_some(), "the target is kept in the memory");
    assert_eq!(f.measure.term(), "(lex total ours)", "the plain measure is the distance where the maker names it");
}
