//! PLAN 79.101 (SYSTEM_SPEC 11 block "How ideas are handled, and the bench"; ledger rows 105, 104, 103, 98). Tests of the piece only: the recorder of `subgoal/bench.rs` and the whole reading (`Limits::whole_reading`). This file names the game and its units (a test source, not a layer crate).
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::{held_goal, hold_picture, picture_asks};
use cs_tactics::limits::{Limits, END_NODES};
use cs_tactics::subgoal::bench::{self, Answer};
use cs_tactics::subgoal::{analyse, Analysis, Stretching, Verdict, HOPEFUL_PRIORITY};
use driver::{judge, leader_kind, world};
use std::cell::RefCell;

/// The position the line comes to after the first step and the reply of the corner start (as `stop_79_81`).
const SECOND: &str = "7K/8/8/2k5/R7/8/8/8 w - - 0 1";

fn ask(fen: &str, lim: Limits) -> Analysis {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let mut mem = WorkingMemory::new();
    let (pics, asks) = picture_asks(&mut WorkingMemory::new(), &g, &st, &j, 0, leader, &s);
    let held = hold_picture(&pics, &asks, "drive", &mut mem).expect("a held picture");
    let (goal, _) = held_goal(&mut WorkingMemory::new(), &g, &st, &j, 0, leader, &s, 3, END_NODES, &held).expect("a goal toward the held picture");
    let cell = RefCell::new(Some(asks));
    let pictures = |_m: &mut WorkingMemory, _x: &<KernelGame as Game>::State| cell.borrow_mut().take().unwrap_or_default();
    let setup = Stretching { key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: None, gain_at: None };
    analyse(&g, &st, &s, 0, &[goal], &HOPEFUL_PRIORITY, &j, lim, &mut mem, Some(&setup))
}

fn whole() -> Limits { Limits { k: 3, nodes: 5000, stretch_nodes: 5000, whole_reading: true, ..Limits::default() } }

/// THE RECORDER'S FORM: every item made is written down once with its parent made before it; the items opened are the openings of the log, numbered in order from one; a picture is a root; the reading ends with nothing unread.
#[test]
fn the_recorder_writes_every_item_made_and_the_openings_of_the_log() {
    bench::reset();
    let a = ask(SECOND, whole());
    let items = bench::take();
    println!("OBS 79.101 recorder: {} items made, {} opened, log {} openings, left unread {}", items.len(), items.iter().filter(|i| i.opened).count(), a.log.len(), bench::left_unread());
    assert!(!items.is_empty() && a.bench_reading.is_some());
    assert_eq!(items.iter().filter(|i| i.opened).count(), a.log.len(), "the items opened are the openings of the log, no second log");
    let mut orders: Vec<u32> = items.iter().filter_map(|i| i.order).collect();
    orders.sort();
    assert_eq!(orders, (1..=a.log.len() as u32).collect::<Vec<_>>(), "the order of opening runs from one without a gap");
    for i in &items {
        assert!(i.parent.is_none_or(|p| p < i.id), "a parent is made before its child");
        if i.what == "picture" { assert!(i.parent.is_none(), "a picture is a root"); }
        assert!(i.opened == i.order.is_some());
        assert!(i.weight > 0.0 && i.weight <= 1.0);
    }
    assert_eq!(bench::left_unread(), 0, "the whole reading leaves no item unread within its bound");
    assert!(items.iter().any(|i| i.what == "position" && i.replies.is_some()), "a position after a reply carries the count of replies");
}

/// THE ANSWER'S ITEMS (3): the stretch that was settled is the answer; the marks of a PROOF are on its picture and on the positions of its strategy (each opened), none on the others; with another kind of answer no mark of the proof counts.
#[test]
fn the_answer_of_a_settled_stretch_is_marked_on_its_strategy() {
    bench::reset();
    let a = ask(SECOND, whole());
    let mut items = bench::take();
    assert!(matches!(a.shown[0].verdict, Verdict::Drop { .. }), "the stretch settled");
    bench::settle_answer(&mut items, a.bench_reading, Answer::Proof);
    let on: Vec<_> = items.iter().filter(|i| i.on_answer).collect();
    println!("OBS 79.101 answer: {} of {} items on the answer: {:?}", on.len(), items.len(), on.iter().map(|i| (i.what.clone(), i.made, i.outlook)).collect::<Vec<_>>());
    assert!(!on.is_empty() && on.iter().any(|i| i.what == "picture" && i.parent.is_none()), "the picture the stretch was settled for is on the answer");
    assert!(on.iter().all(|i| i.opened && i.outlook == "proven"), "an item of a proof was opened and is proven at the end");
    assert!(on.iter().all(|i| i.reading == a.bench_reading.unwrap()), "only the chosen reading's items");
    // the same marks read as another kind of answer, or with no reading chosen, put nothing on the answer
    bench::settle_answer(&mut items, a.bench_reading, Answer::None);
    assert!(items.iter().all(|i| !i.on_answer));
    bench::settle_answer(&mut items, None, Answer::Proof);
    assert!(items.iter().all(|i| !i.on_answer));
}

/// A reading that is not whole records nothing, is not changed by the recorder (the same answer as the whole one) and the whole one has the same first step: the measuring mode changes what is read, never what is answered here.
#[test]
fn the_recorder_is_off_by_default_and_the_answer_is_the_same_whole() {
    bench::reset();
    let main = ask(SECOND, Limits { k: 3, nodes: 500, ..Limits::default() });
    assert!(bench::take().is_empty() && main.bench_reading.is_none(), "nothing is recorded by default");
    bench::reset();
    let w = ask(SECOND, whole());
    assert_eq!(main.shown[0].verdict, w.shown[0].verdict, "the whole reading gives the answer main gives");
    assert!(!Limits::default().whole_reading);
}

/// A whole plan's answer (no stretch): the defects the best plan rests on are marked, and the chain is empty where the plan needs no defect read.
#[test]
fn a_whole_plan_marks_the_defects_it_rests_on() {
    bench::reset();
    let a = ask("7K/8/8/3k4/8/8/8/R7 w - - 0 1", whole());
    let mut items = bench::take();
    bench::settle_answer(&mut items, a.bench_reading, Answer::Plan);
    let marked: Vec<_> = items.iter().filter(|i| i.on_answer).collect();
    println!("OBS 79.101 plan answer: {} defects marked of {} items, verdict {:?}", marked.len(), items.len(), a.shown[0].verdict);
    assert!(marked.iter().all(|i| i.what.starts_with("defect:") && i.opened), "a plan rests on defects that were read");
}
