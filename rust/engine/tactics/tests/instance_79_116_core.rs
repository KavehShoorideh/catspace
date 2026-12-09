//! PLAN 79.116, THE INSTANCE OF A SIDE, game-free core, on small made stand-ins (SYSTEM_SPEC 11 block "Each side has its own goals, kept and rolled forward ..."; ledger row 114). Tests of the piece only. The maker is the test's own and gives each record the read set the test chooses (narrow ones, which the adapter for a real position does not give): so what is tested is the mechanism, found again where the entry stands unmarked and made anew otherwise.
//! Run: `timeout 900 cargo test --offline --release -p cs_tactics --test instance_79_116_core`.
use cs_base::logic::{Fact, FactIndex, Sym};
use cs_rep::statement::Change;
use cs_rep::working::{Read, Reader};
use cs_tactics::assembly::{all_cards, Assembly, DOORS};
use cs_tactics::subgoal::aim::{Aim, AimKind, AlwaysToWin, ALWAYS_TO_WIN_CARD};
use cs_tactics::subgoal::instance::{Listing, Instance, Instances, ListMade, Made, Item};
use std::cell::Cell;

/// A read set of the rows `rels` (each with its first argument fixed to `arg`).
fn reading(rels: &[(&str, &str)]) -> Read {
    let idx = FactIndex::from_facts(vec![]);
    let rd = Reader::new(&idx);
    for (rel, arg) in rels { rd.note(Sym::of(rel), &[Some(Sym::of(arg)), None]); }
    rd.finish()
}

/// A move that adds and removes a row of `rel` about `arg`.
fn change(rel: &str, arg: &str) -> Change {
    Change { added: vec![Fact { relation: Sym::of(rel), args: vec![Sym::of(arg), Sym::of("to")] }], removed: vec![Fact { relation: Sym::of(rel), args: vec![Sym::of(arg), Sym::of("from")] }], keys: vec![] }
}

fn record(side: usize, target: &str, gain: f64) -> Item { Item { side, by: "stand_in".into(), aim: "Target".into(), target: target.into(), gain: Some(gain), key: Some(format!("k{gain}")) } }

/// Three items, each reading the rows of its own piece (`a`, `b`, `c`); the list reads the rows of `lister`. `gain` is what a record is worth now (a record made anew carries it).
fn three(gain: f64) -> ListMade {
    ListMade { made: ["a", "b", "c"].iter().map(|n| Made { record: record(0, n, gain), read: reading(&[("on", n)]) }).collect(), list_read: reading(&[("lister", "all")]) }
}

fn ask(inst: &mut Instance, stamp: &str, gain: f64, calls: &Cell<u32>) -> Listing {
    inst.goals_with(stamp, |kind| { assert_eq!(kind, AimKind::ToWin); calls.set(calls.get() + 1); three(gain) })
}

#[test]
fn the_first_asking_makes_all_and_the_second_serves_them_without_making() {
    let mut i = Instance::new(0, &AlwaysToWin);
    let calls = Cell::new(0);
    let first = ask(&mut i, "s", 1.0, &calls);
    assert_eq!((first.found_again, first.made_anew, first.proposals.len(), calls.get()), (0, 3, 3, 1));
    // nothing moved: the list entry and every entry stand, the maker is NOT called, the gain the maker would now give (2.0) is not asked
    let second = ask(&mut i, "s", 2.0, &calls);
    assert_eq!((second.found_again, second.made_anew, calls.get()), (3, 0, 1));
    assert_eq!(second.proposals, first.proposals);
}

#[test]
fn a_move_that_touches_nothing_a_goal_read_leaves_every_goal_found_again() {
    let mut i = Instance::new(0, &AlwaysToWin);
    let calls = Cell::new(0);
    let first = ask(&mut i, "s", 1.0, &calls);
    // a row of a piece no goal read, and a relation none read
    let r = i.roll_change(&change("on", "z"));
    assert_eq!((r.marked, r.kept), (0, 3));
    let r = i.roll_change(&change("other_relation", "a"));
    assert_eq!((r.marked, r.kept), (0, 3));
    let again = ask(&mut i, "s", 2.0, &calls);
    assert_eq!((again.found_again, again.made_anew, calls.get()), (3, 0, 1));
    assert_eq!(again.proposals, first.proposals, "found again, so the kept values are served, not the 2.0 the maker would give");
}

#[test]
fn a_move_that_touches_what_one_goal_read_marks_that_goal_only() {
    let mut i = Instance::new(0, &AlwaysToWin);
    let calls = Cell::new(0);
    ask(&mut i, "s", 1.0, &calls);
    let r = i.roll_change(&change("on", "b"));
    assert_eq!((r.marked, r.kept), (1, 2));
    let again = ask(&mut i, "s", 2.0, &calls);
    // the list could not be served (one entry is marked), so the maker was called; two are found again and keep their value, the marked one is made anew with the new value
    assert_eq!((again.found_again, again.made_anew, calls.get()), (2, 1, 2));
    let gains: Vec<(String, f64)> = again.proposals.iter().map(|r| (r.target.clone(), r.gain.unwrap())).collect();
    assert_eq!(gains, vec![("a".to_string(), 1.0), ("b".to_string(), 2.0), ("c".to_string(), 1.0)]);
    // and it stands again
    let third = ask(&mut i, "s", 3.0, &calls);
    assert_eq!((third.found_again, third.made_anew, calls.get()), (3, 0, 2));
}

#[test]
fn a_change_of_what_the_listing_read_calls_the_maker_and_keeps_the_goals_that_stand() {
    let mut i = Instance::new(0, &AlwaysToWin);
    let calls = Cell::new(0);
    ask(&mut i, "s", 1.0, &calls);
    // a goal that could appear from nothing is a change of what the listing read: no proposal entry is marked, the list entry is
    let r = i.roll_change(&change("lister", "all"));
    assert_eq!(r.marked, 0);
    let again = ask(&mut i, "s", 2.0, &calls);
    assert_eq!((again.found_again, again.made_anew, calls.get()), (3, 0, 2));
}

#[test]
fn set_aim_marks_every_goal_of_the_side() {
    let mut i = Instance::new(0, &AlwaysToWin);
    let calls = Cell::new(0);
    ask(&mut i, "s", 1.0, &calls);
    assert_eq!((i.held(), i.held_marked()), (3, 0));
    i.set_aim(AimKind::ToWin);
    assert_eq!((i.held(), i.held_marked()), (3, 3), "every goal of the side is marked, through the entry of the aim they depend on");
    let again = ask(&mut i, "s", 2.0, &calls);
    assert_eq!((again.found_again, again.made_anew), (0, 3));
    assert_eq!(again.proposals.iter().map(|r| r.gain.unwrap()).collect::<Vec<_>>(), vec![2.0, 2.0, 2.0]);
    assert_eq!(i.held_marked(), 0);
}

#[test]
fn another_stamp_is_never_found_again() {
    let mut i = Instance::new(0, &AlwaysToWin);
    let calls = Cell::new(0);
    ask(&mut i, "side to move: 0", 1.0, &calls);
    let other = ask(&mut i, "side to move: 1", 2.0, &calls);
    assert_eq!((other.found_again, other.made_anew, calls.get()), (0, 3, 2));
}

#[test]
fn a_proposal_that_is_no_longer_proposed_is_let_go() {
    let mut i = Instance::new(0, &AlwaysToWin);
    i.goals_with("s", |_| three(1.0));
    assert_eq!(i.held(), 3);
    i.roll_change(&change("lister", "all"));
    let g = i.goals_with("s", |_| ListMade { made: vec![Made { record: record(0, "a", 1.0), read: reading(&[("on", "a")]) }], list_read: reading(&[("lister", "all")]) });
    assert_eq!((g.found_again, g.made_anew, g.proposals.len()), (1, 0, 1));
    assert_eq!(i.held(), 1);
}

#[test]
fn the_goals_of_the_other_side_are_kept_under_its_owner_and_the_same_goal_twice_is_two_entries() {
    let mut i = Instance::new(0, &AlwaysToWin);
    let theirs = record(1, "t", 1.0);
    let g = i.goals_with("s", |_| ListMade { made: vec![Made { record: record(0, "a", 1.0), read: reading(&[("on", "a")]) }, Made { record: theirs.clone(), read: reading(&[("on", "t")]) }, Made { record: theirs.clone(), read: reading(&[("on", "t")]) }], list_read: Read::default() });
    assert_eq!((g.made_anew, i.held()), (3, 3));
    let owners: std::collections::BTreeSet<String> = i.memory().by_kind("proposal").into_iter().filter_map(|id| i.memory().get(id).map(|e| e.owner.clone())).collect();
    assert_eq!(owners.len(), 2, "ours and the part for the other side: {owners:?}");
}

#[test]
fn instances_are_one_for_each_side_and_set_aim_reaches_one_side() {
    let mut is = Instances::of(&[0, 1], &AlwaysToWin);
    assert_eq!(is.sides(), vec![0, 1]);
    let calls = Cell::new(0);
    for s in [0, 1] { ask(is.get(s).unwrap(), "s", 1.0, &calls); }
    is.set_aim(1, AimKind::ToWin);
    assert_eq!(is.get(0).unwrap().held_marked(), 0);
    assert_eq!(is.get(1).unwrap().held_marked(), 3);
}

#[test]
fn the_door_aim_has_one_kind_a_card_and_a_place_in_the_assembly() {
    assert_eq!(AlwaysToWin.of(0), AimKind::ToWin);
    assert_eq!(AlwaysToWin.of(1), AimKind::ToWin);
    assert_eq!(AlwaysToWin.name(), "always_to_win");
    assert_eq!(ALWAYS_TO_WIN_CARD.door, "aim");
    assert_eq!(ALWAYS_TO_WIN_CARD.name, "always_to_win");
    assert!(DOORS.contains(&"aim"));
    let on_aim: Vec<_> = all_cards().into_iter().filter(|c| c.door == "aim").collect();
    assert_eq!(on_aim.len(), 1, "one kind and no other");
    assert_eq!(on_aim[0], ALWAYS_TO_WIN_CARD);
    let main = Assembly::main();
    assert_eq!(main.kind_of("aim").as_deref(), Some("always_to_win"));
    assert_eq!(main.aim().name(), "always_to_win");
    assert!(main.with("aim", "no_such_aim").is_err());
}
