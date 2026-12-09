//! PLAN 79.116 (`subgoal::instance`, `subgoal::aim`; SYSTEM_SPEC 11 block "Each side has its own goals, kept and rolled forward ..."; ledger row 114): THE PIECE ONLY, on the two positions in hand, each with a line of four plies from the rules. (a) the instance's goals EQUAL the goals made fresh at every position of the two lines, for each side; (b) the goals asked again at the same position are served from the entries, the proposers not asked; (c) `set_aim` marks every goal of the side; (d) `main`'s answers are unchanged by the door `aim` (the answers the plan 79.115 prints gave: e1e5 and e2c4); (e) the door's card and the assembly's ninth door.
//! Run: `timeout 1800 cargo test --offline --release -p cs_decision --test instance_79_116 -- --nocapture`.
#[path = "../examples/instance_print.rs"]
mod instance_print;
#[path = "../examples/race_print.rs"]
mod race_print;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::assembly::Assembly;
use cs_tactics::subgoal::aim::{AimKind, AlwaysToWin};
use cs_tactics::subgoal::instance::{fresh, Instance};
use instance_print::{run, A, B, LINE_A, LINE_B};

fn line_is_equal(tag: &str, fen: &str, line: &[&str]) {
    let out = run(tag, fen, line);
    assert_eq!(out.rows.len(), 2 * (line.len() + 1), "two sides at every position of the line");
    for r in &out.rows {
        assert!(r.equal, "{tag} ply {} side {}: the instance's list equals the list made fresh", r.ply, r.side);
        assert_eq!(r.found_again + r.made_anew, r.total, "{tag} ply {} side {}: every proposal was found again or made anew", r.ply, r.side);
    }
    assert!(out.rows.iter().any(|r| r.total > 0), "proposals were made on {tag}");
    // the measure was printed for every position after the first
    assert!(out.rows.iter().filter(|r| r.ply > 0).all(|r| r.same_goal.is_some()));
}

#[test]
fn the_instances_goals_equal_the_fresh_goals_on_the_line_of_a() { line_is_equal("A", A, &LINE_A); }

#[test]
fn the_instances_goals_equal_the_fresh_goals_on_the_line_of_b() { line_is_equal("B", B, &LINE_B); }

#[test]
fn asked_again_at_the_same_position_the_goals_are_served_from_the_entries_and_set_aim_marks_every_goal() {
    let (g, st, gv, p, lim) = instance_print::setup();
    let j = instance_print::puzzle::driver::judge(instance_print::puzzle::GAME);
    let w = instance_print::puzzle::worth();
    let assembly = Assembly::main();
    let s = KernelGame::from_fen(instance_print::puzzle::GAME, A).unwrap().initial();
    let mut i = Instance::new(0, &AlwaysToWin);
    i.roll(&g, &st, None, &s);
    let first = i.goals(&assembly, &g, &st, &s, &gv, &p, &j, &*w, lim);
    assert!(first.made_anew > 0 && first.found_again == 0);
    let fresh_list = fresh(&assembly, &g, &st, &s, 0, AimKind::ToWin, &gv, &p, &j, &*w, lim);
    assert_eq!(first.proposals, fresh_list);
    // nothing moved: every proposal is found again, the list is the same
    let again = i.goals(&assembly, &g, &st, &s, &gv, &p, &j, &*w, lim);
    assert_eq!((again.found_again, again.made_anew), (first.made_anew, 0));
    assert_eq!(again.proposals, first.proposals);
    // the aim is set: every goal of the side is marked, and made again
    assert_eq!(i.held_marked(), 0);
    i.set_aim(AimKind::ToWin);
    assert_eq!(i.held_marked(), i.held());
    let after = i.goals(&assembly, &g, &st, &s, &gv, &p, &j, &*w, lim);
    assert_eq!((after.found_again, after.made_anew), (0, first.made_anew));
    assert_eq!(after.proposals, fresh_list);
    // an instance asked at a position it does not stand at keeps nothing of another
    let moved = g.apply(&s, &g.moves(&s)[0]);
    let elsewhere = i.goals(&assembly, &g, &st, &moved, &gv, &p, &j, &*w, lim);
    assert_eq!(elsewhere.found_again, 0);
}

#[test]
fn mains_answers_are_the_ones_the_plan_79_115_prints_gave_with_the_door_aim_in_place() {
    let a = race_print::run("FORK", race_print::FORK, false);
    assert_eq!(a.answer.as_deref(), Some("e1e5"));
    let b = race_print::run("8jpRQ", race_print::RECORD, false);
    assert_eq!(b.answer.as_deref(), Some("e2c4"));
}

#[test]
fn the_door_aim_is_the_ninth_door_with_the_one_kind_in_the_assembly() {
    let m = Assembly::main();
    assert_eq!(cs_tactics::assembly::DOORS[8], "aim");
    assert_eq!(m.kind_of("aim").as_deref(), Some("always_to_win"));
    assert!(m.describe().contains("aim=always_to_win"));
    let table = cs_tactics::assembly::cards_table();
    assert!(table.contains("| aim | always_to_win | used |"), "{table}");
}
