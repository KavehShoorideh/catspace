//! PLAN 79.83 STEPS 2 AND 3 (SYSTEM_SPEC 11 blocks "The end of the game for us, forced within the limit, is answered before every other root", "A technique is a stretch of moves that ends nearer the goal", "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 90, 85, 83, 68). Tests of the piece only: the first stage of the roots (`roots::read_end`) on records of the dev set that failed for different causes before. This file names the game (a test source, not a layer crate).
//! Each record: the first step of the stage is the step the rules' referee gives (the test only), `Analysis::won` says so, and the strategy tree carries, for each legal reply, the ending step (or the rules' own end).
//! The causes (the table of `end_in_two_print`, before): (a) a whole plan of two own moves exists and answered no reply, the stretch was let go (`htmoH`); (b) the step is a sacrifice the exchange refused (`QGvE3`); (c) the reply's position was read for a picture it is not about, so the end after it was not seen, and every reply was read at once (`mfN0g`).
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::Limits;
use cs_tactics::roots::{end_maker, read_end, Given, Params};
use cs_tactics::subgoal::{Drop, Stretching, Strat};
use driver::{given, judge, leader_kind, world};

fn setup() -> (KernelGame, cs_tactics::sheet::base_graph::Static, cs_tactics::ledger::Worth, u8, Given) {
    let (g, st) = world("chess");
    let leader = leader_kind(&g, "chess");
    let kinds = g.kind_names();
    let worths: Vec<(u8, i64)> = given("chess", "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    (g, st, judge("chess"), leader, Given { leader, worths })
}

/// The first stage on a position: the first step, whether `won` says the end, the strategy's first node, and the legal replies after the step.
fn stage(fen: &str) -> (Option<String>, bool, Option<Strat>, usize) {
    let (g, st, j, leader, gv) = setup();
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let asker = g.turn(&s);
    let p = Params { k: 3, end_nodes: 200_000, tree_nodes: 4000 };
    let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let setup = Stretching { key: "t".into(), goal_kind: "t".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let (_, an) = read_end(&g, &st, &s, asker, &gv, &p, &j, Limits::default(), &mut WorkingMemory::new(), Some(&setup));
    let an = an.expect("the roots of the end have an end to ask");
    let names = g.place_names();
    let step = an.plan.as_ref().and_then(|p| p.steps.first()).map(|x| format!("{}{}", names[x.from as usize], names[x.to as usize]));
    let strat = match an.stretches.first() { Some(Some(Drop::Found(f))) => Some(f.strat.clone()), _ => None };
    let replies = strat.as_ref().map(|t| { let m = g.find_step(&s, t.step.0, t.step.1).expect("the step is legal"); g.moves(&g.apply(&s, &m)).len() }).unwrap_or(0);
    (step, an.won.is_some(), strat, replies)
}

/// Every legal reply has the end after it: the rules' own end, or one more step of ours that is the floor.
fn carries_every_reply(t: &Strat, legal: usize) {
    assert_eq!(t.replies.len(), legal, "every legal reply is in the tree");
    for r in &t.replies { assert!(r.ended.is_some() || r.next.as_ref().is_some_and(|n| n.win), "reply {} has no ending step", r.name); }
}

/// (a) A whole plan of two own moves exists (it answers no reply): the stretch for the end is asked all the same and its first step is the answer.
#[test]
fn a_whole_plan_of_two_does_not_let_go_the_stretch_for_the_end() {
    let (step, won, strat, legal) = stage("2k5/7p/pBp2N2/6p1/5R1q/1B4bb/PPP3P1/6QK b - - 0 24");
    assert_eq!(step.as_deref(), Some("h3g4"));
    assert!(won);
    carries_every_reply(&strat.expect("the strategy tree"), legal);
}

/// (b) The first step gives a unit up by the exchange: it is not refused on the way to the end of the game.
#[test]
fn a_sacrifice_is_not_refused_on_the_way_to_the_end() {
    let (step, won, strat, legal) = stage("4r1k1/3Pq1p1/pp4Qp/2p5/2Pp2R1/P7/2P2PPP/1R4K1 b - - 0 25");
    assert_eq!(step.as_deref(), Some("e7e1"));
    assert!(won);
    carries_every_reply(&strat.expect("the strategy tree"), legal);
}

/// (c) After a reply the other side's leader stands on another place: the end is read where it stands then (the last own move reads the end at its position, not the picture the step was named by), and a reply's position is read when the heap opens it.
#[test]
fn the_end_after_a_reply_is_read_where_the_leader_stands_then() {
    let (step, won, strat, legal) = stage("2Rr2k1/3P2pp/8/pP2P1qr/5p2/6P1/4Q1K1/4R3 b - - 2 38");
    assert_eq!(step.as_deref(), Some("g5g3"));
    assert!(won);
    carries_every_reply(&strat.expect("the strategy tree"), legal);
}

/// (e) A unit stays on a row whose line another unit shuts: the picture's first steps are the means of the removal of the shutter (the units that take it, or the shutter itself where it is ours), asked of the one generator of means. Before the mend such a picture named no first step.
#[test]
fn a_line_shut_by_a_unit_gives_the_steps_that_remove_it() {
    let (step, won, strat, legal) = stage("6rk/pp3ppp/1qb1rB2/3p4/3P2Q1/6R1/PP3PPP/3R2K1 w - - 4 23");
    assert_eq!(step.as_deref(), Some("f6g7"));
    assert!(won);
    carries_every_reply(&strat.expect("the strategy tree"), legal);
}

/// (f) A row nothing holds now is made in one move by another unit than the one the assignment chose: that unit's step onto a stop of the row is a first step of the picture as well.
#[test]
fn another_unit_that_makes_the_row_in_one_move_gives_its_step_too() {
    let (step, won, strat, legal) = stage("1Qqk1b1r/p1pnpppp/8/8/5B2/7P/PPP2PP1/3R2K1 w - - 5 19");
    assert_eq!(step.as_deref(), Some("f4c7"));
    assert!(won);
    carries_every_reply(&strat.expect("the strategy tree"), legal);
}

/// (d) A picture's stop that a unit of ours reaches by taking: the distance counts the legal step onto it (not a unit that cannot go there at all), and the first step of the assignment is that step. Before the mend a unit that could never reach the stop was given it at the same cost and the picture named no first step.
#[test]
fn a_stop_reached_by_taking_gives_its_first_step() {
    let (step, won, strat, legal) = stage("6rr/p1p2k2/1b1p1p2/5P2/2N2B2/2P2Ppp/P5P1/R4R1K b - - 1 27");
    assert_eq!(step.as_deref(), Some("h3g2"));
    assert!(won);
    carries_every_reply(&strat.expect("the strategy tree"), legal);
}
