//! PLAN 79.96 STEP 3, THE LINES STANDING (setup as gain_in_two_79_86.rs; SYSTEM_SPEC 11 "Several goals pursued at once: the other side has one reply ..."; ledger rows 102, 98, 100). Tests of the piece only (this file names the game: a test source).
//! At a step of ours after which one own move is left, the position after the step is read with the other side given no move; the steps of ours there that reach the floor are the lines standing; a reply is tried against them by the same floor test and is opened only where none holds.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::Limits;
use cs_tactics::roots::{decide, end_maker, Analysis, Given, Params};
use cs_tactics::subgoal::{Drop, Strat, Stretching};
use driver::{given, judge, leader_kind, world};

/// The worth door's one implementation on main, its table the one fitted on game results that layer 3's fixture holds (read, never written).
fn worth() -> cs_tactics::subgoal::shell::ByUnits { cs_tactics::subgoal::shell::ByUnits::from_record(include_str!("../../value/tests/fixtures/value.fixture")).expect("the fitted table of layer 3's fixture") }

fn setup() -> (KernelGame, cs_tactics::sheet::base_graph::Static, cs_tactics::ledger::Worth, u8, Given) {
    let (g, st) = world("chess");
    let leader = leader_kind(&g, "chess");
    let kinds = g.kind_names();
    let worths: Vec<(u8, i64)> = given("chess", "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    (g, st, judge("chess"), leader, Given { leader, worths })
}

/// The staged analysis of a position as the puzzle driver asks it: the first step, the analysis, the strategy tree and the least gain of the stretch where one was settled, the legal replies after the step.
fn staged(fen: &str, lines: bool) -> (Option<String>, Analysis, Option<Strat>, Option<i64>, usize) {
    let (g, st, j, leader, gv) = setup();
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let asker = g.turn(&s);
    let p = Params { k: 3, end_nodes: 200_000, tree_nodes: 4000 };
    let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let an = decide(&g, &st, &s, asker, &gv, &p, &j, &worth(), Limits { lines_first: lines, ..Limits::default() }, &mut WorkingMemory::new(), Some(&setup));
    let names = g.place_names();
    let step = an.read.plan.as_ref().and_then(|p| p.steps.first()).map(|x| format!("{}{}", names[x.from as usize], names[x.to as usize]));
    let (strat, gain) = match an.read.stretches.first() { Some(Some(Drop::Found(f))) => (Some(f.strat.clone()), f.gain), _ => (None, None) };
    let replies = strat.as_ref().map(|t| { let m = g.find_step(&s, t.step.0, t.step.1).expect("the step is legal"); g.moves(&g.apply(&s, &m)).len() }).unwrap_or(0);
    (step, an, strat, gain, replies)
}

fn stats_of(an: &Analysis) -> cs_tactics::subgoal::DropStats { match an.read.stretches.first() { Some(Some(Drop::Found(f))) => f.stats.clone(), Some(Some(Drop::Silent { stats, .. })) => stats.clone(), _ => Default::default() } }

/// (a) A REPLY THAT BREAKS ONE LINE IS ANSWERED BY ANOTHER: a record of the end in two where, after the first step, the other side given no move leaves our end standing by more than one line. Replies are answered by a line standing and not opened; the step is that of reading every reply; the counts add up (replies = answered + defences opened); with the lines off every reply is opened and counted so.
#[test]
fn a_reply_that_breaks_one_of_two_lines_is_answered_by_the_other_and_not_opened() {
    let fen = "1k4rr/p1p5/Qb6/3P4/8/PR6/1P5p/R6K b - - 0 44";
    let (step0, an0, _, _, legal0) = staged(fen, false);
    let (step1, an1, strat1, _, legal1) = staged(fen, true);
    assert_eq!(step1, step0, "the first step is the same with the lines read first");
    assert_eq!(legal1, legal0);
    let (st0, st1) = (stats_of(&an0), stats_of(&an1));
    println!("OBS 79.96 test: {fen}: lines off: replies {} opened {} answered {}; lines on: replies {} answered {} opened {} broke {}", st0.replies, st0.defences_opened, st0.replies_answered, st1.replies, st1.replies_answered, st1.defences_opened, st1.defences_broke);
    assert_eq!(st0.replies_answered, 0);
    assert_eq!(st0.defences_opened, st0.replies, "with the lines off every reply is opened and counted so");
    assert!(st1.replies_answered > 0, "some reply is answered by a line standing: {st1:?}");
    assert_eq!(st1.replies, st1.replies_answered + st1.defences_opened, "the counts add up: {st1:?}");
    assert!(st1.defences_opened < st0.defences_opened, "fewer replies are opened with the lines read first");
    let t = strat1.expect("the strategy tree");
    assert_eq!(t.replies.len(), legal1, "every legal reply is in the tree, answered or opened");
    for r in t.replies.iter().filter(|r| r.answered.is_some()) { assert!(r.child.is_none() && r.next.as_ref().is_some_and(|n| n.win), "an answered reply is not a position of the stretch and its line is the floor"); }
}

/// (b) WHERE THE GAME GIVES NO PASS (the other side must answer a check) THERE ARE NO LINES AND EVERY REPLY IS OPENED, as before: the knight's step that gives check.
#[test]
fn where_the_game_gives_no_pass_every_reply_is_opened() {
    let fen = "4r3/1pk3b1/3p4/1R1P2N1/1pr1Pp1P/8/1P3K2/7R w - - 3 27";
    let (step0, _, _, gain0, _) = staged(fen, false);
    let (step, an, strat, gain, legal) = staged(fen, true);
    assert_eq!(step, step0);
    assert_eq!(gain, gain0);
    assert_eq!(step.as_deref(), Some("g5e6"));
    let st = stats_of(&an);
    assert_eq!(st.replies_answered, 0, "no line stands after a check: nothing answers a reply");
    assert_eq!(st.defences_opened, st.replies, "every reply is opened as before");
    assert!(st.replies as usize >= legal);
    let t = strat.expect("the strategy tree");
    assert!(t.replies.iter().all(|r| r.answered.is_none()));
}
