//! PLAN 79.87 STEP 3 (SYSTEM_SPEC 11 blocks "The roots are made and read stage by stage from the stake down", "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 91, 90, 85, 73; piece: tactical reasoner, layer 4). Tests of the piece only: one record a mend, each said without the record. This file may name the game: it is a test source.
//! (M0) a taking is lost at its stop only by what the other side wins there beyond what the step took (`reading::lost_at`, the one reading of the exchange at a stop): the unit of the other side that stands where the step ends is not a defect of a taking that wins more than it loses.
//! (M1) the other side's leader is a root of the stretch for gain: a step of ours that bears on it forces the other side's reply, so it is a candidate of the first own move, and the gain behind it (a unit of theirs on a line the leader shuts or must leave) is read after every reply.
//! (M2) a stage whose answer is a save of a unit of ours also asks the stretch for gain; a gain forced against every reply with the line's gain above nought ranks above the save.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::Lit;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::Limits;
use cs_tactics::roots::{decide, end_maker, Analysis, Given, Params};
use cs_tactics::subgoal::{analyse, defects, index_of, means_lazy, parse, DefectKind, Drop, Goal, Stretching, HOPEFUL_PRIORITY, How};
use driver::{given, judge, leader_kind, world};

/// PLAN 79.93: the worth door's one implementation on main, its table the one fitted on game results that layer 3's fixture holds (read, never written).
fn worth() -> cs_tactics::subgoal::shell::ByUnits { cs_tactics::subgoal::shell::ByUnits::from_record(include_str!("../../value/tests/fixtures/value.fixture")).expect("the fitted table of layer 3's fixture") }


fn setup() -> (KernelGame, cs_tactics::sheet::base_graph::Static, cs_tactics::ledger::Worth, u8, Given) {
    let (g, st) = world("chess");
    let leader = leader_kind(&g, "chess");
    let kinds = g.kind_names();
    let worths: Vec<(u8, i64)> = given("chess", "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    (g, st, judge("chess"), leader, Given { leader, worths })
}

/// The staged analysis of a position as the puzzle driver asks it: the first step, the analysis, the least gain of the stretch where one was settled.
fn staged(fen: &str) -> (Option<String>, Analysis, Option<i64>) {
    let (g, st, j, leader, gv) = setup();
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let asker = g.turn(&s);
    let p = Params { k: 3, end_nodes: 200_000, tree_nodes: 4000 };
    let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let an = decide(&g, &st, &s, asker, &gv, &p, &j, &worth(), Limits::default(), &mut WorkingMemory::new(), Some(&setup));
    let names = g.place_names();
    let step = an.read.plan.as_ref().and_then(|p| p.steps.first()).map(|x| format!("{}{}", names[x.from as usize], names[x.to as usize]));
    let gain = match an.read.stretches.first() { Some(Some(Drop::Found(f))) => f.gain, _ => None };
    (step, an, gain)
}

fn row(text: &str) -> Lit {
    let w: Vec<&str> = text.split_whitespace().collect();
    Lit::pos(w[0], &w[1..])
}

/// (M0) The unit of ours takes the queen on the place the other side's rook covers: the rook wins the queen back and the king takes the rook, so the step wins more than it loses and the stop is not lost; and the goal "a unit of ours stands there" has a plan, the stage answers with the taking.
const TAKING_COVERED: &str = "8/ppr3pp/1q2Q1n1/3p1k2/3P4/B6P/P4PP1/4R1K1 b - - 2 24";

#[test]
fn a_taking_is_not_lost_at_its_stop_by_what_it_took() {
    let (g, st, j, _, _) = setup();
    let s = KernelGame::from_fen("chess", TAKING_COVERED).unwrap().initial();
    let goal = Goal::new(1, row("unit black ?k e6"));
    let idx = index_of(&g, &st, &s, &goal.says);
    let part = &parse(&g, &goal.says).parts[0];
    let m = means_lazy(&g, &s, 1, part, 1, false).into_iter().find(|m| matches!(m.how, How::Step) && g.place_names()[m.from as usize] == "b6").expect("the queen's step is a means");
    let index_after = |x: &<KernelGame as Game>::State| index_of(&g, &st, x, &goal.says);
    let ds = defects(&g, &s, &idx, 1, part, &[], &m, &j, &index_after);
    assert!(!ds.iter().any(|d| d.kind == DefectKind::StopLost), "the stop is not lost: the step took more than the exchange there wins back; defects {:?}", ds.iter().map(|d| d.kind).collect::<Vec<_>>());
    let t = analyse(&g, &st, &s, 1, &[goal], &HOPEFUL_PRIORITY, &j, Limits::new(3, 4000), &mut WorkingMemory::new(), None).shown.remove(0);
    assert!(t.verdict.cost().is_some_and(|c| c >= 1), "the taking has a plan: {}", t.verdict.word());
    let (step, an, _) = staged(TAKING_COVERED);
    assert_eq!(step.as_deref(), Some("b6e6"));
    assert!(an.roots.iter().all(|r| r.worth == Some(9)), "the stage of the unit taken answered");
}

/// (M1) A step that bears on the other side's leader and leaves a unit behind it (or one it must leave unguarded) to be taken after every reply: the leader's picture makes it a candidate of the first own move; the stretch's gain is the worth of the unit taken.
#[test]
fn a_step_that_bears_on_the_other_leader_is_a_candidate_and_the_gain_behind_it_is_read() {
    let (step, an, gain) = staged("4r1k1/B4pp1/8/7p/2B5/5KPb/2P4P/3R4 b - - 0 27");
    assert_eq!(step.as_deref(), Some("h3g4"), "the bishop bears on the leader and takes the rook behind it");
    assert_eq!(gain, Some(5), "the least gain over the replies is the rook");
    assert!(an.read.won.is_none(), "the end of the game is not forced here: the gain is");
    let (step, _an, gain) = staged("8/8/2K5/1rp5/1k6/8/7R/8 w - - 2 51");
    assert_eq!(step.as_deref(), Some("h2b2"), "with no unit of theirs that bears is borne on, the leader's picture alone names the step");
    assert_eq!(gain, Some(5));
}

/// (M2) A stage whose floor is a save of a unit of ours (the exchange after it is not lost) asks the stretch for gain too: the line that forces a gain above nought against every reply is the answer, the save is not.
#[test]
fn a_gain_forced_against_every_reply_ranks_above_a_save_of_our_unit() {
    // the queen is borne on; the step that checks with a rook wins the borne queen's price back and more, the plain steps of the queen win nothing
    let (step, _an, gain) = staged("6k1/ppp2pp1/5n1p/3P1q2/2PPr2N/3Q3P/P4PP1/R5K1 b - - 3 20");
    assert_eq!(step.as_deref(), Some("e4e1"));
    assert_eq!(gain, Some(4));
    // a unit of ours is saved by a trade (nothing won); the step that takes a unit and keeps more than it gives is the answer
    let (step, _an, gain) = staged("r1r3k1/5pp1/4p3/np1pPb1p/3P1P2/PN3N1P/6P1/2R2RK1 w - - 0 20");
    assert_eq!(step.as_deref(), Some("c1c8"));
    assert_eq!(gain, Some(3));
}
