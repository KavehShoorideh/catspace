//! PLAN 79.84 STEPS 2 AND 3 (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN", the roots from the stake down, "The heap's key is weighted by the stake"; ledger rows 73, 71, 79, 86, 90). Tests of the piece only: the stages of `roots::decide` and the floor of a gain, each on a record of the dev set that failed for a different cause before. This file names the game (a test source, not a layer crate).
//! The causes (the table of `unit_won_print`, before): (a) a gain on offer was a tick, no root: the unit the line takes had no goal; (b) a position where the rules give the other side no move had no roots at all; (c) a danger of the stake `Royal` was answered before any gain although a gain that meets it exists; (d) every root of every stake was made and read before the answer was taken (here: only the stage that answers is made).
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::limits::Limits;
use cs_tactics::roots::{decide, Analysis, Given, Params};
use cs_tactics::subgoal::replies::gain_kept;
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

/// The first step of the staged analysis and the analysis.
fn staged(fen: &str) -> (Option<String>, Analysis) {
    let (g, st, j, _, gv) = setup();
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let asker = g.turn(&s);
    let p = Params { k: 3, end_nodes: 200_000, tree_nodes: 4000 };
    let an = decide(&g, &st, &s, asker, &gv, &p, &j, &worth(), Limits::default(), &mut WorkingMemory::new(), None);
    let names = g.place_names();
    let step = an.read.plan.as_ref().and_then(|p| p.steps.first()).map(|x| format!("{}{}", names[x.from as usize], names[x.to as usize]));
    (step, an)
}

/// (a) and (b): the unit the line takes stands where a unit of ours bears on it and the exchange is won, and the rules give the other side no move (our leader is attacked): the gain is a root and its first step is the taking.
#[test]
fn a_gain_on_offer_is_a_root_even_where_the_other_side_has_no_move_to_read() {
    let (step, an) = staged("8/8/2k5/P1p5/2K5/4np2/8/3N4 w - - 1 55");
    assert_eq!(step.as_deref(), Some("d1e3"));
    assert!(an.roots.iter().any(|r| r.worth == Some(3) && r.ends.len() == 1 && r.ticked.is_none()), "the unit taken has a root with an end");
}

/// (a), (d): a gain of the greatest worth on offer: the stage of that worth answers and no stage below it is made (every root of the answer is of that stake).
#[test]
fn a_gain_on_offer_is_answered_by_its_stage_and_the_stages_below_are_not_made() {
    let (step, an) = staged("1k1rq1nr/pp5p/2nb1p2/2pN3Q/3pPB1P/3P3B/PPP5/R4K1R b - - 1 20");
    assert_eq!(step.as_deref(), Some("e8h5"));
    assert!(an.roots.iter().all(|r| r.worth == Some(9)), "only the stage of the worth that answers was made");
}

/// (c): the other side has its end of our leader in one own move; the gain that takes the unit that threatens it meets the danger and is the answer, before the answer of the stake `Royal` (which was another step).
#[test]
fn a_gain_that_meets_the_danger_is_answered_before_the_answer_of_the_danger() {
    let (step, _) = staged("1r3k2/p3brp1/3N3p/1R2p3/1n1p1p2/5P2/PPP2BPP/3R2K1 b - - 2 27");
    assert_eq!(step.as_deref(), Some("e7d6"));
}

/// (e) A step that only bears on a unit of theirs (a threat: the unit may step away) does not answer a stage before a taking whose gain is kept, a stage below: the queen's attack (stake 9) is a threat, the taking of the bishop (stake 3) is a gain.
#[test]
fn a_threat_to_a_great_unit_does_not_outrank_a_gain_that_is_kept() {
    let (step, _) = staged("2kr3r/pp2npp1/5q1p/Q7/3bPB2/5N2/PP3PPP/R3R1K1 b - - 4 18");
    assert_eq!(step.as_deref(), Some("f6f4"));
}

/// (f) A step that only guards a unit of ours that nothing bears on yet (the other side needs a move first) does not answer a stage before a taking whose gain is kept: a danger answered first is one that holds now.
#[test]
fn a_guard_of_a_unit_nothing_bears_on_does_not_outrank_a_gain_that_is_kept() {
    let (step, _) = staged("rn1qkbnr/pp1b1ppp/4P3/1Bp5/1P6/8/P1PP1PPP/RNBQK1NR b KQkq - 0 5");
    assert_eq!(step.as_deref(), Some("d7b5"));
    let (step, _) = staged("r4rk1/pb6/2q1p1pp/1p2Qp2/2pn1n2/P1P2N2/1P3BPP/2R2RK1 w - - 0 25");
    assert_eq!(step.as_deref(), Some("f2d4"));
}

/// (g) TIME, in the owner: the memo of ways of the arena is dropped only above what an opening changed, a way is asked for only where one can be had (`has_way`), and the roots of the end are read once. A position whose reading took ninety seconds (the stop of a root and the end at once each composed every way of the whole tree at every defect read) is read within the seconds a puzzle may take and has an answer.
#[test]
fn a_position_that_took_ninety_seconds_is_read_in_the_seconds_a_puzzle_may_take() {
    let t = std::time::Instant::now();
    let (step, _) = staged("r1b1r1k1/ppp4p/5QpP/2b1n3/2Pq2N1/2NP2P1/PP6/2KR1B1R b - - 0 19");
    let secs = t.elapsed().as_secs_f64();
    assert!(secs <= cs_tactics::limits::PUZZLE_SECONDS, "{secs} s");
    assert!(step.is_some());
}

/// The floor of a gain: after the taking, the unit of ours stands on the place and no reply wins back as much as was taken (`replies::gain_kept`). A knight taken by a knight that a pawn guards: the taking is kept when it is taken back for less.
#[test]
fn the_floor_of_a_gain_says_kept_and_not_kept() {
    let (g, _st, j, _, _) = setup();
    let names = g.place_names();
    let at = |n: &str| names.iter().position(|x| x == n).unwrap() as u16;
    // the knight on e3 is taken by the knight from d1 and nothing of the other side bears on e3: kept
    let s = KernelGame::from_fen("chess", "8/8/2k5/P1p5/2K5/4np2/8/3N4 w - - 1 55").unwrap().initial();
    let m = g.find_step(&s, at("d1"), at("e3")).unwrap();
    let after = g.apply(&s, &m);
    assert!(gain_kept(&g, &j, &after, g.turn(&s), at("e3"), 3));
    // a unit of ours is not on the place: not kept
    assert!(!gain_kept(&g, &j, &after, g.turn(&s), at("h8"), 3));
    // a taking that the other side wins back for more: the greatest unit takes a unit guarded by another, and is taken: not kept
    let s = KernelGame::from_fen("chess", "4k3/8/3p4/4p3/8/8/4Q3/K7 w - - 0 1").unwrap().initial();
    let m = g.find_step(&s, at("e2"), at("e5")).unwrap();
    let after = g.apply(&s, &m);
    assert!(!gain_kept(&g, &j, &after, g.turn(&s), at("e5"), 1));
}
