//! PLAN 79.82 STEP 2 (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN", the end picture and the roots; ledger rows 68, 69, 73). Tests of the piece only: one small test for each mend, each on a position made (or taken) for it. This file names the game and its units (a test source, not a layer crate).
//! The mends, by owner: (1) `endpicture`, the place beyond the target on a line is closed by the run-on of a bearer from the side it stands on (a unit beside the target needs another of ours to hold its place); (2) `endpicture`, a neighbour the target's side holds may be taken; (3) `endpicture`, the nearest end is asked as far as it could come; (4) `subgoal`, rows that name a part's unit are read with it; (5) `subgoal`, each way of composing an 'and' has its own count against the fuse; (6) `subgoal`, the end of the game in one own move is answered first, after which the other side has no answer (the mirror), and the reading stops; (7) `roots`, the roots of the end of the game are made first and alone.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::endpicture::{imagine_end, imagine_nearest, Ask, EndAsk, Limits as EndLimits, Target};
use cs_tactics::limits::Limits;
use cs_tactics::roots::{decide, Given, Params};
use cs_rep::working::WorkingMemory;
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

/// The nearest imagined end of the other side's leader for the side to move, and the first moves of its ways.
fn nearest(fen: &str) -> (u32, Vec<String>, Option<String>) {
    let (g, st, j, leader, _) = setup();
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let asker = g.turn(&s);
    let list = imagine_nearest(&EndAsk { game: &g, board: &st, state: &s, asker, target: Target { side: 1 - asker, kind: leader, ask: Ask::Ended }, limits: EndLimits { k: 3, nodes: 200_000 }, judge: &j, prior: None, xray: true });
    let e = list.ends.first().expect("an end is imagined");
    (e.price, e.first_moves(), e.step.as_ref().map(|x| x.to.clone()))
}

/// The first step of the decision, whether the answer is the end of the game PROVEN with one move to go (its key is royal times chance one over one single move: a goal of ours had in one own move, with no answer for the other side), what the heap opened in the reading that holds the answer, and how many goals of the other side were read (none: the line proven against every reply has none).
fn staged(fen: &str) -> (Option<String>, bool, usize, usize) {
    let (g, st, j, _, gv) = setup();
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let asker = g.turn(&s);
    let p = Params { k: 3, end_nodes: 200_000, tree_nodes: 4000 };
    let an = decide(&g, &st, &s, asker, &gv, &p, &j, &worth(), Limits::default(), &mut WorkingMemory::new(), None);
    let names = g.place_names();
    let step = an.read.plan.as_ref().and_then(|p| p.steps.first()).map(|x| format!("{}{}", names[x.from as usize], names[x.to as usize]));
    let proven = an.decision.answer.as_ref().is_some_and(|c| c.row.p >= 1.0 && c.row.moves == 1);
    (step, proven, an.read.log.len(), an.decision.theirs.len())
}

/// (1) A bearer beside the target on a line, held by a pawn of ours: the place beyond the target is closed by the run-on (the target may not take the bearer, which is borne on).
#[test]
fn a_bearer_beside_the_target_is_read_with_the_place_beyond_closed() {
    let (price, first, _) = nearest("2r5/p1r4p/P3p1p1/2Rp1p2/kP6/7P/5PP1/1R4K1 w - - 0 32");
    assert_eq!(price, 1, "the end at the target's own place is one own move away");
    assert!(first.contains(&"c5a5".to_string()), "the bearer comes beside the target: {first:?}");
}

/// (1) The same where the bearer is held by a unit of a kind that is not a pawn, and the place beyond the target is the edge side of the line.
#[test]
fn a_bearer_beside_the_target_held_by_a_knight() {
    let (price, first, _) = nearest("6k1/1p3pbp/p3p1p1/3p4/P2P1n2/NP3r2/3Q1P1K/2R3R1 b - - 0 30");
    assert_eq!(price, 1);
    assert!(first.contains(&"f3h3".to_string()), "{first:?}");
}

/// (1) The place beyond the target is borne on NOW by the unit that will leave: it is closed by the run-on of the bearer all the same (the row that it stays borne is not asked).
#[test]
fn a_place_beyond_the_target_that_the_mover_bears_now_is_closed_by_the_run_on() {
    let (price, first, _) = nearest("r3k2r/pppq1p1p/3p1Q1R/2bNp3/3nP3/3P4/PP3PP1/3K1B2 w kq - 3 17");
    assert_eq!(price, 1);
    assert!(first.contains(&"f6h8".to_string()), "{first:?}");
}

/// (2) A neighbour the target's side holds, taken by a unit of ours that another of ours holds: the end is one own move away.
#[test]
fn a_neighbour_the_target_holds_may_be_taken() {
    let (price, first, _) = nearest("r1b3k1/pp1n2pp/2p1p2r/2Pp1B2/3P1PPq/2N2P2/PPQN2KP/4RR2 b - - 0 18");
    assert_eq!(price, 1);
    assert!(first.contains(&"h4h2".to_string()), "{first:?}");
}

/// (3) The nearest end is the first end of the whole list (the candidates beyond the bound are not priced deeper than a nearer end).
#[test]
fn the_nearest_end_is_the_first_end_of_the_list() {
    let (g, st, j, leader, _) = setup();
    for fen in [
        "2r5/p1r4p/P3p1p1/2Rp1p2/kP6/7P/5PP1/1R4K1 w - - 0 32",
        "r1b3k1/pp1n2pp/2p1p2r/2Pp1B2/3P1PPq/2N2P2/PPQN2KP/4RR2 b - - 0 18",
        "8/5pk1/3P4/1p2p3/1P2NpP1/2P2Pbp/5qP1/3Q3K b - - 1 37",
        "r5k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
        "7k/8/6K1/8/8/8/8/R7 w - - 0 1",
    ] {
        let s = KernelGame::from_fen("chess", fen).unwrap().initial();
        let asker = g.turn(&s);
        let a = EndAsk { game: &g, board: &st, state: &s, asker, target: Target { side: 1 - asker, kind: leader, ask: Ask::Ended }, limits: EndLimits { k: 3, nodes: 200_000 }, judge: &j, prior: None, xray: true };
        let (all, near) = (imagine_end(&a), imagine_nearest(&a));
        let sig = |l: &cs_tactics::endpicture::EndList| l.ends.first().map(|e| (e.at_name.clone(), e.price, e.safe, e.first_moves(), e.lacks()));
        assert_eq!(sig(&all), sig(&near), "{fen}");
        assert!(near.nodes <= all.nodes, "the bound does not spend more: {fen}");
    }
}

/// (4) A row that names the unit of a part is read with it: the line the bearer must stand on is enforced (a queen on the far file is a way to bear on the place but not a way for the end).
#[test]
fn rows_that_name_a_parts_unit_are_read_with_it() {
    let (step, _, _, _) = staged("r2r2k1/1p3pp1/q1p1p1p1/p3P1b1/P2P3Q/1P1n3R/1B3PPP/2R3K1 w - - 0 27");
    assert_eq!(step.as_deref(), Some("h4h8"), "the queen goes beside the target on its line, not to the place that bears on it from off the line");
}

/// (5) An 'and' of four rows that one unit closes from one stop is had in one own move: the assignments tried for one way of composing do not use up the count of the other.
#[test]
fn an_and_of_four_rows_one_unit_closes_is_had_in_one_move() {
    let (step, won, _, _) = staged("3q1rk1/3p2p1/r3p2B/p2p4/7b/6Q1/P1P2PPP/1R3RK1 w - - 1 20");
    assert_eq!(step.as_deref(), Some("g3g7"));
    assert!(won);
}

/// (6) PLAN 79.89: the end of the game for us in one own move is the answer although our own leader is in danger, and it comes out of the key (royal, chance one, one move: above the danger, which is read from nowhere); no goal of the other side was read after the step, since the line is proven against every reply.
#[test]
fn the_end_of_the_game_in_one_move_has_the_greatest_key_and_no_goal_of_theirs_is_read_after_it() {
    // our own leader is attacked (the other side's queen and rook bear on its corner); we have the end of theirs in one move
    let (step, won, opened, theirs) = staged("7Q/pk1p4/np2r3/8/1P2b3/P4qPp/7P/K1R1R3 w - - 2 41");
    assert_eq!(step.as_deref(), Some("h8c8"));
    assert!(won, "the answer is the end proven with one move to go");
    assert_eq!(opened, 0, "no opening of the heap after the end was had");
    assert_eq!(theirs, 0, "no goal of the other side read after a step that begins a proven line");
}

/// (6) A one-move plan that gives the check but that the other side has an answer to (the checker may be taken by another unit of its side) is not the end: the answer is a plan after which it has none.
#[test]
fn a_check_the_other_side_can_answer_is_not_the_end() {
    let (step, won, _, _) = staged("8/5pk1/3P4/1p2p3/1P2NpP1/2P2Pbp/5qP1/3Q3K b - - 1 37");
    assert!(won);
    assert!(matches!(step.as_deref(), Some("h3g2") | Some("f2g2")), "{step:?}");
}

/// (7) Where no end exists, the answer is not the end of the game.
#[test]
fn where_there_is_no_end_in_one_move_the_answer_is_not_the_end() {
    let (_, won, _, _) = staged("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    assert!(!won);
}
