//! PLAN 79.91 STEP 4, THE GATHERER (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN" (6) and "A proposer of sub-goals and a searcher that verifies them", the two labels and the switch; ledger rows 96, 95, 86). Tests of the piece only. This file names the game (a test source).
//! (a) With gathering off nothing is written and no answer changes: a line played with the rows file and without it is the same line, and the one without writes no file. (b) With it on the rows are the ONE writer's: simulation rows when the searcher answered, in-game rows when the line was played. (c) A goal had at a later position of the fixture game gets `had` with its count of single moves.
#[path = "../examples/game_label_print.rs"]
mod label;
#[path = "../examples/subgoal_drive_print.rs"]
mod print;
use cs_tactics::limits::{Limits, LINE_MOVES, OPPONENT_NODES};
use cs_tactics::subgoal::shell::Label;
use print::{play, ruled, Opp};

const GAME_FIXTURE: &str = include_str!("fixtures/game_label_79_91.txt");

/// (c) The fixture game is read from the file the print reads: the proposals at the third own move are had at the next position (our step ends the game), after one single move; the rows of the other positions say not had where their formula never held, with no count.
#[test]
fn a_goal_had_at_a_later_position_of_the_game_gets_had_with_its_count_of_single_moves() {
    let mut lines = GAME_FIXTURE.lines();
    let start = lines.next().unwrap();
    let moves: Vec<&str> = lines.next().unwrap().split_whitespace().collect();
    assert_eq!(moves.len(), 5, "the fixture game is three own moves and two replies");
    let (g, st) = label::driver::world(label::driver::GAME);
    let leader = label::driver::leader_kind(&g, label::driver::GAME);
    let rows = label::label_game(&g, &st, &label::driver::judge(label::driver::GAME), leader, start, &moves, 3).expect("the game is read");
    for (own, r) in &rows { println!("OBS 79.91 test: own move {own}: {}", r.line()); }
    assert!(rows.iter().all(|(_, r)| matches!(r.label, Label::InGame { .. })), "every row of this writer is an in-game row");
    let last: Vec<_> = rows.iter().filter(|(own, _)| *own == 3).collect();
    assert!(!last.is_empty(), "the third own move has a proposal");
    assert!(last.iter().all(|(_, r)| matches!(r.label, Label::InGame { had: true, after_single_moves: Some(1) })), "its goal holds at the position our step made, one single move later: {last:?}");
    for (_, r) in rows.iter().filter(|(_, r)| matches!(r.label, Label::InGame { had: false, .. })) { assert!(matches!(r.label, Label::InGame { had: false, after_single_moves: None })); }
    assert!(rows.iter().any(|(_, r)| matches!(r.label, Label::InGame { had: false, .. })), "a goal never had is said so");
}

/// (a) and (b): the same start played down twice, the first without a rows file (gathering off), the second with one (on). The line is the same; the first writes nothing; the second's rows are simulation rows (one for each proposal the searcher answered) and in-game rows.
#[test]
fn with_gathering_off_nothing_is_written_and_no_answer_changes_and_with_it_on_the_rows_are_the_one_writers() {
    let g = ruled();
    let (_, st) = label::driver::world(label::driver::GAME);
    let bare = cs_game::kernel::KernelGame::new(label::driver::GAME, 518).unwrap();
    let leader = label::driver::leader_kind(&bare, label::driver::GAME);
    let j = label::driver::judge(label::driver::GAME);
    let lim = Limits::default();
    let start = "8/8/8/7Q/8/3K4/5k2/8 w - - 0 1";
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/experiments/plan_79_91");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rows_test.jsonl");
    let _ = std::fs::remove_file(&path);
    let off = play(&g, &st, start, 3, leader, &j, 2 * LINE_MOVES, Opp::Nodes(OPPONENT_NODES), false, &lim, &None, None);
    assert!(!path.exists(), "with gathering off nothing is written");
    let on = play(&g, &st, start, 3, leader, &j, 2 * LINE_MOVES, Opp::Nodes(OPPONENT_NODES), false, &lim, &None, Some(&path));
    let played = |p: &print::Played| -> Vec<String> { p.log.iter().filter(|l| l.starts_with("PLAYED ") || l.starts_with("THE OTHER SIDE PLAYED ")).map(|l| l.split(';').next().unwrap().to_string()).collect() };
    assert_eq!(played(&off), played(&on), "no answer changes");
    assert_eq!(off.stop, on.stop);
    assert_eq!(off.moves, on.moves);
    let text = std::fs::read_to_string(&path).expect("with gathering on the rows are written");
    let rows: Vec<&str> = text.lines().collect();
    let sim = rows.iter().filter(|l| l.contains("\"kind\":\"simulation\"")).count();
    let game = rows.iter().filter(|l| l.contains("\"kind\":\"in_game\"")).count();
    println!("OBS 79.91 test: the line of {} own moves written with gathering on: {} rows, {} simulation and {} in-game, in {}", on.moves, rows.len(), sim, game, path.display());
    assert!(sim >= on.moves, "one simulation row for each proposal the searcher answered (at least one for each own move)");
    assert!(game >= on.moves, "one in-game row for each proposal of each own move played");
    assert_eq!(sim + game, rows.len(), "nothing else is written");
    assert!(rows.iter().all(|l| l.contains("\"own_move\":")));
}
