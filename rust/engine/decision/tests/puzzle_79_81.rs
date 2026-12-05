//! PLAN 79.81 STEP 4 (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 71, 79, 83, 85): the puzzle print asks the core a list of records; a fixture file of three small records, written here, with an end in one own move each: the first step must be found and equal the answer. Test of the piece only: no set of puzzles. This file names the game (a test source).
#[path = "../examples/puzzle_print.rs"]
mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_tactics::limits::Limits;
use cs_tactics::roots::Given;
use puzzle::{ask_record, records_of, ruled, summary, GAME};

const FIXTURE: &str = r#"[
 {"id": "back_rank", "fen": "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", "answer": "a1a8", "themes": ["mateIn1"]},
 {"id": "queen_corner", "fen": "7k/8/6K1/8/8/8/Q7/8 w - - 0 1", "answer": "a2a8", "themes": ["mateIn1"]},
 {"id": "rook_edge", "fen": "7k/8/6K1/8/8/8/8/R7 w - - 0 1", "answer": "a1a8", "themes": ["mateIn1"]}
]"#;

#[test]
fn an_end_in_one_own_move_is_found_and_equals_the_answer() {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("puzzle_79_81_fixture.json");
    std::fs::write(&path, FIXTURE).unwrap();
    let recs = records_of(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(recs.len(), 3);
    assert_eq!(recs[1].themes, vec!["mateIn1".to_string()]);
    let (g, st) = (ruled(), puzzle::driver::world(GAME).1);
    let j = puzzle::driver::judge(GAME);
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = puzzle::driver::leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = puzzle::driver::given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let lim = Limits::default();
    let mut out = vec![];
    for r in &recs {
        let a = ask_record(&g, &st, &j, leader, &gv, r, &lim);
        println!("OBS 79.81 puzzle {}: step {:?}, answer {}, equal {}, kind {}, verdict {}, {:.2} s ({})", a.id, a.step, r.answer, a.right, a.kind, a.verdict, a.seconds, a.note);
        out.push(a);
    }
    for l in summary(&out) { println!("{l}"); }
    for (a, r) in out.iter().zip(recs.iter()) { assert!(a.right, "{}: the step {:?} is not the answer {}", a.id, a.step, r.answer); }
}

#[test]
fn a_record_without_the_keys_is_refused_not_guessed() {
    assert!(records_of("[{\"id\": \"x\"}]").is_err());
    assert!(records_of("{\"id\": \"x\"}").is_err());
}
