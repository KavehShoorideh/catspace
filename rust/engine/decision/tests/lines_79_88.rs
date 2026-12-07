//! PLAN 79.88 STEP 1, THE TEST OF THE PROPERTY (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 79, 87, 88, 89; piece: tactical reasoner). This file names the game (a test source).
//! THE PROPERTY: the lines of the game driver (every own step and every reply) are those of `fixtures/lines_79_100.txt` (PLAN 79.100: written anew where the walk compares the stretches it settles; the file of plan 79.88, written BEFORE any change of the engine in that plan, is kept beside it), written by `subgoal_drive_print lines write` (twelve starts of the 60-start game test). The whole twelve take minutes, so this test plays the four shortest (`HELD`); `subgoal_drive_print lines check <file>` plays all twelve.
//! Run with a timeout: `timeout 900 cargo test --offline --release -p cs_decision --test lines_79_88 -- --nocapture`.
#[path = "../examples/subgoal_drive_print.rs"]
mod print;
use print::{line_of, LINES};
use rayon::prelude::*;

/// PLAN 79.100 (4): the lines as the walk plays them now (it keeps the best stretch it settles and widens where none settles); `fixtures/lines_79_88.txt` is the file of plan 79.88, kept for the compare (`subgoal_drive_print lines check|compare`).
const LINES_FILE: &str = include_str!("fixtures/lines_79_100.txt");

/// The four shortest of the twelve (two of each unit), by their index in `LINES`.
const HELD: [usize; 4] = [2, 3, 8, 9];

#[test]
fn the_lines_are_those_written_before_the_change() {
    let was: Vec<&str> = LINES_FILE.lines().collect();
    assert_eq!(was.len(), LINES.len(), "the file holds a record for every start");
    let now: Vec<(usize, String)> = HELD.par_iter().map(|&i| { let (u, s, w) = LINES[i]; (i, line_of(u, s, w).0) }).collect();
    let mut bad = vec![];
    for (i, rec) in &now {
        println!("OBS 79.88 line {i}: {}", if *rec == was[*i] { "the same" } else { "DIFFERS" });
        if *rec != was[*i] { bad.push(format!("line {i}:\n  was {}\n  now {rec}", was[*i])); }
    }
    for b in &bad { println!("{b}"); }
    assert!(bad.is_empty(), "{} lines differ", bad.len());
}
