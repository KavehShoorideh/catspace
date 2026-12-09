//! PLAN 79.115 STAGE 1 (`subgoal::race`; SYSTEM_SPEC 11 block "Each side has its own goals, kept and rolled forward ..."; ledger row 114): THE PIECE ONLY. (a) the record is produced on the two positions in hand, one record for each first step the decision of `main` considers, each either a race or a said reason for none; (b) `main`'s answer and its steps are the same with the record produced as without it (the record reads, it does not decide: the decision is asked first and the record is made after it, from a memory of its own); (c) the record's own text says it is a least count, not a proof; (d) the same call with the side changed: the goals of the other side at a position are made by the one function `goals_of_side`.
//! Run: `timeout 1800 cargo test --offline --release -p cs_decision --test race_79_115 -- --nocapture`.
#[path = "../examples/race_print.rs"]
mod race_print;
use race_print::{run, FORK, RECORD};

fn produced(tag: &str, fen: &str) {
    let with = run(tag, fen, true);
    let without = run(tag, fen, false);
    for l in &with.lines { println!("{l}"); }
    assert!(!with.step_names.is_empty(), "the decision considers steps");
    assert_eq!(with.races.len(), with.step_names.len(), "one record for each first step the decision considers");
    for (r, n) in with.races.iter().zip(&with.step_names) {
        assert!(r.race.is_some() || !r.why_none.is_empty(), "step {n}: a race, or why there is none");
    }
    assert!(with.races.iter().any(|r| r.race.is_some()), "at least one step has a race on {tag}");
    // the record reads: the answer and the steps of the decision are the same with it as without it
    assert_eq!(with.answer, without.answer, "main's answer is unchanged by producing the record");
    assert_eq!(with.step_names, without.step_names, "main's steps are unchanged by producing the record");
    for r in with.races.iter().filter(|r| r.race.is_some()) { assert!(!r.theirs.is_empty(), "the other side's goals were made by the same call with the side changed"); }
    for r in with.races.iter().filter_map(|r| r.race.as_ref()) {
        let w = r.words();
        assert!(w.contains("LEAST") && w.contains("not a proof"), "{w}");
    }
}

#[test]
fn the_record_on_the_position_of_against_79_105() { produced("FORK", FORK); }

#[test]
fn the_record_on_record_8jpRQ() { produced("8jpRQ", RECORD); }
