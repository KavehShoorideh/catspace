//! PLAN 79.123 (2), THE SOUNDNESS OF THE READ SET OF A PROOF, BY REPLAY (SYSTEM_SPEC 11; ledger rows 113, 112; tactical reasoner, layer 4; `cs_tactics::proof_read`).
//! WHAT IS CHECKED (the piece only): for small positions the proof-number kind proves, every proven position of the trees, and every position that holds the same on every place of its read set (`ReadSet::stands_at` over the occupancy, 79.123 second
//! step), with the same side to move and the same own moves left:
//!   (1) THE PROOF IS REPLAYED there (`replay` of the shared file: the proving step must be a step there, and every legal reply there a reply of the tree whose position replays in turn, down to the rules' end with the asker's win) and must stand. This is the
//!       check with teeth: a fresh search may prove a position by ANOTHER proof, the replay says whether THIS proof stands, which is what the read set claims.
//!   (2) the position is searched FRESH (a decision under `with_proof_number` at that position, its end asked first at those own moves) and must be proven there.
//! Two kinds of other position: (a) the other side's other moves into a position of ours beside a proven one (the siblings), (b) one unit of either side put on another empty place (`Placed::relocate`): EVERY such position the read set lets stand is
//! replayed, and for each unit the first `PER_UNIT` of them searched fresh, the places on a line with the read set first. A failure means the read set misses something the proof read: it is traced to the question whose places were missing and the
//! rule mended, the test is not weakened.
//! The positions: records of `ends_in_two_79_83.json` (the checks and their answers) and `quiet_mates_79_123.json` (made for this plan: a quiet first step after which every reply is answered by an end in one, so that the other side's moves that do not
//! touch the end are siblings; remade by `decision/examples/quiet_mates_make.rs`). The records are read one after another. (A first guess that decisions read beside each other on other threads differ, through the order the table of names is filled
//! in, was tested and ruled out: the run it rested on had been given other arguments; the plan note, 79.123 second step.)
//! Run: `timeout 1800 cargo test --offline --release -p cs_decision --test proof_read_79_123 -- --nocapture`.
#[path = "../examples/proof_read_print.rs"]
mod pr;
use pr::puzzle::records_of;
use pr::{ask_reads, moved_check};

/// The budget of positions of a turn of the end (`Limits::win_nodes`'s default).
fn nodes() -> u64 { cs_tactics::limits::Limits::default().win_nodes }

/// The made fixture, the first `SAMPLE` records of `ends_in_two`, and the three records on which the replay found the read set short before the leader was read with its own relations (a pawn of its side put elsewhere opened a way out; 79.123 note (5)).
fn records() -> Vec<pr::puzzle::Record> {
    let mut recs = records_of(include_str!("fixtures/quiet_mates_79_123.json")).unwrap();
    let two = records_of(include_str!("fixtures/ends_in_two_79_83.json")).unwrap();
    recs.extend(two.iter().take(SAMPLE).cloned());
    recs.extend(two.into_iter().skip(SAMPLE).filter(|r| FOUND_SHORT.contains(&r.id.as_str())));
    recs.extend(records_of(include_str!("fixtures/ends_in_one_79_82.json")).unwrap().into_iter().filter(|r| FOUND_SHORT_ZONE.contains(&r.id.as_str())));
    recs
}

/// The records of `ends_in_two` where the replay found the read set short (see `records`).
const FOUND_SHORT: [&str; 3] = ["8ADO5", "uhMGL", "ts3qz"];
/// The records of `ends_in_one` where the replay found the zone short before the refused steps of a unit read by its steps were read (79.123 second step: a unit put on the line that refused the leader's step let it out).
const FOUND_SHORT_ZONE: [&str; 9] = ["41iCz", "DBcAO", "OwDlV", "rAKmz", "gSuP2", "ejWKi", "ZwaWp", "pGUaf", "nFh3R"];

/// THE SIBLINGS (a): at every sibling whose difference misses the proven position's read set the proof stands (replayed) and a fresh search proves it; and some do miss and replay (the test is not empty).
#[test]
fn at_every_sibling_that_misses_the_read_set_the_proof_stands() {
    let recs = records();
    let (mut sibs, mut miss, mut stands, mut fresh, mut failed, mut size) = (0usize, 0usize, 0usize, 0usize, vec![], 0usize);
    for r in &recs {
        for s in &ask_reads(r, nodes(), true).sibs {
            sibs += 1; size += s.size;
            if !s.stands { continue; }
            miss += 1;
            if s.replayed == Some(true) { stands += 1; }
            if s.fresh == Some(true) { fresh += 1; }
            if s.replayed == Some(false) || s.fresh != Some(true) { failed.push(format!("{}: proven after {}, sibling {} (replayed {:?}, fresh {:?})", s.id, s.proven_via, s.via, s.replayed, s.fresh)); }
        }
    }
    println!("OBS 79.123 (2a) records {} | siblings {sibs} | the same on the read set {miss} | the proof replayed stands {stands} | proven by a fresh search {fresh} | failed {} | mean size of the read sets compared {:.1} places", recs.len(), failed.len(), size as f64 / sibs.max(1) as f64);
    for f in &failed { println!("FAILED {f}"); }
    assert!(stands > 0, "some sibling misses a read set and the proof is replayed there (the test is not empty)");
    assert!(failed.is_empty(), "at every sibling that misses the read set the proof stands and a fresh search proves it: {failed:?}");
}

/// ONE UNIT PUT ON ANOTHER PLACE (b): at every such position whose difference misses the read set the proof stands (replayed) and a fresh search proves it.
#[test]
fn at_every_position_with_one_unit_moved_outside_the_read_set_the_proof_stands() {
    let recs = records();
    let (mut compared, mut asked, mut stands, mut unread, mut searched, mut proven, mut failed) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, vec![]);
    for r in &recs {
        let (c, mv) = moved_check(r, nodes(), Some(PER_UNIT));
        compared += c;
        for m in mv {
            asked += 1;
            if m.replayed == Some(true) { stands += 1; }
            if m.replayed.is_none() { unread += 1; }
            if m.fresh.is_some() { searched += 1; }
            if m.fresh == Some(true) { proven += 1; }
            if m.replayed == Some(false) || m.fresh == Some(false) { failed.push(format!("{}: proven after {}, the unit on {} put on {} (replayed {:?}, fresh {:?})", m.id, m.proven_via, m.from, m.to, m.replayed, m.fresh)); }
        }
    }
    println!("OBS 79.123 (2b) records {} | positions with one unit moved compared {compared} | the same on the read set {asked} | the proof replayed stands {stands} | not read by the replay {unread} | searched fresh {searched} | proven {proven} | failed {}", recs.len(), failed.len());
    for f in &failed { println!("FAILED {f}"); }
    assert!(stands > 0, "some position misses a read set and the proof is replayed there (the test is not empty)");
    assert!(failed.is_empty(), "at every position that misses the read set the proof stands and a fresh search proves it: {failed:?}");
}

/// The records of `ends_in_two` read by the test (the first ones: the held tests are given minutes, not hours).
const SAMPLE: usize = 20;
/// The positions with one unit moved searched fresh for each unit of each proven position (every one is replayed).
const PER_UNIT: usize = 2;
