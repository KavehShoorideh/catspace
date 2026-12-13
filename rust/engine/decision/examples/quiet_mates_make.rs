//! PLAN 79.123, THE MAKER OF THE FIXTURE `decision/tests/fixtures/quiet_mates_79_123.json` (made positions for the soundness test of the read set of a proof; SYSTEM_SPEC 11; ledger row 116). A program of the test's, read by no decision. It names the game (an example
//! driver may).
//! WHY: the records of the 79.112 measure have no proven position whose siblings (the other side's other moves) leave the proof standing: each is an answer to a check. The test needs proofs with a QUIET first step, after which the other side has several
//! replies that do not touch the end.
//! WHAT IT MAKES: white to move with a king and one queen or rook against black's king on h8 and, in a first set, black pawns on a6, b6 and a7; in a second set, for each of a knight, a bishop and a rook of black on a8, black pawns on a7, b7 and c6. Every
//! placement of the white king and the white unit (in the board's order) that the rules accept is asked, in that order: the game is not over; no step of white ends it at once; and some step of white is QUIET (the other side is then not in check: the
//! rules allow it to pass) and leaves three or more replies, every one of which white answers by a step that ends the game with white's win. The first such step is the record's answer. Each set keeps at most `FOUND` positions. Then the picks, in order:
//! from the first set, positions with a first step and a kind of white unit not met twice before, every fifth of them (ids q00, q05, ...); from each set of the second, the first seven with a first step and a kind of white unit not met before (ids
//! qn00, ..., qb00, ..., qr00, ...).
//!   cargo run --offline --release -p cs_decision --example quiet_mates_make -- <out.json>
use cs_game::kernel::KernelGame;
use cs_game::Game;
use cs_rep::serde_json::{json, Value};

/// The positions a set keeps at most (the scan of the first set stops there).
const FOUND: usize = 400;
/// The replies the other side must have after the first step, at least.
const REPLIES: usize = 3;
/// The first set: a first step and a kind of white unit kept this many times, then every `EVERY`-th position picked.
const FIRST_TIMES: usize = 2;
const EVERY: usize = 5;
/// Each set of the second: a first step and a kind of white unit kept once, the first `SECOND_TAKE` picked.
const SECOND_TAKE: usize = 7;

fn sq(f: usize, r: usize) -> usize { r * 8 + f }

fn fen_of(b: &[char; 64]) -> String {
    let mut s = String::new();
    for r in (0..8).rev() {
        let mut e = 0;
        for f in 0..8 { let c = b[sq(f, r)]; if c == ' ' { e += 1; } else { if e > 0 { s.push_str(&e.to_string()); e = 0; } s.push(c); } }
        if e > 0 { s.push_str(&e.to_string()); }
        if r > 0 { s.push('/'); }
    }
    format!("{s} w - - 0 1")
}

fn ends_in_one(g: &KernelGame, s: &<KernelGame as Game>::State) -> bool {
    let me = g.mover(s).unwrap();
    g.moves(s).iter().any(|m| { let t = g.apply(s, m); g.outcome(&t).is_some_and(|o| o[me] > o[1 - me]) })
}

/// The positions of one set: (text, first step, the kind of white's unit), in the order of the scan.
fn scan(black: &[(usize, usize, char)]) -> Vec<(String, String, char)> {
    let mut out = vec![];
    for p in ['Q', 'R'] {
        for wk in 0..64 { for wq in 0..64 {
            let bk = sq(7, 7);
            if wk == wq || wk == bk || wq == bk { continue; }
            let mut b = [' '; 64];
            b[wk] = 'K'; b[wq] = p; b[bk] = 'k';
            for &(f, r, c) in black { if b[sq(f, r)] == ' ' { b[sq(f, r)] = c; } }
            let fen = fen_of(&b);
            let Ok(g) = KernelGame::from_fen("chess", &fen) else { continue };
            let s = g.initial();
            if g.outcome(&s).is_some() || ends_in_one(&g, &s) { continue; }
            for m in g.moves(&s) {
                let s1 = g.apply(&s, &m);
                if g.outcome(&s1).is_some() { continue; }
                let reps = g.moves(&s1);
                if reps.len() < REPLIES || g.pass(&s1).is_none() { continue; }
                if reps.iter().all(|r| { let s2 = g.apply(&s1, r); g.outcome(&s2).is_none() && ends_in_one(&g, &s2) }) { out.push((fen.clone(), g.move_name(&s, &m), p)); break; }
            }
            if out.len() >= FOUND { return out; }
        } }
    }
    out
}

/// The positions with a first step and a kind of white unit met fewer than `times` times before, in order.
fn distinct(v: Vec<(String, String, char)>, times: usize) -> Vec<(String, String, char)> {
    let mut seen: std::collections::BTreeMap<(String, char), usize> = Default::default();
    v.into_iter().filter(|(_, first, p)| { let n = seen.entry((first.clone(), *p)).or_insert(0); *n += 1; *n <= times }).collect()
}

fn record(id: String, fen: &str, answer: &str, made: &str) -> Value { json!({"id": id, "fen": fen, "answer": answer, "themes": ["made", "quietFirstMove", "mateIn2"], "made": made}) }

fn main() {
    let Some(out) = std::env::args().nth(1) else { eprintln!("usage: quiet_mates_make <out.json>"); return };
    let mut recs: Vec<Value> = vec![];
    let first = distinct(scan(&[(0, 5, 'p'), (1, 5, 'p'), (0, 6, 'p')]), FIRST_TIMES);
    for (i, (fen, ans, _)) in first.iter().enumerate().filter(|(i, _)| i % EVERY == 0) {
        recs.push(record(format!("q{i:02}"), fen, ans, "2026-12-12 by the builder of plan 79.123: K and a long-moving unit against K and three pawns, white to move, no end in one, a first step after which the other side is not in check, has three or more replies and every reply is answered by an end in one (checked by the rules when made)"));
    }
    for unit in ['n', 'b', 'r'] {
        let set = distinct(scan(&[(0, 7, unit), (0, 6, 'p'), (1, 6, 'p'), (2, 5, 'p')]), 1);
        for (i, (fen, ans, _)) in set.iter().enumerate().take(SECOND_TAKE) {
            recs.push(record(format!("q{unit}{i:02}"), fen, ans, "2026-12-12 by the builder of plan 79.123: K and a long-moving unit against K, pawns and one other unit, white to move, no end in one, a first step after which the other side is not in check, has three or more replies and every reply is answered by an end in one (checked by the rules when made)"));
        }
    }
    std::fs::write(&out, cs_rep::serde_json::to_string_pretty(&Value::Array(recs.clone())).unwrap() + "\n").expect("write the records");
    println!("OBS 79.123 quiet mates made: {} records | file {out}", recs.len());
}
