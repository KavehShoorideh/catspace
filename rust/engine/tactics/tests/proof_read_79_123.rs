//! PLAN 79.123, THE READ SET OF A PROOF, THE PIECE ALONE (`cs_tactics::proof_read`; SYSTEM_SPEC 11; ledger rows 113, 112; tactical reasoner, layer 4). Positions are the game's text; every expectation was worked by hand from the position before the run.
//! Run: `timeout 600 cargo test --offline --release -p cs_tactics --test proof_read_79_123 -- --nocapture`.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::proof_read::{digest_of, proof_reads, replies_read, ReadSet};
use cs_tactics::subgoal::{MoveTrace, PicTrace, PosTrace, StretchTrace};
use driver::{world, GAME};

fn state(text: &str) -> <KernelGame as Game>::State { KernelGame::from_fen(GAME, text).unwrap().initial() }
fn place(g: &KernelGame, name: &str) -> u16 { g.place_names().iter().position(|p| p == name).unwrap() as u16 }
fn reads(r: &ReadSet, g: &KernelGame, name: &str) -> bool { let p = place(g, name); r.places.contains(&p) || r.cells.iter().any(|c| c.2 == p) }
fn zone(r: &ReadSet, g: &KernelGame) -> Vec<String> { r.zone.iter().map(|x| g.place_names()[*x as usize].clone()).collect() }
fn names(r: &ReadSet, g: &KernelGame) -> Vec<String> { let mut p: std::collections::BTreeSet<u16> = r.places.clone(); p.extend(r.cells.iter().map(|c| c.2)); p.into_iter().map(|x| g.place_names()[x as usize].clone()).collect() }

/// A step of the asker that ends the game by the rules, as the trace of a stretch holds it (proven by the table).
fn ending_step(from: u16, to: u16) -> StretchTrace {
    let mv = MoveTrace { proof: "proven", limit: false, toward: false, from, to, name: String::new(), keep: false, refused: None, win: true, status: "Nearer".into(), replies: vec![] };
    let root = PosTrace { proof: "proven", says: String::new(), limit: false, weight: 1.0, divided: vec![], own: 0, value: String::new(), status: "Nearer".into(), expanded: true, moves: vec![mv] };
    StretchTrace { used: 1, budget: 1, depth: 1, win: true, pictures: vec![PicTrace { name: "test".into(), state: "found", root: Some(root) }] }
}

/// THE END BY THE RULES (black is mated on the last row by the rook on d8): every step of black is refused, and by the given meaning of royal the rook is what refuses each (it bears on black's leader after every one of them). Worked by hand: the read set is
/// the rook and what of it refuses the steps (its bearing along the row onto the leader, through e8 and f8, and onto f8, an end of a refused step); its file is not (nothing on it is a unit of black or an end of a refused step); the pawn on a7, whose
/// steps the rook alone refuses, is NOT read for itself. The leader itself IS read with its own relations: the places it may not step to only because its own pawns stand there (f7, g7, h7) are part of the question (a pawn gone from one of them
/// is a way out; found by the replay of 79.123 on record 8ADO5). With no royal kind given no refusal is explained and the set is whole.
#[test]
fn the_end_by_the_rules_is_read_through_what_refuses_the_replies() {
    let (g, st) = world(GAME);
    let royal = Some(driver::leader_kind(&g, GAME));
    let s = state("3R2k1/p4ppp/8/8/8/8/5PPP/6K1 b - - 1 1");
    assert!(g.outcome(&s).is_some(), "the position is the end of the game");
    let (r, stats) = replies_read(&g, &st, &s, 1, royal);
    println!("OBS 79.123 test (a): the end by the rules reads {} places {:?}; refusals explained {}, refusals not explained {}; zone {} places {:?}", r.places_read(), names(&r, &g), stats.explained, stats.unexplained, r.zone.len(), zone(&r, &g));
    assert!(!r.whole, "every refusal is explained");
    for p in ["d8", "e8", "f8", "g8"] { assert!(reads(&r, &g, p), "{p} is read"); }
    for p in ["f7", "g7", "h7"] { assert!(reads(&r, &g, p), "{p}, a place the leader may not step to only because its own pawn stands there, is read"); }
    assert!(!reads(&r, &g, "d7"), "the rook's file is not what refuses a step of black");
    assert!(!reads(&r, &g, "a7"), "the far pawn, kept from stepping by the rook alone, is not read");
    assert!(replies_read(&g, &st, &s, 1, None).0.whole, "with no royal kind given a refusal is not explained");
}

/// A REFUSAL THAT STANDS ON THE OTHER SIDE'S ROYAL UNIT (the first form, by removal, could not explain it: the rules refuse a board without a royal unit): black is mated by the queen on g7, which white's leader on f6 guards. Worked by hand: the leader's
/// step to take on g7 is refused by white's leader (it bears on g7 after it); not whole; g7 and f6 read; the far pawns on a7, a5 and b6 are not read.
#[test]
fn a_refusal_that_stands_on_the_other_royal_unit_is_explained() {
    let (g, st) = world(GAME);
    let s = state("7k/p5Q1/1p3K2/p7/8/8/8/8 b - - 1 2");
    assert!(g.outcome(&s).is_some(), "the position is the end of the game");
    let (r, stats) = replies_read(&g, &st, &s, 1, Some(driver::leader_kind(&g, GAME)));
    println!("OBS 79.123 test (b): the end by the rules reads {} places {:?}; refusals explained {}, refusals not explained {}", r.places_read(), names(&r, &g), stats.explained, stats.unexplained);
    assert!(!r.whole);
    for p in ["g7", "f6", "h8"] { assert!(reads(&r, &g, p), "{p} is read"); }
    for p in ["a7", "a5", "b6"] { assert!(!reads(&r, &g, p), "{p} is not read"); }
}

/// A REFUSAL THAT STANDS ON TWO UNITS AT ONCE (black's leader taking on f7 is refused by the rook on f1 along the file and the rook on b7 along the row; its step to f8 by the queen on f7). Worked by hand: not whole; both rooks, the queen and the file and
/// row between them read.
#[test]
fn a_refusal_that_stands_on_several_units_reads_them_all() {
    let (g, st) = world(GAME);
    let s = state("2r3k1/1R3Qpp/4p3/2q5/8/8/6PP/2q2R1K b - - 0 1");
    let (r, stats) = replies_read(&g, &st, &s, 1, Some(driver::leader_kind(&g, GAME)));
    println!("OBS 79.123 test (c): the replies read {} places; refusals explained {}, refusals not explained {}", r.places_read(), stats.explained, stats.unexplained);
    assert!(!r.whole);
    for p in ["f7", "f1", "f2", "f6", "b7", "c7", "e7", "g8", "f8"] { assert!(reads(&r, &g, p), "{p} is read"); }
}

/// THE COMPOSITION AND THE RULE OF USE in miniature: white's rook steps d1 to d8 and the rules end the game. The proof's read set is the step's (the rook, its file, the places it stands on, every unit of white) and the end's. Worked by hand: a position where
/// black's far pawn stands on a6, not a7, misses the read set and the same step ends the game there (the proof stands); a position where black's pawn stands on h6 (a place for the leader to go) touches the read set and the step does not end the game there.
#[test]
fn a_proof_stands_where_the_difference_misses_its_read_set_and_not_where_it_touches_it() {
    let (g, st) = world(GAME);
    let at = state("6k1/p4ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1");
    let pr = proof_reads(&g, &st, &at, &ending_step(place(&g, "d1"), place(&g, "d8")), Some(driver::leader_kind(&g, GAME)));
    let r = pr.nodes[0].read.clone().expect("the root is proven");
    println!("OBS 79.123 test (d): the proof reads {} places {:?} | {:?}; zone {} places {:?}", r.places_read(), names(&r, &g), pr.stats, r.zone.len(), zone(&r, &g));
    assert!(!r.whole);
    assert!(!reads(&r, &g, "a7") && !reads(&r, &g, "a6"), "the far pawn is not read");
    let d0 = digest_of(&g, &st, &at);
    let ends = |text: &str| { let s = state(text); let m = g.find_step(&s, place(&g, "d1"), place(&g, "d8")).expect("the step"); g.outcome(&g.apply(&s, &m)).is_some() };
    let far = "6k1/5ppp/p7/8/8/8/5PPP/3R2K1 w - - 0 1";
    let near = "6k1/p4pp1/7p/8/8/8/5PPP/3R2K1 w - - 0 1";
    assert!(r.stands_at(&d0, &digest_of(&g, &st, &state(far))), "the far pawn's other place misses the read set");
    assert!(ends(far), "and the step ends the game there (checked by the rules)");
    assert!(!r.stands_at(&d0, &digest_of(&g, &st, &state(near))), "the place given to the leader touches the read set");
    assert!(!ends(near), "and there the step does not end the game");
    assert!(!ReadSet::whole().stands_at(&d0, &d0), "a whole read set says nothing");
}
