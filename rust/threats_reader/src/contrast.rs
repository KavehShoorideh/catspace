//! THE CONTRAST: WHY THIS AND NOT THAT (stage O; SYSTEM_SPEC 9, the bullet "DERIVED FACTS", (24); docs/ANALYST_PLAN.md, the note of 2026-12-24
//! "THE CONTRAST"; Kaveh, on the rook puzzle won with the king on h4 and drawn with it on h7: "can our engine explain the difference between
//! these two positions? ... the only difference is the king cannot get on the diagonal", then "the interface, and then with modular pieces that
//! can be varied"). A child of `ask.rs`.
//!
//! WHAT IT IS. A person asks "why this and not what I expected". THE FACT is a position and the move that works there; THE FOIL is what was
//! expected in its place: another move of the same position, or a position near it where the move does not work. The answer is made of what the
//! pieces below already say, put side by side; nothing here judges a move and no number is weighed.
//!   (1) WHAT STANDS AGAINST US, were we to pass (the other side's goals, `goals.rs`): its mates at once (`frame_game.rs`, `threats_of`), and
//!       that it would have NO MOVE and not be in check (the draw). Where it has no move, each move it lacks is in the table with THE REASON it
//!       is refused (`options.rs`: the place is borne on, its own unit stands there, ...).
//!   (2) WHAT A MOVE OF OURS DOES ABOUT IT (`Does`): the threats it meets and how (`frame_game.rs`, the moves of the game); the refusals it
//!       LIFTS (a move the other side now has that it was refused) and HOW: it `stands between` the unit that bore on the place and the place;
//!       `the bearer leaves`; it `leaves the place`; `other`. And what the move COMES TO in the game under a frame.
//!   (3) THE KEY is what the fact's move does. In the foil: the moves that do the same THE SAME WAY, the moves that do it ANOTHER WAY, and what
//!       each comes to; THE REST of the foil's moves grouped by what they come to.
//!   (4) HOW FAR (the door `Reach`): where no move of the foil does it the same way, for each unit of ours the fewest moves of its own to a
//!       place from which it would, the other side standing still, and what the FIRST of those moves comes to. That last is "no move to spare".
//!
//!   (5) WHERE THE LINE PARTS (`Parting`, 2026-12-24, traced on the foil with the bishop on d1 and not b3: the key's move does the same there
//!       at once and the answer was empty of its reason): the fact's proven line is played on both positions side by side, and the first place
//!       is given where a move of ours in it is not there in the foil, or where the other side has there a reply it has not here (said with
//!       what it takes) or lacks one.
//!
//! INTERFACE (written before the body; who calls: `lib.rs`, the Python door `cs_threats.contrast`; `experiments/explain/contrast.py` words it).
//!   `contrast(fact_fen, fact_move, foil, fuse, moves, reach) -> Result<Contrast, String>`
//!     `fact_move`: the move that works, where the caller names it; else the move the proof takes (`frame_proof.rs`, goal mate, `moves` own
//!       moves), else the move the game under a frame chooses.
//!     `foil`: THE DOOR `Foil { Position(fen), Move(uci) }`. A reply of the other side as the foil is not built.
//!     `reach`: THE DOOR `Reach { Free }`: a unit's moves by its kind on the board as it stands, a king never onto a place borne on, pawns left
//!       out; at most `limits::CONTRAST_REACH` moves (INVENTED). A kind that counts under the frame (each step held) is not built.
//!     `Contrast { kind, fact, foil, key, won_in, foil_move, same_way, other_ways, rest, near_fact, nearest, parting, probes, microseconds }`.
//! THE WORDS are not made here: the answer is data, and who words it is a door of the caller's (a template today, a language model later).
//! NOT IN IT, said: which contrast a person would ask (the foils are given); a reply as the foil; a key that is neither a threat met nor a
//! refusal lifted (then the two tables of moves stand side by side and nothing is said to be the difference).
use super::frame_game::{frame_game_by, Game, Opening, Scope, Threats};
use super::goals::ByHand;
use super::options::{OPTION, OPTIONS, MOVES};
use super::walk::{left, Seer};
use super::*;
use crate::rules::{pass, uci};
use cs_rep::asking::Order;

#[derive(Clone, Debug)]
pub enum Foil { Position(String), Move(String) }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reach { #[default] Free }

pub const STANDS_BETWEEN: &str = "stands between";
pub const BEARER_LEAVES: &str = "the bearer leaves";
pub const LEAVES_PLACE: &str = "leaves the place";
pub const OTHER: &str = "other";

/// A move the other side has after ours that it was refused were we to pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lift { pub from: String, pub to: String, /** the reason it was refused (`options.rs`) */ pub was: String, pub how: String, /** the unit of ours that bore on the place, where that was the reason */ pub bearer: Option<String> }

/// What a move of ours does about what stands against us, and what it comes to.
#[derive(Clone, Debug, Default)]
pub struct Does { pub uci: String, pub meets: Vec<(String, String)>, pub lifts: Vec<Lift>, pub comes_to: String }

/// One side of the contrast: the position, what stands against us there, and every move of ours.
#[derive(Clone, Debug, Default)]
pub struct Side { pub fen: String, pub threats: Vec<String>, /** the other side would have no move were we to pass */ pub no_move: bool, pub moves: Vec<Does> }

/// A unit of ours and the fewest moves of its own to a place from which it would do what the key does.
#[derive(Clone, Debug)]
pub struct Near { pub unit: String, pub to: String, pub moves: u32, pub path: Vec<String>, pub first: String, pub first_comes_to: String }

/// Where the fact's proven line parts in the foil (the head, (5)): the moves played on both before it; then one of: a move of ours that is not
/// there; replies the other side has there and not here (each with the place of the unit of ours it takes, if any), and those it lacks.
#[derive(Clone, Debug, Default)]
pub struct Parting { pub after: Vec<String>, pub not_there: Option<String>, pub also: Vec<(String, Option<String>)>, pub lacks: Vec<String> }

/// The fact's line played on both positions until it parts; None where it never does.
fn parting(fact: &Chess, foil: &Chess, line: &[String]) -> Option<Parting> {
    let (us, mut a, mut b, mut after) = (fact.turn(), fact.clone(), foil.clone(), vec![]);
    for u in line {
        let ma = parse_uci(&a, u).ok()?;
        if a.turn() != us {
            // the other side's replies, by where from and where to
            let of = |p: &Chess| -> Vec<Move> { p.legal_moves().into_iter().collect() };
            let (ra, rb) = (of(&a), of(&b));
            let has = |v: &[Move], m: &Move| v.iter().any(|x| x.from() == m.from() && x.to() == m.to() && x.promotion() == m.promotion());
            let also: Vec<(String, Option<String>)> = rb.iter().filter(|m| !has(&ra, m)).map(|m| (uci(m), m.is_capture().then(|| m.to().to_string()))).collect();
            let lacks: Vec<String> = ra.iter().filter(|m| !has(&rb, m)).map(uci).collect();
            if !also.is_empty() || !lacks.is_empty() { return Some(Parting { after, not_there: None, also, lacks }); }
        }
        let Some(mb) = b.legal_moves().into_iter().find(|x| x.from() == ma.from() && x.to() == ma.to() && x.promotion() == ma.promotion()) else {
            return Some(Parting { after, not_there: Some(u.clone()), ..Default::default() });
        };
        (a, b) = (play(&a, &ma), play(&b, &mb));
        after.push(u.clone());
    }
    None
}

#[derive(Clone, Debug, Default)]
pub struct Contrast {
    /// "position" or "move"
    pub kind: String,
    pub fact: Side,
    pub foil: Side,
    pub key: Does,
    /// own moves to the mate from the fact, where the proof found it
    pub won_in: Option<u32>,
    /// the foil where it is a move
    pub foil_move: Option<Does>,
    pub same_way: Vec<Does>,
    pub other_ways: Vec<Does>,
    /// the foil's other moves by what they come to
    pub rest: Vec<(String, Vec<String>)>,
    /// the moves of the key's unit to its place in the fact (1)
    pub near_fact: u32,
    pub nearest: Vec<Near>,
    /// where the fact's proven line parts in a foil that is a position
    pub parting: Option<Parting>,
    pub probes: u64,
    pub microseconds: f64,
}

fn side_ix(c: Color) -> usize { if c == Color::White { 0 } else { 1 } }

/// The moves the other side is refused were we to pass, each with its reason, read off the table; empty where it has a move or we are in check.
pub(super) fn refused(pos: &Chess) -> Vec<(Square, Square, String)> {
    if pos.is_check() { return vec![]; }
    let passed = pass(pos);
    if !passed.legal_moves().is_empty() || passed.is_check() { return vec![]; }
    let mut seer = Seer::new(&passed, u64::MAX, Order::Above);
    let _ = left(&mut seer, &passed);
    let them = side_ix(passed.turn());
    let mut out = vec![];
    for m in seer.t.inputs(&name_of(OPTIONS, &[], them, &[])) {
        if m.kind != MOVES { continue; }
        for o in seer.t.inputs(&m) {
            if o.kind != OPTION { continue; }
            let Some(a) = seer.t.answer(&o) else { continue };
            if a.least >= 1 { continue; }
            if let (Ok(f), Ok(t)) = (o.args[0].to_string().parse::<Square>(), o.args[1].to_string().parse::<Square>()) { out.push((f, t, a.why_not.first().cloned().unwrap_or_default())); }
        }
    }
    out
}

/// The units of `us` that bear on `t` with the unit on `f` (the one that would go there) taken off the board.
fn bearers(b: &Board, t: Square, us: Color, f: Square) -> Bitboard { b.attacks_to(t, us, b.occupied() ^ Bitboard::from_square(f)) & b.by_color(us) }

/// The refusals a move of ours lifts (the head, (2)).
pub(super) fn lifts(pos: &Chess, m: &Move, refused: &[(Square, Square, String)]) -> Vec<Lift> {
    let (us, after) = (pos.turn(), play(pos, m));
    let legal = after.legal_moves();
    let mut out = vec![];
    for (f, t, was) in refused {
        if !legal.iter().any(|x| x.from() == Some(*f) && x.to() == *t) { continue; }
        let gone = bearers(pos.board(), *t, us, *f) & !bearers(after.board(), *t, us, *f);
        let (how, bearer) = match gone.into_iter().next() {
            Some(b) if m.from() == Some(b) => (BEARER_LEAVES, Some(b)),
            Some(b) if attacks::between(b, *t).contains(m.to()) => (STANDS_BETWEEN, Some(b)),
            Some(b) => (OTHER, Some(b)),
            None if m.from() == Some(*t) || m.from().is_some_and(|x| attacks::between(*f, *t).contains(x)) => (LEAVES_PLACE, None),
            None => (OTHER, None),
        };
        out.push(Lift { from: f.to_string(), to: t.to_string(), was: was.clone(), how: how.to_string(), bearer: bearer.map(|b| b.to_string()) });
    }
    out
}

/// One side: the game under a frame asked of the position, and each move's lifts beside what the game says of it.
fn side(fen: &str, fuse: u64, moves: u32) -> Result<(Side, Chess, Game), String> {
    let pos = parse_fen(fen)?;
    let g = frame_game_by(fen, fuse, Scope::Every, Threats::Asked, &ByHand, Opening::Breadth, moves)?;
    let no = refused(&pos);
    let mut out = Side { fen: fen.to_string(), threats: g.threats.clone(), no_move: !no.is_empty(), moves: vec![] };
    for a in &g.moves {
        let m = parse_uci(&pos, &a.uci)?;
        out.moves.push(Does { uci: a.uci.clone(), meets: a.meets.clone(), lifts: lifts(&pos, &m, &no), comes_to: a.comes_to.clone() });
    }
    Ok((out, pos, g))
}

/// Whether `d` does a thing the key does (a threat met, a refusal lifted), and whether in the same way.
fn like(key: &Does, d: &Does) -> (bool, bool) {
    let (mut any, mut same) = (false, false);
    for l in &key.lifts { for x in &d.lifts { if (x.from.as_str(), x.to.as_str()) == (l.from.as_str(), l.to.as_str()) { any = true; same |= x.how == l.how; } } }
    for (t, how) in &key.meets { for (u, h) in &d.meets { if u == t { any = true; same |= h == how; } } }
    (any, same)
}

/// The places a unit reaches in one move of its own by its kind, the board standing as it is (the door `Reach::Free`).
fn steps(b: &Board, from: Square, role: Role, us: Color) -> Bitboard {
    let to = attacks::attacks(from, shakmaty::Piece { color: us, role }, b.occupied()) & !b.by_color(us);
    if role != Role::King { return to; }
    let free = b.occupied() ^ Bitboard::from_square(from);
    to.into_iter().filter(|t| (b.attacks_to(*t, !us, free) & b.by_color(!us)).is_empty()).collect()
}

/// HOW FAR (the head, (4)): for each unit of ours but pawns and the bearer, the fewest moves to a place from which the key's lift would be done.
fn nearest(foil: &Chess, key: &Does, table: &[Does]) -> Vec<Near> {
    let us = foil.turn();
    let Some(l) = key.lifts.iter().find(|l| l.how == STANDS_BETWEEN) else { return vec![] };
    let (Ok(f), Ok(t), Some(Ok(bearer))) = (l.from.parse::<Square>(), l.to.parse::<Square>(), l.bearer.as_ref().map(|b| b.parse::<Square>())) else { return vec![] };
    let goal = attacks::between(bearer, t);
    let board = foil.board();
    let mut out = vec![];
    for from in board.by_color(us) {
        let Some(role) = board.role_at(from) else { continue };
        if role == Role::Pawn || from == bearer { continue; }
        // breadth first over the unit's own moves, the rest of the board standing
        let mut seen: Vec<(Square, Option<usize>, u32)> = vec![(from, None, 0)];
        let mut i = 0;
        let mut found: Option<usize> = None;
        while i < seen.len() && found.is_none() {
            let (at, _, d) = seen[i];
            if d < L::CONTRAST_REACH {
                let mut b = board.clone();
                if let Some(p) = b.remove_piece_at(from) { b.set_piece_at(at, p); }
                for to in steps(&b, at, role, us) {
                    if seen.iter().any(|x| x.0 == to) { continue; }
                    seen.push((to, Some(i), d + 1));
                    if !goal.contains(to) { continue; }
                    // the unit there, the other side to move: has it the move that was refused
                    let mut s = foil.clone().into_setup(EnPassantMode::Always);
                    if let Some(p) = s.board.remove_piece_at(from) { s.board.set_piece_at(to, p); }
                    s.turn = !us;
                    s.ep_square = None;
                    if position_of(s).is_ok_and(|q| q.legal_moves().iter().any(|x| x.from() == Some(f) && x.to() == t)) { found = Some(seen.len() - 1); break; }
                }
            }
            i += 1;
        }
        let Some(mut j) = found else { continue };
        let (to, moves) = (seen[j].0, seen[j].2);
        let mut path = vec![seen[j].0];
        while let Some(p) = seen[j].1 { j = p; path.push(seen[j].0); }
        path.reverse();
        let first = format!("{}{}", path[0], path[1]);
        let first_comes_to = table.iter().find(|d| d.uci == first).map_or_else(|| "not a move of the position".to_string(), |d| d.comes_to.clone());
        out.push(Near { unit: from.to_string(), to: to.to_string(), moves, path: path.iter().map(|x| x.to_string()).collect(), first, first_comes_to });
    }
    out.sort_by_key(|n| n.moves);
    out
}

/// THE CONTRAST (see the head).
pub fn contrast(fact_fen: &str, fact_move: Option<&str>, foil: &Foil, fuse: u64, moves: u32, _reach: Reach) -> Result<Contrast, String> {
    let t0 = Instant::now();
    let (fact, fact_pos, fact_game) = side(fact_fen, fuse, moves)?;
    let mut probes = fact_game.positions;
    // the move that works: the caller's, else the proof's, else the game's
    let mut line: Vec<String> = vec![];
    let (key_uci, won_in) = match fact_move {
        Some(m) => (m.to_string(), None),
        None => {
            let p = frame_game_by(fact_fen, fuse, Scope::Every, Threats::Asked, &ByHand, Opening::Proof, moves)?;
            probes += p.positions;
            if p.won_in.is_some() { line = p.line.clone(); }
            match (p.won_in, p.chosen, fact_game.chosen.clone()) {
                (Some(n), Some(m), _) => (m, Some(n)),
                (_, _, Some(m)) => (m, None),
                _ => return Err("no move of the first position is won or held: there is nothing to contrast".into()),
            }
        }
    };
    let key = fact.moves.iter().find(|d| d.uci == key_uci).cloned().ok_or_else(|| format!("`{key_uci}` is not a move of the first position"))?;
    let mut out = Contrast { fact: fact.clone(), key: key.clone(), won_in, near_fact: 1, ..Default::default() };
    let whole = fact_pos.clone();
    let (foil_side, foil_pos) = match foil {
        Foil::Move(m) => {
            out.kind = "move".into();
            out.foil_move = Some(fact.moves.iter().find(|d| &d.uci == m).cloned().ok_or_else(|| format!("`{m}` is not a move of the position"))?);
            (fact, fact_pos)
        }
        Foil::Position(fen) => {
            out.kind = "position".into();
            let (s, p, g) = side(fen, fuse, moves)?;
            probes += g.positions;
            (s, p)
        }
    };
    let mut rest: Vec<(String, Vec<String>)> = vec![];
    for d in &foil_side.moves {
        if out.kind == "move" && d.uci == key.uci { continue; }
        match like(&key, d) {
            (true, true) => out.same_way.push(d.clone()),
            (true, false) => out.other_ways.push(d.clone()),
            _ => match rest.iter_mut().find(|(c, _)| c == &d.comes_to) { Some((_, v)) => v.push(d.uci.clone()), None => rest.push((d.comes_to.clone(), vec![d.uci.clone()])) },
        }
    }
    rest.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
    out.rest = rest;
    if out.kind == "position" { out.parting = parting(&whole, &foil_pos, &line); }
    if out.kind == "position" && out.same_way.is_empty() { out.nearest = nearest(&foil_pos, &key, &foil_side.moves); }
    out.foil = foil_side;
    out.probes = probes;
    out.microseconds = t0.elapsed().as_secs_f64() * 1e6;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rook puzzle after Bb3 a2: the king on h4 (won) and on h7 (the outside program: a draw).
    const H4: &str = "8/8/7B/8/7K/1B6/pp6/bk6 w - - 0 4";
    const H7: &str = "8/7K/7B/8/8/1B6/pp6/bk6 w - - 0 5";

    #[test]
    fn the_king_on_h4_steps_between_the_bishop_and_c1_and_on_h7_it_is_two_moves_from_there_with_no_move_to_spare() {
        let c = contrast(H4, None, &Foil::Position(H7.into()), 5000, 8, Reach::Free).expect("a contrast");
        println!("OBS contrast h4 against h7: key {:?}, won in {:?}; same way {:?}; other ways {:?}; nearest {:?}; rest {:?}; {} probes, {:.2} s", c.key, c.won_in, c.same_way.iter().map(|d| &d.uci).collect::<Vec<_>>(), c.other_ways.iter().map(|d| (&d.uci, &d.lifts[0].how, &d.comes_to)).collect::<Vec<_>>(), c.nearest, c.rest, c.probes, c.microseconds / 1e6);
        assert!(c.fact.no_move && c.foil.no_move && c.fact.threats.is_empty());
        assert_eq!((c.key.uci.as_str(), c.won_in.is_some()), ("h4g5", true));
        assert_eq!(c.key.lifts, vec![Lift { from: "b1".into(), to: "c1".into(), was: super::super::options::BORNE_ON.into(), how: STANDS_BETWEEN.into(), bearer: Some("h6".into()) }]);
        // on h7 no move does it that way; the bishop's leaving does it another way and is held, not won
        assert!(c.same_way.is_empty());
        let other: Vec<&str> = c.other_ways.iter().map(|d| d.uci.as_str()).collect();
        assert!(other.contains(&"h6g7") && other.contains(&"h6f8") && c.other_ways.iter().all(|d| d.lifts.iter().any(|l| l.how == BEARER_LEAVES)));
        // the king is two moves from g5, by g6, and that first step leaves the other side no move
        let k = c.nearest.iter().find(|n| n.unit == "h7").expect("the king");
        assert_eq!((k.moves, k.to.as_str(), k.first.as_str()), (2, "g5", "h7g6"));
        assert!(k.first_comes_to.contains("leaves the other side no move"));
        assert!(c.rest.iter().any(|(what, v)| what.contains("leaves the other side no move") && v.len() >= 8));
    }

    #[test]
    fn with_the_bishop_on_d1_the_line_parts_where_the_king_may_take_it() {
        let c = contrast(H4, None, &Foil::Position("8/8/7B/8/7K/8/pp6/bk1B4 w - - 0 4".into()), 5000, 8, Reach::Free).expect("a contrast");
        let p = c.parting.expect("the line parts");
        println!("OBS contrast b3 against d1: the line parts after {:?}: also {:?}, lacks {:?}, not there {:?}", p.after, p.also, p.lacks, p.not_there);
        assert_eq!(c.same_way.iter().map(|d| d.uci.as_str()).collect::<Vec<_>>(), vec!["h4g5"]);
        assert_eq!(p.after.first().map(String::as_str), Some("h4g5"));
        assert!(p.also.contains(&("c1d1".to_string(), Some("d1".to_string()))), "the king takes the bishop: {:?}", p.also);
    }

    #[test]
    fn the_knight_that_stands_between_against_the_knight_that_guards_from_g3() {
        // the queen sacrifice after the queen is taken: Nf2 and not Ng3
        let c = contrast("1k3r2/pPpP2p1/P1P3P1/8/8/1p6/1P6/K6N w - - 0 2", Some("h1f2"), &Foil::Move("h1g3".into()), 1500, 8, Reach::Free).expect("a contrast");
        let foil = c.foil_move.expect("the foil");
        println!("OBS contrast Nf2 against Ng3: key {:?}; foil {:?}", c.key, foil);
        assert_eq!(c.key.meets, vec![("f8f1".to_string(), "stands between".to_string())]);
        assert_eq!(foil.meets, vec![("f8f1".to_string(), "a guard comes".to_string())]);
        assert!(foil.comes_to.contains("leaves the other side no move") && !c.key.comes_to.starts_with("not held"));
        assert_eq!(c.other_ways.iter().filter(|d| d.uci == "h1g3").count(), 1);
    }
}
