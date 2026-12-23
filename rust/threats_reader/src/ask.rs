//! THE WAYS OF CHESS BEHIND THE DOOR `Way`: STAGE B OF THE BONES OF REASONING THAT ITERATES (SYSTEM_SPEC 9, the bullet "DERIVED FACTS", the bones;
//! docs/ANALYST_PLAN.md, the note of 2026-12-22 "STAGE A BUILT AND REPAIRED; STAGE B, what each question means"). The table of questions is
//! `cs_rep::asking` (stage A), used here and not copied: every way of answering a tactical question sits behind its one door `Way` and writes its
//! answer under the question's one name in ONE table, so that each can read what another found; the table is kept across the moves of a game and a
//! move only marks what read the cells it changed. Chess is allowed here (this crate is not a layer crate).
//!
//! INTERFACE (written before the body; who calls: `lib.rs`, the Python doors `cs_threats.ask` and `cs_threats.ask_game`; the tests below and
//! `tests/test_ask.py`).
//!   THE ROWS    `rows_of(&Chess) -> Vec<Fact>`: one row `cell(place, side, kind)` an occupied place (`cell(e4, white, pawn)`), and nothing else.
//!   THE NAMES   `name_of(kind, &[args], side, &[supposing]) -> Name`; side 0 is White, 1 Black; a place is written `e4`; a supposition is
//!               `at:<from>:<to>` (the unit standing on `from` is taken to stand on `to`; `from` reads as empty) or `gone:<place>`. Values are pawns by
//!               `limits::WORTH`; the king is never taken; a king takes only onto a place the other side does not then bear on.
//!     `exchange[p]@s`   s to move takes the unit of the other side on p: what s wins on that place, 0 or more.
//!     `charge[q]@b`     the unit of the other side on q has left: what b NEWLY wins, the greatest over the places r of
//!                       `exchange[r]@b | gone:q` less `exchange[r]@b`, 0 or more.
//!     `safe[q,t]@o`     the unit of o on q taken to stand on t: `exchange[t]@other | at:q:t`.
//!     `save[q]@o`       the least of `exchange[q]@other` and, over the places t the unit may go to without taking, `safe[q,t]@o`.
//!     `gain[]@s`        the greatest `exchange[p]@s` over the places s bears on.
//!     `loss[]@s`        the fork: with the other side's exchanges g on s's units, the least over the unit i s saves of the greater of `save[i]`
//!                       and the greatest g of the others.
//!   THE WAYS (`impl cs_rep::asking::Way`, every method `&self`, no state of their own).
//!     `Swap`               asks `exchange` only: the plain capture game of `reader::exchange_gain` read through the asker, for the taker named,
//!                          the supposition laid over. An estimate; why not: "no charge", "parts by geometry".
//!     `Local`              asks the six kinds: its exchange leaves out a part the rules forbid and lets the other side stop and cash `charge[q]`;
//!                          one level (under a supposition no charge is asked); a loop of charges is answered whole without the charges of its
//!                          members ("a loop of charges"), a unit read in the order of its loops (decision (e)); the other kinds are
//!                          compositions that ask through the asker.
//!     `Takings::new(Chess)` the referee: `gain` and `loss` of the side to move of the position it holds, no supposition, by the search of every
//!                          legal taking and promotion; one wide read of the whole relation `cell`, so that any move marks its answer.
//!   THE DOORS (plain Rust; `lib.rs` makes them Python dicts).
//!     `ask(fen, kind, &args, side, &supposing, &ways, budget) -> Result<Asked, String>`   one fresh table, one question wanted, run.
//!     `ask_game(fen, &moves, &kinds, &ways, budget) -> Result<Vec<Ply>, String>`          ONE table along a game, `step`ped by the cells each move
//!                          changed (`Change::between`), never rebuilt; the questions `kind[]@(side to move)` wanted at each ply.
//!
//! HOW A WAY READS. Only through the asker: the board view (`View`) asks `rows(cell, [Some(place), None, None])` once a place, the empty ones too,
//! and keeps what it got for the length of one reading (a reading's own scratch, not a store beside the table). It lays the supposition over what
//! it reads: a place the supposition decides is not asked (for `at:f:t` the place t reads as what stands on f, so f is asked). Lines are followed
//! place by place until a unit stands in the way, so an answer reads the places it looked at and no more; the count of places read is what the
//! reading spent (`limits`: the unit of a cost).
//!
//! THE DECISIONS where the note was silent or did not hold, each said in the report of stage B:
//!   (a) the places r of a charge: the note's "every place holding a unit (not the king) of the side of the unit on q, other than q, on which b
//!       bears once that unit is gone" is narrowed to the places whose exchange CAN READ q (`reached`): along each line out of q past units that
//!       slide along it (they may take and open the line), one place past a pawn or a king that bears on it, and a knight's jumps where the unit on
//!       q is a knight; then those on which b bears once q is gone. Elsewhere the two exchanges read the same places, and would be equal, but for
//!       one thing: the unsupposed exchange is read with its charges and the supposed one without (one level), so an unrelated place would show a
//!       charge that q's leaving did not make. The narrowing keeps that out where q is not on the place's lines; on them it stays (named weak).
//!   (b) the first taker is the least unit (the reader's order) in both games; with charges the least unit is not always the best (named weak).
//!   (c) `loss` asks `save` only for the units whose exchange can be above nothing (a unit whose exchange is 0 at most cannot lower the least).
//!   (d) a mated or stalemated side in the referee's search changes no material (0).
//!   (e) a unit is read in the order of its loops (`Local::ask_group`): stage A never breaks a unit up, so a unit made at one position is read
//!       whole at the next even where its loop no longer holds; its members still on a loop are answered without charges (the note's rule), the
//!       others as `local` answers them alone, so that a table kept along a game answers as a fresh one.
#![allow(clippy::too_many_arguments)]

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Instant;

use cs_base::logic::FactIndex;
use cs_rep::asking::{Answer, Asker, Counts, How, Name, Table, Way, OWNER, UNIT_KIND};
use cs_rep::statement::{Change, Says};
use cs_rep::{Fact, Sym};
use shakmaty::fen::Fen;
use shakmaty::{attacks, Bitboard, Chess, Color, EnPassantMode, File, Move, Position, Rank, Role, Square};

use crate::limits as L;
use crate::reader::worth;
use crate::rules::{parse_fen, parse_uci, play};

/// The one relation of the rows of a position.
pub const CELL: &str = "cell";
pub const EXCHANGE: &str = "exchange";
pub const CHARGE: &str = "charge";
pub const SAFE: &str = "safe";
pub const SAVE: &str = "save";
pub const GAIN: &str = "gain";
pub const LOSS: &str = "loss";
/// The names of the ways.
pub const SWAP: &str = "swap";
pub const LOCAL: &str = "local";
pub const TAKINGS: &str = "takings";

const NO_CHARGE: &str = "no charge";
const BY_GEOMETRY: &str = "parts by geometry";
const NO_CHARGE_SUPPOSED: &str = "no charge under a supposition";
const A_LOOP: &str = "a loop of charges";
const LEAST_FIRST: &str = "the least unit first";
const NO_CHECKS: &str = "no checks";
const FUSE: &str = "fuse";
const NOT_TO_MOVE: &str = "the referee answers the side to move only";

const ROLES: [Role; 6] = [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King];
const DIRS: [(i32, i32); 8] = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)];

// ---------------------------------------------------------------------------------------------------- the rows, the words, the names

pub fn side_of(c: Color) -> usize { if c.is_white() { 0 } else { 1 } }
pub fn color_of(s: usize) -> Color { if s == 0 { Color::White } else { Color::Black } }
fn side_word(c: Color) -> &'static str { if c.is_white() { "white" } else { "black" } }
fn kind_word(r: Role) -> &'static str {
    match r { Role::Pawn => "pawn", Role::Knight => "knight", Role::Bishop => "bishop", Role::Rook => "rook", Role::Queen => "queen", Role::King => "king" }
}

struct Syms { cell: Sym, places: [Sym; 64], white: Sym, black: Sym, kinds: [Sym; 6] }
fn syms() -> &'static Syms {
    static S: OnceLock<Syms> = OnceLock::new();
    S.get_or_init(|| Syms {
        cell: Sym::of(CELL),
        places: std::array::from_fn(|i| Sym::of(&Square::new(i as u32).to_string())),
        white: Sym::of("white"),
        black: Sym::of("black"),
        kinds: std::array::from_fn(|i| Sym::of(kind_word(ROLES[i]))),
    })
}

/// The rows of a position: `cell(place, side, kind)` for each occupied place, by place from a1.
pub fn rows_of(pos: &Chess) -> Vec<Fact> {
    let b = pos.board();
    b.occupied().into_iter().map(|sq| { let p = b.piece_at(sq).expect("an occupied place holds a unit"); Fact::new(CELL, &[&sq.to_string(), side_word(p.color), kind_word(p.role)]) }).collect()
}

/// A question of these ways, its suppositions written as given (the name makes them a set).
pub fn name_of(kind: &str, args: &[&str], side: usize, supposing: &[&str]) -> Name { Name::new(kind, args, side, supposing) }
fn name_with(kind: &str, args: &[String], side: usize, supposing: &[String]) -> Name {
    let a: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    let s: Vec<&str> = supposing.iter().map(|s| s.as_str()).collect();
    Name::new(kind, &a, side, &s)
}
pub fn gone_text(sq: Square) -> String { format!("gone:{sq}") }
pub fn at_text(from: Square, to: Square) -> String { format!("at:{from}:{to}") }

fn place(t: &str) -> Option<Square> { Square::from_ascii(t.as_bytes()).ok() }

/// How many arguments a kind takes (None: not a kind of these ways).
pub fn arity(kind: &str) -> Option<usize> {
    match kind { EXCHANGE | CHARGE | SAVE => Some(1), SAFE => Some(2), GAIN | LOSS => Some(0), _ => None }
}

/// A unit: its side and kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit { pub side: Color, pub role: Role }

fn unit_of_row(r: &[Sym]) -> Option<Unit> {
    let s = syms();
    let side = if r[1] == s.white { Color::White } else if r[1] == s.black { Color::Black } else { return None };
    let k = s.kinds.iter().position(|k| *k == r[2])?;
    Some(Unit { side, role: ROLES[k] })
}

/// What a name supposes, read.
#[derive(Clone, Debug, Default)]
struct Sup { gone: Vec<Square>, at: Vec<(Square, Square)> }
impl Sup {
    fn parse(texts: &[String]) -> Option<Sup> {
        let mut s = Sup::default();
        for t in texts {
            let parts: Vec<&str> = t.split(':').collect();
            match parts.as_slice() {
                ["gone", p] => s.gone.push(place(p)?),
                ["at", f, to] => s.at.push((place(f)?, place(to)?)),
                _ => return None,
            }
        }
        Some(s)
    }
    fn is_empty(&self) -> bool { self.gone.is_empty() && self.at.is_empty() }
    fn with_gone(&self, sq: Square) -> Sup { let mut s = self.clone(); s.gone.push(sq); s }
}

/// The places, the side and the supposition of a question these ways can read (None: not one of theirs).
fn parsed(q: &Name) -> Option<(Vec<Square>, Color, Sup)> {
    if arity(&q.kind)? != q.args.len() || q.side > 1 { return None; }
    let places = q.args.iter().map(|a| place(a)).collect::<Option<Vec<_>>>()?;
    Some((places, color_of(q.side), Sup::parse(&q.supposing)?))
}

// ---------------------------------------------------------------------------------------------------- the board view

/// What one reading has asked of the asker, a place at a time (the reading's own scratch: one call per place, kept for the reading only).
struct Raw { seen: [Option<Option<Unit>>; 64], reads: u64 }
impl Raw {
    fn new() -> Raw { Raw { seen: [None; 64], reads: 0 } }
    fn get(&mut self, a: &Asker, sq: Square) -> Option<Unit> {
        let i = u32::from(sq) as usize;
        if let Some(u) = self.seen[i] { return u; }
        self.reads += 1;
        let s = syms();
        let u = a.rows(s.cell, &[Some(s.places[i]), None, None]).first().and_then(|r| unit_of_row(r));
        self.seen[i] = Some(u);
        u
    }
}

/// THE BOARD VIEW over the asker: what stands on a place, with the supposition laid over it and, inside a capture game, the places the takers
/// have left (`removed`) and the unit standing on the place fought over (`on`).
struct View<'x, 'y> { raw: &'x mut Raw, sup: &'x Sup, a: &'x Asker<'y>, removed: Bitboard, on: Option<(Square, Unit)> }
impl<'x, 'y> View<'x, 'y> {
    fn new(raw: &'x mut Raw, sup: &'x Sup, a: &'x Asker<'y>) -> View<'x, 'y> { View { raw, sup, a, removed: Bitboard::EMPTY, on: None } }
    fn at(&mut self, sq: Square) -> Option<Unit> {
        if self.removed.contains(sq) { return None; }
        if let Some((p, u)) = self.on { if p == sq { return Some(u); } }
        if self.sup.gone.contains(&sq) || self.sup.at.iter().any(|(f, _)| *f == sq) { return None; }
        if let Some(&(f, _)) = self.sup.at.iter().find(|(_, t)| *t == sq) { if let Some(u) = self.raw.get(self.a, f) { return Some(u); } }
        self.raw.get(self.a, sq)
    }
}

fn straight(d: (i32, i32)) -> bool { d.0 == 0 || d.1 == 0 }
fn next(sq: Square, d: (i32, i32)) -> Option<Square> {
    let f = u32::from(sq.file()) as i32 + d.0;
    let r = u32::from(sq.rank()) as i32 + d.1;
    ((0..8).contains(&f) && (0..8).contains(&r)).then(|| Square::from_coords(File::new(f as u32), Rank::new(r as u32)))
}
/// Whether a kind moves along a line of this sort (straight or diagonal) as far as it is open.
fn slides(r: Role, straight_line: bool) -> bool { r == Role::Queen || (r == Role::Rook && straight_line) || (r == Role::Bishop && !straight_line) }

/// The first unit along a line out of `from` (not `from` itself), read place by place.
fn first_on(v: &mut View, from: Square, d: (i32, i32)) -> Option<(Square, Unit)> {
    let mut x = from;
    while let Some(y) = next(x, d) {
        if let Some(u) = v.at(y) { return Some((y, u)); }
        x = y;
    }
    None
}

/// Whether any unit of `t` bears on `p` as the view stands (geometry: a unit tied to its king still bears).
fn bears(v: &mut View, p: Square, t: Color) -> bool {
    let pawn = Unit { side: t, role: Role::Pawn };
    let knight = Unit { side: t, role: Role::Knight };
    if attacks::pawn_attacks(!t, p).into_iter().any(|f| v.at(f) == Some(pawn)) { return true; }
    if attacks::knight_attacks(p).into_iter().any(|f| v.at(f) == Some(knight)) { return true; }
    for d in DIRS {
        if let Some((f, u)) = first_on(v, p, d) {
            if u.side == t && (slides(u.role, straight(d)) || (u.role == Role::King && next(p, d) == Some(f))) { return true; }
        }
    }
    false
}

/// The line that ties the unit of `t` on `f` to its king, if any: (the king's place, the place of the unit of the other side that would take it).
fn pin(v: &mut View, f: Square, t: Color) -> Option<(Square, Square)> {
    for d in DIRS {
        if let Some((k, u)) = first_on(v, f, d) {
            if u == (Unit { side: t, role: Role::King }) {
                return match first_on(v, f, (-d.0, -d.1)) {
                    Some((x, w)) if w.side != t && slides(w.role, straight(d)) => Some((k, x)),
                    _ => None,
                };
            }
        }
    }
    None
}

/// Whether the rules let the unit of `t` on `f` leave its place to take on `p`: not where its leaving would leave its own king to be taken along a
/// line, unless `p` lies on that line between the king and the unit that would take it (that unit's place included).
fn free(v: &mut View, f: Square, t: Color, p: Square) -> bool {
    match pin(v, f, t) { None => true, Some((k, x)) => p == x || attacks::between(k, x).contains(p) }
}

/// The least unit of `t` that bears on `p` as the view stands, in `reader::least_attacker`'s order (kind by kind from the pawn, each kind by place
/// from a1); where `legal`, a unit the rules forbid to leave its place for `p` is passed over. Read lazily: the pawns' places, the knights', then the
/// diagonals, then the straight lines, each until a unit stands in the way.
fn least(v: &mut View, p: Square, t: Color, legal: bool) -> Option<(Square, Role)> {
    let me = |r: Role| Unit { side: t, role: r };
    for f in attacks::pawn_attacks(!t, p) { if v.at(f) == Some(me(Role::Pawn)) && (!legal || free(v, f, t, p)) { return Some((f, Role::Pawn)); } }
    for f in attacks::knight_attacks(p) { if v.at(f) == Some(me(Role::Knight)) && (!legal || free(v, f, t, p)) { return Some((f, Role::Knight)); } }
    let mut queens: Vec<Square> = vec![];
    for straight_line in [false, true] {
        let role = if straight_line { Role::Rook } else { Role::Bishop };
        let mut found: Vec<Square> = vec![];
        for d in DIRS.iter().copied().filter(|d| straight(*d) == straight_line) {
            if let Some((f, u)) = first_on(v, p, d) {
                if u.side == t && u.role == role { found.push(f); } else if u.side == t && u.role == Role::Queen { queens.push(f); }
            }
        }
        found.sort();
        for f in found { if !legal || free(v, f, t, p) { return Some((f, role)); } }
    }
    queens.sort();
    for f in queens { if !legal || free(v, f, t, p) { return Some((f, Role::Queen)); } }
    attacks::king_attacks(p).into_iter().find(|&f| v.at(f) == Some(me(Role::King))).map(|f| (f, Role::King))
}

// ---------------------------------------------------------------------------------------------------- the capture game on one place

/// One taking of the line: the place the taker left, and what it wins at once (the unit taken, and a queen less a pawn where a pawn becomes one).
#[derive(Clone, Copy, Debug)]
struct Part { from: Square, gain: i64 }

/// Why there is no line: nothing of the other side on the place, its king there, or no part (none bears, or none the rules allow).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NoLine { Empty, Own, King, NoPart }
impl NoLine {
    fn why(self) -> &'static str {
        match self { NoLine::Empty => "nothing on the place", NoLine::Own => "the unit there is the taker's own", NoLine::King => "the king is never taken", NoLine::NoPart => "nothing of the taker bears on the place" }
    }
}

/// THE CAPTURE GAME ON ONE PLACE, its line (`reader::exchange_gain`'s rule): the least unit first for each side in turn, lines opening behind a unit
/// that has taken, a pawn taking on the last rank made a queen, a king taking only onto a place the other side does not then bear on; where
/// `legal`, a part the rules forbid is no part. The view ends as the line leaves it.
fn line(v: &mut View, p: Square, s: Color, legal: bool) -> Result<Vec<Part>, NoLine> {
    let target = match v.at(p) {
        None => return Err(NoLine::Empty),
        Some(u) if u.side == s => return Err(NoLine::Own),
        Some(u) if u.role == Role::King => return Err(NoLine::King),
        Some(u) => u,
    };
    let last_rank = matches!(p.rank(), Rank::First | Rank::Eighth);
    let (mut on_place, mut turn, mut parts) = (target.role, s, vec![]);
    while let Some((f, kind)) = least(v, p, turn, legal) {
        if kind == Role::King {
            let before = v.removed;
            v.removed.add(f);
            let held = bears(v, p, !turn);
            v.removed = before;
            if held { break; }
        }
        let becomes = if kind == Role::Pawn && last_rank { Role::Queen } else { kind };
        parts.push(Part { from: f, gain: (worth(on_place) + worth(becomes) - worth(kind)) as i64 });
        v.removed.add(f);
        v.on = Some((p, Unit { side: turn, role: becomes }));
        on_place = becomes;
        turn = !turn;
    }
    if parts.is_empty() { Err(NoLine::NoPart) } else { Ok(parts) }
}

/// The value of the line for the first taker: after d takings the side to move takes the next or stops with `stops[d]` (`stops[0]` is what the
/// first taker has by not taking, 0).
fn value(parts: &[Part], stops: &[i64]) -> i64 {
    let mut v = stops[parts.len()];
    for d in (0..parts.len()).rev() { v = stops[d].max(parts[d].gain - v); }
    v
}

// ---------------------------------------------------------------------------------------------------- answers composed of answers

/// How a composed answer stands: forced while every input is (an input not yet answered stands at its widest, sound), an estimate once one is.
struct Compose { how: How, why: Vec<String> }
impl Compose {
    fn new() -> Compose { Compose { how: How::Forced, why: vec![] } }
    fn note(&mut self, w: &str) { if !self.why.iter().any(|x| x == w) { self.why.push(w.to_string()); } }
    fn take(&mut self, a: &Answer) {
        match a.how {
            How::Estimate => { self.how = How::Estimate; self.note("an input is an estimate"); }
            How::NotAsked => self.note("an input not yet answered"),
            How::Forced => {}
        }
    }
    fn answer(self, least: i64, most: i64, spent: u64) -> Answer { Answer { least, most, how: self.how, by: LOCAL.to_string(), spent, why_not: self.why } }
}

fn forced_zero(why: &str, by: &str, spent: u64) -> Answer { Answer { least: 0, most: 0, how: How::Forced, by: by.to_string(), spent, why_not: vec![why.to_string()] } }

// ---------------------------------------------------------------------------------------------------- the way `swap`

/// The plain capture game, read through the asker (see the head).
pub struct Swap;

impl Way for Swap {
    fn name(&self) -> &'static str { SWAP }
    fn asks(&self, q: &Name) -> bool { q.kind == EXCHANGE && parsed(q).is_some() }
    fn widest(&self, _q: &Name) -> (i64, i64) { (0, L::MOST_WON) }
    fn cost(&self, _q: &Name) -> u64 { L::COST_SWAP_EXCHANGE }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        let Some((places, s, sup)) = parsed(q) else { return Answer::not_asked(0, L::MOST_WON, "not a question of this way") };
        let mut raw = Raw::new();
        let won = {
            let mut v = View::new(&mut raw, &sup, a);
            line(&mut v, places[0], s, false).map(|parts| value(&parts, &vec![0; parts.len() + 1])).unwrap_or(0)
        };
        Answer { least: won, most: won, how: How::Estimate, by: SWAP.to_string(), spent: raw.reads, why_not: vec![NO_CHARGE.to_string(), BY_GEOMETRY.to_string()] }
    }
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
}

// ---------------------------------------------------------------------------------------------------- the way `local`

/// The exchange with the rules' parts and the charge, and the four compositions (see the head).
pub struct Local;

/// The places of units of the side of `u` (not the king) whose exchange can read `q`'s place (the head, decision (a)).
fn reached(v: &mut View, q: Square, u: Unit) -> Vec<Square> {
    let o = u.side;
    let mine = |w: Unit| w.side == o && w.role != Role::King;
    let mut out = vec![];
    for d in DIRS {
        let mut x = q;
        while let Some(y) = next(x, d) {
            x = y;
            let Some(w) = v.at(y) else { continue };
            if mine(w) { out.push(y); }
            if slides(w.role, straight(d)) { continue; }
            if matches!(w.role, Role::Pawn | Role::King) {
                if let Some(z) = next(y, d) {
                    if w.role == Role::King || attacks::pawn_attacks(w.side, y).contains(z) {
                        if let Some(w2) = v.at(z) { if mine(w2) { out.push(z); } }
                    }
                }
            }
            break;
        }
    }
    if u.role == Role::Knight { for y in attacks::knight_attacks(q) { if let Some(w) = v.at(y) { if mine(w) { out.push(y); } } } }
    out.sort();
    out.dedup();
    out
}

/// The places the unit `u` on `from` may go to without taking, by its own way of moving (pawn pushes included; castling, en passant and the
/// king's moves left out), and only along the line that ties it to its king where one does.
fn goes(v: &mut View, from: Square, u: Unit) -> Vec<Square> {
    let mut out = vec![];
    match u.role {
        Role::Knight => { for y in attacks::knight_attacks(from) { if v.at(y).is_none() { out.push(y); } } }
        Role::Pawn => {
            let (d, start) = if u.side.is_white() { (1, Rank::Second) } else { (-1, Rank::Seventh) };
            if let Some(y) = next(from, (0, d)) {
                if v.at(y).is_none() {
                    out.push(y);
                    if from.rank() == start { if let Some(z) = next(y, (0, d)) { if v.at(z).is_none() { out.push(z); } } }
                }
            }
        }
        Role::King => {}
        r => {
            for d in DIRS {
                if !slides(r, straight(d)) { continue; }
                let mut x = from;
                while let Some(y) = next(x, d) { if v.at(y).is_some() { break; } out.push(y); x = y; }
            }
        }
    }
    if let Some((k, x)) = pin(v, from, u.side) { out.retain(|t| attacks::between(k, x).contains(*t)); }
    out.sort();
    out
}

impl Local {
    /// `exchange[p]@s`.
    fn exchange(&self, q: &Name, a: &mut Asker) -> Answer {
        let plan = self.plan_exchange(q, a);
        finish(plan, &mut |n: &Name| a.ask(n))
    }

    /// The reading of `exchange[p]@s` up to what it would ask: the line, and the charges it asks (none under a supposition).
    fn plan_exchange(&self, q: &Name, a: &Asker) -> Plan {
        let (places, s, sup) = parsed(q).expect("a question of this way");
        let p = places[0];
        let mut raw = Raw::new();
        // Ok: the line; Err(Some(why)): nothing to take or nothing bears (0, forced); Err(None): something bears and the rules allow no part
        let got: Result<Vec<Part>, Option<&'static str>> = {
            let mut v = View::new(&mut raw, &sup, a);
            match line(&mut v, p, s, true) {
                Ok(parts) => Ok(parts),
                Err(NoLine::NoPart) => Err(if bears(&mut v, p, s) { None } else { Some(NoLine::NoPart.why()) }),
                Err(e) => Err(Some(e.why())),
            }
        };
        let parts = match got {
            Ok(parts) => parts,
            Err(Some(why)) => return Plan::Done(forced_zero(why, LOCAL, raw.reads)),
            Err(None) => return Plan::Done(Answer { least: 0, most: 0, how: How::Estimate, by: LOCAL.to_string(), spent: raw.reads, why_not: vec!["no part the rules allow".to_string(), NO_CHECKS.to_string()] }),
        };
        let mut why: Vec<String> = vec![LEAST_FIRST.to_string(), NO_CHECKS.to_string()];
        let mut charges = vec![];
        if !sup.is_empty() {
            why.push(NO_CHARGE_SUPPOSED.to_string());
        } else {
            // after d takings the side to move may stop and cash the charge of the unit that made the d-th
            for d in 1..=parts.len() {
                let mover = if d % 2 == 0 { s } else { !s };
                charges.push(name_of(CHARGE, &[&parts[d - 1].from.to_string()], side_of(mover), &[]));
            }
        }
        Plan::Exchange { parts, why, reads: raw.reads, charges }
    }

    /// `charge[q]@b`.
    fn charge(&self, q: &Name, a: &mut Asker) -> Answer {
        let plan = self.plan_charge(q, a);
        finish(plan, &mut |n: &Name| a.ask(n))
    }

    /// The reading of `charge[q]@b` up to what it would ask: for each place r, `exchange[r]@b | gone:q` and `exchange[r]@b`.
    fn plan_charge(&self, q: &Name, a: &Asker) -> Plan {
        let (places, b, sup) = parsed(q).expect("a question of this way");
        let qs = places[0];
        let mut raw = Raw::new();
        let read = {
            let mut v = View::new(&mut raw, &sup, a);
            match v.at(qs) {
                None => Err("nothing on the place"),
                Some(u) if u.side == b => Err("the unit there is of the side that would win"),
                Some(u) => Ok(reached(&mut v, qs, u)),
            }
        };
        let reach = match read { Ok(r) => r, Err(why) => return Plan::Done(forced_zero(why, LOCAL, raw.reads)) };
        let sup_gone = sup.with_gone(qs);
        let rs: Vec<Square> = {
            let mut v = View::new(&mut raw, &sup_gone, a);
            reach.into_iter().filter(|r| bears(&mut v, *r, b)).collect()
        };
        let mut supposing_gone = q.supposing.clone();
        supposing_gone.push(gone_text(qs));
        let pairs = rs.into_iter().map(|r| { let rt = vec![r.to_string()]; (name_with(EXCHANGE, &rt, q.side, &supposing_gone), name_with(EXCHANGE, &rt, q.side, &q.supposing)) }).collect();
        Plan::Charge { pairs, reads: raw.reads }
    }

    /// `safe[q,t]@o`.
    fn safe(&self, q: &Name, a: &mut Asker) -> Answer {
        let (places, o, sup) = parsed(q).expect("a question of this way");
        let (from, to) = (places[0], places[1]);
        let mut raw = Raw::new();
        let u = { let mut v = View::new(&mut raw, &sup, a); v.at(from) };
        match u {
            Some(u) if u.side == o && u.role == Role::King => return forced_zero("the king is never taken", LOCAL, raw.reads),
            Some(u) if u.side == o => {}
            _ => return forced_zero("no unit of the side on the place", LOCAL, raw.reads),
        }
        let mut supposing = q.supposing.clone();
        supposing.push(at_text(from, to));
        let e = a.ask(&name_with(EXCHANGE, &[to.to_string()], 1 - q.side, &supposing));
        let mut c = Compose::new();
        c.take(&e);
        c.answer(e.least, e.most, raw.reads)
    }

    /// `save[q]@o`.
    fn save(&self, q: &Name, a: &mut Asker) -> Answer {
        let (places, o, sup) = parsed(q).expect("a question of this way");
        let from = places[0];
        let mut raw = Raw::new();
        let read = {
            let mut v = View::new(&mut raw, &sup, a);
            match v.at(from) {
                Some(u) if u.side == o && u.role == Role::King => Err("the king is never taken"),
                Some(u) if u.side == o => Ok(goes(&mut v, from, u)),
                _ => Err("no unit of the side on the place"),
            }
        };
        let targets = match read { Ok(t) => t, Err(why) => return forced_zero(why, LOCAL, raw.reads) };
        let fs = from.to_string();
        let stay = a.ask(&name_with(EXCHANGE, &[fs.clone()], 1 - q.side, &q.supposing));
        let mut c = Compose::new();
        c.take(&stay);
        let (mut lo, mut hi) = (stay.least, stay.most);
        for t in targets {
            let s = a.ask(&name_with(SAFE, &[fs.clone(), t.to_string()], q.side, &q.supposing));
            c.take(&s);
            lo = lo.min(s.least);
            hi = hi.min(s.most);
        }
        c.answer(lo, hi, raw.reads)
    }

    /// The places of the units of `of` (not the king) on which the other side bears, the whole board read a place at a time.
    fn targets(v: &mut View, of: Color) -> Vec<Square> {
        for sq in Square::ALL { v.at(sq); }
        Square::ALL.into_iter().filter(|&p| matches!(v.at(p), Some(u) if u.side == of && u.role != Role::King) && bears(v, p, !of)).collect()
    }

    /// `gain[]@s`.
    fn gain(&self, q: &Name, a: &mut Asker) -> Answer {
        let (_, s, sup) = parsed(q).expect("a question of this way");
        let mut raw = Raw::new();
        let ps = { let mut v = View::new(&mut raw, &sup, a); Local::targets(&mut v, !s) };
        let mut c = Compose::new();
        let (mut lo, mut hi) = (0i64, 0i64);
        for p in ps {
            let e = a.ask(&name_with(EXCHANGE, &[p.to_string()], q.side, &q.supposing));
            c.take(&e);
            lo = lo.max(e.least);
            hi = hi.max(e.most);
        }
        c.answer(lo, hi, raw.reads)
    }

    /// `loss[]@s` (the head, decision (c)).
    fn loss(&self, q: &Name, a: &mut Asker) -> Answer {
        let (_, s, sup) = parsed(q).expect("a question of this way");
        let mut raw = Raw::new();
        let qs = { let mut v = View::new(&mut raw, &sup, a); Local::targets(&mut v, s) };
        let mut c = Compose::new();
        let gs: Vec<(Square, Answer)> = qs.into_iter().map(|p| (p, a.ask(&name_with(EXCHANGE, &[p.to_string()], 1 - q.side, &q.supposing)))).collect();
        for (_, g) in &gs { c.take(g); }
        let greatest = |skip: Option<usize>| gs.iter().enumerate().filter(|(j, _)| Some(*j) != skip).fold((0i64, 0i64), |m, (_, (_, g))| (m.0.max(g.least), m.1.max(g.most)));
        let (mut lo, mut hi) = greatest(None);
        for (i, (p, g)) in gs.iter().enumerate() {
            if g.most <= 0 { continue; }
            let sv = a.ask(&name_with(SAVE, &[p.to_string()], q.side, &q.supposing));
            c.take(&sv);
            let others = greatest(Some(i));
            lo = lo.min(sv.least.max(others.0));
            hi = hi.min(sv.most.max(others.1));
        }
        c.answer(lo, hi, raw.reads)
    }
}

impl Way for Local {
    fn name(&self) -> &'static str { LOCAL }
    fn asks(&self, q: &Name) -> bool { parsed(q).is_some() }
    fn widest(&self, _q: &Name) -> (i64, i64) { (0, L::MOST_WON) }
    fn cost(&self, q: &Name) -> u64 {
        match q.kind.as_str() {
            EXCHANGE => L::COST_LOCAL_EXCHANGE,
            CHARGE => L::COST_LOCAL_CHARGE,
            SAFE => L::COST_LOCAL_SAFE,
            SAVE => L::COST_LOCAL_SAVE,
            GAIN => L::COST_LOCAL_GAIN,
            _ => L::COST_LOCAL_LOSS,
        }
    }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        if parsed(q).is_none() { return Answer::not_asked(0, L::MOST_WON, "not a question of this way"); }
        match q.kind.as_str() {
            EXCHANGE => self.exchange(q, a),
            CHARGE => self.charge(q, a),
            SAFE => self.safe(q, a),
            SAVE => self.save(q, a),
            GAIN => self.gain(q, a),
            _ => self.loss(q, a),
        }
    }
    /// A UNIT READ WHOLE, in the order of its loops (the head, decision (e)). What each member would ask is read first; the members are taken
    /// by the strongly connected parts of what they ask of one another, those asked before their askers. A part that is A LOOP OF CHARGES (two
    /// or more members, or one that asks itself): its exchanges read without asking any charge, then its charges from those answers, each with
    /// "a loop of charges". A member on no loop (the loop it was made one with no longer holds: stage A never breaks a unit up) is answered as
    /// `local` answers it alone, the answers of the members before it used in place of asking them.
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> {
        let index: BTreeMap<String, usize> = qs.iter().enumerate().map(|(i, q)| (q.text(), i)).collect();
        let mut plans: Vec<Option<Plan>> = qs.iter().map(|q| match q.kind.as_str() {
            EXCHANGE if parsed(q).is_some() => Some(self.plan_exchange(q, a)),
            CHARGE if parsed(q).is_some() => Some(self.plan_charge(q, a)),
            _ => None,
        }).collect();
        let edges: Vec<Vec<usize>> = plans.iter().map(|p| p.as_ref().map_or(vec![], |p| p.asks().iter().filter_map(|x| index.get(&x.text()).copied()).collect())).collect();
        let mut out: Vec<Option<Answer>> = vec![None; qs.len()];
        let mut held: BTreeMap<String, Answer> = BTreeMap::new();
        for mut part in strong_parts(&edges) {
            let looped = part.len() > 1 || edges[part[0]].contains(&part[0]);
            part.sort_by_key(|&i| (qs[i].kind != EXCHANGE, i));
            for i in part {
                let q = &qs[i];
                let mut x = match plans[i].take() {
                    None => self.ask(q, a, allowance),
                    Some(mut plan) => {
                        if looped { if let Plan::Exchange { charges, why, .. } = &mut plan { charges.clear(); why.push(A_LOOP.to_string()); } }
                        finish(plan, &mut |n: &Name| held.get(&n.text()).cloned().unwrap_or_else(|| a.ask(n)))
                    }
                };
                if looped && !x.why_not.iter().any(|w| w == A_LOOP) { x.why_not.push(A_LOOP.to_string()); }
                held.insert(q.text(), x.clone());
                out[i] = Some(x);
            }
        }
        out.into_iter().map(|x| x.expect("every member answered")).collect()
    }
}

/// What a reading of `local`'s exchange or charge would ask, read before anything is asked (so that a unit can be read in the order of its loops).
enum Plan {
    /// the answer needs nothing asked
    Done(Answer),
    /// the line, the why-not, the places read, and the charge cashed after each taking (none under a supposition or in a loop)
    Exchange { parts: Vec<Part>, why: Vec<String>, reads: u64, charges: Vec<Name> },
    /// for each place r: the exchange there once the unit has left, and as it stands
    Charge { pairs: Vec<(Name, Name)>, reads: u64 },
}

impl Plan {
    fn asks(&self) -> Vec<Name> {
        match self {
            Plan::Done(_) => vec![],
            Plan::Exchange { charges, .. } => charges.clone(),
            Plan::Charge { pairs, .. } => pairs.iter().flat_map(|(w, s)| [w.clone(), s.clone()]).collect(),
        }
    }
}

/// The answer of a plan, what it asks answered by `get`.
fn finish(plan: Plan, get: &mut dyn FnMut(&Name) -> Answer) -> Answer {
    match plan {
        Plan::Done(a) => a,
        Plan::Exchange { parts, mut why, reads, charges } => {
            let n = parts.len();
            let (mut lo, mut hi) = (vec![0i64; n + 1], vec![0i64; n + 1]);
            for (k, name) in charges.iter().enumerate() {
                // after d takings the side to move cashes; d even: the first taker's charge raises its value, d odd: the other side's lowers it
                let d = k + 1;
                let c = get(name);
                let (cl, ch) = (c.least.max(0), c.most.max(0));
                if d % 2 == 0 { lo[d] = cl; hi[d] = ch; } else { lo[d] = ch; hi[d] = cl; }
                if c.how == How::NotAsked && !why.iter().any(|w| w == "a charge not yet answered") { why.push("a charge not yet answered".to_string()); }
            }
            Answer { least: value(&parts, &lo), most: value(&parts, &hi), how: How::Estimate, by: LOCAL.to_string(), spent: reads, why_not: why }
        }
        Plan::Charge { pairs, reads } => {
            let mut c = Compose::new();
            let (mut lo, mut hi) = (0i64, 0i64);
            for (with_name, without_name) in &pairs {
                let with = get(with_name);
                let without = get(without_name);
                c.take(&with);
                c.take(&without);
                lo = lo.max(with.least - without.most);
                hi = hi.max(with.most - without.least);
            }
            c.answer(lo, hi, reads)
        }
    }
}

/// The strongly connected parts of a graph given by its edges (Tarjan), each part emitted after every part it reaches: what is asked before its
/// asker. Deterministic: nodes and edges are taken in their order.
fn strong_parts(edges: &[Vec<usize>]) -> Vec<Vec<usize>> {
    struct T<'e> { edges: &'e [Vec<usize>], index: Vec<Option<usize>>, low: Vec<usize>, on: Vec<bool>, stack: Vec<usize>, next: usize, out: Vec<Vec<usize>> }
    fn visit(t: &mut T, v: usize) {
        t.index[v] = Some(t.next);
        t.low[v] = t.next;
        t.next += 1;
        t.stack.push(v);
        t.on[v] = true;
        for k in 0..t.edges[v].len() {
            let w = t.edges[v][k];
            match t.index[w] {
                None => { visit(t, w); t.low[v] = t.low[v].min(t.low[w]); }
                Some(iw) if t.on[w] => t.low[v] = t.low[v].min(iw),
                _ => {}
            }
        }
        if Some(t.low[v]) == t.index[v] {
            let mut part = vec![];
            loop { let w = t.stack.pop().expect("on the stack"); t.on[w] = false; part.push(w); if w == v { break; } }
            part.sort();
            t.out.push(part);
        }
    }
    let n = edges.len();
    let mut t = T { edges, index: vec![None; n], low: vec![0; n], on: vec![false; n], stack: vec![], next: 0, out: vec![] };
    for v in 0..n { if t.index[v].is_none() { visit(&mut t, v); } }
    t.out
}

// ---------------------------------------------------------------------------------------------------- the way `takings`, the referee

/// The search of every legal taking of the position it holds (see the head).
pub struct Takings { pos: Chess, side: usize }

impl Takings {
    pub fn new(pos: Chess) -> Takings { let side = side_of(pos.turn()); Takings { pos, side } }
}

/// The positions one question has made, and whether the fuse was met.
struct Fuse { made: u64, fused: bool }

const INF: i64 = 1 << 40;

/// What a move takes at once: the unit taken (a pawn in passing) and, for a promotion, the kind made less a pawn.
fn own_gain(m: &Move) -> i64 {
    let mut g = m.capture().map_or(0, |r| worth(r) as i64);
    if let Some(p) = m.promotion() { g += (worth(p) - worth(Role::Pawn)) as i64; }
    g
}

/// The material the side to move wins from here by takings and promotions, free to stop (0) where it is not in check; in check every legal move is
/// tried and it may not stop; mated or stalemated, nothing changes. Fail-soft alpha-beta (the root's value is exact with the full window).
fn search(pos: &Chess, mut alpha: i64, beta: i64, fuse: &mut Fuse) -> i64 {
    fuse.made += 1;
    if fuse.made > L::TAKINGS_FUSE { fuse.fused = true; return 0; }
    let check = pos.is_check();
    let moves = pos.legal_moves();
    let mut best;
    if check {
        if moves.is_empty() { return 0; }
        best = -INF;
    } else {
        best = 0;
        if best >= beta { return best; }
        alpha = alpha.max(best);
    }
    let mut list: Vec<(i64, &Move)> = moves.iter().filter(|m| check || m.is_capture() || m.is_promotion()).map(|m| (own_gain(m), m)).collect();
    list.sort_by_key(|(g, m)| (-*g, worth(m.role())));
    for (g, m) in list {
        let child = play(pos, m);
        let v = g - search(&child, g - beta, g - alpha, fuse);
        if v > best {
            best = v;
            if v > alpha { alpha = v; if alpha >= beta { break; } }
        }
    }
    best
}

/// `gain[]@s` of the side to move, whether the fuse was met, and the positions made.
pub fn takings_gain(pos: &Chess) -> (i64, bool, u64) {
    let mut fuse = Fuse { made: 0, fused: false };
    let v = search(pos, -INF, INF, &mut fuse);
    (v, fuse.fused, fuse.made)
}

/// `loss[]@s` of the side to move: the least over its legal moves m of the other side's gain after m less what m took, floored at 0 (no legal
/// move: 0); and whether the fuse was met.
pub fn takings_loss(pos: &Chess) -> (i64, bool, u64) {
    let mut fuse = Fuse { made: 0, fused: false };
    let mut least = INF;
    for m in pos.legal_moves() {
        let g = own_gain(&m);
        let child = play(pos, &m);
        // only whether the value is above 0 and, if so, below the least so far matters: the window (g, least + g)
        let theirs = search(&child, g, least + g, &mut fuse);
        least = least.min(theirs - g);
        if least <= 0 { break; }
    }
    let v = if least == INF { 0 } else { least.max(0) };
    (v, fuse.fused, fuse.made)
}

impl Way for Takings {
    fn name(&self) -> &'static str { TAKINGS }
    /// By the NAME alone (the table values its candidates once a name and a set of ways, `cs_rep::asking`): the side is refused in `ask`, after the
    /// wide read, so that the move that gives that side the turn marks the entry and it is read then.
    fn asks(&self, q: &Name) -> bool { (q.kind == GAIN || q.kind == LOSS) && q.args.is_empty() && q.supposing.is_empty() }
    fn widest(&self, q: &Name) -> (i64, i64) { if q.kind == GAIN { (-L::MOST_WON, L::MOST_WON) } else { (0, L::MOST_WON) } }
    fn cost(&self, _q: &Name) -> u64 { L::COST_TAKINGS }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        if !self.asks(q) { return Answer::not_asked(-L::MOST_WON, L::MOST_WON, "not a question of this way"); }
        // THE WIDE READ: the search reads the whole board, so the answer reads the whole relation and any move marks it
        let _whole = a.rows(syms().cell, &[None, None, None]);
        if q.side != self.side { let (l, m) = self.widest(q); return Answer::not_asked(l, m, NOT_TO_MOVE); }
        let (v, fused, made) = if q.kind == GAIN { takings_gain(&self.pos) } else { takings_loss(&self.pos) };
        Answer { least: v, most: v, how: if fused { How::Estimate } else { How::Forced }, by: TAKINGS.to_string(), spent: made, why_not: if fused { vec![FUSE.to_string()] } else { vec![] } }
    }
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
}

// ---------------------------------------------------------------------------------------------------- the doors

/// An answer as a door gives it.
#[derive(Clone, Debug, PartialEq)]
pub struct Said { pub least: i64, pub most: i64, pub how: String, pub by: String, pub why_not: Vec<String>, pub stands: bool }

/// An entry of the table as a door gives it: its name, its answer, what it waits on (depends on and does not stand), what it depends on, and for a
/// unit of a loop its members.
#[derive(Clone, Debug)]
pub struct Held { pub name: String, pub said: Said, pub waits_on: Vec<String>, pub depends_on: Vec<String>, pub members: Vec<String> }

/// What `ask` gives.
#[derive(Clone, Debug)]
pub struct Asked { pub said: Said, pub counts: Counts, pub entries: Vec<Held>, pub rounds: Vec<(String, String)>, pub left: Vec<String>, pub microseconds: f64 }

/// What `ask_game` gives at one ply (the tallies of this ply only; `entries` the table's size).
#[derive(Clone, Debug)]
pub struct Ply {
    pub ply: usize,
    pub fen: String,
    pub answers: Vec<(String, Said)>,
    pub entries: usize,
    pub marked: usize,
    pub rounds: u64,
    pub rereadings: u64,
    pub changed: u64,
    pub cut: u64,
    pub units: u64,
    pub left: usize,
    pub microseconds: f64,
    /// of them: the store's `step` (marking), and the rounds
    pub step_us: f64,
    pub run_us: f64,
    /// how many entries the store looked at to mark
    pub looked_at: usize,
    /// FOR A TRACE, at the last ply only (empty before it): the table's entries as they stand, and this ply's rounds (what was read, by which way)
    pub held: Vec<Held>,
    pub read: Vec<(String, String)>,
}

/// The ways named, in the order named (the order breaks ties of cost); `takings` holds `pos`.
pub fn ways_of(names: &[String], pos: &Chess) -> Result<Vec<Box<dyn Way>>, String> {
    let mut out: Vec<Box<dyn Way>> = vec![];
    for (i, n) in names.iter().enumerate() {
        if names[..i].contains(n) { return Err(format!("the way {n} is named twice")); }
        out.push(match n.as_str() {
            SWAP => Box::new(Swap),
            LOCAL => Box::new(Local),
            TAKINGS => Box::new(Takings::new(pos.clone())),
            _ => return Err(format!("no such way: {n} (the ways: {SWAP}, {LOCAL}, {TAKINGS})")),
        });
    }
    Ok(out)
}

fn said_of(t: &Table, q: &Name) -> Said {
    let a = t.answer(q).unwrap_or_else(|| Answer::not_asked(0, 0, "not held"));
    Said { least: a.least, most: a.most, how: a.how.word().to_string(), by: a.by, why_not: a.why_not, stands: t.stands(q) }
}

/// Every entry of the table (questions and units of loops), by name.
pub fn entries_of(t: &Table) -> Vec<Held> {
    let mem = t.memory();
    let waiting: BTreeMap<String, Vec<String>> = t.waiting().into_iter().map(|(n, w)| (n.text(), w.iter().map(|x| x.text()).collect())).collect();
    let names: BTreeMap<String, Name> = t.names().into_iter().map(|n| (n.text(), n)).collect();
    let mut out = vec![];
    for id in mem.by_owner(OWNER) {
        let e = mem.get(id).expect("an entry of the table");
        let text = e.statement.id.clone();
        let mut depends_on: Vec<String> = e.depends_on.iter().filter_map(|d| mem.get(*d)).map(|x| x.statement.id.clone()).collect();
        depends_on.sort();
        let waits_on = waiting.get(&text).cloned().unwrap_or_default();
        if e.kind == UNIT_KIND {
            let term: cs_rep::serde_json::Value = match &e.statement.says { Says::Lower { term, .. } => cs_rep::serde_json::from_str(term).unwrap_or_default(), _ => Default::default() };
            let members = term.get("members").and_then(|m| m.as_array()).map(|v| v.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
            let by = term.get("answer").and_then(|x| x.get("by")).and_then(|x| x.as_str()).unwrap_or("").to_string();
            out.push(Held { name: text, said: Said { least: 0, most: 0, how: "unit".to_string(), by, why_not: vec![], stands: !t.marked().iter().any(|m| m.kind == UNIT_KIND && m.text() == e.statement.id) }, waits_on, depends_on, members });
        } else if let Some(n) = names.get(&text) {
            out.push(Held { name: text, said: said_of(t, n), waits_on, depends_on, members: vec![] });
        }
    }
    out.sort_by(|x, y| x.name.cmp(&y.name));
    out
}

/// THE DOOR `ask`: one fresh table over the position, the question wanted at `limits::ASK_STAKE`, run with `budget` by the ways named.
pub fn ask(fen: &str, kind: &str, args: &[String], side: usize, supposing: &[String], ways: &[String], budget: u64) -> Result<Asked, String> {
    let pos = parse_fen(fen)?;
    if arity(kind) != Some(args.len()) { return Err(format!("the kind {kind} is not a kind of these ways, or takes another number of arguments")); }
    let q = name_with(kind, args, side, supposing);
    if parsed(&q).is_none() { return Err(format!("the question {} cannot be read (a place is written e4; a supposition at:e2:e4 or gone:e4)", q.text())); }
    let boxes = ways_of(ways, &pos)?;
    let refs: Vec<&dyn Way> = boxes.iter().map(|b| b.as_ref()).collect();
    let t0 = Instant::now();
    let idx = FactIndex::new(&rows_of(&pos));
    let mut t = Table::new();
    t.want(q.clone(), L::ASK_STAKE);
    let ran = t.run(&refs, &idx, budget);
    let microseconds = t0.elapsed().as_secs_f64() * 1e6;
    Ok(Asked {
        said: said_of(&t, &q),
        counts: t.counts(),
        entries: entries_of(&t),
        rounds: ran.rounds.iter().map(|r| (r.read.text(), r.way.clone())).collect(),
        left: ran.left.iter().map(|n| n.text()).collect(),
        microseconds,
    })
}

fn fen_of(pos: &Chess) -> String { Fen::from_position(pos.clone(), EnPassantMode::Legal).to_string() }

/// THE DOOR `ask_game`: ONE table kept along the game (see the head); a row a position, the start first.
pub fn ask_game(fen: &str, moves: &[String], kinds: &[String], ways: &[String], budget: u64) -> Result<Vec<Ply>, String> {
    for k in kinds { if arity(k) != Some(0) { return Err(format!("ask_game asks questions without arguments ({GAIN}, {LOSS}); not {k}")); } }
    let mut pos = parse_fen(fen)?;
    ways_of(ways, &pos)?;
    let mut t = Table::new();
    let mut cells = rows_of(&pos);
    let mut out = vec![];
    for ply in 0..=moves.len() {
        let t0 = Instant::now();
        let (mut marked, mut step_us, mut looked_at) = (0, 0.0, 0);
        if ply > 0 {
            let m = parse_uci(&pos, &moves[ply - 1])?;
            pos = play(&pos, &m);
            let now = rows_of(&pos);
            let t1 = Instant::now();
            let moved = t.step(Change::between(&cells, &now));
            step_us = t1.elapsed().as_secs_f64() * 1e6;
            marked = moved.marked.len();
            looked_at = moved.looked_at;
            cells = now;
        }
        let idx = FactIndex::new(&cells);
        let boxes = ways_of(ways, &pos)?;
        let refs: Vec<&dyn Way> = boxes.iter().map(|b| b.as_ref()).collect();
        let side = side_of(pos.turn());
        let names: Vec<Name> = kinds.iter().map(|k| name_of(k, &[], side, &[])).collect();
        for n in &names { t.want(n.clone(), L::ASK_STAKE); }
        let before = t.counts();
        let t2 = Instant::now();
        let ran = t.run(&refs, &idx, budget);
        let run_us = t2.elapsed().as_secs_f64() * 1e6;
        let microseconds = t0.elapsed().as_secs_f64() * 1e6;
        let after = t.counts();
        out.push(Ply {
            ply,
            fen: fen_of(&pos),
            answers: names.iter().map(|n| (n.kind.clone(), said_of(&t, n))).collect(),
            entries: after.entries,
            marked,
            rounds: after.rounds - before.rounds,
            rereadings: after.rereadings - before.rereadings,
            changed: after.changed - before.changed,
            cut: after.cut - before.cut,
            units: after.units - before.units,
            left: ran.left.len(),
            microseconds,
            step_us,
            run_us,
            looked_at,
            held: if ply == moves.len() { entries_of(&t) } else { vec![] },
            read: if ply == moves.len() { ran.rounds.iter().map(|r| (r.read.text(), r.way.clone())).collect() } else { vec![] },
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------- tests of the piece

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::{exchange_gain, least_attacker};
    use crate::rules::{legal, pass};

    /// A plain linear congruential generator: the seeded games repeat exactly.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); self.0 >> 33 }
    }

    /// The positions along seeded random games of legal moves from the start (each position after its move).
    fn random_positions(seed: u64, games: usize, plies: usize) -> Vec<Chess> {
        let mut r = Lcg(seed);
        let mut out = vec![];
        for _ in 0..games {
            let mut pos = Chess::default();
            for _ in 0..plies {
                let ms = legal(&pos);
                if ms.is_empty() { break; }
                let m = ms[(r.next() as usize) % ms.len()].clone();
                pos = play(&pos, &m);
                out.push(pos.clone());
            }
        }
        out
    }

    /// One fresh table, one question, these ways.
    fn one(pos: &Chess, q: &Name, ways: &[&dyn Way]) -> (Answer, Counts) {
        let idx = FactIndex::new(&rows_of(pos));
        let mut t = Table::new();
        t.want(q.clone(), L::ASK_STAKE);
        let ran = t.run(ways, &idx, L::ASK_BUDGET);
        assert!(ran.left.is_empty(), "everything stands: {:?}", ran.left);
        (t.answer(q).expect("held"), t.counts())
    }

    /// The capture onto `p` by `reader::least_attacker` of the side to move, as a move (a pawn on the last rank made a queen), legal or not.
    fn least_move(pos: &Chess, p: Square) -> Option<Move> {
        let (f, role) = least_attacker(pos, pos.turn(), p, pos.board().occupied())?;
        let last = matches!(p.rank(), Rank::First | Rank::Eighth);
        Some(Move::Normal { role, from: f, capture: pos.board().role_at(p), to: p, promotion: (role == Role::Pawn && last).then_some(Role::Queen) })
    }

    #[test]
    fn the_way_swap_equals_the_plain_exchange_of_the_reader_for_every_legal_capture_of_the_side_to_move_and_of_the_other_side() {
        let positions = random_positions(20261222, 12, 40);
        let (mut asked, mut by_the_least, mut other_side) = (0, 0, 0);
        let mut reads = 0u64;
        for pos in &positions {
            let mut sides = vec![(pos.clone(), true)];
            if !pos.is_check() { sides.push((pass(pos), false)); }
            for (side_pos, named) in sides {
                let mut places: Vec<Square> = legal(&side_pos).iter().filter(|m| m.is_capture() && !m.is_en_passant()).map(|m| m.to()).collect();
                places.sort();
                places.dedup();
                for p in places {
                    let lm = least_move(&side_pos, p).expect("a legal capture onto the place has a least taker");
                    let want = exchange_gain(&side_pos, &lm).max(0) as i64;
                    // the swap is asked of the ORIGINAL position for the side named, which is not the side to move there when `named` is false
                    let q = name_of(EXCHANGE, &[&p.to_string()], side_of(side_pos.turn()), &[]);
                    let (a, c) = one(pos, &q, &[&Swap]);
                    assert_eq!((a.least, a.most, a.how), (want, want, How::Estimate), "{} {} on {p}", fen_of(&side_pos), q.text());
                    asked += 1;
                    reads += a.spent;
                    assert_eq!(c.rounds, 1);
                    if legal(&side_pos).iter().any(|m| m.from() == lm.from() && m.to() == p) { by_the_least += 1; }
                    if !named { other_side += 1; }
                }
            }
        }
        assert!(asked > 300, "a few hundred places: {asked}");
        println!("OBS ask: (1) swap = max(0, reader::exchange_gain(the least taker's capture)) on {asked} places of {} positions ({other_side} of them for the side not to move, read on the position as it stands); the least taker's capture legal on {by_the_least}; {:.1} places read an exchange", positions.len(), reads as f64 / asked as f64);
    }

    #[test]
    fn the_places_an_exchange_reads_by_swap_and_by_local_are_counted_and_every_answer_stands_on_random_positions() {
        let positions = random_positions(7, 6, 40);
        let (mut n, mut swap_reads, mut local_reads, mut local_rounds, mut units, mut differ) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        for pos in &positions {
            let s = pos.turn();
            for p in Square::ALL {
                let Some(u) = pos.board().piece_at(p) else { continue };
                if u.color == s || u.role == Role::King { continue; }
                let q = name_of(EXCHANGE, &[&p.to_string()], side_of(s), &[]);
                let (sw, _) = one(pos, &q, &[&Swap]);
                let (lo, c) = one(pos, &q, &[&Local]);
                n += 1;
                swap_reads += sw.spent;
                local_reads += lo.spent;
                local_rounds += c.rounds;
                units += c.units;
                if (lo.least, lo.most) != (sw.least, sw.most) { differ += 1; }
                assert!(lo.least <= lo.most);
            }
        }
        println!("OBS ask: (rows) over {n} exchanges of the other side's units on {} positions: places read a reading, swap {:.1}, local {:.1} (the exchange's own reading); a fresh table of local {:.1} rounds an exchange, {} loops made one unit; local differs from swap on {differ}", positions.len(), swap_reads as f64 / n as f64, local_reads as f64 / n as f64, local_rounds as f64 / n as f64, units);
    }

    #[test]
    fn the_kept_views_of_the_table_agree_with_the_store_along_a_game_with_the_three_ways() {
        let mut r = Lcg(99);
        let mut pos = Chess::default();
        let mut t = Table::new();
        let mut cells = rows_of(&pos);
        for ply in 0..24 {
            if ply > 0 {
                let ms = legal(&pos);
                if ms.is_empty() { break; }
                let m = ms[(r.next() as usize) % ms.len()].clone();
                pos = play(&pos, &m);
                let now = rows_of(&pos);
                let moved = t.step(Change::between(&cells, &now));
                cells = now;
                let side = side_of(pos.turn());
                // the referee's answers of the side that moved read the whole relation: the move marks them
                let before = name_of(GAIN, &[], 1 - side, &[]);
                if t.answer(&before).is_some() { assert!(moved.marked.contains(&before), "the wide read is marked by any move"); }
            }
            let idx = FactIndex::new(&cells);
            let tk = Takings::new(pos.clone());
            let ways: [&dyn Way; 3] = [&Swap, &Local, &tk];
            let side = side_of(pos.turn());
            for k in [GAIN, LOSS] { t.want(name_of(k, &[], side, &[]), 1); }
            t.run(&ways, &idx, L::ASK_BUDGET);
            t.views_agree(&ways).unwrap_or_else(|e| panic!("ply {ply}: {e}"));
            let g = t.answer(&name_of(GAIN, &[], side, &[])).unwrap();
            assert_eq!(g.how, How::Forced, "the referee's answer, forced, is the one held: {g:?}");
            assert_eq!(g.least, takings_gain(&pos).0);
        }
    }
}
