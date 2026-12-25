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
//!     `Joint::new(Chess)`  STAGE D (docs/ANALYST_PLAN.md, the note of 2026-12-22 (night) "STAGE D, THE WAY `joint`"): the reasoning names the
//!                          scope of an exchange, one search of legal takings inside it gives the value. Below.
//!   THE DOORS (plain Rust; `lib.rs` makes them Python dicts).
//!     `ask(fen, kind, &args, side, &supposing, &ways, budget) -> Result<Asked, String>`   one fresh table, one question wanted, run.
//!     `ask_game(fen, &moves, &kinds, &ways, budget) -> Result<Vec<Ply>, String>`          ONE table along a game, `step`ped by the cells each move
//!                          changed (`Change::between`), never rebuilt; the questions `kind[]@(side to move)` wanted at each ply.
//!     Every answer a door gives carries `spent` (what the reading that gave it spent: places read for `swap` and `local`, positions made for
//!                          `takings` and `joint`); a row of `ask_game` carries the sum over the rounds of its ply.
//!
//! THE WAY `joint` (STAGE D; SYSTEM_SPEC 9, "DERIVED FACTS", the bones; written before its body). Who calls: `ways_of` (the doors), the tests below,
//! `tests/test_ask.py`; later `ask_judge` with a column for it.
//!   IT HOLDS the position, as the referee does, to play legal moves on, and SAYS WHAT IT READ through the asker so that a move marks the answer.
//!   THE POSITION AS NAMED: the board held with the suppositions laid over it by the one rule `View` lays them by (`lay`), the turn given to the side
//!               named as `rules::pass` gives it (the en passant right cleared), castling rights cleared (castling is never a taking and never legal
//!               in check). Not a legal position (no king, a pawn on the last rank, the side not named in check): NotAsked after the reads, why-not
//!               "not a legal position as named" and the rule broken. So an answer reads nothing the rows do not hold (not whose turn it is).
//!   THE SCOPED SEARCH over a set of places S, from the position as named: the side named takes on p by a legal move or declines (0); then either
//!               side takes legally on a place of S (a taking that lands there) or stops; a side in check may not stop and answers by any legal
//!               move, what it takes counted; mated or stalemated, nothing changes; a taking that promotes counts the kind made less a pawn. The
//!               referee's search with a scope (`search`); past `limits::TAKINGS_FUSE` positions an estimate, why-not "fuse".
//!   THE KINDS (pawns by `limits::WORTH`; every answer 0 or more; `widest` (0, MOST_WON); `cost` by the kind, positions made, `limits::COST_JOINT_*`).
//!     `single[p]@s`     the scoped search with S = {p}. Forced. Asks nothing.
//!     `charge[q]@b`     the greatest over the places r of `single[r]@b | gone:q` less `single[r]@b`, 0 or more, for EITHER side of the unit on q:
//!                       b not its owner (a guard gone), r the owner's units whose exchange can read q (`reached`, decision (a)); b its owner (a
//!                       line opened, the discovered attack), r the other side's units on the lines out of q; both narrowed to the places b bears on
//!                       once q is gone. Asks singles only.
//!     `exchange[p]@s`   THE SCOPE: S starts as {p}; for each place x of S, each unit taking part on x (`takers`: it bears on x, or would once a
//!                       unit bearing on x along the same line has taken) and the unit on x itself, its place u (not a king's): for either side b,
//!                       `charge[u]@b`, and where it can be above 0, every place r of it whose `single[r]@b | gone:u` can be above `single[r]@b`
//!                       enters S; to the fixpoint. THE VALUE: the scoped search with S (S = {p}: the answer of `single[p]@s`, asked). An estimate,
//!                       why-not "takings inside the scope only" and the scope written "scope c4,e6,f7"; forced 0 where nothing of s bears on p.
//!                       Asks charges and singles.
//!     `safe[q,t]@o`     `single[t]@other | at:q:t`.
//!     `save[q]@o`       the least of `exchange[q]@other` and `safe[q,t]@o` over the legal moves of the unit on q that take nothing and push no pawn
//!                       to the last rank; o in check: NotAsked, "in check: the other side does not take next".
//!     `gain[]@s`, `loss[]@s`   the compositions of `local` (shared code) on these exchanges and saves; loss with s in check: NotAsked, as save.
//!   NO LOOP CAN FORM: a single asks nothing, a charge asks singles, an exchange charges and singles, a safe a single, a save exchanges and safes,
//!               gain exchanges, loss exchanges and saves.
//!   WHAT IT READS (the asker's `rows`, one place a call): a single, an exchange, a save: the rows of the kings (`cell(_, _, king)`), the places the
//!               suppositions name, and around each king, around p (around every place of S for an exchange, around q for a save): every place on
//!               every line out of it to the board's edge and its knight's jumps (the pawn's squares lie on those lines); a charge and the scope:
//!               what `reached`, `bears` and `takers` read; gain and loss: the whole board a place at a time. Whether this is enough is measured
//!               (the table kept along games against a fresh one), not assumed. WIDENED (a door, `Reads`, the note's kind kept with its why-not):
//!               around every place that a position in check inside the search answers through (`around_check`).
//!   AN INPUT NOT YET ANSWERED (NotAsked and not a refusal of the way): an exchange that meets one searches nothing and answers NotAsked, "an input
//!               not yet answered"; the table marks it when the input is answered and reads it again (so one search a reading whose inputs stand).
//!   `spent`     positions made by the searches of the answer; 0 for an answer that searches nothing.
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
//! THE DECISIONS OF STAGE D where the note was silent:
//!   (f) the position as named is made from the board alone (see above): the turn of the position held, its en passant right and its castling
//!       rights are not in the rows, so an answer that read them could not be marked by a move.
//!   (g) a unit takes part on x behind ANY unit that bears on x along the same line (a pawn or a king too), not only behind a slider: the capture
//!       game opens a line behind every unit that has taken (`line`).
//!   (h) a king's place enters no charge: a position without its king is not legal. Asked directly, `charge` of a king's place is 0, an estimate,
//!       "a king is never supposed gone".
//!   (i) a move takes on a place when it lands there; the taking in passing lands on the empty place behind the pawn, so it enters no scope at the
//!       first move (where no en passant right is held anyway, (f)).
//!   (j) "above" in the scope rule is by the bounds held: r enters where `with.most > without.least`; a refused single is held at its widest, so its
//!       places enter (an over-wide scope costs positions, never rightness inside it).
//!   (k) a save's targets are the legal moves of the unit (not `goes`), since the way holds the position; save and loss are not read in check.
//!   (l) A QUESTION WITH NO ANSWER IS NOT ASKED. A refusal is NotAsked, and NotAsked never stands, nor anything that depends on it: an exchange that
//!       asked a refused single would never stand (traced on the first measure, 111 of 1220 wanted answers along ten games, kept and fresh alike:
//!       a pinned unit's place, a discovered check, the side named in check). So the scope asks the charge of (u, b) only where the position as
//!       named for b is legal both as it stands and with u gone (what the frame read decides it); elsewhere the places of that charge enter the
//!       scope unasked: over-wide, which costs positions and never rightness inside the scope.
#![allow(clippy::too_many_arguments)]

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Instant;

use cs_base::logic::FactIndex;
use cs_rep::asking::{Answer, Asker, Counts, How, Name, Table, Way, OWNER, UNIT_KIND};
use cs_rep::statement::{Change, Says};
use cs_rep::{Fact, Sym};
use shakmaty::fen::Fen;
use shakmaty::{attacks, Bitboard, Board, Chess, Color, EnPassantMode, File, Move, Position, Rank, Role, Square};

use crate::limits as L;
use crate::reader::worth;
use crate::rules::{parse_fen, parse_uci, play, position_of};

/// STAGE G: what a side can do, and why not the rest (the way `options`).
#[path = "options.rs"]
pub mod options;
/// STAGE I: the forced line and the walk under a frame.
#[path = "walk.rs"]
pub mod walk;

#[path = "goals.rs"]
pub mod goals;

#[path = "frame_game.rs"]
pub mod frame_game;

#[path = "frame_proof.rs"]
pub mod frame_proof;

/// STAGE R: the other side holds, never won.
#[path = "frame_hold.rs"]
pub mod frame_hold;

/// STAGE O: the contrast, why this and not that.
#[path = "contrast.rs"]
pub mod contrast;

/// STAGE P: the foils made by a program.
#[path = "foils.rs"]
pub mod foils;

/// STAGE X: the three ends read off each king's frame.
#[path = "ends.rs"]
pub mod ends;

/// STAGE AC: the ends read through the game's own interface, no chess in it.
#[path = "game_ends.rs"]
pub mod game_ends;

/// STAGE AB: the facts of the ends as questions of the table, and the operations on them.
#[path = "facts.rs"]
pub mod facts;

/// The one relation of the rows of a position.
pub const CELL: &str = "cell";
pub const EXCHANGE: &str = "exchange";
pub const CHARGE: &str = "charge";
pub const SAFE: &str = "safe";
pub const SAVE: &str = "save";
pub const GAIN: &str = "gain";
pub const LOSS: &str = "loss";
/// The kind of `joint` alone: the scoped search on one place.
pub const SINGLE: &str = "single";
/// The names of the ways.
pub const SWAP: &str = "swap";
pub const LOCAL: &str = "local";
pub const TAKINGS: &str = "takings";
pub const JOINT: &str = "joint";

const NO_CHARGE: &str = "no charge";
const BY_GEOMETRY: &str = "parts by geometry";
const NO_CHARGE_SUPPOSED: &str = "no charge under a supposition";
const A_LOOP: &str = "a loop of charges";
const LEAST_FIRST: &str = "the least unit first";
const NO_CHECKS: &str = "no checks";
const FUSE: &str = "fuse";
const NOT_TO_MOVE: &str = "the referee answers the side to move only";
/// The why-nots of `joint`. The first two are REFUSALS (`refused`): the question has no answer in this position, read again only when a move
/// marks what was read.
const NOT_LEGAL: &str = "not a legal position as named";
const IN_CHECK: &str = "in check: the other side does not take next";
const PENDING: &str = "an input not yet answered";
const REFUSED_INPUT: &str = "an input refused";
const INSIDE_SCOPE: &str = "takings inside the scope only";
const KING_NOT_GONE: &str = "a king is never supposed gone";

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
    match kind { EXCHANGE | CHARGE | SAVE | SINGLE => Some(1), SAFE => Some(2), GAIN | LOSS => Some(0), _ => None }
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
        let (raw, a) = (&mut *self.raw, self.a);
        lay(self.sup, sq, |x| raw.get(a, x))
    }
}

/// THE ONE RULE a supposition is laid over a board by (the view's and the position as named of `joint`): a place gone, or one a unit is taken
/// from, is empty; a place a unit is taken to holds that unit (where its place of origin holds one); every other place is as it stands. `get` is
/// asked only for the places the rule leaves to the board.
fn lay(sup: &Sup, sq: Square, mut get: impl FnMut(Square) -> Option<Unit>) -> Option<Unit> {
    if sup.gone.contains(&sq) || sup.at.iter().any(|(f, _)| *f == sq) { return None; }
    if let Some(&(f, _)) = sup.at.iter().find(|(_, t)| *t == sq) { if let Some(u) = get(f) { return Some(u); } }
    get(sq)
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

/// How a composed answer stands: forced while every input is (an input not yet answered stands at its widest, sound), an estimate once one is; an
/// input refused (`refused`: only `joint` refuses) bounds nothing, so it makes an estimate.
struct Compose { how: How, why: Vec<String> }
impl Compose {
    fn new() -> Compose { Compose { how: How::Forced, why: vec![] } }
    fn note(&mut self, w: &str) { if !self.why.iter().any(|x| x == w) { self.why.push(w.to_string()); } }
    fn take(&mut self, a: &Answer) {
        match a.how {
            How::Estimate => { self.how = How::Estimate; self.note("an input is an estimate"); }
            How::NotAsked if refused(a) => { self.how = How::Estimate; self.note(REFUSED_INPUT); }
            How::NotAsked => self.note(PENDING),
            How::Forced => {}
        }
    }
    fn answer(self, least: i64, most: i64, spent: u64, by: &str) -> Answer { Answer { least, most, how: self.how, by: by.to_string(), spent, why_not: self.why } }
}

fn forced_zero(why: &str, by: &str, spent: u64) -> Answer { Answer { least: 0, most: 0, how: How::Forced, by: by.to_string(), spent, why_not: vec![why.to_string()] } }

/// Whether an answer is a REFUSAL of `joint` (the question has no answer in this position), as against one not yet given.
fn refused(a: &Answer) -> bool { a.how == How::NotAsked && a.why_not.iter().any(|w| w == NOT_LEGAL || w == IN_CHECK) }
/// Whether an answer is not yet given: NotAsked and not a refusal.
fn pending(a: &Answer) -> bool { a.how == How::NotAsked && !refused(a) }
/// A refusal by `by`, with its reasons.
fn refusal(why: &[&str], by: &str) -> Answer {
    Answer { least: 0, most: L::MOST_WON, how: How::NotAsked, by: by.to_string(), spent: 0, why_not: why.iter().map(|w| w.to_string()).collect() }
}

// ---------------------------------------------------------------------------------------------------- the compositions, shared by `local` and `joint`
// Each reads what the question names through the asker and asks its inputs by name; `by` is the way answering, `landing` the kind a supposed
// landing is asked as (`exchange` for `local`, `single` for `joint`). `spent` is what the reading read (places), the caller's to keep or not.

/// `safe[q,t]@o`: `landing[t]@other | at:q:t`.
fn compose_safe(q: &Name, a: &mut Asker, by: &str, landing: &str) -> Answer {
    let (places, o, sup) = parsed(q).expect("a question of this way");
    let (from, to) = (places[0], places[1]);
    let mut raw = Raw::new();
    let u = { let mut v = View::new(&mut raw, &sup, a); v.at(from) };
    match u {
        Some(u) if u.side == o && u.role == Role::King => return forced_zero("the king is never taken", by, raw.reads),
        Some(u) if u.side == o => {}
        _ => return forced_zero("no unit of the side on the place", by, raw.reads),
    }
    let mut supposing = q.supposing.clone();
    supposing.push(at_text(from, to));
    let e = a.ask(&name_with(landing, &[to.to_string()], 1 - q.side, &supposing));
    if refused(&e) { return Answer { by: by.to_string(), spent: raw.reads, ..e }; }
    let mut c = Compose::new();
    c.take(&e);
    c.answer(e.least, e.most, raw.reads, by)
}

/// `save[q]@o` given the places the unit may go to: the least of `exchange[q]@other` and `safe[q,t]@o` over them.
fn compose_save(q: &Name, a: &mut Asker, targets: Vec<Square>, reads: u64, by: &str) -> Answer {
    let fs = q.args[0].clone();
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
    c.answer(lo, hi, reads, by)
}

/// `gain[]@s` given the places of the other side's units s bears on: the greatest `exchange[p]@s`.
fn compose_gain(q: &Name, a: &mut Asker, ps: Vec<Square>, reads: u64, by: &str) -> Answer {
    let mut c = Compose::new();
    let (mut lo, mut hi) = (0i64, 0i64);
    for p in ps {
        let e = a.ask(&name_with(EXCHANGE, &[p.to_string()], q.side, &q.supposing));
        c.take(&e);
        lo = lo.max(e.least);
        hi = hi.max(e.most);
    }
    c.answer(lo, hi, reads, by)
}

/// `loss[]@s` given the places of s's units the other side bears on: the fork (the head, decision (c)).
fn compose_loss(q: &Name, a: &mut Asker, qs: Vec<Square>, reads: u64, by: &str) -> Answer {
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
    c.answer(lo, hi, reads, by)
}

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

/// The places of units of side `o` (not the king) whose exchange can read `q`'s place (the head, decision (a)); a knight's jumps too where
/// `knight` (the unit on q is a knight).
fn reached(v: &mut View, q: Square, o: Color, knight: bool) -> Vec<Square> {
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
    if knight { for y in attacks::knight_attacks(q) { if let Some(w) = v.at(y) { if mine(w) { out.push(y); } } } }
    out.sort();
    out.dedup();
    out
}

/// THE PLACES r OF A CHARGE `charge[q]@b` (shared by `local` and `joint`), read through the view under `sup`: the places `reached` gives, narrowed
/// to those b bears on once q is gone. Where the unit on q is b's own, `own_too` reads the other half of the charge (a line opened: the other
/// side's units on the lines out of q; `joint`) and otherwise refuses ("the unit there is of the side that would win"; `local`).
fn charge_places(raw: &mut Raw, sup: &Sup, a: &Asker, q: Square, b: Color, own_too: bool) -> Result<Vec<Square>, &'static str> {
    let reach = {
        let mut v = View::new(raw, sup, a);
        match v.at(q) {
            None => Err("nothing on the place"),
            Some(u) if u.side == b && !own_too => Err("the unit there is of the side that would win"),
            Some(u) if u.side == b => Ok(reached(&mut v, q, !b, false)),
            Some(u) => Ok(reached(&mut v, q, u.side, u.role == Role::Knight)),
        }
    }?;
    let sup_gone = sup.with_gone(q);
    let mut v = View::new(raw, &sup_gone, a);
    Ok(reach.into_iter().filter(|r| bears(&mut v, *r, b)).collect())
}

/// THE UNITS TAKING PART ON x, of both sides (the places, kings included): a unit that bears on x, and along a line behind a unit that bears on
/// x along it, each unit that slides along that line (the head, decision (g)). Read lazily through the view, each line until a unit that does not.
fn takers(v: &mut View, x: Square) -> Vec<Square> {
    let mut out: Vec<Square> = attacks::knight_attacks(x).into_iter().filter(|&f| matches!(v.at(f), Some(u) if u.role == Role::Knight)).collect();
    for d in DIRS {
        let mut y0 = x;
        while let Some(y) = next(y0, d) {
            y0 = y;
            let Some(w) = v.at(y) else { continue };
            let adjacent = next(x, d) == Some(y);
            let bears_on_x = slides(w.role, straight(d)) || (adjacent && (w.role == Role::King || (w.role == Role::Pawn && attacks::pawn_attacks(w.side, y).contains(x))));
            if !bears_on_x { break; }
            out.push(y);
        }
    }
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
        let rs = match charge_places(&mut raw, &sup, a, qs, b, false) { Ok(rs) => rs, Err(why) => return Plan::Done(forced_zero(why, LOCAL, raw.reads)) };
        let mut supposing_gone = q.supposing.clone();
        supposing_gone.push(gone_text(qs));
        let pairs = rs.into_iter().map(|r| { let rt = vec![r.to_string()]; (name_with(EXCHANGE, &rt, q.side, &supposing_gone), name_with(EXCHANGE, &rt, q.side, &q.supposing)) }).collect();
        Plan::Charge { pairs, reads: raw.reads, by: LOCAL }
    }

    /// `safe[q,t]@o`.
    fn safe(&self, q: &Name, a: &mut Asker) -> Answer { compose_safe(q, a, LOCAL, EXCHANGE) }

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
        match read { Ok(targets) => compose_save(q, a, targets, raw.reads, LOCAL), Err(why) => forced_zero(why, LOCAL, raw.reads) }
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
        compose_gain(q, a, ps, raw.reads, LOCAL)
    }

    /// `loss[]@s` (the head, decision (c)).
    fn loss(&self, q: &Name, a: &mut Asker) -> Answer {
        let (_, s, sup) = parsed(q).expect("a question of this way");
        let mut raw = Raw::new();
        let qs = { let mut v = View::new(&mut raw, &sup, a); Local::targets(&mut v, s) };
        compose_loss(q, a, qs, raw.reads, LOCAL)
    }
}

impl Way for Local {
    fn name(&self) -> &'static str { LOCAL }
    /// The six kinds of stage B; `single` is `joint`'s alone.
    fn asks(&self, q: &Name) -> bool { q.kind != SINGLE && parsed(q).is_some() }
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
        if !self.asks(q) { return Answer::not_asked(0, L::MOST_WON, "not a question of this way"); }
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
    /// for each place r: the question there once the unit has left, and as it stands (`exchange` for `local`, `single` for `joint`, the way `by`)
    Charge { pairs: Vec<(Name, Name)>, reads: u64, by: &'static str },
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
        Plan::Charge { pairs, reads, by } => {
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
            c.answer(lo, hi, reads, by)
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

/// The positions one question has made, and whether the fuse was met; the SCOPE of the search (None: every taking and promotion, the referee's;
/// Some(S): the takings that land on a place of S, `joint`'s); and, where `around_checks`, the places a position in check made the search depend on
/// beyond the scope and the kings (gathered for `joint`'s reads, `Reads::Checks`).
struct Fuse { made: u64, fused: bool, scope: Option<Bitboard>, around_checks: bool, checks: Bitboard }

impl Fuse {
    fn referee() -> Fuse { Fuse { made: 0, fused: false, scope: None, around_checks: false, checks: Bitboard::EMPTY } }
    fn scoped(scope: Bitboard, around_checks: bool) -> Fuse { Fuse { made: 0, fused: false, scope: Some(scope), around_checks, checks: Bitboard::EMPTY } }
    /// Whether the search plays this move where the side to move is not in check.
    fn plays(&self, m: &Move) -> bool {
        match self.scope { None => m.is_capture() || m.is_promotion(), Some(s) => (m.is_capture() || m.is_promotion()) && s.contains(m.to()) }
    }
}

/// THE PLACES A POSITION IN CHECK MAKES THE ANSWER DEPEND ON (the answer by any legal move): the king's place and the places it may step to, each
/// checker's place and the places between it and the king. What stands around each of them decides which moves are legal.
fn around_check(pos: &Chess) -> Bitboard {
    let Some(k) = pos.board().king_of(pos.turn()) else { return Bitboard::EMPTY };
    let mut out = attacks::king_attacks(k);
    out.add(k);
    for c in pos.checkers() { out.add(c); out |= attacks::between(c, k); }
    out
}

const INF: i64 = 1 << 40;

/// What a move takes at once: the unit taken (a pawn in passing) and, for a promotion, the kind made less a pawn.
fn own_gain(m: &Move) -> i64 {
    let mut g = m.capture().map_or(0, |r| worth(r) as i64);
    if let Some(p) = m.promotion() { g += (worth(p) - worth(Role::Pawn)) as i64; }
    g
}

/// The material the side to move wins from here by takings and promotions (by the takings landing on the scope, where the fuse holds one), free
/// to stop (0) where it is not in check; in check every legal move is tried and it may not stop; mated or stalemated, nothing changes. Fail-soft
/// alpha-beta (the root's value is exact with the full window).
fn search(pos: &Chess, mut alpha: i64, beta: i64, fuse: &mut Fuse) -> i64 {
    fuse.made += 1;
    if fuse.made > L::TAKINGS_FUSE { fuse.fused = true; return 0; }
    let check = pos.is_check();
    let moves = pos.legal_moves();
    let mut best;
    if check {
        if fuse.around_checks { fuse.checks |= around_check(pos); }
        if moves.is_empty() { return 0; }
        best = -INF;
    } else {
        best = 0;
        if best >= beta { return best; }
        alpha = alpha.max(best);
    }
    let mut list: Vec<(i64, &Move)> = moves.iter().filter(|m| check || fuse.plays(m)).map(|m| (own_gain(m), m)).collect();
    list.sort_by_key(|(g, m)| (-*g, worth(m.role())));
    for (g, m) in list {
        let child = play(pos, m);
        // A MOVE THE SCOPE DID NOT FORESEE (an answer to a check that is no taking inside it): the scope was reasoned from the position before it
        // and no longer describes what stands, so the rest of that line is searched with every taking (found in stage D, 2026-12-22: a king
        // stepping out of check onto a place from which it takes a unit no exchange had named).
        let kept = fuse.scope;
        if check && kept.is_some() && !fuse.plays(m) { fuse.scope = None; }
        let v = g - search(&child, g - beta, g - alpha, fuse);
        fuse.scope = kept;
        if v > best {
            best = v;
            if v > alpha { alpha = v; if alpha >= beta { break; } }
        }
    }
    best
}

/// `gain[]@s` of the side to move, whether the fuse was met, and the positions made.
pub fn takings_gain(pos: &Chess) -> (i64, bool, u64) {
    let mut fuse = Fuse::referee();
    let v = search(pos, -INF, INF, &mut fuse);
    (v, fuse.fused, fuse.made)
}

/// `loss[]@s` of the side to move: the least over its legal moves m of the other side's gain after m less what m took, floored at 0 (no legal
/// move: 0); and whether the fuse was met.
pub fn takings_loss(pos: &Chess) -> (i64, bool, u64) {
    let mut fuse = Fuse::referee();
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

// ---------------------------------------------------------------------------------------------------- the way `joint` (stage D)

/// WHAT `joint` SAYS IT READ (the head, "WHAT IT READS"): a door with two kinds (`Joint::with_reads`).
///   `Note`    the read set of the note of stage D: around the place (each place of the scope), around each king, the rows of the kings, the places
///             supposed. WHY NOT: a position in check inside the search answers by ANY legal move, and whether the king may step to a place, or a
///             unit take the checker or stand between, depends on the lines out of those places, which are neither the scope's nor the kings'.
///             Made by hand (the test `joint_a_position_in_check_inside_the_search_...`): on `r6k/6Np/8/8/7K/8/8/R5R1 w` the single on a8 is 5 (Rxa8
///             mates: the knight of g7 the king would take is guarded by the rook of g1); after Rg1-d1 it is 2 (Kxg7), and the move marks nothing,
///             since g1 and d1 lie on no line and no jump of a8, h8 or h4. Along the seeded games no such difference was met (stage D's measure).
///   `Checks`  THE KIND USED. The same, and for every position of the search where the side to move is in check, around each place `around_check`
///             names (the king's place and the places it may step to, each checker's place and those between): the general rule, what decides the
///             legal moves of a side in check is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Reads { Note, #[default] Checks }

/// HOW `joint` ANSWERS `gain[]@s`: a door with two kinds (`Joint::with_gain`).
///   `Greatest`  the composition of stage B: the greatest `exchange[p]@s`. WHY NOT (`ask_judge`, 2026-12-22, not in check: above the referee on
///               5.19 percent of the positions): the side that takes on one place gives the other side the move, and what the other side
///               ALREADY wins on another place (its own exchange above nothing as the position stands) is its answer; no unit of the first
///               exchange leaving changes that place, so it is in no exchange's scope. And in check the side has no right to stop.
///   `Joined`    THE KIND USED. THE HOT PLACES: every place where an exchange of EITHER side is above nothing as the position stands, and the
///               landing of every push to the last rank either side has. THE SCOPE: the hot places and the scopes of their exchanges, together,
///               and every place a unit standing on a hot place can take on (a unit at stake may sell itself).
///               THE VALUE: one search from the position as named, the first move free: a legal taking or promotion that lands in the scope, or
///               stopping; in check any legal move and no stopping (so the value may be below nothing). The exchanges asked are the reason each
///               place is in. Where an exchange of the other side has no answer (the side named is in check), its place enters unasked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Gain { Greatest, #[default] Joined }

/// HOW `joint` ANSWERS `loss[]@s`, under the kind `Gain::Joined` (under `Gain::Greatest` it is the fork of stage B, kept). WHY NOT THE FORK
/// (`ask_judge`, 2026-12-22: equal to the referee on 85.98 percent, and no answer in check): it values a unit's flight by the place it lands on
/// alone, and knows no check. THE JOINED FORM, said on `gain`:
///   in check                 the side may not stop, so what it loses is what its best answer leaves: 0 or `-gain[]@s`, whichever is more.
///   `gain[]@s` above 0       0: a taking of its own leaves it ahead.
///   else                     the least of what the other side then wins, over A WAITING MOVE (`gain[]@other` as the position stands) and THE
///                            DEFENCES OF EACH UNIT AT STAKE, named by where a quiet move lands (`gain[]@other | at:f:t`): the unit goes; another
///                            unit comes to bear on its place (a guard); another unit stands between it and one that bears on it along a line;
///                            0 as soon as one of them is 0.
/// NOT IN IT, named: a counter-threat, and any quiet move that is none of the three; so it may say more than is lost. A waiting move is taken to
/// exist.
const WAITING_MOVE: &str = "a waiting move is taken to exist";
const NO_GUARD_COMING: &str = "no counter-threat, no other quiet move";

/// The reasoning names the scope, a search of legal takings inside it gives the value (see the head).
pub struct Joint { pos: Chess, reads: Reads, gain: Gain, supposed: Supposed }

/// HOW `joint` ASKS A QUESTION UNDER A SUPPOSED MOVE (`at:<from>:<to>`): a door with two kinds.
///   `Asked`     the supposed name is asked as it is: a new entry, read from nothing. WHY NOT (`ask_judge`, 2026-12-22): each flight of a unit at
///               stake asked a whole `gain` under a supposition, whose every exchange and single was a new name, though the move changed two places.
///   `Standing`  THE KIND USED. The supposed move is a change of rows; where the same question without the move is held, stands, and the change
///               touches nothing it or its inputs read, the standing answer IS the answer (`Asker::unchanged_by`), under its standing name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Supposed { Asked, #[default] Standing }

impl Joint {
    pub fn new(pos: Chess) -> Joint { Joint { pos, reads: Reads::default(), gain: Gain::default(), supposed: Supposed::default() } }
    /// The way with a kind of `gain` named.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn with_gain(pos: Chess, gain: Gain) -> Joint { Joint { pos, reads: Reads::default(), gain, supposed: Supposed::default() } }
    /// The way with a kind of reads named (the doors use the default; the tests hold the two kinds side by side).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn with_reads(pos: Chess, reads: Reads) -> Joint { Joint { pos, reads, gain: Gain::default(), supposed: Supposed::default() } }
}

/// The board of the position with the suppositions laid over it (`lay`).
fn supposed_board(pos: &Chess, sup: &Sup) -> Board {
    let b = pos.board();
    let mut out = Board::empty();
    for sq in Square::ALL {
        if let Some(u) = lay(sup, sq, |x| b.piece_at(x).map(|p| Unit { side: p.color, role: p.role })) { out.set_piece_at(sq, u.role.of(u.side)); }
    }
    out
}

/// THE POSITION AS NAMED (the head): `board`, the turn to `side` as `rules::pass` gives it (no en passant right), no castling right, made by the
/// rules' one constructor (`rules::position_of`). Err: the rules it breaks, in shakmaty's words.
fn as_named(pos: &Chess, board: Board, side: Color) -> Result<Chess, String> {
    let mut s = pos.clone().into_setup(EnPassantMode::Legal);
    s.board = board;
    s.turn = side;
    s.ep_square = None;
    s.castling_rights = Bitboard::EMPTY;
    position_of(s).map_err(|e| e.to_string())
}

/// Read around a place through the asker: the place, every place on every line out of it to the board's edge, its knight's jumps (the pawn's
/// squares lie on the lines).
fn read_around(raw: &mut Raw, a: &Asker, sq: Square) {
    raw.get(a, sq);
    for d in DIRS { let mut x = sq; while let Some(y) = next(x, d) { raw.get(a, y); x = y; } }
    for y in attacks::knight_attacks(sq) { raw.get(a, y); }
}

/// Read the places the suppositions name (what stood there decides whether the position as named is legal).
fn read_supposed(raw: &mut Raw, a: &Asker, sup: &Sup) {
    for g in &sup.gone { raw.get(a, *g); }
    for (f, t) in &sup.at { raw.get(a, *f); raw.get(a, *t); }
}

/// Whether there is a unit of the other side than `s` on p to take (in `NoLine`'s words where not).
fn target(pos: &Chess, p: Square, s: Color) -> Result<(), NoLine> {
    match pos.board().piece_at(p) {
        None => Err(NoLine::Empty),
        Some(u) if u.color == s => Err(NoLine::Own),
        Some(u) if u.role == Role::King => Err(NoLine::King),
        Some(_) => Ok(()),
    }
}

/// THE FIRST MOVE OF THE SCOPED SEARCH: the side to move takes on p by a legal move or declines (0); from there `search` with the scope.
fn scoped_root(pos: &Chess, p: Square, fuse: &mut Fuse) -> i64 {
    fuse.made += 1;
    let moves = pos.legal_moves();
    let mut list: Vec<(i64, &Move)> = moves.iter().filter(|m| m.is_capture() && m.to() == p).map(|m| (own_gain(m), m)).collect();
    list.sort_by_key(|(g, m)| (-*g, worth(m.role())));
    let mut best = 0i64;
    for (g, m) in list {
        let child = play(pos, m);
        let v = g - search(&child, g - INF, g - best, fuse);
        if v > best { best = v; }
    }
    best
}

/// An exchange or a charge that met an input not yet answered (the head).
fn waiting() -> Answer { refusal(&[PENDING], JOINT) }

/// The rows of a board (`rows_of` for a board that is no position).
fn rows_of_board(b: &Board) -> Vec<Fact> {
    b.occupied().into_iter().map(|sq| { let p = b.piece_at(sq).expect("an occupied place holds a unit"); Fact::new(CELL, &[&sq.to_string(), side_word(p.color), kind_word(p.role)]) }).collect()
}

impl Joint {
    /// ASK A QUESTION, UNDER ITS STANDING NAME WHERE A SUPPOSED MOVE CHANGES NOTHING IT READ (the door `Supposed`): the answer and the name it was
    /// answered under.
    fn asked(&self, a: &mut Asker, n: &Name) -> (Answer, Name) {
        if self.supposed == Supposed::Standing && n.supposing.iter().any(|t| t.starts_with("at:")) {
            let base = Name { supposing: n.supposing.iter().filter(|t| !t.starts_with("at:")).cloned().collect(), ..n.clone() };
            if let (Some(full), Some(less)) = (Sup::parse(&n.supposing), Sup::parse(&base.supposing)) {
                let c = Change::between(&rows_of_board(&supposed_board(&self.pos, &less)), &rows_of_board(&supposed_board(&self.pos, &full)));
                if let Some(ans) = a.unchanged_by(&base, &c) { return (ans, base); }
            }
        }
        (a.ask(n), n.clone())
    }

    /// THE FRAME of a question that plays moves (a single, an exchange, a save): the reads of the head (the rows of the kings, the places supposed,
    /// around each king of the supposed board, around each place of `around`), then the position as named.
    fn frame(&self, raw: &mut Raw, a: &Asker, sup: &Sup, side: Color, around: &[Square]) -> Result<Chess, String> {
        let s = syms();
        let _kings = a.rows(s.cell, &[None, None, Some(s.kinds[5])]);
        read_supposed(raw, a, sup);
        let board = supposed_board(&self.pos, sup);
        for k in board.by_role(Role::King) { read_around(raw, a, k); }
        for x in around { read_around(raw, a, *x); }
        as_named(&self.pos, board, side)
    }

    /// The scoped search over `scope` from the position as named, and (the kind `Reads::Checks`) the reads around what its positions in check
    /// depended on: the value, whether the fuse was met, the positions made.
    fn searched(&self, raw: &mut Raw, a: &Asker, pos: &Chess, p: Square, scope: Bitboard) -> (i64, bool, u64) {
        let mut fuse = Fuse::scoped(scope, self.reads == Reads::Checks);
        let v = scoped_root(pos, p, &mut fuse);
        for x in fuse.checks { read_around(raw, a, x); }
        (v, fuse.fused, fuse.made)
    }

    /// `single[p]@s`.
    fn single(&self, q: &Name, a: &mut Asker) -> Answer {
        let (places, s, sup) = parsed(q).expect("a question of this way");
        let p = places[0];
        let mut raw = Raw::new();
        let pos = match self.frame(&mut raw, a, &sup, s, &[p]) { Ok(x) => x, Err(e) => return refusal(&[NOT_LEGAL, &e], JOINT) };
        if let Err(no) = target(&pos, p, s) { return forced_zero(no.why(), JOINT, 0); }
        let (v, fused, made) = self.searched(&mut raw, a, &pos, p, Bitboard::from_square(p));
        Answer { least: v, most: v, how: if fused { How::Estimate } else { How::Forced }, by: JOINT.to_string(), spent: made, why_not: if fused { vec![FUSE.to_string()] } else { vec![] } }
    }

    /// `charge[q]@b`, either side of the unit on q.
    fn charge(&self, q: &Name, a: &mut Asker) -> Answer {
        let (places, b, sup) = parsed(q).expect("a question of this way");
        let qs = places[0];
        let mut raw = Raw::new();
        let king = { let mut v = View::new(&mut raw, &sup, a); matches!(v.at(qs), Some(u) if u.role == Role::King) };
        if king { return Answer { least: 0, most: 0, how: How::Estimate, by: JOINT.to_string(), spent: 0, why_not: vec![KING_NOT_GONE.to_string()] }; }
        let rs = match charge_places(&mut raw, &sup, a, qs, b, true) { Ok(rs) => rs, Err(why) => return forced_zero(why, JOINT, 0) };
        let mut gone = q.supposing.clone();
        gone.push(gone_text(qs));
        let pairs = rs.into_iter().map(|r| { let rt = vec![r.to_string()]; (name_with(SINGLE, &rt, q.side, &gone), name_with(SINGLE, &rt, q.side, &q.supposing)) }).collect();
        finish(Plan::Charge { pairs, reads: 0, by: JOINT }, &mut |n: &Name| self.asked(a, n).0)
    }

    /// THE SCOPE of `exchange[p]@s` (the head): its places, sorted; None where an input it asked is not yet answered. A question with no answer is
    /// not asked (decision (l)): where the position as named for b, as it stands or with u gone, is not legal, the places of the charge enter unasked.
    fn scope(&self, q: &Name, p: Square, sup: &Sup, raw: &mut Raw, a: &mut Asker) -> Option<Vec<Square>> {
        let (mut scope, mut done, mut waits, mut i) = (vec![p], Vec::<Square>::new(), false, 0);
        let legal = |sup: &Sup, b: usize| as_named(&self.pos, supposed_board(&self.pos, sup), color_of(b)).is_ok();
        let as_it_stands = [legal(sup, 0), legal(sup, 1)];
        while i < scope.len() {
            let x = scope[i];
            i += 1;
            let units: Vec<Square> = {
                let mut v = View::new(raw, sup, a);
                let mut us = takers(&mut v, x);
                us.push(x);
                us.into_iter().filter(|u| matches!(v.at(*u), Some(w) if w.role != Role::King)).collect()
            };
            for u in units {
                if done.contains(&u) { continue; }
                done.push(u);
                let mut gone = q.supposing.clone();
                gone.push(gone_text(u));
                let sup_gone = sup.with_gone(u);
                for b in [0usize, 1] {
                    if !(as_it_stands[b] && legal(&sup_gone, b)) {
                        if let Ok(rs) = charge_places(raw, sup, a, u, color_of(b), true) { for r in rs { if !scope.contains(&r) { scope.push(r); } } }
                        continue;
                    }
                    let ch = self.asked(a, &name_with(CHARGE, &[u.to_string()], b, &q.supposing)).0;
                    if pending(&ch) { waits = true; continue; }
                    if ch.most <= 0 { continue; }
                    let Ok(rs) = charge_places(raw, sup, a, u, color_of(b), true) else { continue };
                    for r in rs {
                        let rt = vec![r.to_string()];
                        let with = self.asked(a, &name_with(SINGLE, &rt, b, &gone)).0;
                        let without = self.asked(a, &name_with(SINGLE, &rt, b, &q.supposing)).0;
                        if pending(&with) || pending(&without) { waits = true; continue; }
                        if with.most > without.least && !scope.contains(&r) { scope.push(r); }
                    }
                }
            }
        }
        if waits { return None; }
        scope.sort();
        Some(scope)
    }

    /// `exchange[p]@s`.
    fn exchange(&self, q: &Name, a: &mut Asker) -> Answer {
        let (places, s, sup) = parsed(q).expect("a question of this way");
        let p = places[0];
        let mut raw = Raw::new();
        let pos = match self.frame(&mut raw, a, &sup, s, &[p]) { Ok(x) => x, Err(e) => return refusal(&[NOT_LEGAL, &e], JOINT) };
        if let Err(no) = target(&pos, p, s) { return forced_zero(no.why(), JOINT, 0); }
        let any = { let mut v = View::new(&mut raw, &sup, a); bears(&mut v, p, s) };
        if !any { return forced_zero(NoLine::NoPart.why(), JOINT, 0); }
        let Some(scope) = self.scope(q, p, &sup, &mut raw, a) else { return waiting() };
        let mut why = vec![INSIDE_SCOPE.to_string(), format!("scope {}", scope.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))];
        if scope.len() == 1 {
            // the scope {p}: the search is the single's, asked
            let one = self.asked(a, &name_with(SINGLE, &[p.to_string()], q.side, &q.supposing)).0;
            if one.how == How::NotAsked { return waiting(); }
            for w in one.why_not { if !why.contains(&w) { why.push(w); } }
            return Answer { least: one.least, most: one.most, how: How::Estimate, by: JOINT.to_string(), spent: 0, why_not: why };
        }
        for x in &scope { read_around(&mut raw, a, *x); }
        let bb = scope.iter().fold(Bitboard::EMPTY, |b, x| b | Bitboard::from_square(*x));
        let (v, fused, made) = self.searched(&mut raw, a, &pos, p, bb);
        if fused { why.push(FUSE.to_string()); }
        Answer { least: v, most: v, how: How::Estimate, by: JOINT.to_string(), spent: made, why_not: why }
    }

    /// `save[q]@o`: the legal moves of the unit that take nothing and push no pawn to the last rank (the head, decision (k)).
    fn save(&self, q: &Name, a: &mut Asker) -> Answer {
        let (places, o, sup) = parsed(q).expect("a question of this way");
        let from = places[0];
        let mut raw = Raw::new();
        let pos = match self.frame(&mut raw, a, &sup, o, &[from]) { Ok(x) => x, Err(e) => return refusal(&[NOT_LEGAL, &e], JOINT) };
        match pos.board().piece_at(from) {
            Some(u) if u.color == o && u.role == Role::King => return forced_zero("the king is never taken", JOINT, 0),
            Some(u) if u.color == o => {}
            _ => return forced_zero("no unit of the side on the place", JOINT, 0),
        }
        if pos.is_check() { return refusal(&[IN_CHECK], JOINT); }
        let mut targets: Vec<Square> = pos.legal_moves().iter().filter(|m| m.from() == Some(from) && !m.is_capture() && !m.is_promotion() && !m.is_castle()).map(|m| m.to()).collect();
        targets.sort();
        targets.dedup();
        compose_save(q, a, targets, 0, JOINT)
    }

    /// `gain[]@s` and `loss[]@s`: the whole board read, then the position as named (loss: not in check), then the composition.
    fn gain_or_loss(&self, q: &Name, a: &mut Asker) -> Answer {
        let (_, s, sup) = parsed(q).expect("a question of this way");
        let is_gain = q.kind == GAIN;
        let mut raw = Raw::new();
        let ps = { let mut v = View::new(&mut raw, &sup, a); Local::targets(&mut v, if is_gain { !s } else { s }) };
        read_supposed(&mut raw, a, &sup);
        let pos = match as_named(&self.pos, supposed_board(&self.pos, &sup), s) {
            Err(e) => return refusal(&[NOT_LEGAL, &e], JOINT),
            Ok(pos) if !is_gain && self.gain == Gain::Greatest && pos.is_check() => return refusal(&[IN_CHECK], JOINT),
            Ok(pos) => pos,
        };
        if !is_gain && self.gain == Gain::Joined { return self.loss_joined(q, a, &pos, ps); }
        if !is_gain { return compose_loss(q, a, ps, 0, JOINT); }
        if self.gain == Gain::Greatest { return compose_gain(q, a, ps, 0, JOINT); }
        self.gain_joined(q, a, &sup, &mut raw, &pos, ps)
    }

    /// `loss[]@s`, the joined form (see above `Joint`): `mine` the places of s's units the other side bears on.
    fn loss_joined(&self, q: &Name, a: &mut Asker, pos: &Chess, mine: Vec<Square>) -> Answer {
        let mut c = Compose::new();
        let own = a.ask(&name_with(GAIN, &[], q.side, &q.supposing));
        if own.how == How::NotAsked { return waiting(); }
        c.take(&own);
        let done = |c: Compose, lo: i64, hi: i64, why: &[&str]| { let mut w = c.why; for x in why { if !w.iter().any(|y| y == x) { w.push(x.to_string()); } } Answer { least: lo, most: hi, how: How::Estimate, by: JOINT.to_string(), spent: 0, why_not: w } };
        if pos.is_check() { return done(c, (-own.most).max(0), (-own.least).max(0), &[]); }
        if own.least > 0 { return done(c, 0, 0, &[]); }
        let wait = a.ask(&name_with(GAIN, &[], 1 - q.side, &q.supposing));
        if wait.how == How::NotAsked { return waiting(); }
        c.take(&wait);
        let (mut lo, mut hi) = (wait.least.max(0), wait.most.max(0));
        if hi > 0 {
            'units: for p in &mine {
                let e = self.asked(a, &name_with(EXCHANGE, &[p.to_string()], 1 - q.side, &q.supposing)).0;
                if e.how == How::NotAsked || e.most <= 0 { continue; }
                // THE DEFENCES OF THE UNIT AT STAKE ON p, named by where a quiet move lands: the unit itself goes; another unit comes to bear on
                // p (a guard); another unit stands between p and a unit of the other side that bears on p along a line
                let board = pos.board();
                let lines = board.attacks_to(*p, !pos.turn(), board.occupied()).into_iter().fold(Bitboard::EMPTY, |b, x| b | attacks::between(x, *p));
                let mut ms: Vec<(Square, Square)> = pos.legal_moves().iter().filter(|m| !m.is_capture() && !m.is_promotion() && !m.is_castle()).filter_map(|m| {
                    let (f, t) = (m.from()?, m.to());
                    if f == *p { return Some((f, t)); }
                    let after = (board.occupied() ^ Bitboard::from_square(f)) | Bitboard::from_square(t);
                    (attacks::attacks(t, m.role().of(pos.turn()), after).contains(*p) || lines.contains(t)).then_some((f, t))
                }).collect();
                ms.sort_by_key(|(f, t)| (*f != *p, *f, *t));
                ms.dedup();
                for (f, t) in ms {
                    let mut sup = q.supposing.clone();
                    sup.push(at_text(f, t));
                    let after = a.ask(&name_with(GAIN, &[], 1 - q.side, &sup));
                    if after.how == How::NotAsked { continue; }
                    c.take(&after);
                    lo = lo.min(after.least.max(0));
                    hi = hi.min(after.most.max(0));
                    if hi <= 0 { break 'units; }
                }
            }
        }
        done(c, lo, hi, &[WAITING_MOVE, NO_GUARD_COMING])
    }

    /// `gain[]@s`, the kind `Gain::Joined` (see the door): `mine` the places of the other side's units s bears on.
    fn gain_joined(&self, q: &Name, a: &mut Asker, sup: &Sup, raw: &mut Raw, pos: &Chess, mine: Vec<Square>) -> Answer {
        let s = pos.turn();
        let theirs = { let mut v = View::new(raw, sup, a); Local::targets(&mut v, s) };
        let (mut scope, mut waits, mut c) = (Vec::<Square>::new(), false, Compose::new());
        for (side, ps) in [(q.side, &mine), (1 - q.side, &theirs)] {
            for p in ps {
                // a question known to have no answer is not asked (decision (l)): s in check, the other side has no position to take from
                if side != q.side && pos.is_check() { if !scope.contains(p) { scope.push(*p); } continue; }
                let (e, n) = self.asked(a, &name_with(EXCHANGE, &[p.to_string()], side, &q.supposing));
                if pending(&e) { waits = true; continue; }
                if refused(&e) { if side != q.side && !scope.contains(p) { scope.push(*p); } continue; }
                c.take(&e);
                if e.most <= 0 { continue; }
                // the scope of the exchange under the name it was answered by (the standing one where the supposed move touches nothing of it)
                let under = Sup::parse(&n.supposing).expect("a name of this way");
                let sup = &under;
                match self.scope(&n, *p, sup, raw, a) { Some(xs) => for x in xs { if !scope.contains(&x) { scope.push(x); } }, None => waits = true }
                // THE UNIT AT STAKE MAY SELL ITSELF: a unit the other side wins is lost as it stands, so every place it can take on enters the
                // scope (the taking that would lose it on a quiet board costs nothing now; the desperado)
                let board = pos.board();
                if let Some(u) = board.piece_at(*p) { for x in board.attacks_from(*p) & board.by_color(!u.color) { if !scope.contains(&x) { scope.push(x); } } }
            }
        }
        if waits { return waiting(); }
        // the pushes to the last rank either side has: the landing is a hot place
        let b = pos.board();
        for pawn in b.by_role(Role::Pawn) {
            let white = b.color_at(pawn) == Some(Color::White);
            if pawn.rank() != (if white { Rank::Seventh } else { Rank::Second }) { continue; }
            if let Some(to) = next(pawn, (0, if white { 1 } else { -1 })) { if b.piece_at(to).is_none() && !scope.contains(&to) { scope.push(to); } }
        }
        if scope.is_empty() && !pos.is_check() {
            return Answer { least: 0, most: 0, how: c.how, by: JOINT.to_string(), spent: 0, why_not: if c.why.is_empty() { vec!["no hot place".to_string()] } else { c.why } };
        }
        scope.sort();
        let bb = scope.iter().fold(Bitboard::EMPTY, |x, y| x | Bitboard::from_square(*y));
        let mut fuse = Fuse::scoped(bb, self.reads == Reads::Checks);
        let v = search(pos, -INF, INF, &mut fuse);
        let mut why = vec![INSIDE_SCOPE.to_string(), format!("scope {}", scope.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))];
        if fuse.fused { why.push(FUSE.to_string()); }
        Answer { least: v, most: v, how: How::Estimate, by: JOINT.to_string(), spent: fuse.made, why_not: why }
    }
}

impl Way for Joint {
    fn name(&self) -> &'static str { JOINT }
    /// The seven kinds, by the name alone; a position that gives the question no answer is refused in `ask`, after the reads.
    fn asks(&self, q: &Name) -> bool { parsed(q).is_some() }
    fn widest(&self, q: &Name) -> (i64, i64) { if q.kind == GAIN { (-L::MOST_WON, L::MOST_WON) } else { (0, L::MOST_WON) } }
    fn cost(&self, q: &Name) -> u64 {
        match q.kind.as_str() { SINGLE => L::COST_JOINT_SINGLE, EXCHANGE => L::COST_JOINT_EXCHANGE, _ => L::COST_JOINT_COMPOSED }
    }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        if !self.asks(q) { return Answer::not_asked(0, L::MOST_WON, "not a question of this way"); }
        match q.kind.as_str() {
            SINGLE => self.single(q, a),
            CHARGE => self.charge(q, a),
            EXCHANGE => self.exchange(q, a),
            SAFE => Answer { spent: 0, ..compose_safe(q, a, JOINT, SINGLE) },
            SAVE => self.save(q, a),
            _ => self.gain_or_loss(q, a),
        }
    }
    /// No loop can form among the questions of `joint` (the head); asked a group all the same, each is answered alone.
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
}

// ---------------------------------------------------------------------------------------------------- the doors

/// An answer as a door gives it; `spent` what the reading that gave it spent (the head, THE DOORS).
#[derive(Clone, Debug, PartialEq)]
pub struct Said { pub least: i64, pub most: i64, pub how: String, pub by: String, pub why_not: Vec<String>, pub stands: bool, pub spent: u64 }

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
    /// what the rounds of this ply spent, summed (`Ran::spent`)
    pub spent: u64,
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

/// The ways named, in the order named (the order breaks ties of cost); `takings` and `joint` hold `pos`.
pub fn ways_of(names: &[String], pos: &Chess) -> Result<Vec<Box<dyn Way>>, String> {
    let mut out: Vec<Box<dyn Way>> = vec![];
    for (i, n) in names.iter().enumerate() {
        if names[..i].contains(n) { return Err(format!("the way {n} is named twice")); }
        out.push(match n.as_str() {
            SWAP => Box::new(Swap),
            LOCAL => Box::new(Local),
            TAKINGS => Box::new(Takings::new(pos.clone())),
            JOINT => Box::new(Joint::new(pos.clone())),
            options::OPTIONS_WAY => Box::new(options::Options),
            _ => return Err(format!("no such way: {n} (the ways: {SWAP}, {LOCAL}, {TAKINGS}, {JOINT}, {})", options::OPTIONS_WAY)),
        });
    }
    Ok(out)
}

fn said_of(t: &Table, q: &Name) -> Said {
    let a = t.answer(q).unwrap_or_else(|| Answer::not_asked(0, 0, "not held"));
    Said { least: a.least, most: a.most, how: a.how.word().to_string(), by: a.by, why_not: a.why_not, stands: t.stands(q), spent: a.spent }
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
            out.push(Held { name: text, said: Said { least: 0, most: 0, how: "unit".to_string(), by, why_not: vec![], stands: !t.marked().iter().any(|m| m.kind == UNIT_KIND && m.text() == e.statement.id), spent: 0 }, waits_on, depends_on, members });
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
    if arity(kind).or_else(|| options::arity(kind)) != Some(args.len()) { return Err(format!("the kind {kind} is not a kind of these ways, or takes another number of arguments")); }
    let q = name_with(kind, args, side, supposing);
    if parsed(&q).is_none() && !options::Options.asks(&q) { return Err(format!("the question {} cannot be read (a place is written e4; a supposition at:e2:e4 or gone:e4)", q.text())); }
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
    for k in kinds { if arity(k).or_else(|| options::arity(k)) != Some(0) { return Err(format!("ask_game asks questions without arguments ({GAIN}, {LOSS}); not {k}")); } }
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
            spent: ran.spent,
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

    // ------------------------------------------------------------------------------------------------ the way `joint` (stage D)

    fn fen(f: &str) -> Chess { parse_fen(f).expect("a position") }

    /// One fresh table, one question of `joint` (the kind of reads given), answered.
    fn joint_one(pos: &Chess, q: &Name, reads: Reads) -> (Answer, Counts) {
        let j = Joint::with_reads(pos.clone(), reads);
        one(pos, q, &[&j])
    }

    #[test]
    fn joint_on_the_three_positions_of_stage_c_the_guard_taken_the_check_that_keeps_the_turn_and_the_tied_knight() {
        // (a) the unit taken (f7) guarded e6, the rook that takes (f4) guarded c4: both places enter the scope
        let a = fen("8/5p2/4p3/4K1k1/2P2R2/6P1/2r5/8 w - - 0 1");
        let (x, c) = joint_one(&a, &name_of(EXCHANGE, &["f7"], 0, &[]), Reads::default());
        assert_eq!((x.least, x.most, x.how), (1, 1, How::Estimate), "{x:?}");
        assert!(x.why_not.iter().any(|w| w == "scope c4,e6,f7"), "{x:?}");
        assert_eq!(c.units, 0);
        // (b) the rook takes on g4 with check: Black must answer the check and cannot cash c4
        let b = fen("8/5p2/4p1k1/4K3/2PR2p1/6P1/2r5/8 w - - 0 1");
        let (y, _) = joint_one(&b, &name_of(EXCHANGE, &["g4"], 0, &[]), Reads::default());
        assert_eq!((y.least, y.most), (1, 1), "{y:?}");
        assert!(y.why_not.iter().any(|w| w.starts_with("scope ") && w.contains("c4")), "{y:?}");
        // (c) the knight tied to its king takes nothing
        let t = fen("4r2k/8/8/3b4/8/4N3/8/4K3 w - - 0 1");
        let (z, _) = joint_one(&t, &name_of(EXCHANGE, &["d5"], 0, &[]), Reads::default());
        assert_eq!((z.least, z.most), (0, 0), "{z:?}");
        println!("OBS ask: (D3 rust) exchange f7 {} {:?}; exchange g4 {} {:?}; the tied knight {}", x.least, x.why_not, y.least, y.why_not, z.least);
    }

    #[test]
    fn joint_makes_no_unit_of_a_loop_and_every_wanted_answer_not_in_check_stands_on_random_positions() {
        let positions = random_positions(31, 8, 40);
        let (mut asked, mut units, mut in_check) = (0u64, 0u64, 0u64);
        for pos in &positions {
            let s = side_of(pos.turn());
            for k in [GAIN, LOSS] {
                let q = name_of(k, &[], s, &[]);
                let j = Joint::new(pos.clone());
                let idx = FactIndex::new(&rows_of(pos));
                let mut t = Table::new();
                t.want(q.clone(), L::ASK_STAKE);
                t.run(&[&j], &idx, L::ASK_BUDGET);
                units += t.counts().units;
                asked += 1;
                // `loss` in check: refused by the fork (`Gain::Greatest`); by the joined form (the kind used) it is 0 or `-gain`, and stands
                if pos.is_check() && k == LOSS { in_check += 1; }
                assert!(t.stands(&q), "{} {}: {:?} left {:?}", fen_of(pos), q.text(), t.answer(&q), t.left());
            }
        }
        assert_eq!(units, 0);
        println!("OBS ask: (D5 rust) joint, {asked} wanted questions on {} positions: units of a loop made {units}; loss in check refused {in_check}", positions.len());
    }

    /// A seeded game of legal moves, a taking chosen at every other ply where there is one (more exchanges than a game of random moves).
    fn taking_game(seed: u64, plies: usize) -> Vec<Move> {
        let mut r = Lcg(seed);
        let mut pos = Chess::default();
        let mut out = vec![];
        for _ in 0..plies {
            let ms = legal(&pos);
            if ms.is_empty() { break; }
            let takes: Vec<&Move> = ms.iter().filter(|m| m.is_capture()).collect();
            let m = if !takes.is_empty() && r.next() % 2 == 0 { takes[(r.next() as usize) % takes.len()].clone() } else { ms[(r.next() as usize) % ms.len()].clone() };
            pos = play(&pos, &m);
            out.push(m);
        }
        out
    }

    /// ONE TABLE KEPT ALONG A GAME AGAINST A FRESH ONE, for every entry that stands in the kept table (not only the wanted ones): (entries that
    /// stand, entries that differ, a few differences shown, entries a move marked, re-readings), summed over the plies.
    fn kept_against_fresh(moves: &[Move], reads: Reads) -> (u64, u64, Vec<String>, u64, u64) {
        let mut pos = Chess::default();
        let mut t = Table::new();
        let mut cells = rows_of(&pos);
        let (mut standing, mut differ, mut shown, mut marked) = (0u64, 0u64, vec![], 0u64);
        for ply in 0..=moves.len() {
            if ply > 0 {
                pos = play(&pos, &moves[ply - 1]);
                let now = rows_of(&pos);
                marked += t.step(Change::between(&cells, &now)).marked.len() as u64;
                cells = now;
            }
            let idx = FactIndex::new(&cells);
            let j = Joint::with_reads(pos.clone(), reads);
            let side = side_of(pos.turn());
            for k in [GAIN, LOSS] { t.want(name_of(k, &[], side, &[]), L::ASK_STAKE); }
            t.run(&[&j], &idx, L::ASK_BUDGET);
            for n in t.names() {
                if !t.stands(&n) { continue; }
                standing += 1;
                let held = t.answer(&n).unwrap();
                let mut f = Table::new();
                f.want(n.clone(), L::ASK_STAKE);
                f.run(&[&j], &idx, L::ASK_BUDGET);
                let fresh = f.answer(&n).unwrap();
                if held.seen() != fresh.seen() {
                    differ += 1;
                    if shown.len() < 3 { shown.push(format!("ply {ply} {} kept {:?} fresh {:?} at {}", n.text(), held.seen(), fresh.seen(), fen_of(&pos))); }
                }
            }
        }
        (standing, differ, shown, marked, t.counts().rereadings)
    }

    #[test]
    fn joint_one_table_kept_along_seeded_games_answers_every_standing_entry_as_a_fresh_table() {
        let games: Vec<Vec<Move>> = (0..4).map(|seed| taking_game(seed, 50)).collect();
        let plies: usize = games.iter().map(|g| g.len()).sum();
        for reads in [Reads::Checks, Reads::Note] {
            let (mut standing, mut differ, mut marked, mut reread) = (0u64, 0u64, 0u64, 0u64);
            for (seed, moves) in games.iter().enumerate() {
                let (s, d, shown, m, r) = kept_against_fresh(moves, reads);
                (standing, differ, marked, reread) = (standing + s, differ + d, marked + m, reread + r);
                // the kind used must hold; the note's kind is printed, not asserted (its why-not is a position made by hand)
                if reads == Reads::default() { assert!(d == 0, "seed {seed}: {shown:?}"); }
            }
            println!("OBS ask: (D6 rust) joint, reads {reads:?}, one table kept along 4 seeded games ({plies} plies) against a fresh table for every entry that stands: {standing} entries compared, {differ} differ; a move marked {:.1} entries, {:.1} re-readings a ply", marked as f64 / plies as f64, reread as f64 / plies as f64);
        }
    }

    /// A PLACE THE NOTE'S READ SET DOES NOT HOLD (`Reads::Note`), made by hand: the rook of a1 takes the rook of a8 with check; the king of h8 may
    /// escape only by taking the knight of g7, which the rook of g1 guards along the g-file. g1 lies on no line and no jump of a8 or of either king
    /// (h8, h4), so the note's reads do not hold it; a move of that rook to d1 changes the answer (mate, 5; the king takes, 2) and marks nothing.
    #[test]
    fn joint_a_position_in_check_inside_the_search_reads_around_its_king_and_checker_so_that_a_far_guard_moving_marks_the_answer() {
        let a = fen("r6k/6Np/8/8/7K/8/8/R5R1 w - - 0 1");
        let moved = Move::Normal { role: Role::Rook, from: Square::G1, capture: None, to: Square::D1, promotion: None };
        let b = play(&a, &moved);
        let q = name_of(SINGLE, &["a8"], 0, &[]);
        let mut found = vec![];
        for reads in [Reads::Note, Reads::Checks] {
            let j = Joint::with_reads(a.clone(), reads);
            let (before, _) = one(&a, &q, &[&j]);
            let (after_fresh, _) = one(&b, &q, &[&Joint::with_reads(b.clone(), reads)]);
            let mut t = Table::new();
            t.want(q.clone(), L::ASK_STAKE);
            t.run(&[&j], &FactIndex::new(&rows_of(&a)), L::ASK_BUDGET);
            let marked = t.step(Change::between(&rows_of(&a), &rows_of(&b))).marked.iter().any(|n| *n == q);
            found.push((reads, before.least, after_fresh.least, marked));
        }
        assert_eq!(found[0], (Reads::Note, 5, 2, false), "{found:?}");
        assert_eq!(found[1], (Reads::Checks, 5, 2, true), "{found:?}");
        println!("OBS ask: (D6 trace) single(a8)@0 on r6k/6Np/8/8/7K/8/8/R5R1 w: {} (mate), after Rg1-d1 {} (Kxg7); the move marks it: by the note's read set {}, by Reads::Checks {}", found[0].1, found[0].2, found[0].3, found[1].3);
    }
}
