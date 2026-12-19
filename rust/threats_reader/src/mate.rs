//! MATE BY PROOF NUMBER (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "THE MATE QUESTION IS A DOOR: BY ORDER, AND BY PROOF NUMBER"): a second KIND of
//! the question "does this side force mate from here", beside the trees by order of `reader.rs`.
//!
//! THE METHOD is proof-number search with thresholds (df-pn, Nagai 2002; Allis, van der Meulen and van den Herik 1994 for the numbers), and it is
//! NOT WRITTEN AGAIN HERE: the algorithm and its table are the game-free piece of the layer crate (`cs_tactics::subgoal::proof_number::solve`,
//! `proof_table::Table`; plan 79.109, held to an independent reference there). This file gives it the PROBLEM only, by the rules of the game:
//!   a node is a position; the asker moves where the attacker is to move;
//!   PROVEN: the defender is to move, in check, with no legal move (mate);
//!   DISPROVEN BY THE RULES: a side has no legal move otherwise (the defender has drawn by having no move; the attacker is mated or has no move),
//!     or neither side has the material to mate; a position met again on the path is the algorithm's own disproof (its step 14);
//!   the children are every legal move. No move is left out and no pass is used, so a draw by having no move is read as what it is.
//! Every unread node has the numbers 1 and 1 (the default of the method); after it is opened the defender's count of replies IS its proof number,
//! so the reading goes first where the defender has the fewest moves. Nothing of ours orders it.
//!
//! INTERFACE (written before the body).
//!   `forced_mate(pos, attacker, fuse) -> Mate { verdict, line, opened }`
//!        `verdict`: PROVEN (a forced mate), DISPROVEN (there is none, by the rules alone), NOT_DECIDED (the fuse was met: the count of times the moves of a position were made).
//!        `line`: for PROVEN, a line of the proof: the attacker's proving move at each of its turns, the defender's longest defence in the proof.
//!        It is A mate, not the shortest (the method finds a proof, not the least one).
//! WHO CALLS: the Python door (`lib.rs: forced_mate`), for `threats/mate_door.py`.

use cs_tactics::subgoal::proof_number::{solve, Disproof, Expansion, Mover, Problem, Status};
use cs_tactics::subgoal::proof_table::Table;
use rustc_hash::FxHashMap;
use shakmaty::{Chess, Color, Move, Position, Role};

use crate::reader::{exchange_gain, worth};
use crate::rules::{key, legal, pass, pieces, play};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict { Proven, Disproven, NotDecided }

impl Verdict {
    pub fn text(self) -> &'static str {
        match self { Verdict::Proven => "proven", Verdict::Disproven => "disproven", Verdict::NotDecided => "not decided" }
    }
}

pub struct Mate { pub verdict: Verdict, pub line: Vec<Move>, pub opened: u64 }

/// `opened` counts EVERY time the moves of a node are made, a node read again too (the method reads nodes again as its thresholds move, and among
/// positions that repeat it can do so without end while opening nothing new: 2026-12-19, traced on a boxed king). THE FUSE is on that count: once
/// met, a node is given back as a disproof that rests on the path (never stored), the search unwinds, and the verdict is NOT_DECIDED.
struct MateProblem { attacker: Color, fuse: u64, opened: u64, ask: Ask }

/// WHAT IS ASKED of the proof-number search. `Mate`: the defender mated. `Material { floor, base }` (SYSTEM_SPEC 9, "MATERIAL BY PROOF NUMBER, COUNTED
/// ONLY WHERE THE POSITION IS SETTLED"): the defender mated, or the attacker's balance of material at least `floor` pawns above `base` (the balance at
/// the root) at a SETTLED position. WHAT STANDS at a position is the balance LESS THE MOST THE DEFENDER CAN TAKE AT ONCE (one taking or promotion
/// and the exchange on its place). The position is settled when what stands is at least `floor`, nobody is in check, and either the attacker is
/// to move (the stand-pat of a quiescence search) or the defender is to move and has no check to give (the captures and checks such a search
/// reads). Where it is not settled the reading goes on; that is never a disproof. WHY NOT PLAIN STAND-PAT (2026-12-19, traced on the rook given up
/// on b1): it read "the rook took a knight, so three pawns are won" with that rook attacked and a pawn about to promote.
/// A NAMED LIMIT, the standard one: a quiet move of the defender that makes two threats at once is not seen by this test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ask { Mate, Material { floor: i32, base: i32 } }

pub fn balance(pos: &Chess, attacker: Color) -> i32 {
    let mut s = 0;
    for r in [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen] {
        s += worth(r) * (pieces(pos, r, attacker).count() as i32 - pieces(pos, r, !attacker).count() as i32);
    }
    s
}

/// The most the side to move at `pos` is left ahead by one taking or promotion and the exchange on its place (0: nothing pays).
pub fn most_pays(pos: &Chess) -> i32 {
    legal(pos).iter().filter(|m| m.is_capture() || m.is_promotion()).map(|m| exchange_gain(pos, m)).max().unwrap_or(0).max(0)
}

/// Whether the side to move has a check to give.
fn checks(pos: &Chess, moves: &shakmaty::MoveList) -> bool {
    moves.iter().any(|m| play(pos, m).is_check())
}

fn status_of(pos: &Chess, attacker: Color, ask: Ask) -> Status {
    let moves = legal(pos);
    if moves.is_empty() {
        return if pos.turn() != attacker && pos.is_check() { Status::Proven } else { Status::Disproven(Disproof::Rules) };
    }
    if let Ask::Material { floor, base } = ask {
        let ahead = balance(pos, attacker) - base;
        if ahead >= floor && !pos.is_check() {
            // WHAT STANDS is the balance less the most the defender can take at once. The attacker to move stands on it (the stand-pat of a
            // quiescence search); with the defender to move it stands only where the defender has no check to give.
            let holds = if pos.turn() == attacker { ahead - most_pays(&pass(pos)) >= floor } else { ahead - most_pays(pos) >= floor && !checks(pos, &moves) };
            if holds { return Status::Proven; }
        }
        return Status::Open; // a side that cannot mate may still take
    }
    if pos.is_insufficient_material() { return Status::Disproven(Disproof::Rules); }
    Status::Open
}

impl Problem for MateProblem {
    type Node = Chess;
    type Key = u128;
    fn key(&self, n: &Chess) -> u128 { key(n) }
    fn mover(&self, n: &Chess) -> Mover { if n.turn() == self.attacker { Mover::Asker } else { Mover::Defender } }
    fn reach(&self, _: &Chess) -> u32 { 0 }
    fn status(&mut self, n: &mut Chess) -> Status { status_of(n, self.attacker, self.ask) }
    fn children(&mut self, n: &mut Chess) -> Expansion<Chess> {
        if self.opened >= self.fuse { return Expansion::Decided(Status::Disproven(Disproof::Path)); }
        self.opened += 1;
        Expansion::Children(legal(n).iter().map(|m| play(n, m)).collect())
    }
    fn spent(&mut self) -> bool { self.opened >= self.fuse }
}

/// The length and first move of the proof below a proven node: the attacker's quickest proving move, the defender's longest defence.
fn proof_line(pos: &Chess, attacker: Color, ask: Ask, table: &Table<u128>, memo: &mut FxHashMap<u128, Option<(u32, Option<Move>)>>, path: &mut Vec<u128>) -> Option<(u32, Option<Move>)> {
    let k = key(pos);
    if let Some(v) = memo.get(&k) { return v.clone(); }
    if status_of(pos, attacker, ask) == Status::Proven { return Some((0, None)); }
    if path.contains(&k) || !table.peek(&k, 0).is_some_and(|h| h.numbers.pn == 0) { return None; }
    path.push(k);
    let asker = pos.turn() == attacker;
    let mut best: Option<(u32, Option<Move>)> = None;
    let mut whole = true;
    for m in legal(pos).iter() {
        match proof_line(&play(pos, m), attacker, ask, table, memo, path) {
            Some((n, _)) => {
                let better = match &best { None => true, Some((b, _)) => if asker { n + 1 < *b } else { n + 1 > *b } };
                if better { best = Some((n + 1, Some(m.clone()))); }
            }
            None => whole = false,
        }
    }
    path.pop();
    let out = if asker || whole { best } else { None };
    memo.insert(k, out.clone());
    out
}

pub fn forced_mate(pos: &Chess, attacker: Color, fuse: u64) -> Mate { forced(pos, attacker, Ask::Mate, fuse) }

/// MATERIAL BY PROOF NUMBER: whether `attacker` forces mate or a settled position at least `floor` pawns above the balance at `pos`.
pub fn forced_material(pos: &Chess, attacker: Color, floor: i32, fuse: u64) -> Mate {
    forced(pos, attacker, Ask::Material { floor, base: balance(pos, attacker) }, fuse)
}

pub fn forced(pos: &Chess, attacker: Color, ask: Ask, fuse: u64) -> Mate {
    let mut problem = MateProblem { attacker, fuse, opened: 0, ask };
    let mut table: Table<u128> = Table::new();
    let answer = solve(&mut problem, &mut table, pos.clone());
    let met = answer.spent || problem.opened >= fuse;
    let verdict = if answer.numbers.pn == 0 { Verdict::Proven } else if answer.numbers.dn == 0 && !met { Verdict::Disproven } else { Verdict::NotDecided };
    let mut line = Vec::new();
    if verdict == Verdict::Proven {
        let (mut memo, mut path, mut at) = (FxHashMap::default(), Vec::new(), pos.clone());
        while let Some((_, Some(m))) = proof_line(&at, attacker, ask, &table, &mut memo, &mut path) {
            at = play(&at, &m);
            line.push(m);
        }
    }
    Mate { verdict, line, opened: problem.opened }
}
