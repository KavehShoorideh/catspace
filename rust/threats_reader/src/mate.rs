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
//!   `forced_mate(pos, attacker, fuse) -> Mate { verdict, line, plan, opened }`  (`plan`: the proving move at every position of the proof, see `plan_of`)
//!        `verdict`: PROVEN (a forced mate), DISPROVEN (there is none, by the rules alone), NOT_DECIDED (the fuse was met: the count of times the moves of a position were made).
//!        `line`: for PROVEN, a line of the proof: the attacker's proving move at each of its turns, the defender's longest defence in the proof.
//!        It is A mate, not the shortest (the method finds a proof, not the least one).
//! WHO CALLS: the Python door (`lib.rs: forced_mate`), for `threats/mate_door.py`.

use cs_tactics::subgoal::proof_number::{solve, Disproof, Expansion, Mover, Problem, Status};
use cs_tactics::subgoal::proof_table::{Numbers, Table};
use rustc_hash::FxHashMap;
use shakmaty::{Bitboard, Board, Chess, Color, Move, Piece, Position, Role, Square};

use crate::reader::{exchange_gain, king_squares, worth};
use crate::rules::{key, legal, pass, pieces, play};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict { Proven, Disproven, NotDecided }

impl Verdict {
    pub fn text(self) -> &'static str {
        match self { Verdict::Proven => "proven", Verdict::Disproven => "disproven", Verdict::NotDecided => "not decided" }
    }
}

pub struct Mate { pub verdict: Verdict, pub line: Vec<Move>, /** the plan of the proof: see `plan_of` */ pub plan: Vec<(Vec<Move>, Move)>, pub opened: u64 }

/// `opened` counts EVERY time the moves of a node are made, a node read again too (the method reads nodes again as its thresholds move, and among
/// positions that repeat it can do so without end while opening nothing new: 2026-12-19, traced on a boxed king). THE FUSE is on that count: once
/// met, a node is given back as a disproof that rests on the path (never stored), the search unwinds, and the verdict is NOT_DECIDED.
struct MateProblem { attacker: Color, fuse: u64, opened: u64, ask: Ask, first: First, own: Own }

/// THE ATTACKER'S OWN MOVES ARE A DOOR (branch `explain`, 2026-12-21; SYSTEM_SPEC 9, "THE PLAN DIRECTS THE READING"; after one position was read
/// beside how a person reads it: a person starts from the goal, lets it name the moves, and reads those moves deep against every reply).
/// `All`: every legal move of the attacker, the kind kept. WHY NOT `All` alone: asked again with 100 times the positions it found the win in 3 of
/// the 6 largest falls among the moves held equal; it spends its positions on moves that serve nothing.
/// `Plan(squares)`: only the moves that FOLLOW THE PLAN, where the plan is the squares it names (the targets of the side's wishes) and the square
/// of the defender's king. `Zone`: the same with the plan being that king's square and the squares beside it, where it stands at each position.
/// A MOVE FOLLOWS THE PLAN (one rule, `follows`) when it takes or promotes, or the attacker's units bear on the plan's squares more times after it
/// than before (a unit comes to bear, a line opens, a check), or the unit moved is NEARER to bearing on them than it was (it bears in one more
/// move and did not before). THE DEFENDER KEEPS EVERY LEGAL MOVE, so a proof found is a proof (the published way of mate solvers, which give the
/// attacker checks alone; PARADISE, Wilkins 1980, for moves named by a plan). What is not found is NOT DECIDED, never disproven.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Own { All, Plan(Bitboard), Zone }

impl Own {
    pub fn of(name: &str, squares: Bitboard) -> Option<Own> {
        match name { "all" => Some(Own::All), "plan" => Some(Own::Plan(squares)), "zone" => Some(Own::Zone), _ => None }
    }
    /// the plan's squares at `pos` (None: every move is read)
    fn squares(self, pos: &Chess, attacker: Color) -> Option<Bitboard> {
        let king = pos.board().king_of(!attacker)?;
        match self {
            Own::All => None,
            Own::Plan(s) => Some(s | Bitboard::from_square(king)),
            Own::Zone => Some(shakmaty::attacks::king_attacks(king) | Bitboard::from_square(king)),
        }
    }
}

/// How many times the units of `side` bear on the squares `t`.
fn bearings(b: &Board, side: Color, t: Bitboard) -> u32 {
    let occ = b.occupied();
    t.into_iter().map(|s| b.attacks_to(s, side, occ).count() as u32).sum()
}

/// How far a unit of `side` on `sq` is from bearing on `t`: 0 it bears now, 1 it bears after one move of its own, 2 otherwise.
fn far(b: &Board, side: Color, role: Role, sq: Square, t: Bitboard) -> u32 {
    let occ = b.occupied();
    let piece = Piece { color: side, role };
    if !(shakmaty::attacks::attacks(sq, piece, occ) & t).is_empty() { return 0; }
    let steps = if role == Role::Pawn {
        match sq.offset(if side == Color::White { 8 } else { -8 }) { Some(s) if !occ.contains(s) => Bitboard::from_square(s), _ => Bitboard::EMPTY }
    } else {
        shakmaty::attacks::attacks(sq, piece, occ) & !b.by_color(side)
    };
    if steps.into_iter().any(|s| !(shakmaty::attacks::attacks(s, piece, occ) & t).is_empty()) { 1 } else { 2 }
}

/// Whether the attacker's move `m` at `pos` follows the plan whose squares are `t` (see `Own`).
fn follows(pos: &Chess, after: &Chess, m: &Move, attacker: Color, t: Bitboard) -> bool {
    if m.is_capture() || m.is_promotion() { return true; }
    if bearings(after.board(), attacker, t) > bearings(pos.board(), attacker, t) { return true; }
    match *m {
        // nearer to ANY ONE square of the plan (2026-12-21, traced on a rook that went e8-e6 for a check on g6: it already stood one move
        // from another square of the plan, so the least over all the squares did not fall)
        Move::Normal { role, from, to, .. } => t.into_iter().any(|s| { let one = Bitboard::from_square(s); far(after.board(), attacker, role, to, one) < far(pos.board(), attacker, role, from, one) }),
        _ => false,
    }
}

/// A NODE: the position and THE OWN MOVES LEFT (the attacker's moves the position may still be read with). It is the layer's own `reach`: a node
/// with the attacker to move and none left is disproven BY THE LIMIT, which the table uses only at that count or less. WHY A LIMIT AT ALL
/// (2026-12-19, traced on a queen, rook and knight against a bare king): with none the search went thousands of moves down lines that only
/// shuffle, and since a node on the path is looked for in the path, its seconds grew with the square of the positions.
type Node = (Chess, u32);

/// THE FIRST NUMBERS OF AN UNREAD NODE, a door with kinds (SYSTEM_SPEC 9, "THE FIRST NUMBERS OF AN UNREAD NODE ARE A DOOR"). They order the reading
/// only. `Default`: 1 and 1, the method's own, the kind kept. `Mobility`: the published one (Allis 1994): with the attacker to move 1 and the count of
/// its moves, with the defender to move the count of its moves and 1. `Conditions`: THE UNMET CONDITIONS OF MATE as the proof number (a sub-goal
/// ordering what is read): 1 and the squares the defender's king can go to. `Region`: 1 and the squares that king can still REACH, walking over
/// squares not held by its own units and not borne on by the attacker (the trap of the king; SYSTEM_SPEC section 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum First { Default, Mobility, Conditions, Region }

impl First {
    pub fn of(name: &str) -> Option<First> {
        match name { "default" => Some(First::Default), "mobility" => Some(First::Mobility), "conditions" => Some(First::Conditions), "region" => Some(First::Region), _ => None }
    }
}

/// The squares the king of `side` can still reach (see `First::Region`), itself not counted.
pub fn king_region(pos: &Chess, side: Color) -> u64 {
    let b = pos.board();
    let k = b.king_of(side).expect("a king of the side");
    let mut x = b.clone();
    x.discard_piece_at(k);
    let occ = x.occupied();
    let own = b.by_color(side);
    let mut seen = shakmaty::Bitboard::from_square(k);
    let mut stack = vec![k];
    while let Some(sq) = stack.pop() {
        for q in shakmaty::attacks::king_attacks(sq) {
            if seen.contains(q) || own.contains(q) || !x.attacks_to(q, !side, occ).is_empty() { continue; }
            seen.add(q);
            stack.push(q);
        }
    }
    seen.count() as u64 - 1
}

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
    type Node = Node;
    type Key = u128;
    fn key(&self, n: &Node) -> u128 { key(&n.0) }
    fn mover(&self, n: &Node) -> Mover { if n.0.turn() == self.attacker { Mover::Asker } else { Mover::Defender } }
    fn reach(&self, n: &Node) -> u32 { n.1 }
    fn status(&mut self, n: &mut Node) -> Status {
        let st = status_of(&n.0, self.attacker, self.ask);
        if st == Status::Open && n.1 == 0 && n.0.turn() == self.attacker { Status::Disproven(Disproof::Limit) } else { st }
    }
    fn children(&mut self, n: &mut Node) -> Expansion<Node> {
        if self.opened >= self.fuse { return Expansion::Decided(Status::Disproven(Disproof::Path)); }
        self.opened += 1;
        let left = if n.0.turn() == self.attacker { n.1 - 1 } else { n.1 };
        let plan = if n.0.turn() == self.attacker { self.own.squares(&n.0, self.attacker) } else { None };
        let kids: Vec<Node> = legal(&n.0).iter().filter_map(|m| {
            let after = play(&n.0, m);
            if plan.is_some_and(|t| !follows(&n.0, &after, m, self.attacker, t)) { None } else { Some((after, left)) }
        }).collect();
        // no move follows the plan: not read further, a disproof that rests on the limit (never a disproof by the rules)
        if kids.is_empty() { return Expansion::Decided(Status::Disproven(Disproof::Limit)); }
        Expansion::Children(kids)
    }
    fn spent(&mut self) -> bool { self.opened >= self.fuse }
    fn first(&self, n: &Node) -> Numbers {
        let n = &n.0;
        let asker = n.turn() == self.attacker;
        match self.first {
            First::Default => Numbers { pn: 1, dn: 1 },
            First::Mobility => { let m = (legal(n).len() as u64).max(1); if asker { Numbers { pn: 1, dn: m } } else { Numbers { pn: m, dn: 1 } } }
            First::Conditions => Numbers { pn: 1 + king_squares(n, !self.attacker) as u64, dn: 1 },
            First::Region => Numbers { pn: 1 + king_region(n, !self.attacker), dn: 1 },
        }
    }
}

/// The length and first move of the proof below a proven node: the attacker's quickest proving move, the defender's longest defence. `cut` is set
/// where a line was left because it met a position of the path; an answer None that rests on such a cut holds for this path only and is NOT kept
/// (2026-12-19, traced: a mate proven with no line to show, the None of one path having been kept for every path).
#[allow(clippy::too_many_arguments)]
fn proof_line(pos: &Chess, left: u32, attacker: Color, ask: Ask, table: &Table<u128>, memo: &mut FxHashMap<u128, Option<(u32, Option<Move>)>>, path: &mut Vec<u128>, cut: &mut bool) -> Option<(u32, Option<Move>)> {
    let k = key(pos);
    if let Some(v) = memo.get(&k) { return v.clone(); }
    if status_of(pos, attacker, ask) == Status::Proven { return Some((0, None)); }
    if path.contains(&k) { *cut = true; return None; }
    if !table.peek(&k, left).is_some_and(|h| h.numbers.pn == 0) { return None; }
    path.push(k);
    let before = std::mem::replace(cut, false);
    let asker = pos.turn() == attacker;
    let mut best: Option<(u32, Option<Move>)> = None;
    let mut whole = true;
    for m in legal(pos).iter() {
        match proof_line(&play(pos, m), if asker { left.saturating_sub(1) } else { left }, attacker, ask, table, memo, path, cut) {
            Some((n, _)) => {
                let better = match &best { None => true, Some((b, _)) => if asker { n + 1 < *b } else { n + 1 > *b } };
                if better { best = Some((n + 1, Some(m.clone()))); }
            }
            None => whole = false,
        }
    }
    path.pop();
    let out = if asker || whole { best } else { None };
    if out.is_some() || !*cut { memo.insert(k, out.clone()); }
    *cut = before || (out.is_none() && *cut);
    out
}

/// THE PLAN OF A PROOF: for every position of the proof with the attacker to move, the moves played to reach it from the root and the proving
/// move there, against EVERY reply. Following it reaches what was proven with no question asked again. False: it would hold more than
/// `limits::PROOF_PLAN_MOVES` moves.
#[allow(clippy::too_many_arguments)]
fn plan_of(pos: &Chess, left: u32, attacker: Color, ask: Ask, table: &Table<u128>, memo: &mut FxHashMap<u128, Option<(u32, Option<Move>)>>, seq: &mut Vec<Move>, out: &mut Vec<(Vec<Move>, Move)>) -> bool {
    let (mut path, mut cut) = (Vec::new(), false);
    let Some((_, Some(best))) = proof_line(pos, left, attacker, ask, table, memo, &mut path, &mut cut) else { return true };
    if pos.turn() == attacker {
        if out.len() >= crate::limits::PROOF_PLAN_MOVES { return false; }
        out.push((seq.clone(), best.clone()));
        seq.push(best.clone());
        let ok = plan_of(&play(pos, &best), left.saturating_sub(1), attacker, ask, table, memo, seq, out);
        seq.pop();
        return ok;
    }
    for m in legal(pos).iter() {
        seq.push(m.clone());
        let ok = plan_of(&play(pos, m), left, attacker, ask, table, memo, seq, out);
        seq.pop();
        if !ok { return false; }
    }
    true
}

pub fn forced_mate(pos: &Chess, attacker: Color, fuse: u64, moves: u32) -> Mate { forced(pos, attacker, Ask::Mate, fuse, First::Default, moves) }

/// MATERIAL BY PROOF NUMBER: whether `attacker` forces mate or a settled position at least `floor` pawns above the balance at `pos`.
pub fn forced_material(pos: &Chess, attacker: Color, floor: i32, fuse: u64, moves: u32) -> Mate {
    forced(pos, attacker, Ask::Material { floor, base: balance(pos, attacker) }, fuse, First::Default, moves)
}

/// `moves`: the most moves of its own the attacker may make in a line (the limit of the reading: a mate or a gain further off is NOT DECIDED).
pub fn forced(pos: &Chess, attacker: Color, ask: Ask, fuse: u64, first: First, moves: u32) -> Mate { forced_by(pos, attacker, ask, fuse, first, moves, Own::All) }

/// `own`: which of its moves the attacker is read with (the door `Own`). With a kind other than `All` nothing is ever DISPROVEN.
pub fn forced_by(pos: &Chess, attacker: Color, ask: Ask, fuse: u64, first: First, moves: u32, own: Own) -> Mate {
    let mut problem = MateProblem { attacker, fuse, opened: 0, ask, first, own };
    let mut table: Table<u128> = Table::new();
    let answer = solve(&mut problem, &mut table, (pos.clone(), moves));
    let met = answer.spent || problem.opened >= fuse;
    let verdict = if answer.numbers.pn == 0 { Verdict::Proven } else if answer.numbers.dn == 0 && !met && !answer.by_limit && own == Own::All { Verdict::Disproven } else { Verdict::NotDecided };
    let (mut line, mut plan) = (Vec::new(), Vec::new());
    if verdict == Verdict::Proven {
        let (mut memo, mut at, mut left) = (FxHashMap::default(), pos.clone(), moves);
        loop {
            let (mut path, mut cut) = (Vec::new(), false);
            let Some((_, Some(m))) = proof_line(&at, left, attacker, ask, &table, &mut memo, &mut path, &mut cut) else { break };
            if at.turn() == attacker { left = left.saturating_sub(1); }
            at = play(&at, &m);
            line.push(m);
        }
        if !plan_of(pos, moves, attacker, ask, &table, &mut memo, &mut Vec::new(), &mut plan) { plan.clear(); }
    }
    Mate { verdict, line, plan, opened: problem.opened }
}
