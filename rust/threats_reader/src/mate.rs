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
use shakmaty::{Chess, Color, Move, Position};

use crate::rules::{key, legal, play};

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
struct MateProblem { attacker: Color, fuse: u64, opened: u64 }

fn status_of(pos: &Chess, attacker: Color) -> Status {
    if legal(pos).is_empty() {
        return if pos.turn() != attacker && pos.is_check() { Status::Proven } else { Status::Disproven(Disproof::Rules) };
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
    fn status(&mut self, n: &mut Chess) -> Status { status_of(n, self.attacker) }
    fn children(&mut self, n: &mut Chess) -> Expansion<Chess> {
        if self.opened >= self.fuse { return Expansion::Decided(Status::Disproven(Disproof::Path)); }
        self.opened += 1;
        Expansion::Children(legal(n).iter().map(|m| play(n, m)).collect())
    }
    fn spent(&mut self) -> bool { self.opened >= self.fuse }
}

/// The length and first move of the proof below a proven node: the attacker's quickest proving move, the defender's longest defence.
fn proof_line(pos: &Chess, attacker: Color, table: &Table<u128>, memo: &mut FxHashMap<u128, Option<(u32, Option<Move>)>>, path: &mut Vec<u128>) -> Option<(u32, Option<Move>)> {
    let k = key(pos);
    if let Some(v) = memo.get(&k) { return v.clone(); }
    if status_of(pos, attacker) == Status::Proven { return Some((0, None)); }
    if path.contains(&k) || !table.peek(&k, 0).is_some_and(|h| h.numbers.pn == 0) { return None; }
    path.push(k);
    let asker = pos.turn() == attacker;
    let mut best: Option<(u32, Option<Move>)> = None;
    let mut whole = true;
    for m in legal(pos).iter() {
        match proof_line(&play(pos, m), attacker, table, memo, path) {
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

pub fn forced_mate(pos: &Chess, attacker: Color, fuse: u64) -> Mate {
    let mut problem = MateProblem { attacker, fuse, opened: 0 };
    let mut table: Table<u128> = Table::new();
    let answer = solve(&mut problem, &mut table, pos.clone());
    let met = answer.spent || problem.opened >= fuse;
    let verdict = if answer.numbers.pn == 0 { Verdict::Proven } else if answer.numbers.dn == 0 && !met { Verdict::Disproven } else { Verdict::NotDecided };
    let mut line = Vec::new();
    if verdict == Verdict::Proven {
        let (mut memo, mut path, mut at) = (FxHashMap::default(), Vec::new(), pos.clone());
        while let Some((_, Some(m))) = proof_line(&at, attacker, &table, &mut memo, &mut path) {
            at = play(&at, &m);
            line.push(m);
        }
    }
    Mate { verdict, line, opened: problem.opened }
}
