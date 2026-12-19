//! WHAT A CHANGE OF STATE IS MADE OF, the Rust kind: `catspace/incubator/analyst/experiments/threats/requirements.py` ported for the counts of
//! `no_move` and for `forced_no_move` (goal regression, Waldinger 1977: only the missing conditions of the draw by having no move are looked for).
//! The squares a fact read (`_reads`, `stands_after`) and the mate by its conditions (`mate`) are not ported.
//!
//! INTERFACE (who calls: `lib.rs`).
//!   no_move(pos, side) -> NoMove                      the counts: the king's squares, the pawns that can move, the other units that can move, in check
//!   forced_no_move(h, side, mates, free) -> Option<(Line, why)>
//!   Mates::new(fuse).ask(h, side) -> bool             the `mates` callback of the Python: a forced mate up to `DRAW_MATE_ORDER`, one memory by position

use rustc_hash::FxHashMap;
use shakmaty::{Bitboard, Chess, Color, Move, Position, Role, Square};

use crate::limits as L;
use crate::reader::{lowest_order, Goal, Line};
use crate::rules::{game_over, key, legal, pass, play, Hist};

/// The counts of `requirements.NoMove`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoMove {
    pub king_squares: usize,
    pub pawns: usize,
    pub others: usize,
    pub in_check: bool,
}

impl NoMove {
    /// how many units can still move; the draw is there at 0 with no check
    pub fn missing(&self) -> usize {
        (if self.king_squares > 0 { 1 } else { 0 }) + self.pawns + self.others
    }
}

/// One move as `no_move` reads it: the kind of the unit, from, to, whether castling.
type Read = (Role, Square, Square, bool);

fn reads_of(moves: impl IntoIterator<Item = Move>) -> Vec<Read> {
    moves
        .into_iter()
        .map(|m| match m {
            Move::Castle { king, rook } => (Role::King, king, rook, true),
            Move::Normal { role, from, to, .. } => (role, from, to, false),
            Move::EnPassant { from, to } => (Role::Pawn, from, to, false),
            Move::Put { role, to } => (role, to, to, false),
        })
        .collect()
}

/// `no_move`: the draw by having no move, for `side`, by its counts. The side's own moves are read with that side to move (the turn handed over by
/// the pass where it is not that side's turn, as the Python's `_to_move`).
pub fn no_move(pos: &Chess, side: Color) -> Option<NoMove> {
    if pos.turn() != side && pos.is_check() {
        return None; // CANNOT SAY: the side to move is in check, so the turn cannot be handed to `side`
    }
    let reads: Vec<Read> = if pos.turn() == side { reads_of(pos.legal_moves()) } else { reads_of(pass(pos).legal_moves()) };
    let (mut kings, mut pawns, mut others) = (Bitboard::EMPTY, Bitboard::EMPTY, Bitboard::EMPTY);
    for (role, from, to, castle) in reads {
        match role {
            Role::King => {
                if !castle {
                    kings.add(to);
                }
            }
            Role::Pawn => pawns.add(from),
            _ => others.add(from),
        }
    }
    let b = pos.board();
    let king = b.king_of(side).expect("a king of the side");
    Some(NoMove {
        king_squares: kings.count(),
        pawns: pawns.count(),
        others: others.count(),
        in_check: b.attacks_to(king, !side, b.occupied()).any(),
    })
}

/// The `mates` callback of the Python (`kinds.DrawByWhatIsMissing._mates`): whether `side`, to move, has a forced mate by the trees for the goal
/// `win` up to `DRAW_MATE_ORDER`. ONE MEMORY by position and side, for as long as it lives.
pub struct Mates {
    memo: FxHashMap<(u128, bool), bool>,
    fuse: u64,
    /// A MATE NOT DECIDED IS NOT "NO MATE": set when a question met its fuse; the caller then says the whole answer is not decided.
    pub fused: bool,
}

impl Mates {
    pub fn new(fuse: u64) -> Mates {
        Mates { memo: FxHashMap::default(), fuse, fused: false }
    }

    pub fn ask(&mut self, h: &Hist, side: Color) -> bool {
        let k = (key(h.pos), side.is_white());
        if let Some(&v) = self.memo.get(&k) {
            return v;
        }
        let r = lowest_order(h, side, L::MATE, Goal::Win, Some(L::draw_mate_order() as i64), true, self.fuse);
        if r.order.is_none() && r.why.fused() {
            self.fused = true;
            return false; // not remembered
        }
        let v = r.order.is_some();
        self.memo.insert(k, v);
        v
    }
}

pub const WHY_RULES: &str = "the goal is obtained: a draw, the game ends by the rules";
pub const WHY_EVERY: &str = "the goal is obtained: a draw, after every reply there is no legal move, or the reply is mated";

/// `forced_no_move`: whether `side`, to move at `h`, forces the draw by having no move: ONLY THE MISSING CONDITIONS ARE LOOKED FOR. A move serves when
/// after EVERY reply the game is drawn, or fewer units of `side` can move and the same holds again, or the reply is mated (`mates`).
pub fn forced_no_move(h: &Hist, side: Color, mates: &mut Mates, free: Option<usize>) -> Option<(Line, &'static str)> {
    let free = free.unwrap_or_else(|| no_move(h.pos, side).expect("the side is to move").missing());
    if free > L::no_move_free_most() {
        return None;
    }
    let pos = h.pos;
    for m in &legal(pos) {
        let a = play(pos, m);
        let ha = h.child(&a, Some(m));
        if a.is_checkmate() {
            continue; // a mate is the business of the goal `win`
        }
        if game_over(&ha) {
            return Some((Line::one(m.clone()), WHY_RULES));
        }
        let mut line: Option<Line> = None;
        let mut held = true;
        for r in &legal(&a) {
            let c = play(&a, r);
            let hc = ha.child(&c, Some(r));
            if c.is_checkmate() {
                held = false;
            } else if game_over(&hc) {
                if line.is_none() {
                    line = Some(Line::one(r.clone()));
                }
            } else {
                let left = no_move(&c, side).expect("the side is to move").missing();
                let deeper = if left < free { forced_no_move(&hc, side, mates, Some(left)) } else { None };
                if let Some((dl, _)) = deeper {
                    if line.as_ref().is_none_or(|l| dl.len() + 1 > l.len()) {
                        line = Some(Line::cons(r.clone(), dl));
                    }
                } else if !mates.ask(&hc, side) {
                    held = false;
                }
            }
            if !held {
                break;
            }
        }
        if held {
            if let Some(l) = line {
                return Some((Line::cons(m.clone(), l), WHY_EVERY));
            }
        }
    }
    None
}
