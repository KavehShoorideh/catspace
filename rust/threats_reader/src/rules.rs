//! THE RULES AS THE PYTHON READS THEM, on shakmaty. The oracle is written on python-chess; where python-chess and shakmaty differ in what they do
//! (the order moves come in, the pass, when the game is over, the en passant square of a key), this module does what python-chess does:
//!   `legal(pos)`        the legal moves in python-chess's order (`Board.generate_legal_moves`), so that lines and fuses agree with the oracle;
//!   `pass(pos)`         `Board.push(chess.Move.null())`: the turn flips, en passant is cleared, the halfmove clock counts one more;
//!   `position_of(setup)` the one constructor the pass uses (which broken rules are let pass); `ask.rs`'s way `joint` makes its positions by it;
//!   `Hist`              the move stack of the board the Python pushes on (only the end of the game by repetition reads it);
//!   `game_over(h)`      `Board.is_game_over()` with `claim_draw=False`: mate, stalemate, insufficient material, seventy-five moves, fivefold;
//!   `key(pos)`          `Board._transposition_key()`: the pieces, the turn, the castling rights, en passant only where it is legal.

use shakmaty::zobrist::{Zobrist128, ZobristHash};
use shakmaty::{
    attacks, fen::Fen, uci::UciMove, Bitboard, CastlingMode, Chess, Color, EnPassantMode, File, FromSetup, Move, MoveList, Position, PositionError,
    Role, Square,
};

use crate::limits as L;

pub fn parse_fen(fen: &str) -> Result<Chess, String> {
    let f = Fen::from_ascii(fen.trim().as_bytes()).map_err(|e| format!("{e}: {fen}"))?;
    f.into_position(CastlingMode::Standard)
        .or_else(PositionError::ignore_invalid_castling_rights)
        .or_else(PositionError::ignore_invalid_ep_square)
        .or_else(PositionError::ignore_too_much_material)
        .or_else(PositionError::ignore_impossible_check)
        .map_err(|e| format!("{e}: {fen}"))
}

pub fn parse_uci(pos: &Chess, uci: &str) -> Result<Move, String> {
    UciMove::from_ascii(uci.trim().as_bytes())
        .map_err(|e| format!("{e}: {uci}"))?
        .to_move(pos)
        .map_err(|e| format!("{e}: {uci}"))
}

pub fn uci(m: &Move) -> String {
    m.to_uci(CastlingMode::Standard).to_string()
}

/// `Board._transposition_key()`, as a 128-bit Zobrist hash with en passant only where a capture in passing is legal.
#[inline]
pub fn key(pos: &Chess) -> u128 {
    let z: Zobrist128 = pos.zobrist_hash(EnPassantMode::Legal);
    z.0
}

#[inline]
pub fn play(pos: &Chess, m: &Move) -> Chess {
    let mut c = pos.clone();
    c.play_unchecked(m);
    c
}

/// `move.to_square` of python-chess: castling is the king's move to its square (e1g1), where shakmaty's `to()` is the rook's square.
#[inline]
pub fn py_to(m: &Move) -> Square {
    match *m {
        Move::Castle { king, rook } => Square::from_coords(if rook > king { File::G } else { File::C }, king.rank()),
        _ => m.to(),
    }
}

/// The order of a legal move in python-chess's `generate_legal_moves`: not in check, the units other than pawns by their square from the highest
/// (each by its target from the highest), then castling (the king's side first), then pawn takings, single steps, double steps, en passant; in check
/// the king's moves come first (by target from the highest), then the same without castling.
#[inline]
fn order_key(m: &Move, check: bool) -> u32 {
    let r = |s: Square| 63 - u32::from(s);
    let promo = |p: Option<Role>| match p {
        Some(Role::Queen) | None => 0,
        Some(Role::Rook) => 1,
        Some(Role::Bishop) => 2,
        Some(_) => 3,
    };
    let (cat, a, b, c) = match *m {
        Move::Normal { role: Role::King, to, .. } if check => (0, r(to), 0, 0),
        Move::Normal { role: Role::Pawn, from, to, capture: Some(_), promotion } => (3, r(from), r(to), promo(promotion)),
        Move::Normal { role: Role::Pawn, from, to, capture: None, promotion } => {
            if u32::from(to).abs_diff(u32::from(from)) == 16 {
                (5, r(to), 0, 0)
            } else {
                (4, r(to), promo(promotion), 0)
            }
        }
        Move::Normal { from, to, .. } => (1, r(from), r(to), 0),
        Move::Castle { rook, .. } => (2, r(rook), 0, 0),
        Move::EnPassant { from, .. } => (6, r(from), 0, 0),
        Move::Put { .. } => (7, 0, 0, 0),
    };
    (cat << 24) | (a << 16) | (b << 8) | c
}

/// `list(b.legal_moves)`, in python-chess's order.
pub fn legal(pos: &Chess) -> MoveList {
    let mut ms = pos.legal_moves();
    let check = pos.is_check();
    ms.sort_unstable_by_key(|m| order_key(m, check));
    ms
}

/// `b.push(chess.Move.null())`. Never asked where the side to move is in check (the Python never does it there inside the reader; `no_move`, which
/// does, reads the moves of that illegal position by itself: `requirements::moves_after_pass_in_check`).
pub fn pass(pos: &Chess) -> Chess {
    let black = pos.turn() == Color::Black;
    let mut s = pos.clone().into_setup(EnPassantMode::Always);
    s.swap_turn();
    s.halfmoves = s.halfmoves.saturating_add(1);
    if black {
        s.fullmoves = s.fullmoves.saturating_add(1);
    }
    position_of(s).expect("a pass is asked only where the side to move is not in check")
}

/// THE ONE CONSTRUCTOR of a position from a setup that the pass uses (and `ask.rs`'s way `joint`, for the position as named): castling rights that
/// no longer hold, too much material and an impossible check are let pass; any other broken rule (no king, a pawn on the last rank, the side not to
/// move in check) is an error.
pub fn position_of(s: shakmaty::Setup) -> Result<Chess, PositionError<Chess>> {
    Chess::from_setup(s, CastlingMode::Standard)
        .or_else(PositionError::ignore_invalid_castling_rights)
        .or_else(PositionError::ignore_too_much_material)
        .or_else(PositionError::ignore_impossible_check)
}

/// THE MOVE STACK of the board the Python pushes on, as a chain on the Rust stack: each link a position, the move that led to it (None: the pass),
/// the link before. Only the end of the game by repetition reads it.
pub struct Hist<'a> {
    pub pos: &'a Chess,
    mv: Option<&'a Move>,
    parent: Option<&'a Hist<'a>>,
    depth: u32,
}

impl<'a> Hist<'a> {
    pub fn root(pos: &'a Chess) -> Hist<'a> {
        Hist { pos, mv: None, parent: None, depth: 0 }
    }

    /// the position after `mv` (None: the pass) was pushed on this one
    pub fn child<'b>(&'b self, pos: &'b Chess, mv: Option<&'b Move>) -> Hist<'b> {
        Hist { pos, mv, parent: Some(self), depth: self.depth + 1 }
    }
}

/// `Board.is_fivefold_repetition()`: the position stood `FIVEFOLD_REPETITION` times, counted back through the stack until an irreversible move.
fn fivefold(h: &Hist) -> bool {
    let occupied = h.pos.board().occupied();
    let mut count = L::FIVEFOLD_REPETITION;
    let mut this: Option<u128> = None;
    let mut node = h;
    loop {
        if count <= 1 {
            return true;
        }
        if node.depth < count - 1 {
            return false;
        }
        let parent = match node.parent {
            Some(p) => p,
            None => return false,
        };
        // python-chess `is_irreversible`, read at the position before the move; the pass is irreversible only where it cedes a capture in passing
        let irreversible = match node.mv {
            Some(m) => parent.pos.is_irreversible(m),
            None => parent.pos.legal_ep_square().is_some(),
        };
        if irreversible {
            return false;
        }
        if parent.pos.board().occupied() == occupied {
            let k = *this.get_or_insert_with(|| key(h.pos));
            if key(parent.pos) == k {
                count -= 1;
            }
        }
        node = parent;
    }
}

/// `Board.is_game_over()` (claim_draw=False).
pub fn game_over(h: &Hist) -> bool {
    let p = h.pos;
    p.legal_moves().is_empty() || p.is_insufficient_material() || p.halfmoves() >= L::SEVENTYFIVE_MOVES_HALFMOVES || fivefold(h)
}

/// `Board.is_capture(m)` for a legal move (en passant included; castling never).
#[inline]
pub fn is_capture(m: &Move) -> bool {
    m.is_capture()
}

#[inline]
pub fn pieces(pos: &Chess, role: Role, side: Color) -> Bitboard {
    pos.board().by_piece(role.of(side))
}

/// `b.attacks_mask(f)` of python-chess for a unit that does not slide
#[inline]
pub fn stepper_attacks(role: Role, side: Color, f: Square) -> Bitboard {
    match role {
        Role::Pawn => attacks::pawn_attacks(side, f),
        Role::Knight => attacks::knight_attacks(f),
        Role::King => attacks::king_attacks(f),
        _ => Bitboard::EMPTY,
    }
}
