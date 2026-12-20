//! THE ONE LIMITS FILE of the Rust kind of the threat reader (branch `explain`, 2026-12-18). Every number of the reader is named here, name by name as
//! in `catspace/incubator/analyst/experiments/threats/limits.py` (and the two numbers `threat_reader.py` holds itself: `MATE`, `FLOORS`). INVENTED
//! marks a number nobody derived, as the Python marks it. The Python stays the owner of the numbers it passes around: the fuse, the highest order,
//! the floor and `since_root` are parameters of every Python-facing function, with these as their defaults.

/// The worth of the kinds of unit, in pawns: the standard values (Kaveh: standard piece values for the stake). The king has none: it is never taken.
pub struct Worth {
    pub p: i32,
    pub n: i32,
    pub b: i32,
    pub r: i32,
    pub q: i32,
}
pub const WORTH: Worth = Worth { p: 1, n: 3, b: 3, r: 5, q: 9 };

/// THE NUMBERS BELOW ARE OWNED BY THE PYTHON LIMITS FILE (`experiments/threats/limits.py`) and set from it (`set`; the Python function `set_limits`);
/// what stands here is only what they are before anything is set, the same values. They are read through the functions.
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering::Relaxed};

/// The most orders the trees can hold (the size of the table of depths), not a limit of the reading.
pub const ORDERS: usize = 6;
static MAX_ORDER: AtomicUsize = AtomicUsize::new(2);
static DEPTH_OF_ORDER: [AtomicI32; ORDERS] = [AtomicI32::new(1), AtomicI32::new(7), AtomicI32::new(7), AtomicI32::new(7), AtomicI32::new(7), AtomicI32::new(7)];
static DRAW_MATE_ORDER: AtomicUsize = AtomicUsize::new(1);
static DRAW_ORDER: AtomicUsize = AtomicUsize::new(1);
static NO_MOVE_FREE_MOST: AtomicUsize = AtomicUsize::new(2);

/// The highest order of threat read (Kaveh 2026-12-18: orders 0, 1 and 2).
pub fn max_order() -> usize { MAX_ORDER.load(Relaxed) }
/// INVENTED. The depth in plies a tree of order n is searched to (Thomsen 2000, section 3.1). Deeper finds longer forced lines and costs more.
pub fn depth_of_order(n: usize) -> i32 { DEPTH_OF_ORDER[n].load(Relaxed) }
/// INVENTED. Inside the goal `draw`, the highest order a mate of the reply is looked for at.
pub fn draw_mate_order() -> usize { DRAW_MATE_ORDER.load(Relaxed) }
/// INVENTED. The highest order the goal `draw` is looked for at (the caller passes it as `highest`).
pub fn draw_order() -> usize { DRAW_ORDER.load(Relaxed) }
/// INVENTED. The draw by what is missing is looked for only where at most so many units of the side can still move.
pub fn no_move_free_most() -> usize { NO_MOVE_FREE_MOST.load(Relaxed) }

/// Set from the Python limits file. `depths[n]` is the depth of order n; there must be one for every order up to `max_order`.
pub fn set(max_order: usize, depths: &[i32], draw_mate_order: usize, draw_order: usize, no_move_free_most: usize) -> Result<(), String> {
    if max_order >= ORDERS || depths.len() <= max_order { return Err(format!("orders up to {} need {} depths, and at most {} orders are held", max_order, max_order + 1, ORDERS)); }
    MAX_ORDER.store(max_order, Relaxed);
    for (i, d) in depths.iter().enumerate().take(ORDERS) { DEPTH_OF_ORDER[i].store(*d, Relaxed); }
    DRAW_MATE_ORDER.store(draw_mate_order, Relaxed);
    DRAW_ORDER.store(draw_order, Relaxed);
    NO_MOVE_FREE_MOST.store(no_move_free_most, Relaxed);
    Ok(())
}

/// INVENTED. The most positions one question (one side, one order) may make before it says "not decided".
pub const FUSE_POSITIONS: u64 = 400_000;

/// The stake of mate, above any material there is (the sum of every unit's worth is far below it). In `threat_reader.py`.
pub const MATE: i32 = 1000;

/// The stakes there are, highest first: mate, then a unit's worth (a queen, a rook, a minor unit, a pawn). In `threat_reader.py`.
pub const FLOORS: [i32; 5] = [MATE, 9, 5, 3, 1];

/// THE FLOORS ASKED, a door with two kinds (`limits.py`, `FLOORS_KIND`; set by `set_floors`): every whole amount from a queen's worth down (`whole`),
/// or the worths of the units alone (`units`, the kind kept: a gain of 2 pawns was said as 1, of 4 as 3).
static FLOORS_WHOLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_floors(whole: bool) { FLOORS_WHOLE.store(whole, Relaxed) }

/// the floors asked, highest first
pub fn floors() -> Vec<i32> {
    if FLOORS_WHOLE.load(Relaxed) { std::iter::once(MATE).chain((1..=9).rev()).collect() } else { FLOORS.to_vec() }
}

// ---------------------------------------------------------------------------------------------- the rules of the game, not limits of the reader
// Named so that no number is hidden: python-chess ends the game by itself at these (`Board.is_game_over()` with `claim_draw=False`), and the reader
// reads the game's end through that call, so the Rust kind applies the same two rules. Not invented: they are the FIDE rules.

/// The seventy-five-move rule: the game ends when the halfmove clock reaches this and the side to move has a legal move.
pub const SEVENTYFIVE_MOVES_HALFMOVES: u32 = 150;

/// The fivefold repetition: the game ends when the position has stood this many times, counted back through reversible moves only.
pub const FIVEFOLD_REPETITION: u32 = 5;

/// INVENTED. The most moves of its own the attacker may make in a line of a proof by proof number (`mate.rs`), where the Python passes none. The
/// Python limits file owns it (`PROOF_OWN_MOVES`) and passes it.
pub const PROOF_OWN_MOVES: u32 = 16;

/// INVENTED. The most moves of the attacker the plan of one proof may hold (`mate.rs: plan_of`); a proof with more gives its line and no plan.
pub const PROOF_PLAN_MOVES: usize = 20_000;
