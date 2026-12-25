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

// ---------------------------------------------------------------------------------------------- the ways of chess behind the door `Way` (ask.rs)
// SYSTEM_SPEC 9, "DERIVED FACTS", the bones, stage B. THE UNIT OF A COST AND OF WHAT A READING SPENT: for `swap` and `local` one place read through
// the asker (one `rows` call); for `takings` and `joint` (stage D) one position made. The two are not the same work; that the one is weighed as the
// other is INVENTED.

/// The most pawns one side can win on the board, the widest bound of every question of the ways (`Way::widest`): the most material a side can
/// hold by the standard worths (nine queens, two rooks, two bishops, two knights: 81 + 10 + 6 + 6 = 103) and what its own promotions add (eight
/// pawns made queens, each a queen less a pawn: 8 x 8 = 64). Derived from the worths, not invented; it is wide, and only a priority reads it.
pub const MOST_WON: i64 = 103 + 64;

/// INVENTED. What `swap` expects one `exchange` to spend (places read): small and fixed, so it is asked before `local`.
pub const COST_SWAP_EXCHANGE: u64 = 12;
/// INVENTED. What `local` expects each kind of question to spend (places read); every one above `swap`'s, so `swap` is asked first where both ask.
pub const COST_LOCAL_EXCHANGE: u64 = 24;
pub const COST_LOCAL_CHARGE: u64 = 32;
pub const COST_LOCAL_SAFE: u64 = 24;
pub const COST_LOCAL_SAVE: u64 = 28;
pub const COST_LOCAL_GAIN: u64 = 64;
pub const COST_LOCAL_LOSS: u64 = 64;
/// INVENTED. What `takings` expects one `gain` or `loss` to spend (positions made): large, so that the planner asks the referee last.
pub const COST_TAKINGS: u64 = 100_000;
/// INVENTED. The most positions one question of `takings` may make; past it the answer is an estimate with the why-not "fuse". The same fuse holds
/// each scoped search of `joint`.
pub const TAKINGS_FUSE: u64 = 200_000;
/// INVENTED. What `joint` expects each kind to spend, in positions made (stage D): a single a small search, an exchange a larger one (its scope),
/// every other kind none of its own (a charge and the compositions only ask). Only the order of reading reads them.
pub const COST_JOINT_SINGLE: u64 = 8;
pub const COST_JOINT_EXCHANGE: u64 = 32;
pub const COST_JOINT_COMPOSED: u64 = 1;
/// The stake a door wants its question with (`Table::want`): the door asks one thing, so any stake above nothing orders the same.
pub const ASK_STAKE: i64 = 1;
/// INVENTED. The budget of the doors `ask` and `ask_game` where the caller passes none: far above what a position's questions spend.
pub const ASK_BUDGET: u64 = 1_000_000_000;

// ---------------------------------------------------------------------------------------------------- the way `options` and the forced line
/// FROM THE RULES. The most places one unit may go to (a queen on an open board), and so the widest `moves[f]`.
pub const MOST_OPTIONS_UNIT: i64 = 27;
/// FROM THE RULES, loosely: sixteen units of at most `MOST_OPTIONS_UNIT` each, the widest `options[]`.
pub const MOST_OPTIONS_SIDE: i64 = 16 * MOST_OPTIONS_UNIT;
/// INVENTED. What the way `options` expects each kind to spend (places read): `borne` the lines out of a place, `option` its two places and the
/// line between, the sums next to nothing of their own.
pub const COST_OPTIONS_BORNE: u64 = 16;
pub const COST_OPTIONS_OPTION: u64 = 4;
pub const COST_OPTIONS_SUM: u64 = 2;
/// INVENTED. The most positions `forced_line` may stand on (a probe of the other side's options after a move counts one) where the caller passes
/// none; past it the line is not found and says so.
pub const FORCED_LINE_FUSE: u64 = 20_000;
/// INVENTED. The most positions `frame_game` may stand on (the probes of `walk.rs`) where the caller passes none; past it what is not opened
/// counts as not won and not held, and the answer says the fuse was met.
pub const FRAME_GAME_FUSE: u64 = 5_000;
/// INVENTED. The count by which a side must be ahead of the start, by the standard worths, for the goal `gain` of the setter by hand to be met
/// (`goals.rs`): a knight or a bishop.
pub const GAIN_STANDS: i32 = 3;
/// INVENTED. The most own moves within which `frame_proof.rs` looks for a goal of ours where the caller passes none.
pub const FRAME_PROOF_MOVES: u32 = 8;
/// INVENTED. The most entries the one table of questions kept along a search (`walk.rs`, `Seer`) may hold before it is begun again.
pub const SEER_ENTRIES: usize = 200;
/// INVENTED. The most moves of its own within which `contrast.rs` looks for a unit's way to a place (the door `Reach::Free`).
pub const CONTRAST_REACH: u32 = 4;
/// INVENTED. The bytes of stack the proof by proof number is given (it goes as deep as a line is long).
pub const FRAME_PROOF_STACK: usize = 1 << 30;
/// INVENTED. How many times the fuse of probes the proof by proof number may make the children of a node (it comes back to a node many times).
pub const FRAME_PROOF_OPENINGS: u64 = 20;

/// INVENTED: how deep a line of the reading of the ends is followed (`ends.rs`, the door `Follow::Within`): what a landing may still lack, the
/// moves its unit is short and the places a second unit must cover, together. Kaveh: "if we are 2 moves deep, stop", until a chance is learned.
pub const ENDS_FOLLOW: u32 = 2;
/// INVENTED: what a reading of a base fact of the ends, and of a fact derived from facts, is expected to spend (`facts.rs`; the table's order
/// is stake x width / cost, so these only say a derived fact is cheaper than a reading of the board).
pub const COST_ENDS_BASE: u64 = 8;
pub const COST_ENDS_DERIVED: u64 = 2;
