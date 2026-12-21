//! `cs_threats`: THE THREAT READER of the experiment `threats` in Rust (branch `explain`, 2026-12-18), a faster kind of the same piece. The Python
//! (`catspace/incubator/analyst/experiments/threats/threat_reader.py`, `requirements.py`) is the spec and stays the oracle; `tests/test_threats_rust.py`
//! holds the two side by side. Chess-specific experiment code: not one of the layer crates.
//!
//! THE PYTHON-FACING FUNCTIONS (positions as FEN, moves in and out as UCI, a side as a bool, True = White). The numbers the Python passes around are
//! parameters here with the Python's defaults (`limits.rs`), so the Python side stays their owner.
//!   exchange_gain(fen, uci) -> int                        stake_of(fen, uci) -> int                king_squares(fen, white) -> int
//!   no_move(fen, white) -> (king_squares, pawns_free, others_free, in_check, missing)
//!   lowest_order(fen, attacker_white, floor=1, goal="win", highest=None, since_root=True, fuse=FUSE_POSITIONS) -> (order | None, line, why, made)
//!   most_at_stake(fen, attacker_white, since_root=True, fuse=FUSE_POSITIONS, mate_proof=0, material_proof=0, by_order=True) -> (stake, order | None, line, why)   `mate_proof`: the
//!        fuse of the mate question's kind by proof number (0: by order alone, the kind kept and the Python oracle's); see `reader::most_at_stake`
//!   safe_moves(fen, fuse=FUSE_POSITIONS, parallel=True, mate_proof=0, material_proof=0, by_order=True) -> [(uci, own, theirs, order | None, line | None, safe)]   line None: the game ends after it
//!   forced_no_move(fen, side_white, fuse=FUSE_POSITIONS) -> (line, why) | None
//!   draws(fen, uci, fuse=FUSE_POSITIONS) -> str | None
//!   forced_material(fen, attacker_white, floor, fuse) -> (verdict, line, opened)   material by proof number at a settled position (`mate.rs`)
//!   forced_mate(fen, attacker_white, fuse, first="default") -> (verdict, line, opened)   the mate question by proof number (`mate.rs`); verdict: proven | disproven | not decided
//!   legal_moves(fen) -> [uci]                             the moves in the order the reader reads them (python-chess's)
//! The `why` strings are the Python's word for word. Every function releases the GIL while it reads.

mod limits;
mod mate;
mod measure;
mod reader;
mod requirements;
mod rules;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use shakmaty::{Chess, Color};

use crate::reader::{Goal, NoDepthOfOrder};
use crate::rules::{parse_fen, parse_uci, uci, Hist};

fn pos_of(fen: &str) -> PyResult<Chess> {
    parse_fen(fen).map_err(PyValueError::new_err)
}

fn move_of(pos: &Chess, m: &str) -> PyResult<shakmaty::Move> {
    parse_uci(pos, m).map_err(PyValueError::new_err)
}

#[pyfunction]
fn exchange_gain(fen: &str, uci: &str) -> PyResult<i32> {
    let pos = pos_of(fen)?;
    let m = move_of(&pos, uci)?;
    Ok(reader::exchange_gain(&pos, &m))
}

#[pyfunction]
fn stake_of(fen: &str, uci: &str) -> PyResult<i32> {
    let pos = pos_of(fen)?;
    let m = move_of(&pos, uci)?;
    Ok(reader::stake_of(&pos, &m))
}

#[pyfunction]
fn king_squares(fen: &str, white: bool) -> PyResult<usize> {
    let pos = pos_of(fen)?;
    Ok(reader::king_squares(&pos, Color::from_white(white)))
}

#[pyfunction]
fn no_move(fen: &str, white: bool) -> PyResult<Option<(usize, usize, usize, bool, usize)>> {
    let pos = pos_of(fen)?;
    Ok(requirements::no_move(&pos, Color::from_white(white)).map(|r| (r.king_squares, r.pawns, r.others, r.in_check, r.missing())))
}

#[pyfunction]
#[pyo3(signature = (fen, attacker_white, floor=1, goal="win", highest=None, since_root=true, fuse=limits::FUSE_POSITIONS))]
#[allow(clippy::too_many_arguments)]
fn lowest_order(
    py: Python<'_>,
    fen: &str,
    attacker_white: bool,
    floor: i32,
    goal: &str,
    highest: Option<i64>,
    since_root: bool,
    fuse: u64,
) -> PyResult<(Option<usize>, Vec<String>, String, u64)> {
    let pos = pos_of(fen)?;
    let goal = Goal::of(goal);
    let r = py.allow_threads(|| {
        let root = Hist::root(&pos);
        reader::lowest_order_checked(&root, Color::from_white(attacker_white), floor, goal, highest, since_root, fuse)
            .map(|r| (r.order, r.line.ucis(), r.why.text(), r.made))
    });
    r.map_err(|NoDepthOfOrder(n)| PyKeyError::new_err(n))
}

#[pyfunction]
#[pyo3(signature = (fen, attacker_white, since_root=true, fuse=limits::FUSE_POSITIONS, mate_proof=0, material_proof=0, by_order=true, proof_moves=limits::PROOF_OWN_MOVES, mate_first="default"))]
#[allow(clippy::too_many_arguments)]
fn most_at_stake(py: Python<'_>, fen: &str, attacker_white: bool, since_root: bool, fuse: u64, mate_proof: u64, material_proof: u64, by_order: bool, proof_moves: u32, mate_first: &str) -> PyResult<(i32, Option<usize>, Vec<String>, String)> {
    let pos = pos_of(fen)?;
    let mate_first = mate::First::of(mate_first).ok_or_else(|| PyValueError::new_err(format!("no such kind of first numbers: {mate_first}")))?;
    Ok(py.allow_threads(|| {
        let root = Hist::root(&pos);
        let r = reader::most_at_stake(&root, Color::from_white(attacker_white), since_root, fuse, reader::Ask { proof_moves, mate_first, mate_proof, material_proof, by_order });
        (r.stake, r.order, r.line.ucis(), r.why)
    }))
}

type SafeRow = (String, i32, i32, Option<usize>, Option<Vec<String>>, bool);

#[pyfunction]
#[pyo3(signature = (fen, fuse=limits::FUSE_POSITIONS, parallel=true, mate_proof=0, material_proof=0, by_order=true, proof_moves=limits::PROOF_OWN_MOVES, mate_first="default"))]
#[allow(clippy::too_many_arguments)]
fn safe_moves(py: Python<'_>, fen: &str, fuse: u64, parallel: bool, mate_proof: u64, material_proof: u64, by_order: bool, proof_moves: u32, mate_first: &str) -> PyResult<Vec<SafeRow>> {
    let pos = pos_of(fen)?;
    let mate_first = mate::First::of(mate_first).ok_or_else(|| PyValueError::new_err(format!("no such kind of first numbers: {mate_first}")))?;
    Ok(py.allow_threads(|| {
        reader::safe_moves(&pos, fuse, parallel, reader::Ask { proof_moves, mate_first, mate_proof, material_proof, by_order })
            .into_iter()
            .map(|r| (uci(&r.mv), r.own, r.theirs, r.order, r.line.map(|l| l.iter().map(uci).collect()), r.safe))
            .collect()
    }))
}

#[pyfunction]
#[pyo3(signature = (fen, side_white, fuse=limits::FUSE_POSITIONS))]
fn forced_no_move(py: Python<'_>, fen: &str, side_white: bool, fuse: u64) -> PyResult<Option<(Vec<String>, String)>> {
    let pos = pos_of(fen)?;
    Ok(py.allow_threads(|| {
        let root = Hist::root(&pos);
        let mut mates = requirements::Mates::new(fuse);
        let found = requirements::forced_no_move(&root, Color::from_white(side_white), &mut mates, None).map(|(l, why)| (l.ucis(), why.to_string()));
        // not found, and a mate inside was not decided: the answer is not "no draw"
        if found.is_none() && mates.fused { Some((Vec::new(), "not decided: the fuse was met".to_string())) } else { found }
    }))
}

#[pyfunction]
#[pyo3(signature = (fen, uci, fuse=limits::FUSE_POSITIONS))]
fn draws(py: Python<'_>, fen: &str, uci: &str, fuse: u64) -> PyResult<Option<String>> {
    let pos = pos_of(fen)?;
    let m = move_of(&pos, uci)?;
    Ok(py.allow_threads(|| {
        let root = Hist::root(&pos);
        reader::draws(&root, &m, fuse).map(|o| o.text())
    }))
}

#[pyfunction]
#[pyo3(signature = (fen, attacker_white, fuse, first="default", moves=limits::PROOF_OWN_MOVES))]
fn forced_mate(py: Python<'_>, fen: &str, attacker_white: bool, fuse: u64, first: &str, moves: u32) -> PyResult<(String, Vec<String>, u64)> {
    let pos = pos_of(fen)?;
    let first = mate::First::of(first).ok_or_else(|| PyValueError::new_err(format!("no such kind of first numbers: {first}")))?;
    Ok(py.allow_threads(|| {
        let r = mate::forced(&pos, Color::from_white(attacker_white), mate::Ask::Mate, fuse, first, moves);
        (r.verdict.text().to_string(), r.line.iter().map(uci).collect(), r.opened)
    }))
}

/// A forced mate with THE PLAN of its proof: (verdict, [(the moves from `fen` as one text, the attacker's proving move there)], positions).
#[pyfunction]
#[pyo3(signature = (fen, attacker_white, fuse, first="default", moves=limits::PROOF_OWN_MOVES))]
fn forced_mate_plan(py: Python<'_>, fen: &str, attacker_white: bool, fuse: u64, first: &str, moves: u32) -> PyResult<(String, Vec<(String, String)>, u64)> {
    let pos = pos_of(fen)?;
    let first = mate::First::of(first).ok_or_else(|| PyValueError::new_err(format!("no such kind of first numbers: {first}")))?;
    Ok(py.allow_threads(|| {
        let r = mate::forced(&pos, Color::from_white(attacker_white), mate::Ask::Mate, fuse, first, moves);
        (r.verdict.text().to_string(), r.plan.iter().map(|(seq, m)| (seq.iter().map(uci).collect::<Vec<_>>().join(" "), uci(m))).collect(), r.opened)
    }))
}

#[pyfunction]
#[pyo3(signature = (fen, attacker_white, floor, fuse, moves=limits::PROOF_OWN_MOVES))]
fn forced_material(py: Python<'_>, fen: &str, attacker_white: bool, floor: i32, fuse: u64, moves: u32) -> PyResult<(String, Vec<String>, u64)> {
    let pos = pos_of(fen)?;
    Ok(py.allow_threads(|| {
        let r = mate::forced_material(&pos, Color::from_white(attacker_white), floor, fuse, moves);
        (r.verdict.text().to_string(), r.line.iter().map(uci).collect(), r.opened)
    }))
}

/// THE PROOF READ ALONG A PLAN (`mate::Own`): `floor` 0 asks mate, more asks that many pawns at a settled position; `own`: "all" | "plan" | "zone";
/// `squares`: the plan's squares (python-chess numbers), read by the kind "plan". -> (verdict, a line of the proof, positions).
#[pyfunction]
#[pyo3(signature = (fen, attacker_white, floor, fuse, own, squares=vec![], moves=limits::PROOF_OWN_MOVES))]
fn forced_plan(py: Python<'_>, fen: &str, attacker_white: bool, floor: i32, fuse: u64, own: &str, squares: Vec<u32>, moves: u32) -> PyResult<(String, Vec<String>, u64)> {
    let pos = pos_of(fen)?;
    let mut t = shakmaty::Bitboard::EMPTY;
    for s in squares { t.add(shakmaty::Square::new(s)); }
    let own = mate::Own::of(own, t).ok_or_else(|| PyValueError::new_err(format!("no such kind of own moves: {own}")))?;
    let attacker = Color::from_white(attacker_white);
    Ok(py.allow_threads(|| {
        let ask = if floor <= 0 { mate::Ask::Mate } else { mate::Ask::Material { floor, base: mate::balance(&pos, attacker) } };
        let r = mate::forced_by(&pos, attacker, ask, fuse, mate::First::Default, moves, own);
        (r.verdict.text().to_string(), r.line.iter().map(uci).collect(), r.opened)
    }))
}

#[pyfunction]
fn legal_moves(fen: &str) -> PyResult<Vec<String>> {
    let pos = pos_of(fen)?;
    Ok(rules::legal(&pos).iter().map(uci).collect())
}

/// THE LIMITS, set from the Python limits file (its owner): the highest order, the depth of each order, and the three limits of the draw goals.
#[pyfunction]
fn set_limits(max_order: usize, depths: Vec<i32>, draw_mate_order: usize, draw_order: usize, no_move_free_most: usize) -> PyResult<()> {
    limits::set(max_order, &depths, draw_mate_order, draw_order, no_move_free_most).map_err(pyo3::exceptions::PyValueError::new_err)
}

/// WHICH FLOORS ARE ASKED (`limits.py`, `FLOORS_KIND`): every whole amount, or the worths of the units alone.
#[pyfunction]
fn set_floors(whole: bool) { limits::set_floors(whole) }

#[pymodule]
fn cs_threats(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(exchange_gain, m)?)?;
    m.add_function(wrap_pyfunction!(stake_of, m)?)?;
    m.add_function(wrap_pyfunction!(king_squares, m)?)?;
    m.add_function(wrap_pyfunction!(no_move, m)?)?;
    m.add_function(wrap_pyfunction!(lowest_order, m)?)?;
    m.add_function(wrap_pyfunction!(most_at_stake, m)?)?;
    m.add_function(wrap_pyfunction!(safe_moves, m)?)?;
    m.add_function(wrap_pyfunction!(forced_no_move, m)?)?;
    m.add_function(wrap_pyfunction!(draws, m)?)?;
    m.add_class::<measure::Measure>()?;
    m.add_function(wrap_pyfunction!(forced_mate, m)?)?;
    m.add_function(wrap_pyfunction!(forced_material, m)?)?;
    m.add_function(wrap_pyfunction!(forced_mate_plan, m)?)?;
    m.add_function(wrap_pyfunction!(forced_plan, m)?)?;
    m.add_function(wrap_pyfunction!(legal_moves, m)?)?;
    m.add_function(wrap_pyfunction!(set_limits, m)?)?;
    m.add_function(wrap_pyfunction!(set_floors, m)?)?;
    m.add("FUSE_POSITIONS", limits::FUSE_POSITIONS)?;
    m.add("MAX_ORDER", limits::max_order())?;
    m.add("MATE", limits::MATE)?;
    m.add("FLOORS", limits::FLOORS.to_vec())?;
    m.add("DRAW_MATE_ORDER", limits::draw_mate_order())?;
    m.add("DRAW_ORDER", limits::draw_order())?;
    m.add("NO_MOVE_FREE_MOST", limits::no_move_free_most())?;
    Ok(())
}
