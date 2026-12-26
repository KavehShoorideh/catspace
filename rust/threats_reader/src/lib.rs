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
//!   ask(fen, kind, args, side_white, supposing=[], ways=["local"], budget=ASK_BUDGET) -> dict   one tactical question asked of a fresh table of
//!        questions (`ask.rs`, SYSTEM_SPEC 9, the bones, stages B and D; the ways swap, local, takings, joint): least, most, how, by, why_not,
//!        stands, spent, counts, entries, rounds, microseconds
//!   ask_game(fen, moves, kinds, ways=["local"], budget=ASK_BUDGET) -> [dict]   ONE table kept along a game, a dict a position (`ask.rs`)
//!        the way "options" (`options.rs`): the kinds borne, check, option, moves, options (what a side can do, and why not the rest)
//!   forced_line(fen, fuse=FORCED_LINE_FUSE) -> dict   the forced line and the walk under a frame for the side to move (`walk.rs`): won, moves,
//!        walk_from, blow, unmet, scope, verified, positions, fused, work {kind: (readings, cutoffs)}, entries, microseconds, along
//!   frame_game(fen, fuse=FRAME_GAME_FUSE, scope="meeting", threats=True, goals=None, their_goals=None, by="breadth", moves=FRAME_PROOF_MOVES, steps=None) -> dict   (goals: texts of `goals.rs`; by "proof": `frame_proof.rs`)   the other side's threat, the moves that meet it, and the game
//!        under a frame (`frame_game.rs`): threats, moves, chosen, replies (grouped by threat), won_in, held, line, verified, scope, positions, states
//!   steps_of_line(fen, line) -> list[str]   the steps read off a teacher's line (`goals.rs`, `steps_of_line`): texts to hand back in as `steps`
//!   contrast(fact, foil_fen=None, foil_move=None, fact_move=None, fuse=FRAME_GAME_FUSE, moves=FRAME_PROOF_MOVES) -> dict   why this and not that
//!        (`contrast.rs`): kind, fact, foil, key, won_in, foil_move, same_way, other_ways, rest, near_fact, nearest, probes, microseconds
//!   foils(fen, fuse=FRAME_GAME_FUSE, moves=FRAME_PROOF_MOVES) -> dict   the foils of a position made by a program (`foils.rs`): won_in, key,
//!        settled, moves [{uci, comes_to, refused}], positions [{fen, unit, to, ours, won_in, settled, turns}], asked, probes, microseconds
//!   nearby(fen, kind="one_step") -> list   the nearby positions alone, nothing asked (`foils.rs`, `nearby`): [{fen, unit, to (None: taken off), ours, far}];
//!        kind `one_step` or `taken_off`
//!   ends(fen, follow=ENDS_FOLLOW) -> dict   the three ends read off each king's frame (`ends.rs`): `sides`, white's king framed then black's, each with its frame,
//!        the landings (a check that covers every free place: unit, at, line, far, now, answers, mate), the movers, the only mover, the ties
//!   facts(fen, follow=ENDS_FOLLOW, game=None) -> dict   the facts of the ends as questions of the one table, with the operations on them run to a fixed
//!        point (`facts.rs`): `rows` (name, kind, side, args, least, most, how, by, why_not, depends_on, stands, verified), and the counts
//!   holds(fen, their_goals=None, fuse=FRAME_GAME_FUSE, replier=None) -> dict   the other side holds, never won (`frame_hold.rs`): holds, broken,
//!        fused, verified, ours, theirs, answers, their_goals, probes, asked_of_replier, microseconds; `replier(fen) -> uci` orders the reading only
//!   steps_after(fen, steps, line) -> list[str]   the steps of a plan carried across the moves played (`goals.rs`, `steps_after`)
//! The `why` strings are the Python's word for word. Every function releases the GIL while it reads.

mod ask;
mod lambda;
mod limits;
mod mate;
mod measure;
mod reader;
mod requirements;
mod rules;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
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

/// THE LAMBDA SEARCH, STANDING ALONE (`lambda.rs`, its head): every first move of the attacker that is a threat of order 0 or 1.
#[pyfunction]
#[pyo3(signature = (fen, attacker_white, order=1, depth=3, replies=false, fuse=limits::FUSE_POSITIONS))]
fn lambda_threats<'py>(py: Python<'py>, fen: &str, attacker_white: bool, order: usize, depth: i32, replies: bool, fuse: u64) -> PyResult<Bound<'py, PyDict>> {
    if order > 1 {
        return Err(PyValueError::new_err("the standing lambda search reads orders 0 and 1"));
    }
    if replies && depth < 3 && order == 1 {
        return Err(PyValueError::new_err("a threat of order 1 needs a depth of at least 3 plies: the threat, a reply, the goal"));
    }
    let pos = pos_of(fen)?;
    let t = py.allow_threads(|| lambda::threats(&pos, Color::from_white(attacker_white), order, depth, replies, fuse));
    let d = PyDict::new(py);
    d.set_item("passed", t.passed)?;
    d.set_item("no_pass", t.no_pass)?;
    d.set_item("made", t.made)?;
    d.set_item("fused", t.fused)?;
    let rows = PyList::empty(py);
    for r in t.rows {
        let x = PyDict::new(py);
        x.set_item("move", r.first)?;
        x.set_item("order", r.order)?;
        x.set_item("stake", r.stake)?;
        x.set_item("forced", if r.forced < 0 { None } else { Some(r.forced) })?;
        x.set_item("check", r.check)?;
        x.set_item("line", r.line)?;
        x.set_item("answers", r.answers)?;
        rows.append(x)?;
    }
    d.set_item("rows", rows)?;
    Ok(d)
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

fn said_into<'py>(d: &Bound<'py, PyDict>, s: &ask::Said) -> PyResult<()> {
    d.set_item("least", s.least)?;
    d.set_item("most", s.most)?;
    d.set_item("how", &s.how)?;
    d.set_item("by", &s.by)?;
    d.set_item("why_not", s.why_not.clone())?;
    d.set_item("stands", s.stands)?;
    d.set_item("spent", s.spent)?;
    Ok(())
}

fn said_dict<'py>(py: Python<'py>, s: &ask::Said) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    said_into(&d, s)?;
    Ok(d)
}

/// ONE TACTICAL QUESTION asked of a fresh table of questions by the ways named (`ask.rs`): `kind` one of exchange, charge, safe, save, gain, loss,
/// single (the last `joint`'s alone); `args` its places (`e4`); `supposing` texts `at:<from>:<to>` or `gone:<place>`; `ways` among "swap",
/// "local", "takings", "joint", in any order. Each answer's dict carries `spent` (places read, or positions made for takings and joint).
#[pyfunction]
#[pyo3(name = "ask", signature = (fen, kind, args, side_white, supposing=vec![], ways=vec![ask::LOCAL.to_string()], budget=limits::ASK_BUDGET))]
#[allow(clippy::too_many_arguments)]
fn py_ask<'py>(py: Python<'py>, fen: &str, kind: &str, args: Vec<String>, side_white: bool, supposing: Vec<String>, ways: Vec<String>, budget: u64) -> PyResult<Bound<'py, PyDict>> {
    let side = if side_white { 0 } else { 1 };
    let r = py.allow_threads(|| ask::ask(fen, kind, &args, side, &supposing, &ways, budget)).map_err(PyValueError::new_err)?;
    let d = said_dict(py, &r.said)?;
    let c = PyDict::new(py);
    c.set_item("entries", r.counts.entries)?;
    c.set_item("meetings", r.counts.meetings)?;
    c.set_item("rounds", r.counts.rounds)?;
    c.set_item("rereadings", r.counts.rereadings)?;
    c.set_item("changed", r.counts.changed)?;
    c.set_item("cut", r.counts.cut)?;
    c.set_item("units", r.counts.units)?;
    c.set_item("abandoned", r.counts.abandoned)?;
    c.set_item("disagreed", r.counts.disagreed)?;
    c.set_item("cut_read", r.counts.cut_read)?;
    d.set_item("counts", c)?;
    let entries = PyList::empty(py);
    for e in &r.entries {
        let x = said_dict(py, &e.said)?;
        x.set_item("name", &e.name)?;
        x.set_item("waits_on", e.waits_on.clone())?;
        x.set_item("depends_on", e.depends_on.clone())?;
        x.set_item("members", e.members.clone())?;
        entries.append(x)?;
    }
    d.set_item("entries", entries)?;
    d.set_item("rounds", r.rounds.clone())?;
    d.set_item("left", r.left.clone())?;
    d.set_item("microseconds", r.microseconds)?;
    Ok(d)
}

/// ONE TABLE KEPT ALONG A GAME (`ask.rs`): the start and the position after each UCI move; the questions `kind[]@(side to move)` for each kind
/// (gain, loss) wanted at each ply; a dict a ply (`spent`: what the ply's rounds spent, summed).
#[pyfunction]
#[pyo3(name = "ask_game", signature = (fen, moves, kinds, ways=vec![ask::LOCAL.to_string()], budget=limits::ASK_BUDGET))]
fn py_ask_game<'py>(py: Python<'py>, fen: &str, moves: Vec<String>, kinds: Vec<String>, ways: Vec<String>, budget: u64) -> PyResult<Bound<'py, PyList>> {
    let rows = py.allow_threads(|| ask::ask_game(fen, &moves, &kinds, &ways, budget)).map_err(PyValueError::new_err)?;
    let out = PyList::empty(py);
    for p in &rows {
        let d = PyDict::new(py);
        d.set_item("ply", p.ply)?;
        d.set_item("fen", &p.fen)?;
        let answers = PyDict::new(py);
        for (k, s) in &p.answers { answers.set_item(k, said_dict(py, s)?)?; }
        d.set_item("answers", answers)?;
        d.set_item("entries", p.entries)?;
        d.set_item("marked", p.marked)?;
        d.set_item("rounds", p.rounds)?;
        d.set_item("rereadings", p.rereadings)?;
        d.set_item("changed", p.changed)?;
        d.set_item("cut", p.cut)?;
        d.set_item("units", p.units)?;
        d.set_item("left", p.left)?;
        d.set_item("spent", p.spent)?;
        d.set_item("microseconds", p.microseconds)?;
        d.set_item("step_microseconds", p.step_us)?;
        d.set_item("run_microseconds", p.run_us)?;
        d.set_item("looked_at", p.looked_at)?;
        if !p.held.is_empty() {
            let entries = PyList::empty(py);
            for e in &p.held {
                let x = said_dict(py, &e.said)?;
                x.set_item("name", &e.name)?;
                x.set_item("waits_on", e.waits_on.clone())?;
                x.set_item("depends_on", e.depends_on.clone())?;
                x.set_item("members", e.members.clone())?;
                entries.append(x)?;
            }
            d.set_item("held", entries)?;
            d.set_item("read", p.read.clone())?;
        }
        out.append(d)?;
    }
    Ok(out)
}

/// THE CONTRAST, WHY THIS AND NOT THAT (`contrast.rs`; SYSTEM_SPEC 9, 'DERIVED FACTS', (24)). The foil is a position (`foil_fen`) or a move of the
/// same position (`foil_move`); the answer is data, worded by the caller.
#[pyfunction]
#[pyo3(name = "contrast", signature = (fact, foil_fen=None, foil_move=None, fact_move=None, fuse=limits::FRAME_GAME_FUSE, moves=limits::FRAME_PROOF_MOVES))]
fn py_contrast<'py>(py: Python<'py>, fact: &str, foil_fen: Option<String>, foil_move: Option<String>, fact_move: Option<String>, fuse: u64, moves: u32) -> PyResult<Bound<'py, PyDict>> {
    use ask::contrast::{contrast, Does, Foil, Reach, Side};
    let foil = match (foil_fen, foil_move) {
        (Some(f), None) => Foil::Position(f),
        (None, Some(m)) => Foil::Move(m),
        _ => return Err(PyValueError::new_err("the foil is one of `foil_fen` (a position) and `foil_move` (a move of the same position)")),
    };
    let c = py.allow_threads(|| contrast(fact, fact_move.as_deref(), &foil, fuse, moves, Reach::Free)).map_err(PyValueError::new_err)?;
    let does = |x: &Does| -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("uci", &x.uci)?;
        d.set_item("meets", x.meets.clone())?;
        let lifts = PyList::empty(py);
        for l in &x.lifts {
            let e = PyDict::new(py);
            e.set_item("from", &l.from)?;
            e.set_item("to", &l.to)?;
            e.set_item("was", &l.was)?;
            e.set_item("how", &l.how)?;
            e.set_item("bearer", l.bearer.clone())?;
            lifts.append(e)?;
        }
        d.set_item("lifts", lifts)?;
        d.set_item("comes_to", &x.comes_to)?;
        Ok(d)
    };
    let list = |v: &[Does]| -> PyResult<Bound<'py, PyList>> { let l = PyList::empty(py); for x in v { l.append(does(x)?)?; } Ok(l) };
    let side = |s: &Side| -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("fen", &s.fen)?;
        d.set_item("threats", s.threats.clone())?;
        d.set_item("no_move", s.no_move)?;
        d.set_item("moves", list(&s.moves)?)?;
        Ok(d)
    };
    let d = PyDict::new(py);
    d.set_item("kind", &c.kind)?;
    d.set_item("fact", side(&c.fact)?)?;
    d.set_item("foil", side(&c.foil)?)?;
    d.set_item("key", does(&c.key)?)?;
    d.set_item("won_in", c.won_in)?;
    d.set_item("foil_move", match &c.foil_move { Some(x) => Some(does(x)?), None => None })?;
    d.set_item("same_way", list(&c.same_way)?)?;
    d.set_item("other_ways", list(&c.other_ways)?)?;
    d.set_item("rest", c.rest.clone())?;
    d.set_item("near_fact", c.near_fact)?;
    let near = PyList::empty(py);
    for n in &c.nearest {
        let e = PyDict::new(py);
        e.set_item("unit", &n.unit)?;
        e.set_item("to", &n.to)?;
        e.set_item("moves", n.moves)?;
        e.set_item("path", n.path.clone())?;
        e.set_item("first", &n.first)?;
        e.set_item("first_comes_to", &n.first_comes_to)?;
        near.append(e)?;
    }
    d.set_item("nearest", near)?;
    match &c.parting {
        Some(p) => {
            let e = PyDict::new(py);
            e.set_item("after", p.after.clone())?;
            e.set_item("not_there", p.not_there.clone())?;
            e.set_item("also", p.also.clone())?;
            e.set_item("lacks", p.lacks.clone())?;
            d.set_item("parting", e)?;
        }
        None => d.set_item("parting", py.None())?,
    }
    d.set_item("probes", c.probes)?;
    d.set_item("microseconds", c.microseconds)?;
    Ok(d)
}

/// THE THREE ENDS READ OFF EACH KING'S FRAME (`ends.rs`; SYSTEM_SPEC 9, 'DERIVED FACTS', (33)).
#[pyfunction]
#[pyo3(name = "ends", signature = (fen, follow=limits::ENDS_FOLLOW))]
fn py_ends<'py>(py: Python<'py>, fen: &str, follow: u32) -> PyResult<Bound<'py, PyDict>> {
    let e = ask::ends::ends(fen, ask::ends::Follow::Within(follow)).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    let sides = PyList::empty(py);
    for s in &e.sides {
        let x = PyDict::new(py);
        x.set_item("framed", &s.framed)?;
        x.set_item("king", &s.king)?;
        x.set_item("read", s.read)?;
        x.set_item("free", s.free)?;
        x.set_item("frame", s.frame.iter().map(|b| (b.place.clone(), b.free, b.why.clone(), b.by.clone())).collect::<Vec<_>>())?;
        let ls = PyList::empty(py);
        for l in &s.landings {
            let y = PyDict::new(py);
            y.set_item("unit", &l.unit)?;
            y.set_item("role", &l.role)?;
            y.set_item("at", &l.at)?;
            y.set_item("line", &l.line)?;
            y.set_item("far", l.far)?;
            y.set_item("now", l.now.clone())?;
            y.set_item("mate", l.mate)?;
            y.set_item("covers", l.covers.clone())?;
            y.set_item("needs", l.needs.iter().map(|n| (n.place.clone(), n.by.clone())).collect::<Vec<_>>())?;
            y.set_item("depth", l.depth)?;
            y.set_item("chance", l.chance)?;
            y.set_item("followed", l.followed)?;
            y.set_item("came_to", &l.came_to)?;
            y.set_item("reached", l.reached)?;
            y.set_item("answers", l.answers.iter().map(|r| (r.uci.clone(), r.how.clone(), r.then.clone())).collect::<Vec<_>>())?;
            ls.append(y)?;
        }
        x.set_item("landings", ls)?;
        x.set_item("movers", s.movers.clone())?;
        x.set_item("king_moves", s.king_moves)?;
        x.set_item("only_mover", s.only_mover.clone())?;
        x.set_item("open", s.open)?;
        x.set_item("ties", s.ties.iter().map(|t| (t.landing.clone(), t.keeps.clone(), t.lets_in.clone(), t.leaves_with_check.clone(), t.draws.clone(), t.reached)).collect::<Vec<_>>())?;
        sides.append(x)?;
    }
    d.set_item("sides", sides)?;
    Ok(d)
}

/// THE FACTS OF THE ENDS IN THE ONE TABLE (`facts.rs`; SYSTEM_SPEC 9, 'DERIVED FACTS', (38)).
#[pyfunction]
#[pyo3(name = "facts", signature = (fen, follow=limits::ENDS_FOLLOW, game=None))]
fn py_facts<'py>(py: Python<'py>, fen: &str, follow: u32, game: Option<String>) -> PyResult<Bound<'py, PyDict>> {
    use ask::facts::{facts_by, Base, Propose};
    // `game`: None, the chess reading of `ends.rs`; a name ("chess", "kingofthehill", ...), the reading through the game's own interface
    let base = game.map_or(Base::Chess, Base::Game);
    let f = py.allow_threads(|| facts_by(fen, &base, ask::ends::Follow::Within(follow), Propose::All)).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    let rows = PyList::empty(py);
    for r in &f.rows {
        let x = PyDict::new(py);
        x.set_item("name", &r.name)?;
        x.set_item("kind", &r.kind)?;
        x.set_item("side", r.side)?;
        x.set_item("args", r.args.clone())?;
        x.set_item("least", r.least)?;
        x.set_item("most", r.most)?;
        x.set_item("how", &r.how)?;
        x.set_item("by", &r.by)?;
        x.set_item("why_not", r.why_not.clone())?;
        x.set_item("depends_on", r.depends_on.clone())?;
        x.set_item("stands", r.stands)?;
        x.set_item("verified", r.verified)?;
        rows.append(x)?;
    }
    d.set_item("rows", rows)?;
    for (k, v) in [("wanted", f.wanted as u64), ("rounds", f.rounds), ("entries", f.entries as u64), ("base", f.base as u64), ("derived", f.derived as u64), ("material", f.material as u64), ("rejected", f.rejected as u64), ("left", f.left as u64)] { d.set_item(k, v)?; }
    d.set_item("microseconds", f.microseconds)?;
    Ok(d)
}

/// THE NEARBY POSITIONS ALONE (`foils.rs`, `nearby`; SYSTEM_SPEC 9, 'DERIVED FACTS', (52)): `kind` is `one_step` or `taken_off`.
#[pyfunction]
#[pyo3(name = "nearby", signature = (fen, kind="one_step"))]
fn py_nearby<'py>(py: Python<'py>, fen: &str, kind: &str) -> PyResult<Bound<'py, PyList>> {
    use ask::foils::{nearby, Nearby};
    let k = match kind { "one_step" => Nearby::OneStep, "taken_off" => Nearby::TakenOff, _ => return Err(PyValueError::new_err("no kind of nearby position: one_step, taken_off")) };
    let out = PyList::empty(py);
    for n in nearby(fen, k).map_err(PyValueError::new_err)? {
        let e = PyDict::new(py);
        e.set_item("fen", n.fen)?;
        e.set_item("unit", n.unit)?;
        e.set_item("to", n.to)?;
        e.set_item("ours", n.ours)?;
        e.set_item("far", n.far)?;
        out.append(e)?;
    }
    Ok(out)
}

/// THE FOILS OF A POSITION, MADE BY A PROGRAM (`foils.rs`; SYSTEM_SPEC 9, 'DERIVED FACTS', (25)): the other moves, and the positions one unit one
/// step away with the same question asked of each.
#[pyfunction]
#[pyo3(name = "foils", signature = (fen, fuse=limits::FRAME_GAME_FUSE, moves=limits::FRAME_PROOF_MOVES))]
fn py_foils<'py>(py: Python<'py>, fen: &str, fuse: u64, moves: u32) -> PyResult<Bound<'py, PyDict>> {
    use ask::foils::{foils, Expect, Nearby, Verdict};
    let f = py.allow_threads(|| foils(fen, fuse, moves, Nearby::OneStep, Verdict::Proof, Expect::Near)).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("won_in", f.won_in)?;
    d.set_item("key", f.key.clone())?;
    d.set_item("settled", f.settled)?;
    let ms = PyList::empty(py);
    for m in &f.moves {
        let e = PyDict::new(py);
        e.set_item("uci", &m.uci)?;
        e.set_item("comes_to", &m.comes_to)?;
        e.set_item("refused", m.refused)?;
        e.set_item("does", m.does)?;
        ms.append(e)?;
    }
    d.set_item("moves", ms)?;
    let ps = PyList::empty(py);
    for p in &f.positions {
        let e = PyDict::new(py);
        e.set_item("fen", &p.fen)?;
        e.set_item("unit", &p.unit)?;
        e.set_item("to", &p.to)?;
        e.set_item("ours", p.ours)?;
        e.set_item("won_in", p.won_in)?;
        e.set_item("settled", p.settled)?;
        e.set_item("turns", p.turns)?;
        e.set_item("far", p.far)?;
        ps.append(e)?;
    }
    d.set_item("positions", ps)?;
    d.set_item("asked", f.asked)?;
    d.set_item("probes", f.probes)?;
    d.set_item("microseconds", f.microseconds)?;
    Ok(d)
}

/// THE OTHER SIDE HOLDS, NEVER WON (`frame_hold.rs`; SYSTEM_SPEC 9, 'DERIVED FACTS', (27)). `replier`: a function from a position's text to
/// the reply to try first there (a teacher's; it orders the reading only), or None.
#[pyfunction]
#[pyo3(name = "holds", signature = (fen, their_goals=None, fuse=limits::FRAME_GAME_FUSE, replier=None))]
fn py_holds<'py>(py: Python<'py>, fen: &str, their_goals: Option<Vec<String>>, fuse: u64, replier: Option<Py<PyAny>>) -> PyResult<Bound<'py, PyDict>> {
    use ask::goals::{ByHand, Given, Goal, Goals, Setter};
    use shakmaty::{fen::Fen, EnPassantMode};
    let hand = ByHand.goals(&shakmaty::Chess::default());
    let theirs = their_goals.unwrap_or_else(|| hand.theirs.iter().map(Goal::text).collect());
    let setter = Given(Goals::parse(&["mate".to_string()], &theirs).map_err(PyValueError::new_err)?);
    let mut calls = 0u64;
    let mut ask = |pos: &shakmaty::Chess| -> Option<shakmaty::Move> {
        let cb = replier.as_ref()?;
        calls += 1;
        let text = Fen::from_position(pos.clone(), EnPassantMode::Legal).to_string();
        let u: Option<String> = Python::with_gil(|py| cb.call1(py, (text,)).ok().and_then(|x| x.extract::<Option<String>>(py).ok().flatten()));
        u.and_then(|u| rules::parse_uci(pos, &u).ok())
    };
    let (h, probes, micro) = py.allow_threads(|| ask::frame_hold::holds(fen, fuse, &setter, &mut ask)).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("holds", h.holds)?;
    d.set_item("broken", h.broken)?;
    d.set_item("fused", h.spent)?;
    d.set_item("verified", h.verified)?;
    d.set_item("ours", h.ours)?;
    d.set_item("theirs", h.theirs)?;
    d.set_item("answers", h.answers.clone())?;
    d.set_item("their_goals", theirs)?;
    d.set_item("probes", probes)?;
    d.set_item("asked_of_replier", calls)?;
    d.set_item("microseconds", micro)?;
    Ok(d)
}

/// THE STEPS CARRIED ACROSS THE MOVES PLAYED (`goals.rs`, `steps_after`; SYSTEM_SPEC 9, 'DERIVED FACTS', (28)).
#[pyfunction]
#[pyo3(name = "steps_after")]
fn py_steps_after(fen: &str, steps: Vec<String>, line: Vec<String>) -> PyResult<Vec<String>> {
    use shakmaty::{fen::Fen, CastlingMode};
    let root: shakmaty::Chess = fen.parse::<Fen>().map_err(|e| PyValueError::new_err(e.to_string()))?.into_position(CastlingMode::Standard).map_err(|e| PyValueError::new_err(e.to_string()))?;
    ask::goals::steps_after(&root, &steps, &line).map_err(PyValueError::new_err)
}

/// THE STEPS READ OFF A LINE (`goals.rs`, `steps_of_line`; SYSTEM_SPEC 9, 'DERIVED FACTS', (23)): the texts of the steps, to hand back as `steps`.
#[pyfunction]
#[pyo3(name = "steps_of_line")]
fn py_steps_of_line(fen: &str, line: Vec<String>) -> PyResult<Vec<String>> {
    use shakmaty::{fen::Fen, CastlingMode};
    let root: shakmaty::Chess = fen.parse::<Fen>().map_err(|e| PyValueError::new_err(e.to_string()))?.into_position(CastlingMode::Standard).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(ask::goals::steps_of_line(&root, &line).map_err(PyValueError::new_err)?.iter().map(ask::goals::Goal::text).collect())
}

/// THE OTHER SIDE'S GOAL AND ITS REFUTATION, THE GAME UNDER A FRAME for the side to move (`frame_game.rs`, SYSTEM_SPEC 9, 'DERIVED FACTS', (18)).
#[pyfunction]
#[pyo3(name = "frame_game", signature = (fen, fuse=limits::FRAME_GAME_FUSE, scope="meeting", threats=true, goals=None, their_goals=None, by="breadth", moves=limits::FRAME_PROOF_MOVES, steps=None, seconds=None, order="checks"))]
#[allow(clippy::too_many_arguments)]
fn py_frame_game<'py>(py: Python<'py>, fen: &str, fuse: u64, scope: &str, threats: bool, goals: Option<Vec<String>>, their_goals: Option<Vec<String>>, by: &str, moves: u32, steps: Option<Vec<String>>, seconds: Option<f64>, order: &str) -> PyResult<Bound<'py, PyDict>> {
    use ask::frame_game::{frame_game_within, Opening, Scope, Threats};
    let order = match order { "checks" => ask::frame_proof::Try::Checks, "progress" => ask::frame_proof::Try::Progress, x => return Err(PyValueError::new_err(format!("order is `checks` or `progress`, not `{x}`"))) };
    let opening = match by { "breadth" => Opening::Breadth, "proof" => Opening::Proof, "hold" => Opening::Hold, x => return Err(PyValueError::new_err(format!("by is `breadth`, `proof` or `hold`, not `{x}`"))) };
    use ask::goals::{ByHand, Given, Goal, Goals, Setter};
    // the goals: by hand where none are given; a list given (a person's, later a learned setter's) comes through `Given`
    let setter: Box<dyn Setter + Send + Sync> = if goals.is_none() && their_goals.is_none() && steps.is_none() { Box::new(ByHand) } else {
        let hand = ByHand.goals(&shakmaty::Chess::default());
        let ours = goals.unwrap_or_else(|| hand.ours.iter().map(Goal::text).collect());
        let theirs = their_goals.unwrap_or_else(|| hand.theirs.iter().map(Goal::text).collect());
        Box::new(Given(Goals::parse(&ours, &theirs).and_then(|g| g.with_steps(&steps.unwrap_or_default())).map_err(PyValueError::new_err)?))
    };
    let sc = match scope { "meeting" => Scope::Meeting, "every" => Scope::Every, x => return Err(PyValueError::new_err(format!("scope is `meeting` or `every`, not `{x}`"))) };
    let th = if threats { Threats::Asked } else { Threats::Not };
    let g = py.allow_threads(|| frame_game_within(fen, fuse, sc, th, setter.as_ref(), opening, moves, seconds, order)).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("threats", g.threats.clone())?;
    let moves = PyList::empty(py);
    for m in &g.moves {
        let x = PyDict::new(py);
        x.set_item("uci", &m.uci)?;
        x.set_item("meets", m.meets.clone())?;
        x.set_item("comes_to", &m.comes_to)?;
        moves.append(x)?;
    }
    d.set_item("moves", moves)?;
    d.set_item("chosen", g.chosen.clone())?;
    let replies = PyList::empty(py);
    for r in &g.replies {
        let x = PyDict::new(py);
        x.set_item("threats", r.threats.clone())?;
        x.set_item("replies", r.replies.clone())?;
        x.set_item("answers", r.answers.clone())?;
        x.set_item("comes_to", r.comes_to.clone())?;
        replies.append(x)?;
    }
    d.set_item("replies", replies)?;
    d.set_item("won_in", g.won_in)?;
    d.set_item("by", g.by.clone())?;
    d.set_item("setter", &g.setter)?;
    d.set_item("opening", &g.opening)?;
    d.set_item("refuted", g.refuted.clone())?;
    d.set_item("refuted_why", &g.refuted_why)?;
    d.set_item("never", g.never)?;
    d.set_item("steps", g.steps.clone())?;
    d.set_item("ours", g.ours.clone())?;
    d.set_item("their_goals", g.theirs.clone())?;
    d.set_item("held", g.held)?;
    d.set_item("line", g.line.clone())?;
    d.set_item("verified", g.verified)?;
    d.set_item("scope", g.scope.clone())?;
    d.set_item("positions", g.positions)?;
    d.set_item("states", g.states)?;
    // the count of the questions under by="proof": for each step (times the children were made; positions of ours opened, their children;
    // positions of theirs opened, their children), and the positions asked afresh by the question that asked
    d.set_item("census_steps", g.census.0.iter().map(|r| r.to_vec()).collect::<Vec<_>>())?;
    d.set_item("census_asked", g.census.1.clone())?;
    d.set_item("census_boards", g.census.2.iter().map(|r| r.to_vec()).collect::<Vec<_>>())?;
    d.set_item("fused", g.fused)?;
    let w = PyDict::new(py);
    for (k, r, c) in &g.work { w.set_item(k, (*r, *c))?; }
    d.set_item("work", w)?;
    d.set_item("entries", g.entries)?;
    d.set_item("microseconds", g.microseconds)?;
    Ok(d)
}

/// THE FORCED LINE AND THE WALK UNDER A FRAME for the side to move (`walk.rs`, SYSTEM_SPEC 9, 'DERIVED FACTS', (17)).
#[pyfunction]
#[pyo3(name = "forced_line", signature = (fen, fuse=limits::FORCED_LINE_FUSE))]
fn py_forced_line<'py>(py: Python<'py>, fen: &str, fuse: u64) -> PyResult<Bound<'py, PyDict>> {
    let l = py.allow_threads(|| ask::walk::forced_line(fen, fuse)).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("won", l.won)?;
    d.set_item("moves", l.moves.clone())?;
    d.set_item("walk_from", l.walk_from)?;
    d.set_item("blow", l.blow.clone())?;
    d.set_item("unmet", l.unmet.clone())?;
    d.set_item("scope", l.scope.clone())?;
    d.set_item("verified", l.verified)?;
    d.set_item("positions", l.positions)?;
    d.set_item("fused", l.fused)?;
    let w = PyDict::new(py);
    for (k, r, c) in &l.work { w.set_item(k, (*r, *c))?; }
    d.set_item("work", w)?;
    d.set_item("entries", l.entries)?;
    d.set_item("microseconds", l.microseconds)?;
    let along = PyList::empty(py);
    for a in &l.along {
        let x = PyDict::new(py);
        x.set_item("ply", a.ply)?;
        x.set_item("by", &a.by)?;
        x.set_item("options", a.options)?;
        x.set_item("check", a.check)?;
        let w = PyDict::new(py);
        for (k, r, c) in &a.work { w.set_item(k, (*r, *c))?; }
        x.set_item("work", w)?;
        x.set_item("read", a.read.clone())?;
        x.set_item("cut", a.cut.clone())?;
        along.append(x)?;
    }
    d.set_item("along", along)?;
    Ok(d)
}

#[pymodule]
fn cs_threats(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(exchange_gain, m)?)?;
    m.add_function(wrap_pyfunction!(stake_of, m)?)?;
    m.add_function(wrap_pyfunction!(king_squares, m)?)?;
    m.add_function(wrap_pyfunction!(no_move, m)?)?;
    m.add_function(wrap_pyfunction!(lowest_order, m)?)?;
    m.add_function(wrap_pyfunction!(most_at_stake, m)?)?;
    m.add_function(wrap_pyfunction!(lambda_threats, m)?)?;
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
    m.add_function(wrap_pyfunction!(py_ask, m)?)?;
    m.add_function(wrap_pyfunction!(py_ask_game, m)?)?;
    m.add_function(wrap_pyfunction!(py_forced_line, m)?)?;
    m.add_function(wrap_pyfunction!(py_frame_game, m)?)?;
    m.add_function(wrap_pyfunction!(py_steps_of_line, m)?)?;
    m.add_function(wrap_pyfunction!(py_steps_after, m)?)?;
    m.add_function(wrap_pyfunction!(py_contrast, m)?)?;
    m.add_function(wrap_pyfunction!(py_holds, m)?)?;
    m.add_function(wrap_pyfunction!(py_ends, m)?)?;
    m.add_function(wrap_pyfunction!(py_facts, m)?)?;
    m.add_function(wrap_pyfunction!(py_foils, m)?)?;
    m.add_function(wrap_pyfunction!(py_nearby, m)?)?;
    m.add("FORCED_LINE_FUSE", limits::FORCED_LINE_FUSE)?;
    m.add("FRAME_GAME_FUSE", limits::FRAME_GAME_FUSE)?;
    m.add("ENDS_FOLLOW", limits::ENDS_FOLLOW)?;
    m.add("FRAME_PROOF_MOVES", limits::FRAME_PROOF_MOVES)?;
    m.add("ASK_BUDGET", limits::ASK_BUDGET)?;
    m.add("TAKINGS_FUSE", limits::TAKINGS_FUSE)?;
    m.add("FUSE_POSITIONS", limits::FUSE_POSITIONS)?;
    m.add("MAX_ORDER", limits::max_order())?;
    m.add("MATE", limits::MATE)?;
    m.add("FLOORS", limits::FLOORS.to_vec())?;
    m.add("DRAW_MATE_ORDER", limits::draw_mate_order())?;
    m.add("DRAW_ORDER", limits::draw_order())?;
    m.add("NO_MOVE_FREE_MOST", limits::no_move_free_most())?;
    Ok(())
}
