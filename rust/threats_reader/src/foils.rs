//! THE FOILS MADE BY A PROGRAM (stage P; SYSTEM_SPEC 9, the bullet "DERIVED FACTS", (25); docs/ANALYST_PLAN.md, the note of 2026-12-24 "THE FOILS
//! MADE"; Kaveh: "what is the contrast question that the human would likely want to ask? That is what we're looking for", then "go on to step
//! 2"). A child of `ask.rs`, beside `contrast.rs`, which answers ONE contrast once its foil is given. This piece GIVES the foils; which of them
//! a person would ask is the next piece (the ranking) and is not here.
//!
//! WHAT IT IS. For a position (the fact), the things a person might have expected in its place:
//!   MOVES: every other move of ours there, with what the game under a frame says it comes to and whether it was REFUSED (not held, with the
//!     reason). A refused move that looked right is "why not that move". (Where a move mates at once the game opens no other, and none is given.)
//!   POSITIONS (the door `Nearby`): the positions ONE UNIT ONE STEP AWAY, the same side to move: a unit of either side set on a free place it
//!     reaches by one move of its kind as the board stands (a pawn one place along its file, either way), kept where the rules allow the
//!     position and the game is not over there. Each is ASKED THE SAME QUESTION AS THE FACT (the door `Verdict`): is it won. A position where
//!     the answer TURNS (won here and no win found there, or the other way) is "why here and not there". TRACED on the first run (2026-12-24):
//!     a position that is not won is almost never SETTLED so (to rule out a win within n moves costs every move of ours at every turn; 13 of
//!     22 met the fuse), so a turn is said with `settled` beside it, and "no win found" is never worded as a draw. The caller may have the
//!     turned positions looked at by a judge from outside (the outside program, a measurement; `experiments/explain/foils.py`).
//! INTERFACE (written before the body; who calls: `lib.rs`, the Python door `cs_threats.foils`; `experiments/explain/foils.py`).
//!   `foils(fen, fuse, moves, nearby, verdict, expect) -> Result<Foils, String>`
//!     `Foils { won_in, key, moves: Vec<MoveFoil>, positions: Vec<PositionFoil>, asked, probes, microseconds }`
//!     `MoveFoil { uci, comes_to, refused, does }`; `PositionFoil { fen, unit, to, ours, won_in, settled, turns, far }`; both lists in THE ORDER
//!     `nearby`: THE DOOR `Nearby { OneStep, TakenOff }`. `TakenOff` (stage AO, 2026-12-25): a unit taken off, never a king; given by `nearby(fen, kind)`,
//!       the positions alone with nothing asked of them, for a caller with its own question; `foils` itself asks `OneStep` as before. Two units
//!       moved, the other side to move: not built.
//!     `verdict`: THE DOOR `Verdict { Proof }`: the goal mate (and the hand setter's gain) proven by proof number within `moves` own moves and
//!       `fuse` probes (`frame_proof.rs`): won in n; not won (the search ended); not settled (the fuse met), which is NOT a draw and is said.
//!   The positions are asked on every core at once (each its own table; nothing is shared).
//!   THE ORDER (stage Q, 2026-12-24; SYSTEM_SPEC 9, 'DERIVED FACTS', (26); THE DOOR `Expect { Near }`): which foil a person would ask first is
//!     how much they EXPECTED it with what the engine says of it. `Near` stands in for the expecting WITH NO MODEL OF PEOPLE AND NO DATA, by two
//!     plain orders and no weight: of the moves, those refused first, among them those that DO something about what stands (a threat met, a
//!     refusal lifted: they looked right), then as made; of the positions, those where the answer turns first, among them the SMALLEST change
//!     (the fewest places the unit was moved), then as made. A kind that asks a model of human moves is not built: there is nobody's data yet.
//! NOT IN IT, said: the replies of the other side as foils (`contrast.rs` does not answer one); a position near in another sense
//! (the same structure on another file).
use super::contrast::Foil;
use super::frame_game::{frame_game_by, Opening, Scope, Threats};
use super::goals::ByHand;
use super::*;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Nearby { #[default] OneStep, /** a unit taken off the board, never a king (stage AO, 2026-12-25) */ TakenOff }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Verdict { #[default] Proof }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Expect { #[default] Near }

#[derive(Clone, Debug)]
pub struct MoveFoil { pub uci: String, pub comes_to: String, pub refused: bool, /** how many things it does about what stands against us (threats met, refusals lifted) */ pub does: usize }

#[derive(Clone, Debug)]
pub struct PositionFoil { pub fen: String, /** the place the unit stands on in the fact, and where it stands in the foil */ pub unit: String, pub to: String, /** a unit of the side to move */ pub ours: bool, pub won_in: Option<u32>, /** false: the fuse was met there, nothing is said */ pub settled: bool, /** won on one side and not found won on the other; read with `settled`: where the fuse was met "not won" is only "no win found" */ pub turns: bool, /** how many places the unit was moved (the larger of files and ranks) */ pub far: u32 }

#[derive(Clone, Debug, Default)]
pub struct Foils { pub won_in: Option<u32>, /** the move the proof takes at the fact, else the game's */ pub key: Option<String>, /** false: the fuse was met at the fact */ pub settled: bool, pub moves: Vec<MoveFoil>, pub positions: Vec<PositionFoil>, pub asked: usize, pub probes: u64, pub microseconds: f64 }

impl PositionFoil {
    /// The foil as `contrast.rs` takes it.
    pub fn foil(&self) -> Foil { Foil::Position(self.fen.clone()) }
}

/// The free places a unit reaches by one move of its kind as the board stands; a pawn one place along its file, either way.
fn places(b: &Board, from: Square, p: shakmaty::Piece) -> Vec<Square> {
    if p.role == Role::Pawn {
        return [from.offset(8), from.offset(-8)].into_iter().flatten().filter(|t| !matches!(t.rank(), Rank::First | Rank::Eighth) && b.piece_at(*t).is_none()).collect();
    }
    (attacks::attacks(from, p, b.occupied()) & !b.occupied()).into_iter().collect()
}

/// THE POSITIONS ONE UNIT ONE STEP AWAY (the head): the position, the unit's place, its new place, whether it is ours.
fn one_step(pos: &Chess) -> Vec<(Chess, Square, Square, bool)> {
    let mut out = vec![];
    for from in pos.board().occupied() {
        let Some(p) = pos.board().piece_at(from) else { continue };
        for to in places(pos.board(), from, p) {
            let mut s = pos.clone().into_setup(EnPassantMode::Always);
            s.board.remove_piece_at(from);
            s.board.set_piece_at(to, p);
            s.ep_square = None;
            let Ok(q) = crate::rules::position_of(s) else { continue };
            // a king set beside the other king, or the side not to move left in check, is refused by the rules; a game that is over is left out
            if q.board().kings().count() != 2 || q.legal_moves().is_empty() || (q.board().attacks_to(q.board().king_of(!q.turn()).expect("a king"), q.turn(), q.board().occupied()) & q.board().by_color(q.turn())).any() { continue; }
            out.push((q, from, to, p.color == pos.turn()));
        }
    }
    out
}

/// THE POSITIONS ONE UNIT TAKEN OFF (the door `Nearby::TakenOff`, stage AO): every unit but a king, of either side; kept under the same
/// rule as `one_step`. The place it stood on is given twice (it goes nowhere).
fn taken_off(pos: &Chess) -> Vec<(Chess, Square, Square, bool)> {
    let mut out = vec![];
    for from in pos.board().occupied() {
        let Some(p) = pos.board().piece_at(from) else { continue };
        if p.role == Role::King { continue; }
        let mut s = pos.clone().into_setup(EnPassantMode::Always);
        s.board.remove_piece_at(from);
        s.ep_square = None;
        let Ok(q) = crate::rules::position_of(s) else { continue };
        if q.board().kings().count() != 2 || q.legal_moves().is_empty() || (q.board().attacks_to(q.board().king_of(!q.turn()).expect("a king"), q.turn(), q.board().occupied()) & q.board().by_color(q.turn())).any() { continue; }
        out.push((q, from, from, p.color == pos.turn()));
    }
    out
}

/// One position near the fact: its text, the place the unit stood on, where it stands now (None: taken off), whether it is a unit of the
/// side to move, how many places it was moved.
#[derive(Clone, Debug)]
pub struct Near { pub fen: String, pub unit: String, pub to: Option<String>, pub ours: bool, pub far: u32 }

/// THE NEARBY POSITIONS ALONE, NOTHING ASKED OF THEM (stage AO; SYSTEM_SPEC 9, 'DERIVED FACTS', (52)): the door `Nearby` given to a caller
/// that asks its own question of each (`catspace/engine/hinges.py`, through `cs_threats.nearby`). The same side to move in every one.
pub fn nearby(fen: &str, kind: Nearby) -> Result<Vec<Near>, String> {
    let pos = parse_fen(fen)?;
    let got = match kind { Nearby::OneStep => one_step(&pos), Nearby::TakenOff => taken_off(&pos) };
    Ok(got.iter().map(|(q, from, to, ours)| Near { fen: text(q), unit: from.to_string(), to: (from != to).then(|| to.to_string()), ours: *ours,
        far: (u32::from(from.file()).abs_diff(u32::from(to.file()))).max(u32::from(from.rank()).abs_diff(u32::from(to.rank()))) }).collect())
}

fn text(pos: &Chess) -> String { Fen::from_position(pos.clone(), EnPassantMode::Legal).to_string() }

/// The door `Verdict::Proof`: own moves to the win, whether the search settled it, the move taken, the probes.
fn asked(fen: &str, fuse: u64, moves: u32) -> Result<(Option<u32>, bool, Option<String>, u64), String> {
    let g = frame_game_by(fen, fuse, Scope::Every, Threats::Asked, &ByHand, Opening::Proof, moves)?;
    Ok((g.won_in, g.won_in.is_some() || !g.fused, g.chosen, g.positions))
}

/// THE FOILS OF A POSITION (see the head).
pub fn foils(fen: &str, fuse: u64, moves: u32, _nearby: Nearby, _verdict: Verdict, _expect: Expect) -> Result<Foils, String> {
    let t0 = Instant::now();
    let pos = parse_fen(fen)?;
    let (won_in, settled, taken, mut probes) = asked(fen, fuse, moves)?;
    let game = frame_game_by(fen, fuse, Scope::Every, Threats::Asked, &ByHand, Opening::Breadth, moves)?;
    probes += game.positions;
    let key = taken.or(game.chosen.clone());
    let mut out = Foils { won_in, settled, key: key.clone(), ..Default::default() };
    let no = super::contrast::refused(&pos);
    out.moves = game.moves.iter().filter(|m| Some(&m.uci) != key.as_ref()).map(|m| {
        let lifted = parse_uci(&pos, &m.uci).map_or(0, |x| super::contrast::lifts(&pos, &x, &no).len());
        MoveFoil { uci: m.uci.clone(), comes_to: m.comes_to.clone(), refused: m.comes_to.starts_with("not held"), does: m.meets.len() + lifted }
    }).collect();
    let near = one_step(&pos);
    out.asked = near.len();
    let answers: Vec<Result<(PositionFoil, u64), String>> = near.par_iter().map(|(q, from, to, ours)| {
        let f = text(q);
        let (w, s, _, n) = asked(&f, fuse, moves)?;
        Ok((PositionFoil { fen: f, unit: from.to_string(), to: to.to_string(), ours: *ours, won_in: w, settled: s, turns: w.is_some() != won_in.is_some(), far: (u32::from(from.file()).abs_diff(u32::from(to.file()))).max(u32::from(from.rank()).abs_diff(u32::from(to.rank()))) }, n))
    }).collect();
    for a in answers { let (p, n) = a?; probes += n; out.positions.push(p); }
    // THE ORDER (the head, `Expect::Near`); both sorts keep the order made among equals
    out.moves.sort_by_key(|m| (!m.refused, m.does == 0));
    out.positions.sort_by_key(|p| (!p.turns, p.far));
    out.probes = probes;
    out.microseconds = t0.elapsed().as_secs_f64() * 1e6;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nearby_positions_alone_one_step_and_a_unit_taken_off() {
        let fen = "8/8/7B/8/7K/1B6/pp6/bk6 w - - 0 4";
        let step = nearby(fen, Nearby::OneStep).expect("a position");
        assert!(!step.is_empty() && step.iter().all(|n| n.to.is_some() && n.far >= 1));
        let off = nearby(fen, Nearby::TakenOff).expect("a position");
        // five units that are not kings; one taken off leaves a position the rules allow or it is left out
        assert!(!off.is_empty() && off.len() <= 5 && off.iter().all(|n| n.to.is_none() && n.far == 0));
        assert!(off.iter().all(|n| n.fen.split(' ').nth(1) == Some("w")));
    }

    #[test]
    fn the_positions_one_unit_one_step_away_are_allowed_by_the_rules_and_differ_in_one_unit() {
        let pos = parse_fen("8/8/7B/8/7K/1B6/pp6/bk6 w - - 0 4").expect("a position");
        let near = one_step(&pos);
        println!("OBS foils, the rook puzzle with the king on h4: {} positions one unit one step away", near.len());
        assert!(near.len() >= 15);
        for (q, from, to, _) in &near {
            assert_eq!(q.turn(), pos.turn());
            assert!(q.board().piece_at(*from).is_none() && q.board().piece_at(*to) == pos.board().piece_at(*from));
            assert_eq!((q.board().occupied() ^ pos.board().occupied()).count(), 2);
        }
        // the king set on h5 is one; the black king is never set beside ours, and the bishop in the corner has no free place
        assert!(near.iter().any(|(_, f, t, ours)| (*f, *t, *ours) == (Square::H4, Square::H5, true)));
        assert!(!near.iter().any(|(_, f, _, _)| *f == Square::A1));
    }

    #[test]
    fn the_king_two_steps_from_the_diagonal_is_among_the_foils_of_the_king_one_step_from_it_and_the_answer_turns_there() {
        // the king on g6 wins by Kg5; set on h7 (one step away) it does not: the foil a person asked by hand
        let f = foils("8/8/6KB/8/8/1B6/pp6/bk6 w - - 0 4", 3000, 8, Nearby::OneStep, Verdict::Proof, Expect::Near).expect("foils");
        let turned: Vec<(&str, &str, bool)> = f.positions.iter().filter(|p| p.turns).map(|p| (p.unit.as_str(), p.to.as_str(), p.ours)).collect();
        println!("OBS foils, the king on g6: won in {:?} by {:?}; {} moves as foils, {} refused; {} positions asked, {} turn: {:?}; not settled {}; {} probes, {:.1} s", f.won_in, f.key, f.moves.len(), f.moves.iter().filter(|m| m.refused).count(), f.asked, turned.len(), turned, f.positions.iter().filter(|p| !p.settled).count(), f.probes, f.microseconds / 1e6);
        assert!(f.won_in.is_some() && f.key.as_deref() == Some("g6g5"));
        assert!(f.moves.iter().any(|m| m.uci == "g6h7" && m.refused));
        let h7 = f.positions.iter().find(|p| p.unit == "g6" && p.to == "h7").expect("the king set on h7");
        assert!(h7.won_in.is_none(), "the king on h7 does not win");
        // set on h5, still one step from g5, it wins as before
        assert!(f.positions.iter().find(|p| p.unit == "g6" && p.to == "h5").is_some_and(|p| p.won_in.is_some()));
        // the order: every turn before every position that does not turn, the smallest change first; a refused move before one that is not
        let first_still = f.positions.iter().position(|p| !p.turns).unwrap_or(f.positions.len());
        assert!(f.positions[..first_still].iter().all(|p| p.turns) && f.positions[first_still..].iter().all(|p| !p.turns));
        assert!(f.positions[..first_still].windows(2).all(|w| w[0].far <= w[1].far) && f.positions[0].far == 1);
        assert!(f.moves.windows(2).all(|w| w[0].refused >= w[1].refused));
    }
}
