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
//!   `foils(fen, fuse, moves, nearby, verdict) -> Result<Foils, String>`
//!     `Foils { won_in, key, moves: Vec<MoveFoil>, positions: Vec<PositionFoil>, asked, probes, microseconds }`
//!     `MoveFoil { uci, comes_to, refused }`; `PositionFoil { fen, unit, to, ours, won_in, settled, turns }`
//!     `nearby`: THE DOOR `Nearby { OneStep }`. Two units moved, a unit taken off, the other side to move: not built.
//!     `verdict`: THE DOOR `Verdict { Proof }`: the goal mate (and the hand setter's gain) proven by proof number within `moves` own moves and
//!       `fuse` probes (`frame_proof.rs`): won in n; not won (the search ended); not settled (the fuse met), which is NOT a draw and is said.
//!   The positions are asked on every core at once (each its own table; nothing is shared).
//! NOT IN IT, said: the replies of the other side as foils (`contrast.rs` does not answer one); the ranking; a position near in another sense
//! (the same structure on another file).
use super::contrast::Foil;
use super::frame_game::{frame_game_by, Opening, Scope, Threats};
use super::goals::ByHand;
use super::*;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Nearby { #[default] OneStep }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Verdict { #[default] Proof }

#[derive(Clone, Debug)]
pub struct MoveFoil { pub uci: String, pub comes_to: String, pub refused: bool }

#[derive(Clone, Debug)]
pub struct PositionFoil { pub fen: String, /** the place the unit stands on in the fact, and where it stands in the foil */ pub unit: String, pub to: String, /** a unit of the side to move */ pub ours: bool, pub won_in: Option<u32>, /** false: the fuse was met there, nothing is said */ pub settled: bool, /** won on one side and not found won on the other; read with `settled`: where the fuse was met "not won" is only "no win found" */ pub turns: bool }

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

fn text(pos: &Chess) -> String { Fen::from_position(pos.clone(), EnPassantMode::Legal).to_string() }

/// The door `Verdict::Proof`: own moves to the win, whether the search settled it, the move taken, the probes.
fn asked(fen: &str, fuse: u64, moves: u32) -> Result<(Option<u32>, bool, Option<String>, u64), String> {
    let g = frame_game_by(fen, fuse, Scope::Every, Threats::Asked, &ByHand, Opening::Proof, moves)?;
    Ok((g.won_in, g.won_in.is_some() || !g.fused, g.chosen, g.positions))
}

/// THE FOILS OF A POSITION (see the head).
pub fn foils(fen: &str, fuse: u64, moves: u32, _nearby: Nearby, _verdict: Verdict) -> Result<Foils, String> {
    let t0 = Instant::now();
    let pos = parse_fen(fen)?;
    let (won_in, settled, taken, mut probes) = asked(fen, fuse, moves)?;
    let game = frame_game_by(fen, fuse, Scope::Every, Threats::Asked, &ByHand, Opening::Breadth, moves)?;
    probes += game.positions;
    let key = taken.or(game.chosen.clone());
    let mut out = Foils { won_in, settled, key: key.clone(), ..Default::default() };
    out.moves = game.moves.iter().filter(|m| Some(&m.uci) != key.as_ref()).map(|m| MoveFoil { uci: m.uci.clone(), comes_to: m.comes_to.clone(), refused: m.comes_to.starts_with("not held") }).collect();
    let near = one_step(&pos);
    out.asked = near.len();
    let answers: Vec<Result<(PositionFoil, u64), String>> = near.par_iter().map(|(q, from, to, ours)| {
        let f = text(q);
        let (w, s, _, n) = asked(&f, fuse, moves)?;
        Ok((PositionFoil { fen: f, unit: from.to_string(), to: to.to_string(), ours: *ours, won_in: w, settled: s, turns: w.is_some() != won_in.is_some() }, n))
    }).collect();
    for a in answers { let (p, n) = a?; probes += n; out.positions.push(p); }
    out.probes = probes;
    out.microseconds = t0.elapsed().as_secs_f64() * 1e6;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let f = foils("8/8/6KB/8/8/1B6/pp6/bk6 w - - 0 4", 3000, 8, Nearby::OneStep, Verdict::Proof).expect("foils");
        let turned: Vec<(&str, &str, bool)> = f.positions.iter().filter(|p| p.turns).map(|p| (p.unit.as_str(), p.to.as_str(), p.ours)).collect();
        println!("OBS foils, the king on g6: won in {:?} by {:?}; {} moves as foils, {} refused; {} positions asked, {} turn: {:?}; not settled {}; {} probes, {:.1} s", f.won_in, f.key, f.moves.len(), f.moves.iter().filter(|m| m.refused).count(), f.asked, turned.len(), turned, f.positions.iter().filter(|p| !p.settled).count(), f.probes, f.microseconds / 1e6);
        assert!(f.won_in.is_some() && f.key.as_deref() == Some("g6g5"));
        assert!(f.moves.iter().any(|m| m.uci == "g6h7" && m.refused));
        let h7 = f.positions.iter().find(|p| p.unit == "g6" && p.to == "h7").expect("the king set on h7");
        assert!(h7.won_in.is_none(), "the king on h7 does not win");
        // set on h5, still one step from g5, it wins as before
        assert!(f.positions.iter().find(|p| p.unit == "g6" && p.to == "h5").is_some_and(|p| p.won_in.is_some()));
    }
}
