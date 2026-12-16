//! PLAN 81 piece 6, first form: THE STUDENT AS A PLAYER, ALONE (SYSTEM_SPEC 9, THE WHOLE CYCLE; Kaveh 2026-12-14: "we need in this branch a wake cycle that learns
//! from this and then plays with it"). NO SEARCH and nothing of the engine's reasoning: at a state the player reads which kept facts mark each legal move and plays
//! the move of the greatest sum of weights; equal sums are settled by a hash of a salt and the move. With no fact it plays at random. This is the wake of the first
//! whole cycle only: it says how the facts play BY THEMSELVES. The kept facts as a prior inside the engine's own decision is another piece, not built here.
//! Game-free.
//! INTERFACE.
//!   THE BONE `Mover` (PLAN 85; the table is at the head of `cycle/mod.rs`): `Mover::seat(kit) -> Box<dyn Seat>` what one thread plays with;
//!       `Seat::choose(state, moves, salt) -> usize` an index among `moves`.
//!   The kind built: `Player::new(bodies, fitted reader, fuse, definitions) -> Result<Player, String>`: the kept facts read by a fitted reader, alone. It REFUSES a
//!       reader that may not play (`Fitted::may_play`: the decision is interpretable and reads no network).
//!   `play(kit, [first, second], seed, random_plies, most_plies) -> Played`: one game from the game's start; the first `random_plies` moves are drawn by a hash of
//!       the seed; role `r` is played by `players[r]`. It gives every state met where a player chose (after the random moves), and the outcome if the rules ended it.
//! Called by the harness.
use std::sync::Arc;

use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::Lit;
use cs_rep::matcher::FactIndex;

use super::corpus::{Decision, Kit};
use super::fnv;
use super::pattern::{holds, Definition, RowMaker};
use super::student::{Fitted, Seen};

/// THE BONE `MOVER`. The question: which move do we play? A kind is asked for a SEAT on a kit (what one thread plays with), and the seat chooses.
/// TO ADD A KIND (the reader with a search at its leaf): write a struct, `impl Mover`, and a seat.
pub trait Mover<G: Game + Placed>: Send + Sync {
    fn name(&self) -> String;
    fn seat<'k>(&'k self, kit: &'k Kit<G>) -> Box<dyn Seat<G> + 'k>;
}
pub trait Seat<G: Game> {
    /// The move chosen at `state`, an index among `moves`. `salt` settles equal choices.
    fn choose(&self, state: &G::State, moves: &[G::Move], salt: u64) -> usize;
}

/// KIND OF MOVER: THE KEPT FACTS READ BY A FITTED READER, ALONE (no search).
pub struct Player { pub bodies: Vec<Vec<Lit>>, pub read: Arc<dyn Fitted>, union: Vec<Lit>, fuse: u64, defs: Vec<Definition> }

impl Player {
    pub fn new(bodies: Vec<Vec<Lit>>, read: Arc<dyn Fitted>, fuse: u64, defs: Vec<Definition>) -> Result<Player, String> {
        if !read.may_play() { return Err("this kind of reader may not play: a decision reads only what a person can read (SYSTEM_SPEC 9, the bones)".into()); }
        let union = bodies.iter().flatten().cloned().collect();
        Ok(Player { bodies, read, union, fuse, defs })
    }
}
impl<G: Game + Placed> Mover<G> for Player {
    fn name(&self) -> String { format!("the {} kept facts read alone", self.bodies.len()) }
    fn seat<'k>(&'k self, kit: &'k Kit<G>) -> Box<dyn Seat<G> + 'k> { Box::new(PlayerSeat { player: self, maker: RowMaker::new(kit, Some(&self.union), &self.defs, self.fuse) }) }
}
struct PlayerSeat<'k, G: Game + Placed> { player: &'k Player, maker: RowMaker<'k, G> }
impl<G: Game + Placed> Seat<G> for PlayerSeat<'_, G> {
    fn choose(&self, state: &G::State, moves: &[G::Move], salt: u64) -> usize {
        let p = self.player;
        let hash = |i: usize| { let mut b = salt.to_le_bytes().to_vec(); b.extend((i as u32).to_le_bytes()); fnv(&b) };
        if p.bodies.is_empty() { return (0..moves.len()).min_by_key(|i| hash(*i)).unwrap_or(0); }
        let d = Decision::new(state.clone(), moves.to_vec(), None, 0, 0, 0);
        let mut at = self.maker.at(&d);
        let mut cut = 0;
        // the kept facts that mark each option, then the reader's score of each
        let marks: Vec<Vec<u16>> = (0..moves.len()).map(|i| { let idx = FactIndex::from_facts(self.maker.option(&mut at, &d, i)); (0..p.bodies.len()).filter(|f| holds(&p.bodies[*f], &idx, p.fuse, &mut cut)).map(|f| f as u16).collect() }).collect();
        let s = p.read.scores(&marks.iter().map(|m| Seen { facts: m, bound: &[] }).collect::<Vec<_>>());
        let mut best = (f64::MIN, u64::MAX, 0usize);
        for i in 0..moves.len() { let h = hash(i); if s[i] > best.0 || (s[i] == best.0 && h < best.1) { best = (s[i], h, i); } }
        best.2
    }
}

/// One game played: the states at which a player chose, the outcome by the rules (None where the game was stopped at `most_plies`), the last state, the plies.
pub struct Played<G: Game> { pub met: Vec<G::State>, pub outcome: Option<Vec<i64>>, pub last: G::State, pub plies: usize }

pub fn play<G: Game + Placed>(kit: &Kit<G>, players: [&dyn Mover<G>; 2], seed: u64, random_plies: usize, most_plies: usize) -> Played<G> {
    let g = &kit.game;
    let seats = [players[0].seat(kit), players[1].seat(kit)];
    let mut s = g.initial();
    let mut met = vec![];
    let mut plies = 0;
    loop {
        if let Some(o) = g.outcome(&s) { return Played { met, outcome: Some(o), last: s, plies }; }
        if plies >= most_plies { return Played { met, outcome: None, last: s, plies }; }
        let moves = g.moves(&s);
        let salt = fnv(&[seed.to_le_bytes(), (plies as u64).to_le_bytes()].concat());
        let i = if plies < random_plies { (0..moves.len()).min_by_key(|i| fnv(&[salt.to_le_bytes(), (*i as u64).to_le_bytes()].concat())).unwrap_or(0) } else {
            met.push(s.clone());
            let r = g.turn(&s).min(1);
            seats[r].choose(&s, &moves, salt)
        };
        s = g.apply(&s, &moves[i]);
        plies += 1;
    }
}
