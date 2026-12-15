//! PLAN 81 piece 6, first form: THE STUDENT AS A PLAYER, ALONE (SYSTEM_SPEC 9, THE WHOLE CYCLE; Kaveh 2026-12-14: "we need in this branch a wake cycle that learns
//! from this and then plays with it"). NO SEARCH and nothing of the engine's reasoning: at a state the player reads which kept facts mark each legal move and plays
//! the move of the greatest sum of weights; equal sums are settled by a hash of a salt and the move. With no fact it plays at random. This is the wake of the first
//! whole cycle only: it says how the facts play BY THEMSELVES. The kept facts as a prior inside the engine's own decision is another piece, not built here.
//! Game-free.
//! INTERFACE.
//!   `Player::new(bodies, weights, fuse, definitions)`; `Player::maker(kit) -> RowMaker`; `Player::choose(&maker, state, moves, salt) -> usize` an index among `moves`.
//!   `play(kit, [first, second], seed, random_plies, most_plies) -> Played`: one game from the game's start; the first `random_plies` moves are drawn by a hash of
//!       the seed; role `r` is played by `players[r]`. It gives every state met where a player chose (after the random moves), and the outcome if the rules ended it.
//! Called by the harness.
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::Lit;
use cs_rep::matcher::FactIndex;

use super::corpus::{Decision, Kit};
use super::fnv;
use super::pattern::{holds, Definition, RowMaker};

pub struct Player { pub bodies: Vec<Vec<Lit>>, pub w: Vec<f64>, union: Vec<Lit>, fuse: u64, defs: Vec<Definition> }

impl Player {
    pub fn new(bodies: Vec<Vec<Lit>>, w: Vec<f64>, fuse: u64, defs: Vec<Definition>) -> Player { let union = bodies.iter().flatten().cloned().collect(); Player { bodies, w, union, fuse, defs } }
    pub fn maker<'k, G: Game + Placed>(&self, kit: &'k Kit<G>) -> RowMaker<'k, G> { RowMaker::new(kit, Some(&self.union), &self.defs, self.fuse) }
    pub fn choose<G: Game + Placed>(&self, maker: &RowMaker<G>, state: &G::State, moves: &[G::Move], salt: u64) -> usize {
        let hash = |i: usize| { let mut b = salt.to_le_bytes().to_vec(); b.extend((i as u32).to_le_bytes()); fnv(&b) };
        if self.bodies.is_empty() { return (0..moves.len()).min_by_key(|i| hash(*i)).unwrap_or(0); }
        let d = Decision { state: state.clone(), moves: moves.to_vec(), accepted: vec![], best: 0, first: 0, game: 0, ply: 0 };
        let mut at = maker.at(&d);
        let mut best = (f64::MIN, u64::MAX, 0usize);
        let mut cut = 0;
        for i in 0..moves.len() {
            let idx = FactIndex::from_facts(maker.option(&mut at, &d, i));
            let s: f64 = self.bodies.iter().zip(&self.w).filter(|(b, _)| holds(b, &idx, self.fuse, &mut cut)).map(|(_, w)| *w).sum();
            let h = hash(i);
            if s > best.0 || (s == best.0 && h < best.1) { best = (s, h, i); }
        }
        best.2
    }
}

/// One game played: the states at which a player chose, the outcome by the rules (None where the game was stopped at `most_plies`), the last state, the plies.
pub struct Played<G: Game> { pub met: Vec<G::State>, pub outcome: Option<Vec<i64>>, pub last: G::State, pub plies: usize }

pub fn play<G: Game + Placed>(kit: &Kit<G>, players: [&Player; 2], seed: u64, random_plies: usize, most_plies: usize) -> Played<G> {
    let g = &kit.game;
    let makers = [players[0].maker(kit), players[1].maker(kit)];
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
            players[r].choose(&makers[r], &s, &moves, salt)
        };
        s = g.apply(&s, &moves[i]);
        plies += 1;
    }
}
