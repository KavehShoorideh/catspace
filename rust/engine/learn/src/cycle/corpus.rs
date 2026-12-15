//! PLAN 81 piece 1, THE LABELLED DECISIONS (SYSTEM_SPEC 9, THE WHOLE CYCLE). Game-free.
//! INTERFACE.
//!   `Kit<G>`: a game and its board, one for each thread that reads positions. `MakeKit<G>`: how a thread gets its own.
//!   `Corpus::read(game, text) -> (Corpus, ReadCount)`: the text is one game a line, `<name><TAB><moves by the game's own names><TAB><ply>:<move>,<move>;...`:
//!       at each labelled ply the accepted moves, the teacher's first line first. A decision with fewer than two legal moves, or none of whose accepted moves is
//!       legal, is left out and counted.
//!   `Corpus::of_decisions(id, key, met)`: a corpus of positions met in play (the wake's), already labelled.
//!   `Part` and `part_of(name, limits)`: the stable split of the games by the hash of the name. `Corpus::games_of(part, limits) -> Vec<GameOf<Spot>>`.
//! Called by `pattern`, `student`, `propose` and the harness.
use std::sync::Arc;

use cs_game::graph::Static;
use cs_game::Game;

use super::limits::Limits;
use super::{fnv, Spot};
use crate::gate::GameOf;

/// `leader`: the kind of the unit the game's goal is about, as the game's own description says it (None where the description names none).
pub struct Kit<G> { pub game: G, pub st: Static, pub leader: Option<cs_game::Sym> }
pub type MakeKit<G> = Arc<dyn Fn() -> Kit<G> + Send + Sync>;

/// One labelled decision. `first` is the number of its first option among all options of the corpus; `best` the teacher's first move; `accepted` one flag a move.
pub struct Decision<G: Game> { pub state: G::State, pub moves: Vec<G::Move>, pub accepted: Vec<bool>, pub best: u16, pub first: usize, pub game: u32, pub ply: u32 }

/// The decisions `from..to` are those of game `id`.
pub struct GameSpan { pub id: String, pub from: usize, pub to: usize }

pub struct Corpus<G: Game> { pub decisions: Vec<Decision<G>>, pub games: Vec<GameSpan>, pub options: usize, pub key: String }

#[derive(Debug, Default, Clone, Copy)]
pub struct ReadCount { pub games: usize, pub decisions: usize, pub options: usize, pub moves_not_found: usize, pub label_not_legal: usize, pub one_move: usize }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part { Propose, Fit, Choosing, Sealed }

/// The part a game falls in: the hash of its name against the shares.
pub fn part_of(id: &str, l: &Limits) -> Part {
    let all = l.share_propose + l.share_fit + l.share_choosing + l.share_sealed;
    let h = fnv(id.as_bytes()) % all;
    if h < l.share_propose { Part::Propose } else if h < l.share_propose + l.share_fit { Part::Fit } else if h < l.share_propose + l.share_fit + l.share_choosing { Part::Choosing } else { Part::Sealed }
}

impl<G: Game> Corpus<G> {
    pub fn read(g: &G, text: &str) -> (Corpus<G>, ReadCount) {
        let mut c = Corpus { decisions: vec![], games: vec![], options: 0, key: cs_rep::sha::sha256_hex(text.as_bytes()) };
        let mut n = ReadCount::default();
        for line in text.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() != 3 { continue; }
            let labels: std::collections::HashMap<u32, Vec<&str>> = f[2].split(';').filter_map(|l| { let (p, m) = l.split_once(':')?; Some((p.parse().ok()?, m.split(',').collect())) }).collect();
            let from = c.decisions.len();
            let mut s = g.initial();
            for (ply, name) in f[1].split_whitespace().enumerate() {
                if g.outcome(&s).is_some() { break; }
                if let Some(acc) = labels.get(&(ply as u32)) {
                    let moves = g.moves(&s);
                    let names: Vec<String> = moves.iter().map(|m| g.move_name(&s, m)).collect();
                    let accepted: Vec<bool> = names.iter().map(|x| acc.iter().any(|a| a == x)).collect();
                    let best = names.iter().position(|x| x == acc[0]);
                    if moves.len() < 2 { n.one_move += 1; } else if let Some(best) = best {
                        c.options += moves.len();
                        c.decisions.push(Decision { state: s.clone(), accepted, best: best as u16, first: c.options - moves.len(), game: c.games.len() as u32, ply: ply as u32, moves });
                    } else { n.label_not_legal += 1; }
                }
                let Some(m) = g.find_move(&s, name) else { n.moves_not_found += 1; break };
                s = g.apply(&s, &m);
            }
            if c.decisions.len() > from { c.games.push(GameSpan { id: f[0].to_string(), from, to: c.decisions.len() }); } else { c.decisions.truncate(from); }
        }
        n.games = c.games.len();
        n.decisions = c.decisions.len();
        n.options = c.options;
        (c, n)
    }

    /// A corpus of decisions met elsewhere than in a text of games (the wake's own positions): each (state, legal moves, accepted flags, the teacher's first
    /// move), all of one game named `id`. `key` names where they came from.
    pub fn of_decisions(id: &str, key: String, met: Vec<(G::State, Vec<G::Move>, Vec<bool>, u16)>) -> Corpus<G> {
        let mut c = Corpus { decisions: vec![], games: vec![], options: 0, key };
        for (state, moves, accepted, best) in met { c.options += moves.len(); c.decisions.push(Decision { state, accepted, best, first: c.options - moves.len(), game: 0, ply: 0, moves }); }
        c.games.push(GameSpan { id: id.to_string(), from: 0, to: c.decisions.len() });
        c
    }

    /// The games of one part, each with its decisions as whole spots. No game has a twin (these are games people played).
    pub fn games_of(&self, part: Part, l: &Limits) -> Vec<GameOf<Spot>> {
        self.games.iter().filter(|g| part_of(&g.id, l) == part).map(|g| GameOf { id: g.id.clone(), twin: None, positions: (g.from..g.to).map(|d| Spot { decision: d as u32, option: None }).collect() }).collect()
    }
}

/// The decisions of some games, in order.
pub fn decisions_of(games: &[GameOf<Spot>]) -> Vec<u32> { games.iter().flat_map(|g| g.positions.iter().map(|s| s.decision)).collect() }
