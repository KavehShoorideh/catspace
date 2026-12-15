//! PLAN 81 piece 1, THE LABELLED DECISIONS (SYSTEM_SPEC 9, THE WHOLE CYCLE). Game-free.
//! INTERFACE.
//!   `Kit<G>`: a game and its board, one for each thread that reads positions. `MakeKit<G>`: how a thread gets its own.
//!   `Corpus::read(game, text) -> (Corpus, ReadCount)`: the text is one game a line, `<name><TAB><moves by the game's own names><TAB><ply>:<move>,<move>;...`:
//!       at each labelled ply the accepted moves, the teacher's first line first; a ply with no move after its colon is a decision whose label is asked for later. A decision with fewer than two legal moves, or none of whose accepted moves is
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
/// `worth`: PLAN 84, the fitted worth of each kind of unit (layer 3's table of the kinds as whole numbers), for the readers that settle an exchange; None: every unit counts one.
pub struct Kit<G> { pub game: G, pub st: Static, pub leader: Option<cs_game::Sym>, pub worth: Option<Arc<std::collections::HashMap<String, i64>>> }
pub type MakeKit<G> = Arc<dyn Fn() -> Kit<G> + Send + Sync>;

/// One decision. `first` is the number of its first option among all options of the corpus. ITS LABEL (one flag a move for the moves the teacher accepts, and
/// the teacher's first move) may be set when the decision is made or LATER, once, when a reader first needs it (PLAN 82 part A: labels asked only when needed).
pub struct Decision<G: Game> { pub state: G::State, pub moves: Vec<G::Move>, label: std::sync::OnceLock<(Vec<bool>, u16)>, pub first: usize, pub game: u32, pub ply: u32 }

impl<G: Game> Decision<G> {
    pub fn new(state: G::State, moves: Vec<G::Move>, label: Option<(Vec<bool>, u16)>, first: usize, game: u32, ply: u32) -> Self { let l = std::sync::OnceLock::new(); if let Some(x) = label { let _ = l.set(x); } Decision { state, moves, label: l, first, game, ply } }
    pub fn labelled(&self) -> bool { self.label.get().is_some() }
    /// Sets the label if none is set. A decision the teacher could not label is given no accepted move (it is then right for no student, so it moves no difference).
    pub fn set_label(&self, accepted: Vec<bool>, best: u16) { let _ = self.label.set((accepted, best)); }
    fn the_label(&self) -> &(Vec<bool>, u16) { self.label.get().expect("a decision is read before its label is made: the reader did not ask for it") }
    pub fn accepted(&self) -> &[bool] { &self.the_label().0 }
    pub fn best(&self) -> usize { self.the_label().1 as usize }
}

/// The decisions `from..to` are those of game `id`.
pub struct GameSpan { pub id: String, pub from: usize, pub to: usize }

pub struct Corpus<G: Game> { pub decisions: Vec<Decision<G>>, pub games: Vec<GameSpan>, pub options: usize, pub key: String }

#[derive(Debug, Default, Clone, Copy)]
pub struct ReadCount { pub games: usize, pub decisions: usize, pub options: usize, pub moves_not_found: usize, pub label_not_legal: usize, pub one_move: usize, pub unlabelled: usize }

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
                    // a ply named with no move after it is a decision whose label is asked for later
                    let later = acc.len() == 1 && acc[0].is_empty();
                    if moves.len() < 2 { n.one_move += 1; } else if later || best.is_some() {
                        c.options += moves.len();
                        if later { n.unlabelled += 1; }
                        c.decisions.push(Decision::new(s.clone(), moves.clone(), best.filter(|_| !later).map(|b| (accepted, b as u16)), c.options - moves.len(), c.games.len() as u32, ply as u32));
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
        for (state, moves, accepted, best) in met { c.options += moves.len(); let first = c.options - moves.len(); c.decisions.push(Decision::new(state, moves, Some((accepted, best)), first, 0, 0)); }
        c.games.push(GameSpan { id: id.to_string(), from: 0, to: c.decisions.len() });
        c
    }

    /// The games a test picks, each with its decisions as whole spots.
    pub fn games_where(&self, pick: impl Fn(&str) -> bool) -> Vec<GameOf<Spot>> {
        self.games.iter().filter(|g| pick(&g.id)).map(|g| GameOf { id: g.id.clone(), twin: None, positions: (g.from..g.to).map(|d| Spot { decision: d as u32, option: None }).collect() }).collect()
    }

    /// The games of one part, each with its decisions as whole spots. No game has a twin (these are games people played).
    pub fn games_of(&self, part: Part, l: &Limits) -> Vec<GameOf<Spot>> {
        self.games.iter().filter(|g| part_of(&g.id, l) == part).map(|g| GameOf { id: g.id.clone(), twin: None, positions: (g.from..g.to).map(|d| Spot { decision: d as u32, option: None }).collect() }).collect()
    }
}

/// The decisions of some games, in order.
pub fn decisions_of(games: &[GameOf<Spot>]) -> Vec<u32> { games.iter().flat_map(|g| g.positions.iter().map(|s| s.decision)).collect() }
