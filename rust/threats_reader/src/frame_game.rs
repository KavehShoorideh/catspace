//! THE OTHER SIDE'S GOAL AND ITS REFUTATION: THE GAME UNDER A FRAME (stage J; SYSTEM_SPEC 9, the bullet "DERIVED FACTS", (18); docs/ANALYST_PLAN.md,
//! the note of 2026-12-23 "THE OTHER SIDE'S GOAL"; Kaveh, on the queen sacrifice: "the opponent has a goal, and we refute that goal. one is for
//! their rook to enter, the second is for them to give a successful check on the first rank"; the decision of 2026-12-09, each side its own goals).
//! A child of `ask.rs`; every position is asked through the one table of questions of `walk.rs` (`Seer`), the questions those of `options.rs`.
//!
//! WHAT IT IS. `walk.rs` follows the other side only where it has one move. Here it may have any number, and what holds the count down is ITS GOAL:
//!   (a) THE THREAT. At a position of ours where we are not in check, the other side's moves that would mate were we to pass. This is the blow of
//!       `walk.rs` with no condition unmet, asked for the other side (one reasoning, any side).
//!   (b) THE MOVES THAT MEET IT. A move of ours after which a standing threat is still a legal mate is lost and is not looked into; the others are
//!       named by how they meet it: `takes it`, `gives check`, `stands between`, `the king goes`, `a guard comes`, `other`.
//!   (c) THE GAME. The positions of ours reached from the one given, our moves held to a scope of our units (and to the moves that meet the
//!       threats), EVERY reply of the other side followed. Two things are then read off the one graph, both the standard fixed points of a game
//!       on a graph (the attractor of a reachability game; the greatest fixed point of a safety game):
//!         WON IN k: we mate within k own moves whatever the replies (the least fixed point; k is the least in the graph);
//!         HELD: we can go on for ever with neither goal of the other side met: we are not mated, we are not left without a move, and the other
//!               side is not left without a move (its second goal, the draw by having no move).
//!       A position not opened when the fuse is met counts as not won and not held, so what is said is sound and may be short.
//!
//! INTERFACE (written before the body; who calls: `lib.rs`, the Python door `cs_threats.frame_game`; `walk.rs`, the kind `Replies::Every` of its
//! walk; `experiments/explain/frame_game.py`; the tests below).
//!   `frame_game(fen, fuse, scope, threats) -> Result<Game, String>` for the side to move.
//!     `scope`: `Scope::Meeting` (the units a goal `unit:f:t` of ours names; where the goals name none, our units that have a move meeting a
//!              threat at the position given; every unit where there is neither) or `Scope::Every`. A unit is followed as it moves and leaves the scope when it is
//!              taken. Where `gain` is a goal of ours, a taking or a promotion by ANY unit is a move of the game (a step of that goal).
//!     `threats`: `Threats::Asked` (the threat asked first, (b) applied) or `Threats::Not` (every move of the scope opened; the kind held beside it
//!              to count what (b) saves; WHY NOT: it opens the replies of moves a standing threat already settles).
//!   `Game { threats, moves, chosen, replies, won_in, held, line, verified, scope, positions, states, fused, work, entries, microseconds }`:
//!     `threats`  the other side's mates in one at the position given were we to pass (UCI);
//!     `moves`    each move of ours there: (UCI, how it meets each threat, what it comes to: `won in k`, `held`, `not held` with the reason, or
//!                `not settled before the fuse`: not refuted in what was opened, and not shown to hold);
//!     `chosen`   the move the answers pick (the shortest win, else a holding move, else the first not settled);
//!     `replies`  after it, the other side's replies GROUPED BY THE THREAT each makes and by what our answer comes to: (the threats, the replies,
//!                our answers, what they come to);
//!     `line`     where won: our best move and the longest defence, to the mate; `verified`: the whole strategy played over by the rules.
//! THE GOALS (stage K, `goals.rs`): the goals of both sides are DATA given by a setter (`frame_game_for(.., setter)`; `frame_game` asks the setter
//! by hand). WON IN k then says a goal of OURS is forced within k own moves, and `by` names it: `mate`; `unit:f:t` (met by the move that brings
//! the unit there); a gain that stands (read at a position of ours after the reply: ahead by the count, not in check, no mate of theirs standing;
//! such a position is not opened further). A win by a gain or a place is a win FOR THE COUNT, not a proof of the game.
//! NOT IN IT, said: a goal of the other side other than mate in one and having no move (a mate in two of theirs is met only by the graph
//! finding it); the repetition of a position and the fifty-move count; taking in passing and
//! castling are followed by the rules but are not questions of the table.
use super::goals::{balance, hangs, ByHand, Goal, Goals, Setter};
use super::walk::{left, Left, Seer};
use super::*;
use crate::rules::{pass, uci};
use cs_rep::asking::Order;
use std::collections::BTreeSet;

/// Which of our units may move in the game (the head).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Scope { #[default] Meeting, Every }

/// THE DOOR OF THE OPENING (2026-12-23, stage L). `Breadth`: every permitted move of ours at every position, the nearest first; it says WON, HELD
/// and the whole table of our moves (WHY NOT for a win some moves away: about thirty times the probes for each own move of depth, measured).
/// `Proof`: the win asked of the proof-number solver of the layer crate (`frame_proof.rs`), one move of ours at a time, within `moves` own moves;
/// it says WON and the line, and of our moves at the start only how each meets the threat. HELD is not asked by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Opening { #[default] Breadth, Proof, /** the other side holds, one reply to each of our moves (`frame_hold.rs`) */ Hold }

/// Whether the other side's threat is asked first (the head, (b)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Threats { #[default] Asked, Not }

#[derive(Clone, Debug, Default)]
pub struct Answered { pub uci: String, pub meets: Vec<(String, String)>, pub comes_to: String }

#[derive(Clone, Debug, Default)]
pub struct Group { pub threats: Vec<String>, pub replies: Vec<String>, pub answers: Vec<String>, pub comes_to: Vec<String> }

#[derive(Clone, Debug, Default)]
pub struct Game {
    pub threats: Vec<String>,
    pub moves: Vec<Answered>,
    pub chosen: Option<String>,
    pub replies: Vec<Group>,
    pub won_in: Option<u32>,
    /// the goal of ours the line ends on (`mate`, `unit:f:t`, or the gain with its count)
    pub by: Option<String>,
    /// who set the goals, and the goals of each side as texts (`goals.rs`)
    pub setter: String,
    /// the kind of the opening that answered (`breadth` or `proof`, the door `Opening`)
    pub opening: String,
    /// under `Opening::Proof`, not proven and no fuse met: the line that gets furthest before it fails, and why it ends (`frame_proof.rs`)
    pub refuted: Vec<String>,
    pub refuted_why: String,
    /// NEVER WON, under the goals given (stage R): every unit of ours in the game, EVERY position that can be come to opened (no fuse met), and
    /// the start not among those won: the other side holds for ever. (By proof with no count of moves: disproven with no fuse met.)
    pub never: bool,
    /// the steps of ours, in their order (`goals.rs`)
    pub steps: Vec<String>,
    pub ours: Vec<String>,
    pub theirs: Vec<String>,
    pub held: bool,
    pub line: Vec<String>,
    pub verified: bool,
    pub scope: Vec<String>,
    pub positions: u64,
    pub states: usize,
    /// under `Opening::Proof`: the count of the questions (`frame_proof.rs`, `Census`): for each step, and by the question that asked
    pub census: (Vec<[u64; 5]>, Vec<(String, u64)>, Vec<[u64; 2]>),
    pub fused: bool,
    pub work: Vec<(String, u64, u64)>,
    pub entries: usize,
    pub microseconds: f64,
}

pub(super) enum Out { /** a goal of ours is met by the move: its text */ Won(String), Dead(String), /** the other side is left no move: lost to us only where that is a goal of theirs */ Still, Replies(Vec<(Move, usize)>) }
pub(super) struct Edge { pub m: Move, pub meets: Vec<(String, String)>, pub out: Out }
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum State { Unread, Lost, Drawn, Open, /** a goal of ours read at a position of ours (a gain that stands) is met */ Met }
pub(super) struct Node { pub pos: Chess, pub scope: Option<Vec<Square>>, /** where each unit a goal `unit:f:t` follows stands now */ pub units: Vec<Option<Square>>, pub state: State, pub threats: Option<Vec<Move>>, pub edges: Vec<Edge> }

/// The graph of our positions (the head, (c)) and what is read off it.
pub(super) struct Graph { pub nodes: Vec<Node>, pub stalemate_is_theirs: bool, pub rank: Vec<u32>, pub safe: Vec<bool>, /** held were every position not opened held: what the fuse left unsettled */ pub may: Vec<bool> }

pub(super) const NEVER: u32 = u32::MAX;

pub(super) fn same(a: &Move, b: &Move) -> bool { a.from() == b.from() && a.to() == b.to() && a.promotion() == b.promotion() }

/// The other side's mates in one were the side to move of `pos` to pass; asked only where it is not in check.
pub(super) fn threats_of(seer: &mut Seer, pos: &Chess) -> Vec<Move> {
    let passed = pass(pos);
    let mut out = vec![];
    for t in &passed.legal_moves() {
        if seer.spent() { break; }
        // a mate is a check: a move that gives none is not asked (the rules say so of the move itself; no position is probed for it)
        let after = play(&passed, t);
        if !after.is_check() { continue; }
        if let (Left::Mate, _, _) = left(seer, &after) { out.push(t.clone()); }
    }
    out
}

/// How a move of ours meets a threat that it does meet (the head, (b)).
fn how_met(pos: &Chess, m: &Move, t: &Move, after: &Chess) -> &'static str {
    let Some(tf) = t.from() else { return "other" };
    if m.is_capture() && m.to() == tf { "takes it" }
    else if after.is_check() { "gives check" }
    else if attacks::between(tf, t.to()).contains(m.to()) { "stands between" }
    else if m.role() == Role::King { "the king goes" }
    else if after.board().attacks_to(t.to(), pos.turn(), after.board().occupied()).contains(m.to()) { "a guard comes" }
    else { "other" }
}

impl Graph {
    /// THE GRAPH from `start` (ours to move): our moves held to `scope` (None: every unit).
    pub(super) fn of(seer: &mut Seer, start: &Chess, scope: Option<Vec<Square>>, threats: Threats, goals: &Goals) -> Graph {
        let us = start.turn();
        let places: Vec<(Square, Square)> = goals.ours.iter().filter_map(|x| match x { Goal::UnitOn { from, to } => Some((*from, *to)), _ => None }).collect();
        let gain: Option<i32> = goals.ours.iter().find_map(|x| match x { Goal::Gain { by } => Some(*by), _ => None });
        let mate_is_ours = goals.ours.contains(&Goal::Mate);
        let at_start = balance(start, us);
        // a goal of theirs `gain:<n>` (stage R): met at a position where they are to move, it ends that move of ours against us
        let their_gain: Option<i32> = goals.theirs.iter().find_map(|x| match x { Goal::Gain { by } => Some(*by), _ => None });
        let their_start = balance(start, !us);
        let units0: Vec<Option<Square>> = places.iter().map(|(f, _)| Some(*f)).collect();
        let key = |p: &Chess, u: &[Option<Square>]| format!("{} {:?}", p.board(), u);
        let mut g = Graph { nodes: vec![Node { pos: start.clone(), scope, units: units0.clone(), state: State::Unread, threats: None, edges: vec![] }], stalemate_is_theirs: goals.theirs.contains(&Goal::NoMove), rank: vec![], safe: vec![], may: vec![] };
        let mut seen: BTreeMap<String, usize> = BTreeMap::from([(key(start, &units0), 0)]);
        let mut at = 0;
        while at < g.nodes.len() && !seer.spent() {
            let (pos, sc, units) = (g.nodes[at].pos.clone(), g.nodes[at].scope.clone(), g.nodes[at].units.clone());
            let (l, chk, _) = left(seer, &pos);
            match l { Left::Mate => { g.nodes[at].state = State::Lost; at += 1; continue; } Left::NoMove => { g.nodes[at].state = State::Drawn; at += 1; continue; } _ => {} }
            let ahead = at > 0 && !chk && gain.is_some_and(|by| balance(&pos, us) - at_start >= by && balance(&pos, us) - at_start - hangs(&pos) >= by);
            let th = if (threats == Threats::Asked || ahead) && !chk { threats_of(seer, &pos) } else { vec![] };
            if seer.spent() { break; }
            if ahead && th.is_empty() { g.nodes[at].state = State::Met; g.nodes[at].threats = Some(th); at += 1; continue; }
            // first what each move of the scope leaves, no position of ours made yet: a mate among them settles the position (won, so held), and
            // the other moves are then not opened
            let mut first: Vec<(Move, Vec<(String, String)>, Result<Chess, Out>)> = vec![];
            let mut whole = true;
            for m in &pos.legal_moves() {
                // a move of the scope, or a step of the goal `gain` (a taking, a promotion) by any unit
                let gains = gain.is_some() && (m.is_capture() || m.is_promotion());
                if !gains && sc.as_ref().is_some_and(|s| !m.from().is_some_and(|f| s.contains(&f))) { continue; }
                if seer.spent() { whole = false; break; }
                let after = play(&pos, m);
                let unmet = th.iter().find(|t| after.legal_moves().iter().find(|x| same(x, t)).is_some_and(|x| matches!(left(seer, &play(&after, x)).0, Left::Mate)));
                if let Some(t) = unmet { first.push((m.clone(), vec![], Err(Out::Dead(format!("does not meet {}", uci(t)))))); continue; }
                let meets = th.iter().map(|t| (uci(t), how_met(&pos, m, t, &after).to_string())).collect();
                match left(seer, &after).0 {
                    Left::Mate if mate_is_ours => { first = vec![(m.clone(), meets, Err(Out::Won("mate".into())))]; break; }
                    Left::Mate => first.push((m.clone(), meets, Err(Out::Dead("mates, which is no goal given".into())))),
                    Left::NoMove => first.push((m.clone(), meets, Err(Out::Still))),
                    _ if !after.is_check() && their_gain.is_some_and(|by| { let ahead = balance(&after, !us) - their_start; ahead >= by && ahead - hangs(&after) >= by }) && threats_of(seer, &after).is_empty() =>
                        first.push((m.clone(), meets, Err(Out::Dead(format!("the other side's gain stands, {} ahead of the start", balance(&after, !us) - their_start))))),
                    // a unit brought to its place is the goal met only where the other side has no mate at once
                    _ => match places.iter().zip(&units).find(|((_, to), now)| **now == m.from() && m.to() == *to).filter(|_| !after.legal_moves().iter().any(|r| { let q = play(&after, r); q.is_check() && matches!(left(seer, &q).0, Left::Mate) })) {
                        Some(((f, t), _)) => { first = vec![(m.clone(), meets, Err(Out::Won(Goal::UnitOn { from: *f, to: *t }.text())))]; break; }
                        None => first.push((m.clone(), meets, Ok(after))),
                    },
                }
            }
            let mut edges = vec![];
            for (m, meets, what) in first {
                let out = match what {
                    Err(o) => o,
                    Ok(after) => Out::Replies(after.legal_moves().iter().map(|r| {
                        let next = play(&after, r);
                        let s2 = sc.as_ref().map(|s| { let mut v: Vec<Square> = s.iter().map(|x| if Some(*x) == m.from() { m.to() } else { *x }).filter(|x| *x != r.to()).collect(); v.sort(); v });
                        let u2: Vec<Option<Square>> = units.iter().map(|x| if *x == m.from() { Some(m.to()) } else { *x }).map(|x| x.filter(|q| *q != r.to())).collect();
                        let k = *seen.entry(key(&next, &u2)).or_insert_with(|| { g.nodes.push(Node { pos: next, scope: s2, units: u2, state: State::Unread, threats: None, edges: vec![] }); g.nodes.len() - 1 });
                        (r.clone(), k)
                    }).collect()),
                };
                edges.push(Edge { m, meets, out });
            }
            if !whole { break; }
            let n = &mut g.nodes[at];
            n.state = State::Open;
            n.threats = (threats == Threats::Asked && !chk).then_some(th);
            n.edges = edges;
            at += 1;
            // a win of the start is a win whatever else is opened: looked for as the positions are opened, and the opening ends on it
            if at % 32 == 0 { g.solve(); if g.rank[0] != NEVER { return g; } }
        }
        g.solve();
        g
    }

    fn worth(&self, e: &Edge) -> u32 {
        match &e.out { Out::Won(_) => 1, Out::Dead(_) | Out::Still => NEVER, Out::Replies(rs) => rs.iter().map(|(_, k)| self.rank[*k]).max().map_or(NEVER, |x| x.saturating_add(1)) }
    }
    fn keeps(&self, e: &Edge) -> bool {
        match &e.out { Out::Won(_) => true, Out::Dead(_) => false, Out::Still => !self.stalemate_is_theirs, Out::Replies(rs) => rs.iter().all(|(_, k)| self.safe[*k]) }
    }
    fn may_keep(&self, e: &Edge) -> bool {
        match &e.out { Out::Won(_) => true, Out::Dead(_) => false, Out::Still => !self.stalemate_is_theirs, Out::Replies(rs) => rs.iter().all(|(_, k)| self.may[*k]) }
    }

    /// The two fixed points (the head, (c)).
    fn solve(&mut self) {
        let n = self.nodes.len();
        self.rank = self.nodes.iter().map(|x| if x.state == State::Met { 0 } else { NEVER }).collect();
        loop {
            let mut moved = false;
            for i in 0..n {
                if self.nodes[i].state != State::Open { continue; }
                let best = self.nodes[i].edges.iter().map(|e| self.worth(e)).min().unwrap_or(NEVER);
                if best < self.rank[i] { self.rank[i] = best; moved = true; }
            }
            if !moved { break; }
        }
        self.safe = self.nodes.iter().map(|x| matches!(x.state, State::Open | State::Met) || (x.state == State::Drawn && !self.stalemate_is_theirs)).collect();
        loop {
            let mut moved = false;
            for i in 0..n {
                if self.safe[i] && self.nodes[i].state == State::Open && !self.nodes[i].edges.iter().any(|e| self.keeps(e)) { self.safe[i] = false; moved = true; }
            }
            if !moved { break; }
        }
        self.may = self.nodes.iter().map(|x| matches!(x.state, State::Open | State::Unread | State::Met) || (x.state == State::Drawn && !self.stalemate_is_theirs)).collect();
        loop {
            let mut moved = false;
            for i in 0..n {
                if self.may[i] && self.nodes[i].state == State::Open && !self.nodes[i].edges.iter().any(|e| self.may_keep(e)) { self.may[i] = false; moved = true; }
            }
            if !moved { break; }
        }
    }

    /// The move picked at a node: the shortest win, else a holding move.
    pub(super) fn pick(&self, i: usize) -> Option<&Edge> {
        let n = &self.nodes[i];
        if self.rank[i] != NEVER { return n.edges.iter().min_by_key(|e| self.worth(e)); }
        n.edges.iter().find(|e| self.keeps(e)).or_else(|| n.edges.iter().find(|e| self.may_keep(e)))
    }

    /// Our best move and the longest defence from node `i`, to the mate; empty where it is not won.
    pub(super) fn line(&self, mut i: usize) -> Vec<Move> {
        let mut out = vec![];
        while self.rank[i] != NEVER && self.rank[i] != 0 {
            let Some(e) = self.pick(i) else { break };
            out.push(e.m.clone());
            match &e.out {
                Out::Replies(rs) => { let Some((r, k)) = rs.iter().max_by_key(|(_, k)| self.rank[*k]) else { break }; out.push(r.clone()); i = *k; }
                _ => break,
            }
        }
        out
    }

    /// The whole winning strategy from node `i` played over by the rules alone: every legal reply is in it and comes nearer the mate.
    pub(super) fn verified(&self, i: usize) -> bool {
        let mut done: BTreeSet<usize> = BTreeSet::new();
        let mut todo = vec![i];
        while let Some(i) = todo.pop() {
            if !done.insert(i) { continue; }
            if self.rank[i] == NEVER { return false; }
            if self.nodes[i].state == State::Met { continue; }
            let Some(e) = self.pick(i) else { return false };
            if !self.nodes[i].pos.legal_moves().contains(&e.m) { return false; }
            let after = play(&self.nodes[i].pos, &e.m);
            match &e.out {
                Out::Won(what) => if what == "mate" && !after.is_checkmate() { return false; },
                Out::Dead(_) | Out::Still => return false,
                Out::Replies(rs) => {
                    let legal = after.legal_moves();
                    if legal.len() != rs.len() { return false; }
                    for (r, k) in rs {
                        if !legal.contains(r) || self.rank[*k] >= self.rank[i] || play(&after, r).board() != self.nodes[*k].pos.board() { return false; }
                        todo.push(*k);
                    }
                }
            }
        }
        true
    }

    fn comes_to(&self, e: &Edge) -> String {
        let w = self.worth(e);
        if w != NEVER { return format!("won in {w}"); }
        if self.keeps(e) { return "held".into(); }
        if self.may_keep(e) { return "not settled before the fuse".into(); }
        match &e.out {
            Out::Dead(why) => format!("not held: {why}"),
            Out::Replies(rs) => {
                let Some((r, k)) = rs.iter().find(|(_, k)| !self.may[*k]) else { return "not held".into() };
                let n = &self.nodes[*k];
                let why = match n.state {
                    State::Lost => "mates".to_string(),
                    State::Drawn => "leaves us no move".to_string(),
                    State::Unread => "was not opened before the fuse".to_string(),
                    State::Met => "meets a goal of ours".to_string(),
                    State::Open => {
                        let mut parts: Vec<String> = n.edges.iter().take(3).map(|x| match &x.out { Out::Dead(w) => format!("{} {w}", uci(&x.m)), Out::Still => format!("{} leaves the other side no move", uci(&x.m)), _ => format!("{} is not held further on", uci(&x.m)) }).collect();
                        if n.edges.len() > 3 { parts.push(format!("and {} more", n.edges.len() - 3)); }
                        if parts.is_empty() { "leaves the scope no move".to_string() } else { format!("then {}", parts.join("; ")) }
                    }
                };
                format!("not held: after {} {}", uci(r), why)
            }
            Out::Still => "not held: leaves the other side no move".into(),
            Out::Won(_) => "won in 1".into(),
        }
    }
}

/// THE GAME UNDER A FRAME for the side to move, the goals those written by hand (see the head).
pub fn frame_game(fen: &str, fuse: u64, scope: Scope, threats: Threats) -> Result<Game, String> { frame_game_for(fen, fuse, scope, threats, &ByHand) }

/// The same with the setter of the goals named (`goals.rs`).
pub fn frame_game_for(fen: &str, fuse: u64, scope: Scope, threats: Threats, setter: &dyn Setter) -> Result<Game, String> { frame_game_by(fen, fuse, scope, threats, setter, Opening::Breadth, L::FRAME_PROOF_MOVES) }

/// The same with the kind of the opening named, and for `Opening::Proof` the most own moves.
pub fn frame_game_by(fen: &str, fuse: u64, scope: Scope, threats: Threats, setter: &dyn Setter, opening: Opening, moves: u32) -> Result<Game, String> {
    frame_game_within(fen, fuse, scope, threats, setter, opening, moves, None, super::frame_proof::Try::default())
}

/// The same with A LIMIT OF TIME beside the limit of probes (stage U; SYSTEM_SPEC 9, 'DERIVED FACTS', (30)): past `seconds` the search counts
/// as spent, and the answer says the fuse was met.
#[allow(clippy::too_many_arguments)]
pub fn frame_game_within(fen: &str, fuse: u64, scope: Scope, threats: Threats, setter: &dyn Setter, opening: Opening, moves: u32, seconds: Option<f64>, order: super::frame_proof::Try) -> Result<Game, String> {
    let root = parse_fen(fen)?;
    let goals = setter.goals(&root);
    let t0 = Instant::now();
    let mut seer = Seer::new(&root, fuse, Order::Above);
    seer.until = seconds.map(|s| t0 + std::time::Duration::from_secs_f64(s.max(0.0)));
    let standing = if root.is_check() { vec![] } else { threats_of(&mut seer, &root) };
    let legal = root.legal_moves();
    let named: Vec<Square> = goals.ours.iter().filter_map(|x| match x { Goal::UnitOn { from, .. } => Some(*from), _ => None }).collect();
    let sc: Option<Vec<Square>> = if scope == Scope::Every { None } else if !named.is_empty() { let mut v = named.clone(); v.sort(); v.dedup(); Some(v) } else if standing.is_empty() { None } else {
        let mut v: Vec<Square> = vec![];
        for m in &legal {
            let after = play(&root, m);
            let met = standing.iter().all(|t| !after.legal_moves().iter().find(|x| same(x, t)).is_some_and(|x| matches!(left(&mut seer, &play(&after, x)).0, Left::Mate)));
            if let (true, Some(f)) = (met, m.from()) { if !v.contains(&f) { v.push(f); } }
        }
        v.sort();
        Some(v)
    };
    if opening == Opening::Breadth && !goals.steps.is_empty() { return Err("steps are read by the opening `proof` only".into()); }
    if opening == Opening::Hold {
        // every legal move of ours is read, whatever the scope: the claim is about all of them
        let h = super::frame_hold::hold(&mut seer, &root, &goals, &mut |_| None);
        return Ok(Game {
            threats: standing.iter().map(uci).collect(), scope: vec!["every unit".to_string()], positions: seer.probes, states: h.ours, fused: h.spent, never: h.holds, verified: h.verified,
            moves: h.answers.iter().map(|(m, what)| Answered { uci: m.clone(), meets: vec![], comes_to: what.clone() }).collect(),
            refuted_why: if h.broken { "the other side cannot hold: we win".into() } else { String::new() },
            setter: setter.name().to_string(), ours: goals.ours.iter().map(Goal::text).collect(), theirs: goals.theirs.iter().map(Goal::text).collect(), opening: "hold".into(),
            microseconds: t0.elapsed().as_secs_f64() * 1e6, ..Default::default()
        });
    }
    if opening == Opening::Proof {
        let p = super::frame_proof::prove(&mut seer, &root, &goals, sc.clone(), moves, fuse.saturating_mul(L::FRAME_PROOF_OPENINGS), order);
        let mut out = Game {
            threats: standing.iter().map(uci).collect(),
            scope: sc.as_ref().map_or_else(|| vec!["every unit".to_string()], |v| v.iter().map(|x| x.to_string()).collect()),
            positions: seer.probes, states: p.opened as usize, fused: p.spent && !p.proven,
            census: (p.census.stages.clone(), super::frame_proof::CENSUS_ASKED.iter().zip(p.census.asked).map(|(k, n)| (k.to_string(), n)).collect(), p.census.boards.clone()),
            won_in: p.proven.then_some(p.line.len().div_ceil(2) as u32),
            by: p.by.clone(), verified: p.verified, chosen: p.line.first().map(uci), line: p.line.iter().map(uci).collect(),
            setter: setter.name().to_string(), ours: goals.ours.iter().map(Goal::text).collect(), theirs: goals.theirs.iter().map(Goal::text).collect(),
            refuted: p.refuted.iter().map(uci).collect(), refuted_why: p.refuted_why.clone(), never: p.never,
            opening: "proof".into(), steps: goals.steps.iter().zip(goals.step_moves.iter().chain(std::iter::repeat(&0))).map(|(g, n)| if *n > 0 { format!("{}@{n}", g.text()) } else { g.text() }).collect(),
            ..Default::default()
        };
        // of our moves at the start: how each meets the standing threat, and the one the proof takes
        for m in &legal {
            let after = play(&root, m);
            let unmet = standing.iter().find(|t| after.legal_moves().iter().find(|x| same(x, t)).is_some_and(|x| matches!(left(&mut seer, &play(&after, x)).0, Left::Mate)));
            let (meets, comes_to) = match unmet {
                Some(t) => (vec![], format!("not held: does not meet {}", uci(t))),
                None => (standing.iter().map(|t| (uci(t), how_met(&root, m, t, &after).to_string())).collect(), if out.chosen.as_deref() == Some(uci(m).as_str()) { format!("won in {}", out.won_in.unwrap_or(0)) } else { "not asked further".to_string() }),
            };
            out.moves.push(Answered { uci: uci(m), meets, comes_to });
        }
        out.work = seer.t.work();
        out.entries = seer.t.counts().entries;
        out.microseconds = t0.elapsed().as_secs_f64() * 1e6;
        return Ok(out);
    }
    let g = Graph::of(&mut seer, &root, sc.clone(), threats, &goals);
    let mut out = Game {
        threats: standing.iter().map(uci).collect(),
        scope: sc.map_or_else(|| vec!["every unit".to_string()], |v| v.iter().map(|x| x.to_string()).collect()),
        positions: seer.probes,
        states: g.nodes.len(),
        fused: seer.spent(),
        never: !seer.spent() && scope == Scope::Every && g.rank[0] == NEVER && g.nodes.iter().all(|n| n.state != State::Unread),
        won_in: (g.rank[0] != NEVER).then_some(g.rank[0]),
        held: g.safe[0],
        setter: setter.name().to_string(),
        opening: "breadth".into(),
        ours: goals.ours.iter().map(Goal::text).collect(),
        theirs: goals.theirs.iter().map(Goal::text).collect(),
        ..Default::default()
    };
    out.moves = g.nodes[0].edges.iter().map(|e| Answered { uci: uci(&e.m), meets: e.meets.clone(), comes_to: g.comes_to(e) }).collect();
    if let Some(e) = g.pick(0) {
        out.chosen = Some(uci(&e.m));
        if let Out::Replies(rs) = &e.out {
            let mut groups: BTreeMap<(Vec<String>, String), Group> = BTreeMap::new();
            for (r, k) in rs {
                let n = &g.nodes[*k];
                let th: Vec<String> = match (&n.threats, n.state) {
                    (Some(t), _) => t.iter().map(uci).collect(),
                    (None, State::Open) if !n.pos.is_check() => { let mut far = Seer::new(&n.pos, u64::MAX, Order::Above); threats_of(&mut far, &n.pos).iter().map(uci).collect() }
                    _ => vec![],
                };
                let (ans, to) = match g.pick(*k) { Some(a) => (uci(&a.m), g.comes_to(a)), None => ("none".to_string(), match n.state { State::Lost => "we are mated".into(), State::Drawn => "we have no move".into(), State::Unread => "not opened".into(), State::Open => "not held".into(), State::Met => format!("a goal of ours is met: gain, {} ahead of the start", balance(&n.pos, root.turn()) - balance(&root, root.turn())) }) };
                let x = groups.entry((th.clone(), to.clone())).or_insert_with(|| Group { threats: th, ..Default::default() });
                x.replies.push(uci(r));
                if !x.answers.contains(&ans) { x.answers.push(ans); }
                if !x.comes_to.contains(&to) { x.comes_to.push(to); }
            }
            out.replies = groups.into_values().collect();
        }
    }
    if g.rank[0] != NEVER {
        let line = g.line(0);
        // the goal the line ends on: the last move's, or the gain read at the position it comes to
        let mut i = 0;
        for pair in line.chunks(2) {
            let Some(e) = g.nodes[i].edges.iter().find(|e| e.m == pair[0]) else { break };
            match &e.out {
                Out::Won(what) => out.by = Some(what.clone()),
                Out::Replies(rs) => if let Some((_, k)) = pair.get(1).and_then(|r| rs.iter().find(|(x, _)| x == r)) { i = *k; if g.nodes[i].state == State::Met { out.by = Some(format!("gain, {} ahead of the start", balance(&g.nodes[i].pos, root.turn()) - balance(&root, root.turn()))); } },
                _ => {}
            }
        }
        out.line = line.iter().map(uci).collect();
        out.verified = g.verified(0);
    }
    out.work = seer.t.work();
    out.entries = seer.t.counts().entries;
    out.microseconds = t0.elapsed().as_secs_f64() * 1e6;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUEEN_GIVEN: &str = "1k3r2/pPpP2p1/P1P3P1/8/8/1p6/1P6/K6N w - - 0 2";

    #[test]
    fn the_rooks_mate_on_the_first_rank_is_the_threat_and_the_knight_meets_it_by_standing_between_and_the_guard_from_g3_is_refused_for_the_draw() {
        let g = frame_game(QUEEN_GIVEN, 2_000, Scope::Meeting, Threats::Asked).expect("a position");
        println!("OBS frame game, the queen given and taken: threats {:?}, scope {:?}, chosen {:?}, won in {:?}, held {}, {} probes, {} states, fused {}, {:.0} microseconds", g.threats, g.scope, g.chosen, g.won_in, g.held, g.positions, g.states, g.fused, g.microseconds);
        for m in &g.moves { println!("OBS frame game, the queen given and taken: {} meets {:?}: {}", m.uci, m.meets, m.comes_to); }
        for r in &g.replies { println!("OBS frame game, the queen given and taken: replies {:?} threaten {:?}; answers {:?}; {:?}", r.replies, r.threats, r.answers, r.comes_to); }
        assert_eq!(g.threats, vec!["f8f1".to_string()]);
        let of = |u: &str| g.moves.iter().find(|m| m.uci == u).unwrap_or_else(|| panic!("{u} is not among {:?}", g.moves));
        assert_eq!(of("h1f2").meets, vec![("f8f1".to_string(), "stands between".to_string())]);
        assert_eq!(of("h1g3").meets, vec![("f8f1".to_string(), "a guard comes".to_string())]);
        assert!(of("h1g3").comes_to.contains("leaves the other side no move"), "{}", of("h1g3").comes_to);
        assert_eq!(of("h1f2").comes_to, "not settled before the fuse");
        assert_eq!(g.chosen.as_deref(), Some("h1f2"), "the one move of the knight not refuted");
    }

    #[test]
    fn a_goal_given_as_data_is_forced_the_knight_to_f6_from_two_moves_away_and_the_rook_that_took_is_taken_for_the_gain() {
        use super::super::goals::{Given, Goals};
        let given = |from: &str| Given(Goals::parse(&["mate".into(), "gain:3".into(), format!("unit:{from}:f6")], &["mate".into(), "no move".into()]).expect("goals"));
        let one = frame_game_for("1k3r2/pPpP2p1/P1P3P1/7N/8/1p6/1P6/K7 w - - 0 6", L::FRAME_GAME_FUSE, Scope::Meeting, Threats::Asked, &given("h5")).expect("a position");
        let two = frame_game_for("1k5r/pPpP2p1/P1P3P1/8/5N2/1p6/1P6/K7 w - - 0 5", L::FRAME_GAME_FUSE, Scope::Meeting, Threats::Asked, &given("f4")).expect("a position");
        let took = frame_game("1k6/pPpr2p1/P1P3P1/8/8/1p6/1P3N2/K7 w - - 0 4", L::FRAME_GAME_FUSE, Scope::Meeting, Threats::Asked).expect("a position");
        for (name, g) in [("one move from f6", &one), ("two moves from f6", &two), ("the rook has taken on d7", &took)] {
            println!("OBS frame game, goals, {name}: setter {}, ours {:?}, scope {:?}, won in {:?} by {:?}, verified {}, line {:?}, {} probes, {} positions, fused {}", g.setter, g.ours, g.scope, g.won_in, g.by, g.verified, g.line, g.positions, g.states, g.fused);
        }
        assert_eq!((one.won_in, one.by.as_deref(), one.verified), (Some(1), Some("unit:h5:f6"), true));
        assert_eq!((two.won_in, two.by.as_deref(), two.verified), (Some(2), Some("unit:f4:f6"), true));
        assert_eq!(two.line.first().map(String::as_str), Some("f4h5"));
        assert_eq!((took.won_in, took.setter.as_str()), (Some(1), "by hand"));
        assert!(took.by.as_deref().is_some_and(|x| x.starts_with("gain")) && took.line.first().map(String::as_str) == Some("c6d7"), "{:?} {:?}", took.by, took.line);
    }

    #[test]
    fn asking_the_threat_first_gives_the_same_answers_as_opening_every_move_with_fewer_probes() {
        let a = frame_game(QUEEN_GIVEN, 2_000, Scope::Meeting, Threats::Asked).expect("a position");
        let b = frame_game(QUEEN_GIVEN, 2_000, Scope::Meeting, Threats::Not).expect("a position");
        println!("OBS frame game, the threat asked first: {} probes, {} states, held {}, won in {:?}; every move opened: {} probes, {} states, held {}, won in {:?}", a.positions, a.states, a.held, a.won_in, b.positions, b.states, b.held, b.won_in);
        if !a.fused && !b.fused { assert_eq!((a.held, a.won_in), (b.held, b.won_in)); }
    }
}
