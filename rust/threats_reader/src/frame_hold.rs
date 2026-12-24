//! THE OTHER SIDE HOLDS: NEVER WON, SHOWN BY ONE REPLY TO EACH OF OUR MOVES (stage R; SYSTEM_SPEC 9, the bullet "DERIVED FACTS", (27);
//! docs/ANALYST_PLAN.md, the note of 2026-12-24 "THE OTHER SIDE HOLDS"; Kaveh, on what the engine lacks: "lets do the first", the first being
//! that it cannot say a position is NOT won, only that it found no win before its fuse). A child of `ask.rs`: a third KIND of the opening of
//! the game under a frame (`frame_game.rs`, the door `Opening`), beside breadth first and the proof by proof number.
//!
//! WHAT IT SHOWS. That we never win is a claim about EVERY move of ours and ONE reply of theirs: a set of positions of ours, the start among
//! them, such that after every move of ours from any of them the other side either has its goal met there or has a reply that comes back
//! into the set. Such a set is a strategy by which the other side holds for ever (the greatest fixed point of a safety game; a position that
//! comes back, the draw by repetition, is simply a position already in the set). It is GROWN, not searched for whole:
//!   a position of ours is opened: every legal move of ours, and what each leaves;
//!   a position of theirs is GOOD FOR THEM at once where a goal of theirs is met (`goals.rs`): it has no move and is not in check (`no move`);
//!     it is not in check, no mate of ours stands were it to pass, and it is n ahead of the start with what hangs taken off (`gain:<n>`);
//!     else it is given ONE reply, the first in an order (a mate of us, then a reply to a position already in the set, then the most units);
//!   a position of OURS is good for them at once, and is not opened, where their gain stands THERE (traced on the first run, 2026-12-24: of
//!     10000 positions of ours 3427 were positions where the other side had just made a queen, each opened into every move of ours only to
//!     find the gain standing one move later): no move of ours mates at once,
//!     none promotes, and they are n ahead of the start with the most we win by one exchange taken off;
//!   BROKEN is what we win, read backwards from the mate: a position of theirs that is mated, or whose every reply comes to a broken position
//!     of ours; a position of ours with a move to a broken position of theirs. When the position a reply came to is broken, the next reply
//!     in the order is given. Broken is for ever, so a reply once left is never taken again and the growing ends.
//!   THE END: nothing left to open and the start not broken: THE OTHER SIDE HOLDS, under the goals given. The start broken: we win (said, with
//!     no line). The fuse met: nothing is said.
//! WHY NOT THE OTHER KINDS for this question, each traced (2026-12-24, one run each, the rook puzzle with the king on h7): breadth first
//! follows EVERY reply of theirs, where they need one, and had 90625 positions of ours at 100000 probes, not closed; the proof with a count
//! says only "not within n moves" (86201 probes for 4); the proof with no count read 18050 positions and then went round among them without
//! an end, because a disproof that rests on a position met again on the path is never stored by the method.
//!
//! INTERFACE (written before the body; who calls: `frame_game.rs`, `frame_game_by` under `Opening::Hold`).
//!   `hold(seer, root, goals) -> Held { holds, broken, spent, ours, theirs, answers, verified }`
//!     `holds`: the end above; `broken`: the start is won by us; `spent`: the fuse was met; `ours`, `theirs`: positions of each in the set;
//!     `answers`: for each move of ours at the start, what the other side has against it (its goal met, or its reply);
//!     `verified`: the set walked again from the start BY THE RULES ALONE: every legal move of ours from every position in it comes to a
//!     position where the other side's goal is met as the rules and the counts say, or whose reply comes to a position of the set.
//!   THE DOOR OF THE REPLY (`replier`, traced on the second run: with the order above the other side gave its units away and the set did not
//!     close at 200000 probes, 7736 positions of ours with nothing left to it but its king): who names the reply tried FIRST at a position of
//!     theirs. None: the order alone. A function given from outside (a teacher's, the outside program's; `cs_threats.holds(replier=...)`): its
//!     reply first, the order after it. It ORDERS THE READING ONLY: the set is closed and walked again by the rules whoever named the replies.
//!   `holds(fen, fuse, setter, replier) -> Result<(Held, probes, microseconds), String>`: the same from a position's text (the Python door).
//! NOT IN IT, said: the count of fifty moves; a goal of theirs beyond `no move`, `mate` and `gain`; the shortest way for us where the start
//! is broken (the proof kind gives the line); that the goals given are the right ones (a gain of theirs that "stands" is a rule of thumb for
//! "we will not win from here", set by whoever sets the goals).
use super::frame_game::threats_of;
use super::goals::{balance, hangs, Goal, Goals};
use super::walk::{left, Left, Seer};
use super::*;
use crate::rules::{key, uci};
use rustc_hash::FxHashMap;
use std::collections::VecDeque;

struct Ours { pos: Chess, open: bool, broken: bool, /** their gain stands here: not opened */ good: bool, /** the positions of theirs whose reply now comes here */ taken_by: Vec<usize> }
struct Theirs { pos: Chess, /** the goal of theirs met here */ good: Option<String>, broken: bool, replies: Vec<Move>, at: usize, /** the position of ours the reply now given comes to */ to: Option<usize>, /** the positions of ours with a move to here */ from: Vec<usize> }

#[derive(Clone, Debug, Default)]
pub struct Held { pub holds: bool, pub broken: bool, pub spent: bool, pub ours: usize, pub theirs: usize, pub answers: Vec<(String, String)>, pub verified: bool }

struct Set<'a> { replier: &'a mut dyn FnMut(&Chess) -> Option<Move>, seer: &'a mut Seer, us: Color, gain: Option<i32>, their_start: i32, ours: Vec<Ours>, theirs: Vec<Theirs>, o_ix: FxHashMap<u128, usize>, t_ix: FxHashMap<u128, usize>, queue: VecDeque<usize> }

enum Do { BreakOurs(usize), BreakTheirs(usize), Reply(usize) }

impl Set<'_> {
    /// The goal of theirs met at a position where they are to move (None: none), by the table and the counts.
    fn good(&mut self, pos: &Chess) -> Result<Option<String>, ()> {
        let (l, chk, _) = left(self.seer, pos);
        match l { Left::Mate => return Err(()), Left::NoMove => return Ok(Some("the other side has no move".into())), _ => {} }
        if let (false, Some(by)) = (chk, self.gain) {
            let ahead = balance(pos, !self.us) - self.their_start;
            if ahead >= by && ahead - hangs(pos) >= by && threats_of(self.seer, pos).is_empty() { return Ok(Some(format!("the other side's gain stands, {ahead} ahead of the start"))); }
        }
        Ok(None)
    }
    fn ours_of(&mut self, pos: Chess) -> usize {
        let k = key(&pos);
        if let Some(i) = self.o_ix.get(&k) { return *i; }
        let mut good = stands_at_ours(&pos, self.us, self.gain, self.their_start);
        // no move of ours mates at once (a mate is a check: only those are asked)
        if good { for m in &pos.legal_moves() { let q = play(&pos, m); if q.is_check() && matches!(left(self.seer, &q).0, Left::Mate) { good = false; break; } } }
        self.ours.push(Ours { pos, open: good, broken: false, good, taken_by: vec![] });
        self.o_ix.insert(k, self.ours.len() - 1);
        self.ours.len() - 1
    }
    fn theirs_of(&mut self, pos: Chess) -> usize {
        let k = key(&pos);
        if let Some(i) = self.t_ix.get(&k) { return *i; }
        let (good, broken) = match self.good(&pos) { Ok(g) => (g, false), Err(()) => (None, true) };
        let mut replies: Vec<Move> = if good.is_some() || broken { vec![] } else { pos.legal_moves().into_iter().collect() };
        // the order of the replies (it orders the reading only): a mate of us, a position of ours already in the set, the most units
        let us = self.us;
        let rank = |s: &Set, m: &Move| { let q = play(&pos, m); (!q.is_checkmate(), !s.o_ix.contains_key(&key(&q)), -balance(&q, !us)) };
        let mut ranked: Vec<((bool, bool, i32), Move)> = replies.drain(..).map(|m| (rank(self, &m), m)).collect();
        ranked.sort_by_key(|x| x.0);
        let mut replies: Vec<Move> = ranked.into_iter().map(|x| x.1).collect();
        // the door of the reply: the one named from outside is tried first
        if !replies.is_empty() { if let Some(i) = (self.replier)(&pos).and_then(|m| replies.iter().position(|x| *x == m)) { let m = replies.remove(i); replies.insert(0, m); } }
        self.theirs.push(Theirs { pos, good, broken, replies, at: 0, to: None, from: vec![] });
        self.t_ix.insert(k, self.theirs.len() - 1);
        self.theirs.len() - 1
    }
    /// What follows from a position found broken, and the next reply where one is left (no recursion: a list of what is still to do).
    fn settle(&mut self, first: Do) {
        let mut todo = vec![first];
        while let Some(d) = todo.pop() {
            match d {
                Do::BreakOurs(p) => {
                    if self.ours[p].broken { continue; }
                    self.ours[p].broken = true;
                    for t in std::mem::take(&mut self.ours[p].taken_by) { if self.theirs[t].to == Some(p) { self.theirs[t].to = None; self.theirs[t].at += 1; todo.push(Do::Reply(t)); } }
                }
                Do::BreakTheirs(t) => {
                    if self.theirs[t].broken { continue; }
                    self.theirs[t].broken = true;
                    for p in self.theirs[t].from.clone() { todo.push(Do::BreakOurs(p)); }
                }
                Do::Reply(t) => {
                    if self.theirs[t].good.is_some() || self.theirs[t].broken || self.theirs[t].to.is_some() { continue; }
                    let mut given = false;
                    while self.theirs[t].at < self.theirs[t].replies.len() {
                        let next = play(&self.theirs[t].pos, &self.theirs[t].replies[self.theirs[t].at]);
                        let o = self.ours_of(next);
                        if !self.ours[o].broken {
                            self.theirs[t].to = Some(o);
                            self.ours[o].taken_by.push(t);
                            if !self.ours[o].open { self.queue.push_back(o); }
                            given = true;
                            break;
                        }
                        self.theirs[t].at += 1;
                    }
                    if !given { todo.push(Do::BreakTheirs(t)); }
                }
            }
        }
    }
    fn open(&mut self, p: usize) {
        if self.ours[p].open || self.ours[p].broken { return; }
        self.ours[p].open = true;
        let pos = self.ours[p].pos.clone();
        let mut made = vec![];
        for m in &pos.legal_moves() {
            if self.seer.spent() { self.ours[p].open = false; return; }
            let t = self.theirs_of(play(&pos, m));
            self.theirs[t].from.push(p);
            if self.theirs[t].broken { self.settle(Do::BreakOurs(p)); return; }
            made.push(t);
        }
        for t in made { if self.ours[p].broken { return; } self.settle(Do::Reply(t)); }
    }
}

/// Their gain standing at a position of ours, by the counts alone (the head): n ahead of the start with the most we win by one exchange taken
/// off, and no promotion of ours. (That no move of ours mates at once is asked beside it.)
fn stands_at_ours(pos: &Chess, us: Color, gain: Option<i32>, their_start: i32) -> bool {
    let Some(by) = gain else { return false };
    let moves = pos.legal_moves();
    if moves.iter().any(|m| m.is_promotion()) { return false; }
    let most = moves.iter().filter(|m| m.is_capture()).map(|m| crate::reader::exchange_gain(pos, m)).max().unwrap_or(0).max(0);
    balance(pos, !us) - their_start - most >= by
}

/// The set walked again by the rules alone (the head, `verified`).
fn verified(s: &Set, gain: Option<i32>, their_start: i32) -> bool {
    let mut seen = vec![false; s.ours.len()];
    let mut todo = vec![0usize];
    while let Some(p) = todo.pop() {
        if std::mem::replace(&mut seen[p], true) { continue; }
        if s.ours[p].broken { return false; }
        if s.ours[p].good {
            if !stands_at_ours(&s.ours[p].pos, s.us, gain, their_start) || s.ours[p].pos.legal_moves().iter().any(|m| play(&s.ours[p].pos, m).is_checkmate()) { return false; }
            continue;
        }
        for m in &s.ours[p].pos.legal_moves() {
            let after = play(&s.ours[p].pos, m);
            if after.is_checkmate() { return false; }
            if after.is_stalemate() { continue; }
            let Some(t) = s.t_ix.get(&key(&after)).map(|t| &s.theirs[*t]) else { return false };
            if t.good.is_some() {
                // their gain, by the counts: the one goal left that is not the rules' own word
                let ahead = balance(&after, !s.us) - their_start;
                if after.is_check() || !gain.is_some_and(|by| ahead >= by && ahead - hangs(&after) >= by) { return false; }
                continue;
            }
            let Some(o) = t.to else { return false };
            let Some(r) = t.replies.get(t.at) else { return false };
            if !after.legal_moves().contains(r) || key(&play(&after, r)) != key(&s.ours[o].pos) { return false; }
            todo.push(o);
        }
    }
    true
}

/// THE OTHER SIDE HOLDS (see the head).
pub fn hold(seer: &mut Seer, root: &Chess, goals: &Goals, replier: &mut dyn FnMut(&Chess) -> Option<Move>) -> Held {
    let us = root.turn();
    let gain = goals.theirs.iter().find_map(|x| match x { Goal::Gain { by } => Some(*by), _ => None });
    let their_start = balance(root, !us);
    let mut s = Set { replier, seer, us, gain, their_start, ours: vec![], theirs: vec![], o_ix: FxHashMap::default(), t_ix: FxHashMap::default(), queue: VecDeque::new() };
    let start = s.ours_of(root.clone());
    s.queue.push_back(start);
    while let Some(p) = s.queue.pop_front() {
        if s.seer.spent() || s.ours[0].broken { break; }
        s.open(p);
    }
    let spent = s.seer.spent() && !s.ours[0].broken;
    let mut out = Held { broken: s.ours[0].broken, spent, holds: !spent && !s.ours[0].broken, ours: s.ours.iter().filter(|x| x.open && !x.broken && !x.good).count(), theirs: s.theirs.len(), ..Default::default() };
    for m in &root.legal_moves() {
        let what = match s.t_ix.get(&key(&play(root, m))).map(|t| &s.theirs[*t]) {
            None => "not opened".to_string(),
            Some(t) if t.broken => "the other side cannot hold after it".to_string(),
            Some(t) => t.good.clone().unwrap_or_else(|| t.replies.get(t.at).map_or_else(|| "no reply given".to_string(), |r| format!("answered {}", uci(r)))),
        };
        out.answers.push((uci(m), what));
    }
    out.verified = out.holds && verified(&s, gain, their_start);
    out
}

/// The same from a position's text (the head).
pub fn holds(fen: &str, fuse: u64, setter: &dyn super::goals::Setter, replier: &mut dyn FnMut(&Chess) -> Option<Move>) -> Result<(Held, u64, f64), String> {
    let t0 = Instant::now();
    let root = parse_fen(fen)?;
    let mut seer = Seer::new(&root, fuse, cs_rep::asking::Order::Above);
    let h = hold(&mut seer, &root, &setter.goals(&root), replier);
    Ok((h, seer.probes, t0.elapsed().as_secs_f64() * 1e6))
}

#[cfg(test)]
mod tests {
    use super::super::frame_game::{frame_game_by, Opening, Scope, Threats};
    use super::super::goals::{Given, Goals};

    fn given(theirs: &[&str]) -> Given {
        let v = |x: &[&str]| x.iter().map(|s| s.to_string()).collect::<Vec<String>>();
        Given(Goals::parse(&v(&["mate"]), &v(theirs)).expect("goals"))
    }

    #[test]
    fn a_king_shut_in_with_every_move_of_ours_leaving_it_no_move_is_held_and_a_mate_in_one_is_not() {
        // the white king in the corner can only shuffle, and every move leaves Black's king no move or lets it shuffle back: K v K + shut pawns
        let theirs = ["mate", "no move", "gain:1"];
        let drawn = frame_game_by("k7/P7/K7/8/8/8/8/8 w - - 0 1", 20_000, Scope::Every, Threats::Asked, &given(&theirs), Opening::Hold, 0).expect("a position");
        println!("OBS frame hold, king and rook pawn on the seventh: never {}, fused {}, verified {}, {} probes, {} positions of ours; {:?}", drawn.never, drawn.fused, drawn.verified, drawn.positions, drawn.states, drawn.moves.iter().map(|m| (m.uci.as_str(), m.comes_to.as_str())).collect::<Vec<_>>());
        assert!(drawn.never && drawn.verified && !drawn.fused);
        let won = frame_game_by("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1", 20_000, Scope::Every, Threats::Asked, &given(&theirs), Opening::Hold, 0).expect("a position");
        assert!(!won.never && !won.fused && won.refuted_why.contains("cannot hold"));
    }
}
