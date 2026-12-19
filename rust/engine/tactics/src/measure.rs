//! PLAN 79.17 PART B, THE MEASURE OF PROGRESS AS A PIECE (SYSTEM_SPEC 7, "the small endings as the test of means and ends, and a measure of progress"; 8 the rule for choosing a move; piece: the opportunity policy, read by the wake).
//! PLAN 79.24 PART B: THE ATOMS, THE TERMS AND THEIR READING OF A POSITION (what needs no search) MOVED DOWN TO LAYER 3, cs_value::progress, and are re-exported here so every old path resolves (one copy). WHAT STAYS HERE BECAUSE IT NEEDS A SEARCH: the question
//! of October's criterion, `lowering` (is there a move of ours after which, within d of our moves and against every reply, the term is lower than held, or the game's end is found: the search of toward.rs with the leaf "the term is below the held value" read where it is
//! our turn) and `question` (79.18 B: the same counted against the lowest value held, a Fall or a Recovery). The measure never enters a line's value: it orders and names.
//! Called by: the binding (`measure_atoms`, `measure_lowers`), the wake (`cs_decision::wake`, the held goal), the miner's driver in Python.
pub use cs_value::progress::*;
use crate::toward::{toward_memo, Class, Verdict};
use cs_game::placed::Placed;
use cs_game::{Game, Role};
use cs_operator::Budget;

/// What October's question found: the first move (an index into the root's legal moves), how many of our moves the line takes, and whether the game's own end is what was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lowering { pub first: usize, pub moves: u32, pub game_end: bool, pub nodes: u64 }

/// Is there a move of ours at `s` (we are to move; `side` is the measure's side and the side to move) after which, within `d` of our moves and against every reply, the term is below `held` where it is our turn, or the game's end is ours? The search of toward.rs, deepened ply by ply to 2d - 1 plies and
/// one more for the reply; a leaf where it is our turn answers "win" when the term there is below `held`. None: no such line in the budget (a cut is a gap, never a result: `Err` of the budget is None as well, `cut` tells which).
pub fn lowering<G: Game + Placed>(g: &G, geo: &Geometry, s: &G::State, side: Role, term: &Term, held: &[i64], d: u32, history: &cs_rep::history::Seen, b: &mut Budget) -> (Option<Lowering>, bool) {
    if g.mover(s) != Some(side) || d == 0 { return (None, false); }
    let oracle = |gm: &G, st: &G::State| -> Option<Verdict> {
        if gm.mover(st) != Some(side) { return None; }
        let r = Reader::new(gm, geo, st, side);
        if term.atoms().iter().any(|a| match a { Atom::Region(x) | Atom::Span(x, _) | Atom::Edge(x) | Atom::Corner(x) | Atom::AxisEdge(x, _) => !r.present(*x), Atom::Dist(x, y) | Atom::Axis(x, y, _) => !r.present(*x) || !r.present(*y), Atom::Turn => false }) { return None; }
        if lower(&value(term, &r), held) { Some(Verdict::Win) } else { None }
    };
    let t = toward_memo(g, s, side, &oracle, history, 2 * d, None, b);          // PLAN 79.18: the same answers as `toward_with`, a position reached by another order of moves read once
    let best = t.of_class(Class::Win).into_iter().next();
    let found = best.map(|i| Lowering { first: i, moves: (t.depth + 1) / 2, game_end: t.root.iter().find(|r| r.0 == i).is_some_and(|r| crate::toward::is_game_win(r.2)), nodes: t.nodes });
    (found, t.cut)
}

/// PLAN 79.18 B (SYSTEM_SPEC 7, the measure of progress; piece: the measure): what the question of the held goal found. A FALL goes below the lowest value held and is the subgoal reached; a RECOVERY goes only below the value now (the term had risen above the lowest) and is not a subgoal reached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Found { Fall(Lowering), Recovery(Lowering) }

impl Found {
    pub fn lowering(&self) -> &Lowering { match self { Found::Fall(l) | Found::Recovery(l) => l }
    }
    pub fn is_fall(&self) -> bool { matches!(self, Found::Fall(_)) }
}

/// PLAN 79.18 B: THE QUESTION OF THE HELD GOAL, counted against what was held. `lowest` is the lowest value held so far and `now` the value in the position (never below `lowest`: a value below it is registered as an event before the question is asked). The first reading asks for a line of at most `d` of our moves after which
/// the term is below `lowest` against every reply; only where that was read to its end and found nothing, and `now` is above `lowest`, a second asks for a line below `now`. A cut (the budget) is a gap: it is returned as `cut` and nothing is said of what was not read. The history keys are the game's record: a position met before is a draw for the search, so it is never the end of a line that counts.
#[allow(clippy::too_many_arguments)]
pub fn question<G: Game + Placed>(g: &G, geo: &Geometry, s: &G::State, side: Role, term: &Term, lowest: &[i64], now: &[i64], d: u32, history: &cs_rep::history::Seen, b: &mut Budget) -> (Option<Found>, bool) {
    let (fall, cut) = lowering(g, geo, s, side, term, lowest, d, history, b);
    if let Some(l) = fall { return (Some(Found::Fall(l)), cut); }
    if cut || !lower(lowest, now) { return (None, cut); }
    let (rec, cut) = lowering(g, geo, s, side, term, now, d, history, b);
    (rec.map(Found::Recovery), cut)
}

/// THE SAME QUESTION BY PROOF NUMBER, A SECOND KIND (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A MEASURE OF PROGRESS BELONGS TO A CLASS"). `lowering` is the kind by depth (the search of toward.rs, deepened ply by ply) and is kept. This one gives the layer's own proof-number search
/// (`subgoal::proof_number::solve`, nothing of it written again) the problem "the term is below `held` where it is our turn, or the game's end is ours": a node is a state and the own moves left; PROVEN at a state other than the root with `side` to move and the term below `held`, or at an end
/// of the game `side` has won; DISPROVEN BY THE RULES at any other end; BY THE LIMIT with `side` to move and no own move left; the children are every legal move. It reads first where the other side has the fewest replies.
/// INTERFACE: `lowering_by_proof(g, geo, s, side, term, held, d, fuse) -> ByProof { proven, decided, line, plan, game_end, opened }`: `proven` a line of at most `d` of our moves exists against every reply; `decided` false where the fuse (the count of times a node's moves were made) was met;
/// `line` the moves of one line of the proof (ours the quickest proving, theirs the longest defence); `game_end` that line ends in the game's end. Called by the binding of the experiment `threats` (`rust/threats_reader`).
#[allow(clippy::type_complexity)]
pub struct ByProof<M> { pub proven: bool, pub decided: bool, pub line: Vec<M>, /** the plan of the proof: (the moves from the root, our proving move there) for every position of the proof where it is our turn */ pub plan: Vec<(Vec<M>, M)>, pub game_end: bool, pub opened: u64 }

struct LowerProblem<'a, G: Game + Placed> { g: &'a G, geo: &'a Geometry, side: Role, term: &'a Term, held: &'a [i64], fuse: u64, opened: u64, root: u64 }

impl<'a, G: Game + Placed> LowerProblem<'a, G> {
    fn status_of(&self, s: &G::State, left: u32) -> crate::subgoal::proof_number::Status {
        use crate::subgoal::proof_number::{Disproof, Status};
        if let Some(o) = self.g.outcome(s) { return if o[self.side] >= 100 { Status::Proven } else { Status::Disproven(Disproof::Rules) }; }
        if self.g.turn(s) != self.side { return Status::Open; }
        if self.g.key(s) != self.root {
            let r = Reader::new(self.g, self.geo, s, self.side);
            let here = self.term.atoms().iter().all(|a| match a { Atom::Region(x) | Atom::Span(x, _) | Atom::Edge(x) | Atom::Corner(x) | Atom::AxisEdge(x, _) => r.present(*x), Atom::Dist(x, y) | Atom::Axis(x, y, _) => r.present(*x) && r.present(*y), Atom::Turn => true });
            if here && lower(&value(self.term, &r), self.held) { return Status::Proven; }
        }
        if left == 0 { Status::Disproven(Disproof::Limit) } else { Status::Open }
    }
}

impl<'a, G: Game + Placed> crate::subgoal::proof_number::Problem for LowerProblem<'a, G> {
    type Node = (G::State, u32);
    type Key = u64;
    fn key(&self, n: &Self::Node) -> u64 { self.g.key(&n.0) }
    fn mover(&self, n: &Self::Node) -> crate::subgoal::proof_number::Mover { if self.g.turn(&n.0) == self.side { crate::subgoal::proof_number::Mover::Asker } else { crate::subgoal::proof_number::Mover::Defender } }
    fn reach(&self, n: &Self::Node) -> u32 { n.1 }
    fn status(&mut self, n: &mut Self::Node) -> crate::subgoal::proof_number::Status { self.status_of(&n.0, n.1) }
    fn children(&mut self, n: &mut Self::Node) -> crate::subgoal::proof_number::Expansion<Self::Node> {
        use crate::subgoal::proof_number::{Disproof, Expansion, Status};
        if self.opened >= self.fuse { return Expansion::Decided(Status::Disproven(Disproof::Path)); }
        self.opened += 1;
        let left = if self.g.turn(&n.0) == self.side { n.1 - 1 } else { n.1 };
        Expansion::Children(self.g.moves(&n.0).iter().map(|m| (self.g.apply(&n.0, m), left)).collect())
    }
    fn spent(&mut self) -> bool { self.opened >= self.fuse }
}

/// The length and first move of the proof below a proven node: our quickest proving move, their longest defence. `cut` is set where a line was left because it met a position of the path; an answer None that rests on such a cut holds for this path only and is NOT kept (2026-12-19, traced: a mate
/// proven with no line to show, the None of one path having been kept for every path).
#[allow(clippy::type_complexity)]
fn proof_line<G: Game + Placed>(p: &LowerProblem<G>, s: &G::State, left: u32, table: &crate::subgoal::proof_table::Table<u64>, memo: &mut std::collections::HashMap<u64, Option<(u32, Option<G::Move>)>>, path: &mut Vec<u64>, cut: &mut bool) -> Option<(u32, Option<G::Move>)> {
    let k = p.g.key(s);
    if let Some(v) = memo.get(&k) { return v.clone(); }
    if p.status_of(s, left) == crate::subgoal::proof_number::Status::Proven { return Some((0, None)); }
    if path.contains(&k) { *cut = true; return None; }
    if !table.peek(&k, left).is_some_and(|h| h.numbers.pn == 0) { return None; }
    path.push(k);
    let before = std::mem::replace(cut, false);
    let ours = p.g.turn(s) == p.side;
    let (mut best, mut whole): (Option<(u32, Option<G::Move>)>, bool) = (None, true);
    for m in p.g.moves(s) {
        match proof_line(p, &p.g.apply(s, &m), if ours { left.saturating_sub(1) } else { left }, table, memo, path, cut) {
            Some((n, _)) => { if match &best { None => true, Some((b, _)) => if ours { n + 1 < *b } else { n + 1 > *b } } { best = Some((n + 1, Some(m))); } }
            None => whole = false,
        }
    }
    path.pop();
    let out = if ours || whole { best } else { None };
    if out.is_some() || !*cut { memo.insert(k, out.clone()); }
    *cut = before || (out.is_none() && *cut);
    out
}

/// THE PLAN OF A PROOF: for every position of the proof where it is our turn, the moves played to reach it from the root and the proving move there (against EVERY reply, not the longest defence only). Following it reaches what was proven with no question asked again. Empty where it would
/// hold more than `limits::PROOF_PLAN_MOVES` moves of ours.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn plan_of<G: Game + Placed>(p: &LowerProblem<G>, s: &G::State, left: u32, table: &crate::subgoal::proof_table::Table<u64>, memo: &mut std::collections::HashMap<u64, Option<(u32, Option<G::Move>)>>, seq: &mut Vec<G::Move>, out: &mut Vec<(Vec<G::Move>, G::Move)>) -> bool {
    let (mut path, mut cut) = (vec![], false);
    let Some((_, Some(best))) = proof_line(p, s, left, table, memo, &mut path, &mut cut) else { return true };
    let ours = p.g.turn(s) == p.side;
    if ours {
        if out.len() >= crate::limits::PROOF_PLAN_MOVES { return false; }
        out.push((seq.clone(), best.clone()));
        seq.push(best.clone());
        let ok = plan_of(p, &p.g.apply(s, &best), left.saturating_sub(1), table, memo, seq, out);
        seq.pop();
        return ok;
    }
    for m in p.g.moves(s) {
        seq.push(m.clone());
        let ok = plan_of(p, &p.g.apply(s, &m), left, table, memo, seq, out);
        seq.pop();
        if !ok { return false; }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub fn lowering_by_proof<G: Game + Placed>(g: &G, geo: &Geometry, s: &G::State, side: Role, term: &Term, held: &[i64], d: u32, fuse: u64) -> ByProof<G::Move> {
    let mut p = LowerProblem { g, geo, side, term, held, fuse, opened: 0, root: g.key(s) };
    if g.mover(s) != Some(side) || d == 0 { return ByProof { proven: false, decided: true, line: vec![], plan: vec![], game_end: false, opened: 0 }; }
    let mut table = crate::subgoal::proof_table::Table::new();
    let answer = crate::subgoal::proof_number::solve(&mut p, &mut table, (s.clone(), d));
    let met = answer.spent || p.opened >= fuse;
    let proven = answer.numbers.pn == 0;
    let (mut line, mut plan, mut at, mut left) = (vec![], vec![], s.clone(), d);
    if proven {
        let mut memo = std::collections::HashMap::new();
        loop {
            let (mut path, mut cut) = (vec![], false);
            let Some((_, Some(m))) = proof_line(&p, &at, left, &table, &mut memo, &mut path, &mut cut) else { break };
            if g.turn(&at) == side { left = left.saturating_sub(1); }
            at = g.apply(&at, &m);
            line.push(m);
        }
        if !plan_of(&p, s, d, &table, &mut memo, &mut vec![], &mut plan) { plan.clear(); }
    }
    ByProof { proven, decided: proven || !met, game_end: proven && g.outcome(&at).is_some(), line, plan, opened: p.opened }
}
