//! THE FORCED LINE AND THE WALK UNDER A FRAME (stage I; SYSTEM_SPEC 9, the bullet "DERIVED FACTS", (17); docs/ANALYST_PLAN.md, the note of
//! 2026-12-23; Kaveh, on the rook puzzle: "the Black King's frame essentially does not touch any of the white pieces ... black is looping ... once
//! we go through this loop, then we basically should have the result cached ... if the board were 100 squares across, we could still do this").
//! A child of `ask.rs`; the other side's options are the questions of `options.rs`, asked of ONE table of questions kept along the whole search.
//!
//! THE LEMMA. Where the other side's reply is a function of a few facts the mover controls (its option set is one move), the position is a plan
//! for one side. The frame is what those questions read: a step of the mover that touches none of it leaves every answer standing, and a step that
//! brings the frame back to a reading it had is answered without a reading (the table's cutoff by what was read, `cs_rep::asking::Cutoff::Read`).
//!
//! INTERFACE (written before the body; who calls: `lib.rs`, the Python door `cs_threats.forced_line`; `experiments/explain/frame_walk.py`; the tests
//! below). `forced_line(fen, fuse) -> Result<Line, String>` for the side to move:
//!   (a) THE FORCED LINE. A search over the mover's legal moves, the fewest own moves first, in which the other side is followed only where
//!       `options[]@other` says it has exactly one move (the rules agreeing: castling and taking in passing are not in the table). No option and
//!       `check[]@other` 1 ends it won; no option and no check ends that line (the game is drawn there).
//!   (b) THE BLOW ONE CONDITION SHORT. At a node, a move that gives check after which every option left to the other side is a step of its king
//!       names the places stepped to as THE UNMET CONDITIONS (the mover does not bear on them once the blow is struck) and names THE SCOPE: the
//!       mover's other units that could ever bear on one of them (a king, a queen, a rook, a knight; a bishop of that colour of place; no pawn).
//!   (c) THE WALK. The same search with the mover's moves held to the scope, the blow tried first at each of its nodes; it ends where the blow
//!       leaves no option. Tried at a node before the node's own children are followed.
//!   `Line { won, moves (UCI, from the position given), walk_from (how many of them stand before the walk; None: no walk), blow, unmet, scope,
//!           verified (the line played over by the rules: each reply the only legal move, the end mate), positions (probes made), fused, work (by
//!           kind of question: readings by a way, cutoffs), entries, microseconds, along }`.
//!   `along`: THE LINE ASKED AGAIN OF A FRESH TABLE, a position at a time, where the other side is to move: (ply, the move just made, its options,
//!           then for each kind of question the readings by a way and the cutoffs at that position, and the names read and cut in order). It shows
//!           what a loop costs the second time.
//! `positions` counts PROBES: one position of the other side asked its check and its options. The fuse is on them.
//! NOT IN IT, said: a reply set of more than one move; the walk as arithmetic with no step verified (the lemma over every place at once); the
//! fifty-move count and the repetition of a position (a line found is short of both on the board as it is; nothing here counts them); a blow that
//! needs two units to come. Every reply of the other side followed is `frame_game.rs` (stage J), which shares the table and the probe of this file.
use super::options::{options_held, Options, CHECK, OPTIONS};
use super::*;
use crate::rules::uci;
use cs_rep::asking::Order;
use std::collections::{BTreeSet, VecDeque};

/// What `forced_line` gives (see the head).
#[derive(Clone, Debug, Default)]
pub struct Line {
    pub won: bool,
    pub moves: Vec<String>,
    pub walk_from: Option<usize>,
    pub blow: Option<String>,
    pub unmet: Vec<String>,
    pub scope: Vec<String>,
    pub verified: bool,
    pub positions: u64,
    pub fused: bool,
    pub work: Vec<(String, u64, u64)>,
    pub entries: usize,
    pub microseconds: f64,
    pub along: Vec<Along>,
}

/// One position of the line found, asked of a fresh table kept along the line (the head, `along`).
#[derive(Clone, Debug, Default)]
pub struct Along { pub ply: usize, pub by: String, pub options: usize, pub check: bool, pub work: Vec<(String, u64, u64)>, pub read: Vec<String>, pub cut: Vec<String> }

/// The line asked again of a fresh table, the other side's positions only.
fn along(root: &Chess, moves: &[Move], order: Order) -> Vec<Along> {
    let mut seer = Seer::new(root, u64::MAX, order);
    let (mut pos, mut out) = (root.clone(), vec![]);
    for (k, m) in moves.iter().enumerate() {
        pos = play(&pos, m);
        if k % 2 == 1 { continue; }
        let before: BTreeMap<String, (u64, u64)> = seer.t.work().into_iter().map(|(n, r, c)| (n, (r, c))).collect();
        let (check, opts) = seer.see(&pos);
        let work = seer.t.work().into_iter().map(|(n, r, c)| { let b = before.get(&n).copied().unwrap_or((0, 0)); (n, r - b.0, c - b.1) }).collect();
        out.push(Along { ply: k + 1, by: uci(m), options: opts.len(), check, work, read: seer.read.clone(), cut: seer.cut.clone() });
    }
    out
}

/// The one table kept along the search: a position is stepped to by the change of rows between it and the last one asked.
pub(super) struct Seer { pub(super) t: Table, order: Order, cells: Vec<Fact>, pub(super) probes: u64, fuse: u64, /** the time past which it counts as spent (stage U: a limit of time beside the limit of probes) */ pub(super) until: Option<std::time::Instant>, read: Vec<String>, cut: Vec<String> }

impl Seer {
    pub(super) fn new(pos: &Chess, fuse: u64, order: Order) -> Seer { let mut t = Table::new(); t.order(order); Seer { t, order, cells: rows_of(pos), probes: 0, fuse, until: None, read: vec![], cut: vec![] } }
    pub(super) fn spent(&self) -> bool { self.probes >= self.fuse || self.until.is_some_and(|t| std::time::Instant::now() >= t) }
    /// Whether the side to move of `pos` is in check, and its options, as the table answers.
    fn see(&mut self, pos: &Chess) -> (bool, Vec<(Square, Square)>) {
        self.probes += 1;
        let now = rows_of(pos);
        // THE TABLE IS HELD TO A SIZE (2026-12-23, traced on the proof under a frame: a probe cost 3 ms once the table carried the entries of
        // thousands of positions far apart, against 0.1 ms on a line): past `limits::SEER_ENTRIES` entries it is begun again, the order kept
        if self.t.counts().entries > L::SEER_ENTRIES { self.t = Table::new(); self.t.order(self.order); }
        let c = Change::between(&self.cells, &now);
        if !(c.added.is_empty() && c.removed.is_empty()) { self.t.step(c); }
        self.cells = now;
        let side = side_of(pos.turn());
        let (qc, qo) = (name_of(CHECK, &[], side, &[]), name_of(OPTIONS, &[], side, &[]));
        self.t.want(qc.clone(), L::ASK_STAKE);
        self.t.want(qo.clone(), L::ASK_STAKE);
        let idx = FactIndex::new(&self.cells);
        let ways: [&dyn Way; 1] = [&Options];
        let ran = self.t.run(&ways, &idx, L::ASK_BUDGET);
        self.read = ran.rounds.iter().map(|r| r.read.text()).collect();
        self.cut = ran.rounds.iter().flat_map(|r| r.cut.iter().map(|n| n.text())).collect();
        (self.t.answer(&qc).is_some_and(|a| a.least > 0), options_held(&self.t, side))
    }
}

/// What a move of the mover leaves the other side: lost (mate), drawn at once (no move, no check), one reply (the reply), or more.
pub(super) enum Left { Mate, NoMove, One(Move), More }

pub(super) fn left(seer: &mut Seer, after: &Chess) -> (Left, bool, Vec<(Square, Square)>) {
    let (chk, opts) = seer.see(after);
    let legal = after.legal_moves();
    let l = if opts.is_empty() && legal.is_empty() { if chk { Left::Mate } else { Left::NoMove } }
        else if opts.len() == 1 && legal.len() == 1 { Left::One(legal[0].clone()) }
        else { Left::More };
    (l, chk, opts)
}

/// A blow one condition short (the head, (b)).
#[derive(Clone, Debug)]
struct Blow { from: Square, to: Square, role: Role, unmet: Vec<Square> }

fn could_bear(role: Role, from: Square, p: Square) -> bool {
    match role { Role::Pawn => false, Role::Bishop => from.is_light() == p.is_light(), _ => true }
}

/// THE WALK (the head, (c)): the moves from `start` to the mate, the blow last; None where the scope's positions are spent without one.
fn walk(seer: &mut Seer, start: &Chess, blow: &Blow, scope: &[Square]) -> Option<Vec<Move>> {
    struct Node { pos: Chess, scope: Vec<Square>, parent: Option<usize>, by: Vec<Move> }
    let path = |nodes: &[Node], mut i: usize, tail: Vec<Move>| -> Vec<Move> {
        let mut parts: Vec<Vec<Move>> = vec![tail];
        loop { parts.push(nodes[i].by.clone()); match nodes[i].parent { Some(p) => i = p, None => break } }
        parts.into_iter().rev().flatten().collect()
    };
    let mut nodes = vec![Node { pos: start.clone(), scope: scope.to_vec(), parent: None, by: vec![] }];
    let mut seen: BTreeSet<String> = BTreeSet::from([start.board().to_string()]);
    let mut queue: VecDeque<usize> = VecDeque::from([0]);
    while let Some(i) = queue.pop_front() {
        let (pos, sc) = (nodes[i].pos.clone(), nodes[i].scope.clone());
        let legal = pos.legal_moves();
        if i > 0 {
            if let Some(b) = legal.iter().find(|m| m.from() == Some(blow.from) && m.to() == blow.to && m.role() == blow.role && !m.is_promotion()) {
                if seer.spent() { return None; }
                if let (Left::Mate, _, _) = left(seer, &play(&pos, b)) { return Some(path(&nodes, i, vec![b.clone()])); }
            }
        }
        for m in legal.iter().filter(|m| m.from().is_some_and(|f| sc.contains(&f))) {
            if seer.spent() { return None; }
            let after = play(&pos, m);
            match left(seer, &after).0 {
                Left::Mate => return Some(path(&nodes, i, vec![m.clone()])),
                Left::One(r) => {
                    let next_pos = play(&after, &r);
                    if !seen.insert(next_pos.board().to_string()) { continue; }
                    let mut s2: Vec<Square> = sc.iter().map(|x| if Some(*x) == m.from() { m.to() } else { *x }).filter(|x| *x != r.to()).collect();
                    s2.sort();
                    nodes.push(Node { pos: next_pos, scope: s2, parent: Some(i), by: vec![m.clone(), r] });
                    queue.push_back(nodes.len() - 1);
                }
                _ => {}
            }
        }
    }
    None
}

/// The line played over by the rules: from `root`, every reply of the other side its only legal move, the end mate.
fn verified(root: &Chess, moves: &[Move]) -> bool {
    let mut pos = root.clone();
    for (k, m) in moves.iter().enumerate() {
        let legal = pos.legal_moves();
        if !legal.contains(m) || (k % 2 == 1 && legal.len() != 1) { return false; }
        pos = play(&pos, m);
    }
    pos.is_checkmate()
}

/// THE FORCED LINE for the side to move (see the head).
pub fn forced_line(fen: &str, fuse: u64) -> Result<Line, String> { forced_line_by(fen, fuse, Order::Above) }

/// The same with the kind of the table's door `Order` named (the tests hold the two kinds side by side).
pub fn forced_line_by(fen: &str, fuse: u64, order: Order) -> Result<Line, String> {
    struct Node { pos: Chess, parent: Option<usize>, by: Vec<Move> }
    let root = parse_fen(fen)?;
    let t0 = Instant::now();
    let mover = root.turn();
    let mut seer = Seer::new(&root, fuse, order);
    let mut nodes = vec![Node { pos: root.clone(), parent: None, by: vec![] }];
    let mut seen: BTreeSet<String> = BTreeSet::from([root.board().to_string()]);
    let mut queue: VecDeque<usize> = VecDeque::from([0]);
    let mut found: Option<(usize, Vec<Move>, Option<(Blow, Vec<Square>)>)> = None;
    'search: while let Some(i) = queue.pop_front() {
        let pos = nodes[i].pos.clone();
        let (mut blows, mut children): (Vec<Blow>, Vec<(Move, Move)>) = (vec![], vec![]);
        for m in &pos.legal_moves() {
            if seer.spent() { break 'search; }
            let after = play(&pos, m);
            let (l, chk, opts) = left(&mut seer, &after);
            match l {
                Left::Mate => { found = Some((i, vec![m.clone()], None)); break 'search; }
                Left::NoMove => continue,
                Left::One(r) => children.push((m.clone(), r)),
                Left::More => {}
            }
            let king = after.board().king_of(!mover);
            if chk && !m.is_promotion() && !m.is_castle() && opts.len() == after.legal_moves().len() && opts.iter().all(|(f, _)| Some(*f) == king) {
                if let Some(from) = m.from() {
                    let mut unmet: Vec<Square> = opts.iter().map(|(_, t)| *t).collect();
                    unmet.sort();
                    unmet.dedup();
                    blows.push(Blow { from, to: m.to(), role: m.role(), unmet });
                }
            }
        }
        blows.sort_by_key(|b| b.unmet.len());
        for b in &blows {
            let board = pos.board();
            let scope: Vec<Square> = board.by_color(mover).into_iter().filter(|&f| f != b.from && board.role_at(f).is_some_and(|r| b.unmet.iter().any(|p| could_bear(r, f, *p)))).collect();
            if scope.is_empty() { continue; }
            if let Some(tail) = walk(&mut seer, &pos, b, &scope) { found = Some((i, tail, Some((b.clone(), scope)))); break 'search; }
            if seer.spent() { break 'search; }
        }
        for (m, r) in children {
            let next_pos = play(&play(&pos, &m), &r);
            if !seen.insert(next_pos.board().to_string()) { continue; }
            nodes.push(Node { pos: next_pos, parent: Some(i), by: vec![m, r] });
            queue.push_back(nodes.len() - 1);
        }
    }
    let mut out = Line { positions: seer.probes, fused: seer.spent() && found.is_none(), work: seer.t.work(), entries: seer.t.counts().entries, ..Default::default() };
    if let Some((mut i, tail, walked)) = found {
        let mut parts: Vec<Vec<Move>> = vec![];
        loop { parts.push(nodes[i].by.clone()); match nodes[i].parent { Some(p) => i = p, None => break } }
        let head: Vec<Move> = parts.into_iter().rev().flatten().collect();
        if let Some((b, scope)) = walked {
            out.walk_from = Some(head.len());
            out.blow = Some(format!("{}{}", b.from, b.to));
            out.unmet = b.unmet.iter().map(|x| x.to_string()).collect();
            out.scope = scope.iter().map(|x| x.to_string()).collect();
        }
        let all: Vec<Move> = head.into_iter().chain(tail).collect();
        out.won = true;
        out.verified = verified(&root, &all);
        out.along = along(&root, &all, order);
        out.moves = all.iter().map(uci).collect();
    }
    out.microseconds = t0.elapsed().as_secs_f64() * 1e6;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const AFTER_THE_KING_TAKES: &str = "8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 2";
    const AFTER_A2: &str = "8/8/7B/8/7K/1B6/pp6/bk6 w - - 0 5";

    #[test]
    fn the_rook_puzzle_is_won_by_a_forced_line_then_a_walk_of_the_king_named_by_the_blow_one_condition_short() {
        let l = forced_line(AFTER_THE_KING_TAKES, L::FORCED_LINE_FUSE).expect("a position");
        println!("OBS forced line, the rook puzzle after the king takes: won {}, verified {}, {} plies ({}), the walk from ply {:?}, blow {:?}, unmet {:?}, scope {:?}; {} probes, {} entries, {:.0} microseconds; work {:?}",
            l.won, l.verified, l.moves.len(), l.moves.join(" "), l.walk_from, l.blow, l.unmet, l.scope, l.positions, l.entries, l.microseconds, l.work);
        assert!(l.won && l.verified && !l.fused);
        assert_eq!(l.moves.len(), 19, "the mate in ten");
        assert_eq!(&l.moves[..6], ["a6d3", "b1a2", "d3c4", "a2b1", "c4b3", "a3a2"], "the forced line before the walk");
        assert_eq!((l.walk_from, l.blow.as_deref(), l.unmet.clone(), l.scope.clone()), (Some(6), Some("b3c2"), vec!["c2".to_string()], vec!["h4".to_string()]));
    }

    #[test]
    fn the_walk_from_four_places_of_the_king_and_the_kings_options_are_not_read_again_once_the_loop_comes_back() {
        // the position after a2 with the white king on other places: the same blow, the same unmet condition, a shorter or a longer walk
        let mut owns = vec![];
        for (k, fen) in [("e2", "8/8/7B/8/8/1B6/pp2K3/bk6 w - - 0 5"), ("g4", "8/8/7B/8/6K1/1B6/pp6/bk6 w - - 0 5"), ("h4", AFTER_A2), ("g6", "8/8/6KB/8/8/1B6/pp6/bk6 w - - 0 5")] {
            for order in [Order::Above, Order::Below] {
                let l = forced_line_by(fen, L::FORCED_LINE_FUSE, order).expect("a position");
                assert!(l.won && l.verified, "{fen}: {l:?}");
                assert_eq!((l.blow.as_deref(), l.walk_from), (Some("b3c2"), Some(0)), "{fen}");
                let own = l.moves.len().div_ceil(2);
                let read: u64 = l.work.iter().map(|(_, r, _)| *r).sum();
                let cut: u64 = l.work.iter().map(|(_, _, c)| *c).sum();
                println!("OBS walk, the white king on {k}, order {order:?}: mate in {own} own moves, {} probes, {read} readings by a way, {cut} cutoffs, {:.2} readings a probe, {} entries, {:.0} microseconds", l.positions, read as f64 / l.positions as f64, l.entries, l.microseconds);
                let (r, c) = l.along.iter().fold((0, 0), |(r, c), a| (r + a.read.len(), c + a.cut.len()));
                println!("OBS walk, the white king on {k}, order {order:?}, the line asked again of a fresh table: {r} readings by a way and {c} cutoffs over {} positions", l.along.len());
                if order == Order::Below { continue; }
                owns.push(own);
                for a in &l.along { println!("OBS walk, the white king on {k}, the line asked again: ply {} after {}: {} options, check {}; read {}; cut {}", a.ply, a.by, a.options, a.check, a.read.join(" "), a.cut.join(" ")); }
                // THE LOOP: once the black king has stood on b1 and on c1 (the first two positions of the line), a step of its own is asked again
                // under the same name and no way reads it: the reason it may or may not step there is what it was
                for a in l.along.iter().skip(2).filter(|a| a.ply < l.moves.len()) {
                    for n in &a.read { assert!(!(n.starts_with("option(b1,") || n.starts_with("option(c1,")), "{k}, ply {}: {n} was read again by a way", a.ply); }
                }
            }
        }
        assert!(owns[0] < owns[2], "the king farther away walks longer: {owns:?}");
    }
}
