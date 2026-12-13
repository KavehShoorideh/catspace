//! PLAN 79.123, THE READ SET OF A PROOF OF THE PROOF-NUMBER SEARCH (SYSTEM_SPEC 11 blocks "Abstractions mined from proofs" and "A piece that reproduces a known method is the known method"; ledger rows 113, 112; piece: tactical reasoner, layer 4, read by no decision).
//! Game-free: it names no object of a game. It asks the rules only through `Game` and `Placed` (the legal replies, the steps a unit may make) and speaks the vocabulary of `sheet::delta` (the cells and places a
//! position's atoms are about, `Digest`, `Touch`). The one item of a game it reads is GIVEN by the caller: the royal kind (rules/given/<game>/royal.json, SYSTEM_SPEC 5 first block: "the king is royal": a step after which the side's royal unit is borne on is refused).
//!
//! WHAT IT IS. A proof the search found at a position stands at another position without reading where the two differ only in what the proof's QUESTIONS were not about. The read set is what the questions were about, in cells and places, so that an
//! absence the proof relied on is covered too (a later bearer on a place read touches that place). It is NOT the atoms that happened to be true. Only PROOFS get a read set here: a disproof reads every try of the asker and is large; it is not built.
//!
//! METHOD AND SOURCE (looked up; the numbered steps and the departures are in docs/ANALYST_PLAN.md, `## 79.123 BUILT`, (1)): relevance-zone-based search, Shih, Wu, Wei and Wu, "A Novel Approach to Solving Goal-Achieving Problems for Board Games", AAAI 2022
//! (arXiv 2112.02563, sections 3.1 to 3.5 and algorithm 1), which builds on the relevance zone of lambda search (Thomsen 2000). A zone is a set of places such that every position with the same pattern on it and the same side to move is won too (RZ-1); a superset of a
//! zone is a zone (ZX-1); a won leaf gives the zone its own test read (alg. 1 line 2); an OR node won by a step gives the child's zone with the step, dilated (line 9); an AND node gives the union of its children's zones, dilated (lines 18, 24); the replay is
//! consistent where the defender's steps inside the zone are the same in the matching position (CR-1), its steps outside leave the zone as it is (CR-2) and the asker's step stays legal with the same effect (CR-3). Our departures (the plan note says why): the
//! AND node's null-move shrink of the must-play region is not used (the search here reads every reply); the DILATION is ours and asks the rules, naming no game: (a) a step read is dilated by what bears on its unit, by what bears on either of its places
//! or runs through them, and, for the asker's step (CR-3: it must stay allowed; 79.64 READ (b), second cause), by what bears on the mover's units of the kind the rules keep from being borne on (the royal kind, GIVEN, rules/given/<game>/royal.json; where the
//! caller gives none, by the cells of every unit of the mover's side); (b) what was read to make the replies (CR-1, CR-2, and 79.64's first cause: a unit freed to new steps): every unit of the replying side that has a reply, or no step at all, is read
//! with its own atoms and what bears on it, and so is the replying side's royal unit always (its steps are refused for its own sake, where it would stand, so a place it may not step to now only because a unit of its side stands there is part of the
//! question; found by the replay on record 8ADO5, see the plan note); a step the rules REFUSE (a step the unit may make, `Placed::reach_from`, that is not a legal reply) is read through what refuses it, by the given meaning of royal (`Reader::refusers`): the units of the other
//! side whose bearing, as the board's relations show it before the step, reaches the replying side's royal unit after the step: each such bearing (its atom) read, with the places of its line beyond the unit stepping away; a unit all of whose steps are
//! refused is then NOT read itself. A refusal with no such unit (or with no royal kind given) makes the read set the whole position. (Two first forms were left, each with its print in the plan note: the smallest set of units whose removal lets the step be
//! made, for the rules refuse a board without a royal unit, so a refusal that stands on the other side's royal unit could not be explained; and the board after the step made by `Placed::relocate`, for the rules refuse to make it where the two royal
//! units would stand side by side.)
//!
//! INTERFACE (written before the body).
//!   `ReadSet { cells, places, whole }`                         the cells and places a proof's questions were about; `whole`: a question whose read set is not known was asked (the whole position is read: the set says nothing).
//!   `ReadSet::stands_at(&self, found_at: &Digest, other: &Digest) -> bool`   THE RULE OF USE, written once, here: a proof found at the position `found_at` stands at the position `other` where `Touch::between(found_at, other)` holds nothing of the read set
//!                                                              (and the set is not whole). THE CALLER says the rest of the rule: the same side to move and the same own moves left. A position is what the table's key holds (the units and the side to move); what it
//!                                                              does not hold (the rights, the counters, the line that led there) the read set does not hold either: the same debt as the table (`proof_table.rs`), said here.
//!   `ReadSet::places_read(&self) -> usize`                      the places the set holds (a cell counts by its place, as `Touch::hits` compares it): its size against the board's.
//!   `digest_of(game, board, state) -> Digest`                    the digest the rule of use compares (`sheet::delta::Digest::of` over the position's graph, no goal unit marked).
//!   `proof_reads(game, board, root, trace, royal) -> ProofReads<S>`    THE READ SETS OF A PROOF TREE: `trace` is a stretch of the end of the game as the proof-number kind left it (`subgoal::StretchTrace`, the verdicts of the table on its nodes), `root`
//!                                                              the position its pictures start from, `royal` the kind the rules keep from being borne on (GIVEN; None: every unit of the mover is read for its step to stay allowed). Every position of the tree, in the order of the print (pictures in turn, a position before its steps, a step's replies in turn), is rebuilt from
//!                                                              `root` by its steps and replies and given (`PosRead`) its state, its key, its parent (position, step), the reply that led to it, the search's verdict, the own moves made, whether it
//!                                                              was opened, and, where the search PROVED it, its read set, composed along the proof: an asker's position takes what was read to make its proving step (the first step proven, as
//!                                                              the replay and the mining take it) and the goal it was read against, with the read set of the step; a proven step that ends it (the rules end the game with our win: what was
//!                                                              read to say the side to move has no reply there; the floor of the end, `replies::end_had`: the goal's places after the step and after every reply, and what was read to make the
//!                                                              replies) takes that; any other proven step takes what was read to make the replies and the union over every reply (a reply the rules end with our win: the end there; a reply a
//!                                                              line standing answered: the whole position, that reading is off by default and not read here). A proven position the tree does not open (the table held it) takes the read set
//!                                                              of a position of the same key the tree opened, else it is whole. `ProofReads::stats` counts the work (positions rebuilt, digests made, refusals explained, refusals left
//!                                                              unexplained, seconds).
//!   `replies_read(game, board, state, side, royal) -> (ReadSet, ReadStats)`  what was read to make the replies of `side` at one position (the side to move, or where the rules ended the game the side that would have moved): the part an AND node and
//!                                                              the rules' end ask, for a test or a print.
//!   `tree_order(trace) -> Vec<&PosTrace>`                        the positions of a trace in the order `proof_reads` gives them, for a caller that walks the trace beside the read sets (the print, the replay of the test).
//!   `ProofReads::siblings(i) -> Vec<usize>`                    the other positions the same step's replies made (the other side's other moves into a position of ours); `ProofReads::opened_below(i) -> u64` the positions the search opened in the tree under `i`, `i` with them.
//! WHO CALLS. The print of the trees (`decision/examples/proof_tree_print.rs`, a line kind `R`), the measure (`decision/examples/proof_read_print.rs`) and the tests (`decision/tests/proof_read_79_123.rs`, `tactics/tests/proof_read_79_123.rs`). It is
//! called AFTER a decision, on its record (the trace is made where the record switch is on): nothing in a decision calls it, so the answers and the positions a search opens are the same with it and without it by construction.
use crate::progress::whole_key;
use crate::sheet::delta::{AtomSig, Digest, TDesc, Touch};
use crate::sheet::fates::Cell;
use crate::sheet::patterns::Board as AtomBoard;
use crate::subgoal::{PosTrace, StretchTrace};
use cs_game::graph::Static;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::Game;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;

/// What a proof's questions were about (see the head). PLAN 79.123, SECOND STEP: `zone` is the read set as the published method writes it, PLACES whose occupancy decides every answer the proof read (`stands_on`); `cells` and `places` are the first
/// form, read by `Touch` (`stands_at`), kept beside it for one measurement.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReadSet { pub cells: BTreeSet<Cell>, pub places: BTreeSet<Place>, pub whole: bool, pub zone: BTreeSet<Place> }

/// THE OCCUPANCY of a position, place by place: what stands there (owner, kind), or nothing. What the zone's rule of use compares.
pub type Occ = Vec<Option<(cs_game::Role, Kind)>>;

/// The occupancy of a position (`Placed::cells`, one entry a place).
pub fn occupancy_of<G: Game + Placed>(g: &G, s: &G::State) -> Occ {
    let mut o: Occ = vec![None; g.place_names().len()];
    for c in g.cells(s) { o[c.2 as usize] = Some((c.0, c.1)); }
    o
}

impl ReadSet {
    /// The read set of a question whose read set is not known: the whole position.
    pub fn whole() -> ReadSet { ReadSet { whole: true, ..ReadSet::default() } }
    pub fn union(&mut self, o: &ReadSet) { self.cells.extend(o.cells.iter().copied()); self.places.extend(o.places.iter().copied()); self.whole |= o.whole; self.zone.extend(o.zone.iter().copied()); }
    /// The places the first form holds: its places and the places of its cells.
    pub fn places_read(&self) -> usize { let mut p: BTreeSet<Place> = self.places.clone(); p.extend(self.cells.iter().map(|c| c.2)); p.len() }
    /// THE FIRST RULE OF USE (kept for one measurement): the proof found at `found_at` stands at `other` where nothing they differ in is in the set, as `Touch` says it. The caller says that the side to move and the own moves left are the same.
    pub fn stands_at(&self, found_at: &Digest, other: &Digest) -> bool {
        if self.whole { return false; }
        let (cells, places): (Vec<Cell>, Vec<Place>) = (self.cells.iter().copied().collect(), self.places.iter().copied().collect());
        !Touch::between(found_at, other).hits(&cells, &places)
    }
    /// THE RULE OF USE OF THE ZONE (RZ-1 of the published method): the proof found at `found_at` stands at `other` where every place of the zone holds the same (the same owner and kind, or nothing). The caller says that the side to move and the own moves
    /// left are the same; what the occupancy does not hold (the rights, the counters, the line) is the table's debt.
    pub fn stands_on(&self, found_at: &Occ, other: &Occ) -> bool { !self.whole && self.zone.iter().all(|&p| found_at[p as usize] == other[p as usize]) }
}

/// The digest the rule of use compares (see the head).
pub fn digest_of<G: Game + Placed>(g: &G, board: &Static, s: &G::State) -> Digest {
    let part = board.position(g, s);
    let b = AtomBoard::new(board, &part, None);
    Digest::of(&b, &part)
}

/// One position of the tree, as `proof_reads` gives it (see the head).
#[derive(Debug, Clone)]
pub struct PosRead<S> { pub state: Option<S>, pub key: u64, pub parent: Option<(usize, usize)>, pub via: String, pub proof: &'static str, pub own: u32, pub expanded: bool, pub read: Option<ReadSet> }

/// What the work cost (see the head).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ReadStats { pub positions: u64, pub digests: u64, pub explained: u64, pub unexplained: u64, pub seconds: f64 }

/// The read sets of one proof tree (see the head).
#[derive(Debug, Clone)]
pub struct ProofReads<S> { pub nodes: Vec<PosRead<S>>, pub stats: ReadStats }

impl<S> ProofReads<S> {
    /// The other positions made by the replies of the step `i` hangs from.
    pub fn siblings(&self, i: usize) -> Vec<usize> {
        let Some(p) = self.nodes[i].parent else { return vec![] };
        (0..self.nodes.len()).filter(|&j| j != i && self.nodes[j].parent == Some(p)).collect()
    }
    /// The positions the search opened in the tree under `i`, `i` with them.
    pub fn opened_below(&self, i: usize) -> u64 {
        let mut n = u64::from(self.nodes[i].expanded);
        for j in 0..self.nodes.len() { if self.nodes[j].parent.is_some_and(|(p, _)| p == i) { n += self.opened_below(j); } }
        n
    }
}

/// A position of the tree flattened, with what the composition needs: its trace and, for each step, the index of the position each reply made (None: the rules ended it, or a line standing answered it).
struct Flat<'t> { t: &'t PosTrace, kids: Vec<Vec<Option<usize>>> }

/// The questions' read sets of one tree (the work of `proof_reads`). `src[p]`: the places from which some unit (any owner, any kind) would bear on or step to `p`, and `tgt[(owner, kind, q)]`: the places a unit standing on `q` would bear on or step to,
/// both as the rules answer them (`Placed::bearing_from`, `Placed::reach_from`) at the position the tree starts from, once a tree.
struct Reader<'a, G: Game + Placed> { g: &'a G, board: &'a Static, royal: Option<Kind>, digests: HashMap<u64, Rc<Digest>>, replies: HashMap<u64, ReadSet>, stats: ReadStats, occs: HashMap<u64, Rc<Occ>>, src: Vec<Vec<Place>>, tgt: HashMap<(cs_game::Role, Kind, Place), Vec<Place>> }

impl<'a, G: Game + Placed> Reader<'a, G> {
    /// A reader of one tree whose positions start from `at` (where the rules are asked, once, from which places each place could be borne on or stepped to).
    fn new(g: &'a G, board: &'a Static, royal: Option<Kind>, at: &G::State) -> Self {
        let np = g.place_names().len();
        let mut src: Vec<Vec<Place>> = vec![vec![]; np];
        let mut tgt = HashMap::new();
        let b = board.board();
        for o in 0..g.roles().len() {
            for k in 0..g.kind_names().len() as Kind {
                for q in 0..np as Place {
                    let mut t = g.bearing_from(at, o, k, q);
                    t.extend(g.reach_from(at, o, k, q));
                    // what a unit reaches along a line is read by the rays, as the lines stand where it is asked; here only what it reaches off every line through it
                    t.retain(|&p| !b.share_line(p, q));
                    t.sort_unstable(); t.dedup();
                    for &p in &t { if !src[p as usize].contains(&q) { src[p as usize].push(q); } }
                    tgt.insert((o, k, q), t);
                }
            }
        }
        Reader { g, board, royal, digests: HashMap::new(), replies: HashMap::new(), stats: ReadStats::default(), occs: HashMap::new(), src, tgt }
    }

    fn occ(&mut self, s: &G::State) -> Rc<Occ> {
        let k = self.g.key(s);
        if let Some(o) = self.occs.get(&k) { return o.clone(); }
        let o = Rc::new(occupancy_of(self.g, s));
        self.occs.insert(k, o.clone());
        o
    }

    // ------------------------------------------------------------------------------------------------------------------------------ the zone: places whose occupancy decides each answer (PLAN 79.123, second step)

    /// Along every line through `p`, both ways, the places from `p` outward up to and including the first place where something stands (the lines as they stand in `occ`).
    fn rays(&self, p: Place, occ: &Occ) -> Vec<Place> {
        let b = self.board.board();
        let mut out = vec![];
        for &(l, i) in &b.place_lines[p as usize] {
            let line = &b.lines[l as usize].places;
            for q in line[i as usize + 1..].iter() { out.push(*q); if occ[*q as usize].is_some() { break; } }
            for q in line[..i as usize].iter().rev() { out.push(*q); if occ[*q as usize].is_some() { break; } }
        }
        out
    }

    /// WHAT BEARS ON OR COULD STEP TO `p`: `p`, the places along its lines up to and including the first place where something stands, and every place from which the rules say some unit would bear on or step to `p` without a line (`src`). A unit put on any
    /// other place could not reach `p` while these hold what they hold, so an ABSENCE is covered: a unit put where it would bear on `p` changes a place of this set. (A kind whose bearing off the lines is shut by a unit standing between is not covered:
    /// none of the game at hand; said.)
    fn sources(&self, p: Place, occ: &Occ) -> Vec<Place> { let mut v = vec![p]; v.extend(self.rays(p, occ)); v.extend(self.src[p as usize].iter().copied()); v }

    /// A UNIT'S STEPS: its place, the places along its lines up to and including the first that stops it, and the places the rules say it would bear on or step to from there (`tgt`): a step it has not and gets changes a place of this set.
    fn step_places(&self, c: Cell, occ: &Occ) -> Vec<Place> { let mut v = vec![c.2]; v.extend(self.rays(c.2, occ)); v.extend(self.tgt.get(&(c.0, c.1, c.2)).into_iter().flatten().copied()); v }

    /// The places whose occupancy a move changes (its two ends, and any other place it changes: a unit taken off its line, a second unit moved).
    fn move_places(before: &Occ, after: &Occ) -> Vec<Place> { (0..before.len()).filter(|&p| before[p] != after[p]).map(|p| p as Place).collect() }

    /// The place of the side's royal unit in `occ` (the given kind).
    fn royal_at(&self, occ: &Occ, side: cs_game::Role) -> Option<Place> { let k = self.royal?; occ.iter().position(|x| *x == Some((side, k))).map(|p| p as Place) }

    /// THE ZONE OF THE ASKER'S STEP `from` -> `to` at `s`: its two ends, the places between them on a line they share, every place the move changes, and what keeps it allowed: what bears on the mover's royal unit after it (`sources` in the position after
    /// the step). With no royal kind given, the whole position.
    fn zone_step(&mut self, s: &G::State, from: Place, to: Place) -> ReadSet {
        let mut r = ReadSet::default();
        let Some(side) = self.g.mover(s) else { return ReadSet::whole() };
        let Some(after) = self.g.find_step(s, from, to).map(|m| self.g.apply(s, &m)) else { return ReadSet::whole() };
        let (o0, o1) = (self.occ(s), self.occ(&after));
        r.zone.extend([from, to]);
        for l in self.board.board().common_lines(from, to) { r.zone.extend(self.board.board().strictly_between(l, from, to)); }
        r.zone.extend(Self::move_places(&o0, &o1));
        match self.royal_at(&o1, side) { Some(k) => r.zone.extend(self.sources(k, &o1)), None => r.whole = true }
        r
    }

    /// THE ZONE OF THE REPLIES of `side` at `s` (see `replies_read`): for every legal reply, the places it changes and what bears on the side's royal unit after it (the reply stays allowed); every unit of the side with a reply, or with no step at all, and the
    /// royal unit, by its steps (`step_places`); a unit all of whose steps are refused, by what refuses each (the refusing unit's place and its line to the royal unit's place, from `refusers`) and, for a refusal by a bearing onto the royal unit
    /// (not through the unit stepping), every place from which a unit could step onto that line or onto the refusing unit's place (`sources`): a unit put there could lift the refusal.
    fn zone_replies(&mut self, s: &G::State, side: cs_game::Role, d: &Digest) -> ReadSet {
        let g = self.g;
        let mut r = ReadSet::default();
        let o0 = self.occ(s);
        let moves = g.moves(s);
        let legal: HashSet<(Place, Place)> = moves.iter().map(|m| g.move_ends(s, m)).collect();
        for m in &moves {
            let after = g.apply(s, m);
            let o1 = self.occ(&after);
            r.zone.extend(Self::move_places(&o0, &o1));
            match self.royal_at(&o1, side) { Some(k) => r.zone.extend(self.sources(k, &o1)), None => r.whole = true }
        }
        for c in g.cells(s).into_iter().filter(|c| c.0 == side) {
            let reach = g.reach_from(s, c.0, c.1, c.2);
            let has_legal = legal.iter().any(|x| x.0 == c.2);
            // a unit read by its steps: a step of it the rules refuse could be allowed elsewhere, so what refuses it is read too (but no place from which another unit could lift it: that is a reply of another unit, read where that unit is); traced
            // on record 41iCz of ends_in_one: the leader's step to h7 was refused by a bishop's line the zone did not hold, and a unit put on that line let the leader out
            let read = has_legal || reach.is_empty() || self.royal == Some(c.1);
            if read { r.zone.extend(self.step_places(c, &o0)); }
            for t in reach.into_iter().filter(|t| !legal.contains(&(c.2, *t))) {
                let Some(k) = self.royal else { r.whole = true; continue };
                let Some(xs) = self.refusers(d, side, k, c.2, t) else { r.whole = true; continue };
                let to = if c.1 == k { t } else { match self.royal_at(&o0, side) { Some(p) => p, None => { r.whole = true; continue } } };
                r.zone.insert(to);
                for (x, beyond) in xs {
                    let w = x.actor.0 .2;
                    let line: Vec<Place> = if x.line < 0 { vec![] } else { self.board.board().strictly_between(x.line as u32, w, to) };
                    r.zone.insert(w);
                    r.zone.extend(line.iter().copied());
                    if beyond.is_empty() && !read { for z in line.iter().copied().chain(std::iter::once(w)) { r.zone.extend(self.sources(z, &o0)); } }
                }
            }
        }
        r
    }

    /// THE ZONE OF A GOAL'S PLACES at `s`: for every place the goal names, what bears on or could step to it (its rows say what stands there and what bears there).
    fn zone_goal(&mut self, s: &G::State, says: &str, places: &[String]) -> ReadSet {
        let o = self.occ(s);
        let mut r = ReadSet::default();
        for p in goal_places(says, places) { r.zone.extend(self.sources(p, &o)); }
        r
    }

    /// THE ZONE OF THE END BY THE RULES at `s` beyond its replies: what bears on the royal unit of the side that would move (the end is a win, not a draw, while it is borne on).
    fn zone_end(&mut self, s: &G::State, side: cs_game::Role) -> ReadSet {
        let o = self.occ(s);
        let mut r = ReadSet::default();
        match self.royal_at(&o, side) { Some(k) => r.zone.extend(self.sources(k, &o)), None => r.whole = true }
        r
    }

    // ------------------------------------------------------------------------------------------------------------------------------ the first form (Touch), kept for one measurement
    fn digest(&mut self, s: &G::State) -> Rc<Digest> {
        let k = self.g.key(s);
        if let Some(d) = self.digests.get(&k) { return d.clone(); }
        self.stats.digests += 1;
        let d = Rc::new(digest_of(self.g, self.board, s));
        self.digests.insert(k, d.clone());
        d
    }

    /// One atom read: its cells, its places and the places strictly between its actor and its target on the line it runs along (a unit standing there would shut it).
    fn add_atom(&self, r: &mut ReadSet, a: &AtomSig) {
        let (objs, pl) = a.objects();
        for c in &objs { r.cells.insert(*c); r.places.insert(c.2); }
        if let Some(p) = pl { r.places.insert(p); }
        r.places.extend(self.line_places(a));
    }

    fn line_places(&self, a: &AtomSig) -> Vec<Place> {
        if a.line < 0 { return vec![]; }
        let to = match &a.target { TDesc::Unit(u) => u.0 .2, TDesc::Place(p) => *p };
        self.board.board().strictly_between(a.line as u32, a.actor.0 .2, to)
    }

    /// What bears on a unit: its cell and place, and every atom whose target is the unit or that has it between (who bears on it, the lines it stands in).
    fn onto(&self, d: &Digest, c: Cell) -> ReadSet {
        let mut r = ReadSet::default();
        r.cells.insert(c);
        r.places.insert(c.2);
        for a in &d.atoms {
            let at = matches!(&a.target, TDesc::Unit(u) if u.0 == c) || a.between.is_some_and(|b| b.0 == c);
            if at { self.add_atom(&mut r, a); }
        }
        r
    }

    /// A unit's steps read: what bears on it (`onto`) and every atom whose actor it is (where it may step and what it bears on).
    fn steps_read(&self, d: &Digest, c: Cell) -> ReadSet {
        let mut r = self.onto(d, c);
        for a in &d.atoms { if a.actor.0 == c { self.add_atom(&mut r, a); } }
        r
    }


    /// A place read: the place, the cell of what stands there, every atom that bears on it or on what stands there or has it between (the atoms whose actor stands there are not: they are that unit's, read where the unit is read), and, where `through`, every atom whose
    /// line runs through it (a unit that comes there or leaves it shuts or opens that line).
    fn place_read(&self, d: &Digest, p: Place, through: bool) -> ReadSet {
        let mut r = ReadSet::default();
        r.places.insert(p);
        if let Some(c) = d.units.iter().find(|u| u.0 .2 == p).map(|u| u.0) { r.cells.insert(c); }
        for a in &d.atoms {
            if a.actor.0 .2 == p { continue; }
            let (objs, pl) = a.objects();
            if pl == Some(p) || objs.iter().any(|c| c.2 == p) || (through && self.line_places(a).contains(&p)) { self.add_atom(&mut r, a); }
        }
        r
    }

    /// THE ASKER'S STEP (CR-3 and the dilation of the head, (a)): what bears on the unit, its two places with what bears on them and every line through them, the places between them on a line they share; and what keeps the step allowed: what bears on the
    /// mover's units of the kind the rules keep from being borne on (`royal`, GIVEN), or, where none is given, the cells of every unit of the mover's side.
    fn step_read(&mut self, s: &G::State, from: Place, to: Place) -> ReadSet {
        let d = self.digest(s);
        let mut r = ReadSet::default();
        if let Some(c) = d.units.iter().find(|u| u.0 .2 == from).map(|u| u.0) { r.union(&self.onto(&d, c)); }
        r.union(&self.place_read(&d, from, true));
        r.union(&self.place_read(&d, to, true));
        for l in self.board.board().common_lines(from, to) { r.places.extend(self.board.board().strictly_between(l, from, to)); }
        if let Some(m) = self.g.mover(s) {
            for c in self.g.cells(s).into_iter().filter(|c| c.0 == m) {
                match self.royal { Some(k) if c.1 == k => r.union(&self.onto(&d, c)), Some(_) => {} None => { r.cells.insert(c); r.places.insert(c.2); } }
            }
        }
        let z = self.zone_step(s, from, to);
        r.zone = z.zone;
        r.whole |= z.whole;
        r
    }

    /// WHAT WAS READ TO MAKE THE REPLIES of the side `mover` at `s` (the side to move there; where the rules ended the game there, the side that would have moved: the dilation of the head, (b)); also what the rules' end of the game at `s` read (that side has no reply there). Kept by the position's key.
    fn replies_read(&mut self, s: &G::State, mover: cs_game::Role) -> ReadSet {
        let k = self.g.key(s);
        if let Some(r) = self.replies.get(&k) { return r.clone(); }
        let r = self.replies_read_new(s, mover);
        self.replies.insert(k, r.clone());
        r
    }

    fn replies_read_new(&mut self, s: &G::State, mover: cs_game::Role) -> ReadSet {
        let g = self.g;
        let d = self.digest(s);
        let mut r = self.zone_replies(s, mover, &d);
        let legal: HashSet<(Place, Place)> = g.moves(s).iter().map(|m| g.move_ends(s, m)).collect();
        // every legal reply: its two places, read as any step's places are
        for &(f, t) in &legal { r.union(&self.place_read(&d, f, true)); r.union(&self.place_read(&d, t, true)); }
        let cells = g.cells(s);
        let mut refused: Vec<(Place, Place)> = vec![];
        for &c in cells.iter().filter(|c| c.0 == mover) {
            let reach = g.reach_from(s, c.0, c.1, c.2);
            let has_legal = legal.iter().any(|x| x.0 == c.2);
            // a unit with a reply, or with no step at all, is read itself (its steps, what keeps them and what bears on it); a unit whose every step is refused is read through what refuses them, but for the royal unit: its steps are refused for its own
            // sake (by what bears where it would stand), so a place it may not step to now only because a unit of its side stands there is read too (the royal unit's own relations: it bears on that place); traced on record 8ADO5 of 79.123 (2)
            let royal = self.royal == Some(c.1);
            if has_legal || reach.is_empty() || royal { r.union(&self.steps_read(&d, c)); }
            for t in reach { if !legal.contains(&(c.2, t)) { refused.push((c.2, t)); } }
        }
        if refused.is_empty() { return r; }
        // THE REFUSALS, explained by the given royal kind (`refusers`): each refusing atom read, with the places of its line beyond the unit stepping away. A refusal with no such atom, or with no royal kind given, is not explained.
        for &(a, b) in &refused {
            match self.royal.and_then(|k| self.refusers(&d, mover, k, a, b)) {
                Some(xs) => { self.stats.explained += 1; for (x, beyond) in xs { self.add_atom(&mut r, &x); r.places.extend(beyond); } }
                None => { self.stats.unexplained += 1; r.whole = true; }
            }
        }
        r
    }

    /// WHAT REFUSES A STEP, by the given meaning of royal (a step after which the side's royal unit is borne on is refused), read off the board before the step (the rules make no board after a refused step: a board with the two royal units side by side is not
    /// one): the atoms of the other side's units whose bearing, after the step from `a` to `b`, reaches the place of the side's royal unit then (`b` where the unit stepping is royal, else where the royal unit stands): a bearing onto that place, not shut by
    /// the step's unit standing between and not of a unit the step takes; or a bearing onto the unit leaving `a` whose line goes on through `a` to that place, nothing standing between after the step. A leap bears whatever stands between. None: no royal
    /// unit of the side, or no such atom (the refusal has another reason, which this does not read).
    /// Each with the places of its line between the unit leaving `a` and the royal unit's place (empty where the bearing does not go through `a`): a unit standing there would shut it.
    fn refusers(&self, d: &Digest, mover: cs_game::Role, royal: Kind, a: Place, b: Place) -> Option<Vec<(AtomSig, Vec<Place>)>> {
        let at: HashMap<Place, Cell> = d.units.iter().map(|u| (u.0 .2, u.0)).collect();
        let u = *at.get(&a)?;
        let to = if u.1 == royal { b } else { at.values().find(|c| c.0 == mover && c.1 == royal)?.2 };
        let stands_after = |p: Place| p == b || (p != a && at.contains_key(&p));
        let lines = self.board.board();
        let mut out: Vec<(AtomSig, Vec<Place>)> = vec![];
        for x in &d.atoms {
            let w = x.actor.0;
            if w.0 == mover || w.2 == b { continue; }
            let tp = match &x.target { TDesc::Unit(t) => t.0 .2, TDesc::Place(p) => *p };
            if x.line < 0 { if tp == to { out.push((x.clone(), vec![])); } continue; }
            let l = x.line as u32;
            let open = lines.strictly_between(l, w.2, to).iter().all(|q| !stands_after(*q));
            if tp == to && open { out.push((x.clone(), vec![])); }
            else if tp == a && lines.strictly_between(l, w.2, to).contains(&a) && open { out.push((x.clone(), lines.strictly_between(l, a, to))); }
        }
        if out.is_empty() { None } else { Some(out) }
    }

    /// The goal a position was read against, as its places (the places its formula names; a formula that names none adds none).
    fn goal_read(&mut self, s: &G::State, says: &str, places: &[String]) -> ReadSet {
        let d = self.digest(s);
        let mut r = self.zone_goal(s, says, places);
        for p in goal_places(says, places) { r.union(&self.place_read(&d, p, false)); }
        r
    }
}

/// WHAT WAS READ TO MAKE THE REPLIES at one position (the part of `proof_reads` an AND node and the rules' end ask), for a test or a print: the read set and the work.
pub fn replies_read<G: Game + Placed>(g: &G, board: &Static, s: &G::State, side: cs_game::Role, royal: Option<Kind>) -> (ReadSet, ReadStats) {
    let mut rd = Reader::new(g, board, royal, s);
    let r = rd.replies_read(s, side);
    (r, rd.stats)
}

/// The positions of a tree in the order `proof_reads` gives them (pictures in turn, a position before its steps, a step's replies in turn), for a caller that walks the trace beside the read sets (the print, the replay).
pub fn tree_order(trace: &StretchTrace) -> Vec<&PosTrace> {
    fn walk<'t>(p: &'t PosTrace, out: &mut Vec<&'t PosTrace>) { out.push(p); for m in &p.moves { for r in &m.replies { if let Some(c) = &r.child { walk(c, out); } } } }
    let mut out = vec![];
    for pic in &trace.pictures { if let Some(r) = &pic.root { walk(r, &mut out); } }
    out
}

/// The places a formula's text names (a word equal to a place's name; the text is `subgoal::formula_terms`).
fn goal_places(says: &str, places: &[String]) -> Vec<Place> {
    let mut out: Vec<Place> = says.split(|c: char| c == '(' || c == ')' || c.is_whitespace()).filter_map(|w| places.iter().position(|p| p == w).map(|i| i as Place)).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// THE READ SETS OF A PROOF TREE (see the head).
pub fn proof_reads<G: Game + Placed>(g: &G, board: &Static, root: &G::State, trace: &StretchTrace, royal: Option<Kind>) -> ProofReads<G::State> {
    let t0 = std::time::Instant::now();
    let asker = g.mover(root);
    let places = g.place_names().to_vec();
    // the tree flattened in the order of the print, each position rebuilt from the root
    let mut flat: Vec<Flat> = vec![];
    let mut nodes: Vec<PosRead<G::State>> = vec![];
    fn walk<'t, G: Game + Placed>(g: &G, asker: Option<cs_game::Role>, p: &'t PosTrace, state: Option<G::State>, parent: Option<(usize, usize)>, via: &str, flat: &mut Vec<Flat<'t>>, nodes: &mut Vec<PosRead<G::State>>) -> usize {
        let i = flat.len();
        let key = state.as_ref().map(|s| whole_key(g, s)).unwrap_or(0);
        flat.push(Flat { t: p, kids: vec![] });
        nodes.push(PosRead { state: state.clone(), key, parent, via: via.to_string(), proof: p.proof, own: p.own, expanded: p.expanded, read: None });
        let mut kids: Vec<Vec<Option<usize>>> = vec![];
        for (mi, m) in p.moves.iter().enumerate() {
            let s1 = state.as_ref().and_then(|s| g.find_step(s, m.from, m.to).map(|mv| g.apply(s, &mv)));
            let mut row = vec![];
            for r in &m.replies {
                let Some(c) = &r.child else { row.push(None); continue };
                let s2 = s1.as_ref().and_then(|x| g.moves(x).into_iter().find(|mv| g.move_name(x, mv) == r.name).map(|mv| g.apply(x, &mv)));
                let sm2 = s2.and_then(|y| if g.mover(&y) == asker { Some(y) } else { g.pass(&y) });
                row.push(Some(walk(g, asker, c, sm2, Some((i, mi)), &r.name, flat, nodes)));
            }
            kids.push(row);
        }
        flat[i].kids = kids;
        i
    }
    for pic in &trace.pictures { if let Some(r) = &pic.root { walk(g, asker, r, Some(root.clone()), None, "", &mut flat, &mut nodes); } }
    let mut rd = Reader::new(g, board, royal, root);
    rd.stats.positions = nodes.len() as u64;
    // the opened proven positions by key, for a proven position the tree did not open (the table held it)
    let mut by_key: HashMap<u64, usize> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() { if n.proof == "proven" && n.expanded && n.state.is_some() { by_key.entry(n.key).or_insert(i); } }
    let mut memo: Vec<Option<ReadSet>> = vec![None; nodes.len()];
    let mut busy: Vec<bool> = vec![false; nodes.len()];
    fn pos_read<G: Game + Placed>(i: usize, rd: &mut Reader<G>, flat: &[Flat], nodes: &[PosRead<G::State>], by_key: &HashMap<u64, usize>, memo: &mut Vec<Option<ReadSet>>, busy: &mut Vec<bool>, places: &[String]) -> ReadSet {
        if let Some(r) = &memo[i] { return r.clone(); }
        if busy[i] { return ReadSet::whole(); }
        busy[i] = true;
        let r = pos_read_new(i, rd, flat, nodes, by_key, memo, busy, places);
        busy[i] = false;
        memo[i] = Some(r.clone());
        r
    }
    #[allow(clippy::too_many_arguments)]
    fn pos_read_new<G: Game + Placed>(i: usize, rd: &mut Reader<G>, flat: &[Flat], nodes: &[PosRead<G::State>], by_key: &HashMap<u64, usize>, memo: &mut Vec<Option<ReadSet>>, busy: &mut Vec<bool>, places: &[String]) -> ReadSet {
        let n = &nodes[i];
        let Some(s) = n.state.clone() else { return ReadSet::whole() };
        if n.proof != "proven" { return ReadSet::whole(); }
        let t = flat[i].t;
        // the proving step: the first step the search proved (as the replay and the mining take it)
        let Some(mi) = t.moves.iter().position(|m| m.proof == "proven") else {
            // a proven position the tree did not open: the read set of an opened position of the same key
            return match by_key.get(&n.key) { Some(&j) if j != i => pos_read(j, rd, flat, nodes, by_key, memo, busy, places), _ => ReadSet::whole() };
        };
        let m = &t.moves[mi];
        let mut r = rd.step_read(&s, m.from, m.to);
        r.union(&rd.goal_read(&s, &t.says, places));
        let g = rd.g;
        let Some(s1) = g.find_step(&s, m.from, m.to).map(|mv| g.apply(&s, &mv)) else { return ReadSet::whole() };
        // the side that replies after the asker's step (where the rules ended the game, the side that would have moved: the other side, a debt of two sides said where `Game::other` is)
        let Some(asker) = g.mover(&s) else { return ReadSet::whole() };
        let replier = g.mover(&s1).unwrap_or_else(|| g.other(asker));
        if m.win {
            if g.outcome(&s1).is_some() { r.union(&rd.replies_read(&s1, replier)); r.union(&rd.zone_end(&s1, replier)); return r; }
            // the floor of the end (`replies::end_had`): the goal's places after the step and after every reply, and what was read to make the replies
            r.union(&rd.goal_read(&s1, &t.says, places));
            r.union(&rd.replies_read(&s1, replier));
            for mv in g.moves(&s1) { let s2 = g.apply(&s1, &mv); r.union(&rd.goal_read(&s2, &t.says, places)); }
            return r;
        }
        r.union(&rd.replies_read(&s1, replier));
        for (ri, rep) in m.replies.iter().enumerate() {
            match (flat[i].kids[mi][ri], rep.ended, &rep.answered) {
                (Some(c), _, _) => r.union(&pos_read(c, rd, flat, nodes, by_key, memo, busy, places)),
                (None, Some(true), _) => {
                    let s2 = g.moves(&s1).into_iter().find(|x| g.move_name(&s1, x) == rep.name).map(|x| g.apply(&s1, &x));
                    match s2 { Some(s2) => { let next = g.mover(&s2).unwrap_or(asker); r.union(&rd.replies_read(&s2, next)) } None => r.whole = true }
                }
                _ => r.whole = true,
            }
        }
        r
    }
    for i in 0..nodes.len() { if nodes[i].proof == "proven" { let r = pos_read(i, &mut rd, &flat, &nodes, &by_key, &mut memo, &mut busy, &places); nodes[i].read = Some(r); } }
    rd.stats.seconds = t0.elapsed().as_secs_f64();
    ProofReads { nodes, stats: rd.stats }
}
