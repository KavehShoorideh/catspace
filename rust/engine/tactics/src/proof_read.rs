//! PLAN 79.123, THE READ SET OF A PROOF OF THE PROOF-NUMBER SEARCH (SYSTEM_SPEC 11 blocks "Abstractions mined from proofs", "A piece that reproduces a known method is the known method" and "A proof carries its read set"; ledger rows 116, 113, 112; piece:
//! tactical reasoner, layer 4, read by no decision).
//! Game-free: it names no object of a game. It asks the rules only through `Game` and `Placed` (the legal replies, the steps a unit may make, the places a unit standing on a place would bear on or step to, what stands where) and the board's lines, and it
//! reads a position's bearings (`sheet::delta::Digest`) only to say what refuses a step. The one item of a game it reads is GIVEN by the caller: the royal kind (rules/given/<game>/royal.json, SYSTEM_SPEC 5 first block: "the king is royal": a step
//! after which the side's royal unit is borne on is refused).
//!
//! WHAT IT IS. A proof the search found at a position stands at another position without reading where the two hold the same on every place of its READ SET (the same owner and kind, or nothing): the read set is a PATTERN ON PLACES, the places whose
//! occupancy decides every answer the proof's questions got. An absence the proof relied on is covered: a place from which a unit would bear on a place read is itself read. It is NOT the atoms that happened to be true. Only PROOFS get a read set
//! here: a disproof reads every try of the asker and is large; it is not built. (Second step of the plan, 2026-12-12: the first form, cells and places compared through `sheet::delta::Touch`, was measured beside this one on the same positions and left;
//! the plan note says why.)
//! WHAT IT CLAIMS, AND NOT. Each question's answer is a function of the occupancy of the places it adds, so a position that holds the same on them gets the same answers, with the same side to move and the same own moves left (the caller's part). The
//! claim is made over positions whose units are the units of the position found at, moved or taken: a unit of the replying side ADDED where nothing could step into the set (or a unit's kind changed there) may have a reply the proof never read (a
//! search adds none but by a change of kind; the first form had the same debt). The test asks the other side's other moves and one unit put on another place.
//!
//! METHOD AND SOURCE (looked up; the numbered steps and the departures are in docs/ANALYST_PLAN.md, `## 79.123 BUILT`, (1)): relevance-zone-based search, Shih, Wu, Wei and Wu, "A Novel Approach to Solving Goal-Achieving Problems for Board Games", AAAI 2022
//! (arXiv 2112.02563, sections 3.1 to 3.5 and algorithm 1), which builds on the relevance zone of lambda search (Thomsen 2000). A zone is a set of places such that every position with the same pattern on it and the same side to move is won too (RZ-1); a superset of a
//! zone is a zone (ZX-1); a won leaf gives the zone its own test read (alg. 1 line 2); an OR node won by a step gives the child's zone with the step, dilated (line 9); an AND node gives the union of its children's zones, dilated (lines 18, 24); the replay is
//! consistent where the defender's steps inside the zone are the same in the matching position (CR-1), its steps outside leave the zone as it is (CR-2) and the asker's step stays legal with the same effect (CR-3). Our departures (the plan note says why): the
//! AND node's null-move shrink of the must-play region is not used (the search here reads every reply); the DILATION is ours and asks the rules, naming no game. Every question adds the places its answer is a function of:
//!   (a) WHAT BEARS ON OR COULD STEP TO A PLACE p (`Reader::sources`): p; along every line through p, both ways, the places up to and including the first where something stands; and every place from which the rules say a unit of some owner and kind
//!       would bear on or step to p off the lines (`Placed::bearing_from`, `Placed::reach_from`, asked once a tree at the position it starts from). WHERE THE RULES CANNOT SAY it from one asking (at a position of the tree they answer otherwise than at
//!       its start: a kind whose leap off the lines a unit standing between would shut), the conservative set is taken, every place, and counted (`ReadStats::unsaid`).
//!   (b) A UNIT'S STEPS (`Reader::step_places`): its place, along its lines the places up to and including the first that stops it, and the places the rules say it would bear on or step to off them.
//!   (c) THE ASKER'S STEP (CR-3): its two places, the places between them on a line they share, every place the step changes, and what keeps it allowed: (a) of the mover's royal unit after the step.
//!   (d) THE REPLIES MADE (CR-1, CR-2, and 79.64's first cause: a unit freed to new steps): for every legal reply, the places it changes and (a) of the replying side's royal unit after it; every unit of the replying side that has a reply, or no step
//!       at all, and its royal unit always (its steps are refused for its own sake, where it would stand: record 8ADO5), by (b); a step the rules REFUSE (one the unit may make, `Placed::reach_from`, that is not a legal reply) through what refuses it, by
//!       the given meaning of royal (`Reader::refusers`: the units of the other side whose bearing, as the board's relations show it before the step, reaches the replying side's royal unit after it): the refusing unit's place, the places of its line to
//!       the royal unit's place, and that place; where that bearing falls on the royal unit itself and the unit refused is not read by its steps, (a) of each of those places (a unit put there could step in and lift it). A unit all of whose steps are
//!       refused is not read for itself. A refused step of a unit read by its steps is read through what refuses it too (record 41iCz of ends_in_one: the leader's step was refused by a line the set did not hold, and a unit put on that line let it out).
//!   (e) THE GOAL a position was read against: (a) of every place its formula names.  (f) THE END BY THE RULES: (d) at the end, and (a) of the royal unit of the side that would move.
//! A refusal with no such unit (or with no royal kind given), a step the rules do not find, or no royal unit where one is asked makes the set whole. (Two first forms of the refusals were left, each with its print in the plan note: the smallest set of units
//! whose removal lets the step be made, for the rules refuse a board without a royal unit; and the board after the step made by `Placed::relocate`, for the rules refuse to make it where the two royal units would stand side by side.)
//!
//! INTERFACE (written before the body).
//!   `ReadSet { places, whole }`                                the places a proof's questions were about; `whole`: a question whose read set is not known was asked (the set says nothing).
//!   `Occ`, `occupancy_of(game, state) -> Occ`                  what stands on each place (owner, kind), or nothing: what the rule of use compares.
//!   `ReadSet::stands_at(&self, found_at: &Occ, other: &Occ) -> bool`   THE RULE OF USE, written once, here (RZ-1): a proof found at the position `found_at` stands at the position `other` where every place of the set holds the same in both (and the set
//!                                                              is not whole). THE CALLER says the rest of the rule: the same side to move and the same own moves left. What the occupancy does not hold (the rights, the counters, the line that led
//!                                                              there) the read set does not hold either: the same debt as the table (`proof_table.rs`), said here.
//!   `proof_reads(game, board, root, trace, royal) -> ProofReads<S>`    THE READ SETS OF A PROOF TREE: `trace` is a stretch of the end of the game as the proof-number kind left it (`subgoal::StretchTrace`, the verdicts of the table on its nodes), `root`
//!                                                              the position its pictures start from, `royal` the kind the rules keep from being borne on (GIVEN; None: a set that asks it is whole). Every position of the tree, in the order of the print (pictures in turn, a position before its steps, a step's replies in turn), is rebuilt from
//!                                                              `root` by its steps and replies and given (`PosRead`) its state, its key, its parent (position, step), the reply that led to it, the search's verdict, the own moves made, whether it
//!                                                              was opened, and, where the search PROVED it, its read set, composed along the proof: an asker's position takes its proving step (the first step proven, as the replay and the
//!                                                              mining take it, (c)) and the goal it was read against (e); a proven step that ends it (the rules end the game with our win: (f); the floor of the end, `replies::end_had`: the goal
//!                                                              after the step and after every reply, and (d)) takes that; any other proven step takes (d) and the union over every reply (a reply the rules end with our win: (d) there; a reply a
//!                                                              line standing answered: the whole position, that reading is off by default and not read here). A proven position the tree does not open (the table held it) takes the read set
//!                                                              of a position of the same key the tree opened, else it is whole. `ProofReads::stats` counts the work (positions rebuilt, digests made, refusals explained, refusals left
//!                                                              unexplained, positions where the rules could not say (a) from one asking, seconds).
//!   `replies_read(game, board, state, side, royal) -> (ReadSet, ReadStats)`  (d) at one position (`side` the side to move, or where the rules ended the game the side that would have moved), for a test or a print.
//!   `tree_order(trace) -> Vec<&PosTrace>`                        the positions of a trace in the order `proof_reads` gives them, for a caller that walks the trace beside the read sets (the print, the replay of the test).
//!   `ProofReads::siblings(i) -> Vec<usize>`                    the other positions the same step's replies made (the other side's other moves into a position of ours); `ProofReads::opened_below(i) -> u64` the positions the search opened in the tree under `i`, `i` with them.
//! WHO CALLS. The print of the trees (`decision/examples/proof_tree_print.rs`, a line kind `R`), the measure (`decision/examples/proof_read_print.rs`) and the tests (`decision/tests/proof_read_79_123.rs`, `tactics/tests/proof_read_79_123.rs`). It is
//! called AFTER a decision, on its record (the trace is made where the record switch is on): nothing in a decision calls it, so the answers and the positions a search opens are the same with it and without it by construction.
use crate::progress::whole_key;
use crate::sheet::delta::{AtomSig, Digest, TDesc};
use crate::sheet::fates::Cell;
use crate::sheet::patterns::Board as AtomBoard;
use crate::subgoal::{PosTrace, StretchTrace};
use cs_game::graph::Static;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::Game;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;

/// What a proof's questions were about: the places whose occupancy decides every answer they got (see the head).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReadSet { pub places: BTreeSet<Place>, pub whole: bool }

/// THE OCCUPANCY of a position, place by place: what stands there (owner, kind), or nothing. What the rule of use compares.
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
    pub fn union(&mut self, o: &ReadSet) { self.places.extend(o.places.iter().copied()); self.whole |= o.whole; }
    /// THE RULE OF USE (RZ-1 of the published method): the proof found at `found_at` stands at `other` where every place of the set holds the same (the same owner and kind, or nothing). The caller says that the side to move and the own moves left are
    /// the same; what the occupancy does not hold (the rights, the counters, the line) is the table's debt.
    pub fn stands_at(&self, found_at: &Occ, other: &Occ) -> bool { !self.whole && self.places.iter().all(|&p| found_at[p as usize] == other[p as usize]) }
}

/// The digest of a position's bearings (`sheet::delta::Digest::of` over its graph, no goal unit marked): read to say what refuses a step.
fn digest_of<G: Game + Placed>(g: &G, board: &Static, s: &G::State) -> Digest {
    let part = board.position(g, s);
    let b = AtomBoard::new(board, &part, None);
    Digest::of(&b, &part)
}

/// One position of the tree, as `proof_reads` gives it (see the head).
#[derive(Debug, Clone)]
pub struct PosRead<S> { pub state: Option<S>, pub key: u64, pub parent: Option<(usize, usize)>, pub via: String, pub proof: &'static str, pub own: u32, pub expanded: bool, pub read: Option<ReadSet> }

/// What the work cost (see the head). `unsaid`: the positions read where the rules answered from which places a place is borne on off its lines otherwise than at the tree's start (the conservative set was taken there).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ReadStats { pub positions: u64, pub digests: u64, pub explained: u64, pub unexplained: u64, pub unsaid: u64, pub seconds: f64 }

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

/// For every owner, kind and place q, the places a unit of that owner and kind standing on q would bear on or step to OFF every line through q, as the rules answer at `at` (what it reaches along a line is read by the rays, as the lines stand where it
/// is asked).
type Probe = HashMap<(cs_game::Role, Kind, Place), Vec<Place>>;

fn probe<G: Game + Placed>(g: &G, board: &Static, at: &G::State) -> Probe {
    let b = board.board();
    let np = g.place_names().len();
    let mut out = HashMap::new();
    for o in 0..g.roles().len() {
        for k in 0..g.kind_names().len() as Kind {
            for q in 0..np as Place {
                let mut t = g.bearing_from(at, o, k, q);
                t.extend(g.reach_from(at, o, k, q));
                t.retain(|&p| !b.share_line(p, q));
                t.sort_unstable();
                t.dedup();
                out.insert((o, k, q), t);
            }
        }
    }
    out
}

/// The questions' read sets of one tree (the work of `proof_reads`). `tgt`: the probe at the position the tree starts from; `src[p]`: the places q from which some unit (any owner, any kind) would bear on or step to `p` off the lines, by `tgt`.
/// `occs`: a position's occupancy and whether the rules there answer the probe as at the start (`said`; else the conservative set is taken there).
struct Reader<'a, G: Game + Placed> { g: &'a G, board: &'a Static, royal: Option<Kind>, digests: HashMap<u64, Rc<Digest>>, replies: HashMap<u64, ReadSet>, stats: ReadStats, occs: HashMap<u64, (Rc<Occ>, bool)>, src: Vec<Vec<Place>>, tgt: Probe }

impl<'a, G: Game + Placed> Reader<'a, G> {
    /// A reader of one tree whose positions start from `at` (where the rules are asked, once, from which places each place could be borne on or stepped to off its lines).
    fn new(g: &'a G, board: &'a Static, royal: Option<Kind>, at: &G::State) -> Self {
        let tgt = probe(g, board, at);
        let mut src: Vec<Vec<Place>> = vec![vec![]; g.place_names().len()];
        for (&(_, _, q), t) in &tgt { for &p in t { src[p as usize].push(q); } }
        for v in &mut src { v.sort_unstable(); v.dedup(); }
        Reader { g, board, royal, digests: HashMap::new(), replies: HashMap::new(), stats: ReadStats::default(), occs: HashMap::new(), src, tgt }
    }

    /// The occupancy of `s`, and whether the rules there answer the probe as at the tree's start (once a position; a position where they do not is counted).
    fn occ(&mut self, s: &G::State) -> (Rc<Occ>, bool) {
        let k = self.g.key(s);
        if let Some((o, said)) = self.occs.get(&k) { return (o.clone(), *said); }
        let o = Rc::new(occupancy_of(self.g, s));
        let said = probe(self.g, self.board, s) == self.tgt;
        if !said { self.stats.unsaid += 1; }
        self.occs.insert(k, (o.clone(), said));
        (o, said)
    }

    fn digest(&mut self, s: &G::State) -> Rc<Digest> {
        let k = self.g.key(s);
        if let Some(d) = self.digests.get(&k) { return d.clone(); }
        self.stats.digests += 1;
        let d = Rc::new(digest_of(self.g, self.board, s));
        self.digests.insert(k, d.clone());
        d
    }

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

    /// (a) WHAT BEARS ON OR COULD STEP TO `p` (see the head): a unit put on any other place could not reach `p` while these hold what they hold, so an ABSENCE is covered. Where the rules could not say it from one asking (`said` false), every place.
    fn sources(&self, p: Place, occ: &Occ, said: bool) -> Vec<Place> {
        if !said { return (0..occ.len() as Place).collect(); }
        let mut v = vec![p];
        v.extend(self.rays(p, occ));
        v.extend(self.src[p as usize].iter().copied());
        v
    }

    /// (b) A UNIT'S STEPS (see the head): a step it has not and gets changes a place of this set. Where the rules could not say it from one asking, every place.
    fn step_places(&self, c: Cell, occ: &Occ, said: bool) -> Vec<Place> {
        if !said { return (0..occ.len() as Place).collect(); }
        let mut v = vec![c.2];
        v.extend(self.rays(c.2, occ));
        v.extend(self.tgt.get(&(c.0, c.1, c.2)).into_iter().flatten().copied());
        v
    }

    /// The places whose occupancy a move changes (its two ends, and any other place it changes: a unit taken off its line, a second unit moved).
    fn move_places(before: &Occ, after: &Occ) -> Vec<Place> { (0..before.len()).filter(|&p| before[p] != after[p]).map(|p| p as Place).collect() }

    /// The place of the side's royal unit in `occ` (the given kind).
    fn royal_at(&self, occ: &Occ, side: cs_game::Role) -> Option<Place> { let k = self.royal?; occ.iter().position(|x| *x == Some((side, k))).map(|p| p as Place) }

    /// (c) THE ASKER'S STEP `from` -> `to` at `s` (see the head). With no royal unit of the mover after it (or no royal kind given), the whole position.
    fn step_read(&mut self, s: &G::State, from: Place, to: Place) -> ReadSet {
        let mut r = ReadSet::default();
        let Some(side) = self.g.mover(s) else { return ReadSet::whole() };
        let Some(after) = self.g.find_step(s, from, to).map(|m| self.g.apply(s, &m)) else { return ReadSet::whole() };
        let (o0, _) = self.occ(s);
        let (o1, said1) = self.occ(&after);
        r.places.extend([from, to]);
        for l in self.board.board().common_lines(from, to) { r.places.extend(self.board.board().strictly_between(l, from, to)); }
        r.places.extend(Self::move_places(&o0, &o1));
        match self.royal_at(&o1, side) { Some(k) => r.places.extend(self.sources(k, &o1, said1)), None => r.whole = true }
        r
    }

    /// (d) WHAT WAS READ TO MAKE THE REPLIES of the side `mover` at `s` (the side to move there; where the rules ended the game there, the side that would have moved). Kept by the position's key.
    fn replies_read(&mut self, s: &G::State, mover: cs_game::Role) -> ReadSet {
        let k = self.g.key(s);
        if let Some(r) = self.replies.get(&k) { return r.clone(); }
        let r = self.replies_read_new(s, mover);
        self.replies.insert(k, r.clone());
        r
    }

    fn replies_read_new(&mut self, s: &G::State, side: cs_game::Role) -> ReadSet {
        let g = self.g;
        let d = self.digest(s);
        let mut r = ReadSet::default();
        let (o0, said0) = self.occ(s);
        let moves = g.moves(s);
        let legal: HashSet<(Place, Place)> = moves.iter().map(|m| g.move_ends(s, m)).collect();
        // every legal reply: the places it changes, and what keeps it allowed
        for m in &moves {
            let after = g.apply(s, m);
            let (o1, said1) = self.occ(&after);
            r.places.extend(Self::move_places(&o0, &o1));
            match self.royal_at(&o1, side) { Some(k) => r.places.extend(self.sources(k, &o1, said1)), None => r.whole = true }
        }
        for c in g.cells(s).into_iter().filter(|c| c.0 == side) {
            let reach = g.reach_from(s, c.0, c.1, c.2);
            let has_legal = legal.iter().any(|x| x.0 == c.2);
            // a unit with a reply, or with no step at all, and the royal unit, read by its steps; a refused step of any unit read through what refuses it, and for a unit not read by its steps whose step is refused by a bearing onto the royal unit, also
            // every place from which a unit could step onto that bearing's line or onto its unit (a unit read by its steps stands in the set itself)
            let read = has_legal || reach.is_empty() || self.royal == Some(c.1);
            if read { r.places.extend(self.step_places(c, &o0, said0)); }
            for t in reach.into_iter().filter(|t| !legal.contains(&(c.2, *t))) {
                let xs = self.royal.and_then(|k| self.refusers(&d, side, k, c.2, t));
                let (Some(k), Some(xs)) = (self.royal, xs) else { self.stats.unexplained += 1; r.whole = true; continue };
                self.stats.explained += 1;
                let to = if c.1 == k { t } else { match self.royal_at(&o0, side) { Some(p) => p, None => { r.whole = true; continue } } };
                r.places.insert(to);
                for (x, beyond) in xs {
                    let w = x.actor.0 .2;
                    let line: Vec<Place> = if x.line < 0 { vec![] } else { self.board.board().strictly_between(x.line as u32, w, to) };
                    r.places.insert(w);
                    r.places.extend(line.iter().copied());
                    if beyond.is_empty() && !read { for z in line.iter().copied().chain(std::iter::once(w)) { r.places.extend(self.sources(z, &o0, said0)); } }
                }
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

    /// (e) THE GOAL a position was read against: (a) of every place its formula names (a formula that names none adds none).
    fn goal_read(&mut self, s: &G::State, says: &str, places: &[String]) -> ReadSet {
        let (o, said) = self.occ(s);
        let mut r = ReadSet::default();
        for p in goal_places(says, places) { r.places.extend(self.sources(p, &o, said)); }
        r
    }

    /// (f) THE END BY THE RULES at `s`, beyond its replies: (a) of the royal unit of the side that would move (the end is a win, not a draw, while it is borne on).
    fn end_read(&mut self, s: &G::State, side: cs_game::Role) -> ReadSet {
        let (o, said) = self.occ(s);
        let mut r = ReadSet::default();
        match self.royal_at(&o, side) { Some(k) => r.places.extend(self.sources(k, &o, said)), None => r.whole = true }
        r
    }
}

/// (d) WHAT WAS READ TO MAKE THE REPLIES at one position (the part of `proof_reads` an AND node and the rules' end ask), for a test or a print: the read set and the work.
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
            if g.outcome(&s1).is_some() { r.union(&rd.replies_read(&s1, replier)); r.union(&rd.end_read(&s1, replier)); return r; }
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
