//! PLAN 79.75, THE ONE ARENA AND THE ONE HEAP (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN", table row "The method: from a goal to a move"; blocks "The defects of every subgoal wait in one heap", "One tree and not a second planner"; ledger rows 77, 70, 71, 72).
//! PLAN 79.98: `Arena::run(asks, until: Option<Key>) -> Ran { Done, Aside { best } }`: before an item is opened, where `until` is given and the item's key on the proposal's scale (`on_scale`, the one conversion, by `single_moves`) is below it, the item goes back into the heap and the run returns `Aside { best }` (`yields`, the one test); `until: None` is the run as before. The memory is at the root of the decision between two items, and the working memory is lent for the session (`lend`), so an arena set aside leaves it with the caller.
//! A node is a GOAL (a literal has MEANS; an 'and' has its PARTS HAD TOGETHER), a MEANS with its DEFECTS, or a DEFECT with the goals that remove it. The open defects of every goal of every root wait in ONE `BinaryHeap`; there is no second expansion
//! order and no recursion that plans. An 'and' is had together HERE: its parts are goals of the same arena, read from the same heap; the assignment of one means to each part (a unit to one stop, a place to one unit, a unit that serves several parts from one stop counted once), the order of the
//! steps (each playable on the board the ones before it leave) and the read of every row on the board after the steps are made from the parts' plans when the verdict is asked (`cands_g`). Every goal, means and defect is an entry of the working memory (`entries.rs`).
use super::asked::Terms;
use super::entries::{goal_id, index_of, read_goal, settle, ReadStats, Settle};
use super::reading::{defects, means_lazy, parse, play_plan, reread, start_of, would_bear, Defect, DefectKind, How, Means, Parsed};
use super::bench::{Answer, Fields, Recorder, Thing};
use super::stretch::{PictureAsk, StretchRun};
use super::{Became, Cause, Goal, Leaf, Limits, Numbers, Open, Opening, Outcome, Outlook, Priority, ReadLog, Stats};
use crate::ledger::Judge;
use cs_base::logic::{holds, Binding, FactIndex, Formula, Sym};
use cs_rep::lemma::Arg;
use cs_game::graph::Static;
use cs_game::placed::Place;
use cs_game::{Game, Role};
use cs_rep::lemma::Lit;
use cs_rep::working::{parts_count, EntryId, HowFar, WorkingMemory};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::rc::Rc;

pub(super) const INF: u32 = 1 << 20;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Up { Root, Part(usize), Defect(usize) }

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Gs { Holds, Unexpanded, Expanded, Parts, CutLimit, Loop, NoMeans, Unread, /** PLAN 79.78: a picture of a root, put in at once; a stretch is looked for toward it (stretch.rs) */ Picture }

pub(super) struct Gn { pub goal: Goal, pub left: u32, pub depth: u32, pub up: Up, pub state: Gs, pub parsed: Parsed, pub lack: Option<usize>, pub keeps: Vec<Lit>, pub parts: Vec<usize>, pub means: Vec<usize>, pub read_key: Option<super::Key>, pub read_order: usize, pub eid: Option<EntryId>, /** an 'and': the ways together that arrival gave where the means gave none (`widen`), and whether it was asked */ pub given: Vec<Cand>, pub asked: bool }
pub(super) struct Mn { pub g: usize, pub means: Means, pub own: u32, pub defects: Vec<usize>, pub dead: Option<Cause>, pub over: bool, pub eid: Option<EntryId> }
pub(super) struct Dn { pub m: usize, pub defect: Defect, pub alts: Vec<usize>, pub read: bool, pub lb0: u32, pub eid: Option<EntryId> }

/// One way a goal is carried out: its steps in order (every one playable on the board the ones before it leave), the units it moves (from, stop).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cand { pub cost: u32, pub plan: Vec<(Place, Place)>, pub units: Vec<(Place, Place)>, /** the means a literal goal's candidate rests on */ pub via: Option<usize>, /** PLAN 79.101: the defects whose readings the candidate rests on (the defects of the means it goes by and, below them, those of the candidate chosen for each); filled only where the bench's recorder is on (`Limits::whole_reading`), empty else; read by the bench's marking of the answer, by no decision */ pub chain: Vec<usize> }

/// What an item of the one heap points at: a defect of a means, a picture of a root (its index among the stretch's pictures), a position on a stretch (its index among the positions).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum What { Defect(usize), Picture(usize), Position(usize) }

/// PLAN 79.98: how a run of the arena ended: `Done` (the heap is empty of what can be read, or the budget or the clock stopped it, as before) or `Aside { best }` (the best item's key, on the proposal's scale, fell below `until` and the run was left: the items stay in the heap, unread).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Ran { Done, Aside { best: super::Key } }

pub(super) struct Item(pub super::Key, pub u64, pub What);
impl PartialEq for Item { fn eq(&self, o: &Item) -> bool { self.cmp(o) == Ordering::Equal } }
impl Eq for Item {}
impl PartialOrd for Item { fn partial_cmp(&self, o: &Item) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for Item { fn cmp(&self, o: &Item) -> Ordering { self.0.cmp(&o.0).then(o.1.cmp(&self.1)) } }

fn add(a: u32, b: u32) -> u32 { (a + b).min(INF) }

/// PLAN 79.82: THE ROWS OF A GOAL THAT NAME THE UNIT OF A PART ARE READ WITH IT. A row that is not a literal about a unit (a static row of the graph such as `on_line(?xp, L)`) and that names the place variable of the part's unit (the third argument of its row) is `linked` to the part: the unit's stop must satisfy it. Read apart from the part it holds of any place and says nothing (the line a bearer must stand on was not enforced).
pub(super) fn linked_rows(parsed: &Parsed, k: usize) -> Vec<(Sym, Formula)> {
    let Some(Arg::Var(v)) = parsed.parts[k].row.args.get(2) else { return vec![] };
    let mut out: Vec<(Sym, Formula)> = parsed.others.iter().filter(|f| f.free_vars().contains(v)).map(|f| (*v, f.clone())).collect();
    for (j, p) in parsed.parts.iter().enumerate() { if j != k && p.shape.is_none() && p.row.vars().contains(v) { out.push((*v, Formula::Lit(p.row.clone()))); } }
    out
}

/// THE RULE OF AN ASSIGNMENT, written once: a unit goes to one stop and a stop holds one unit (two (from, stop) pairs clash when exactly one of the two ends is shared); the same pair twice is one unit serving two rows from one stop, counted once.
pub(super) fn clash(a: (Place, Place), b: (Place, Place)) -> bool { (a.0 == b.0) != (a.1 == b.1) }

/// PLAN 79.77: THE ASSIGNMENT OF UNITS TO STOPS WITHOUT THE LIMIT: for each unmet part the (from, stop, own moves) its units could be given (the caller reads the moves with layer 2's `reach_from` repeated, not cut at the tree's limit k), the least total of own moves over the assignments under the rule of `clash`, a pair shared by two parts paid once. `fuse`: the search nodes visited at most this many times (a named fuse, as `ASSIGN_FUSE`; the second element says whether it was hit). None where some part has no stop. The same rule as the arena's `assign` and `combine`; no second assignment.
pub fn assign_stops(lists: &[Vec<(Place, Place, u32)>], fuse: u32) -> (Option<(u32, Vec<(Place, Place)>)>, bool) {
    if lists.iter().any(|l| l.is_empty()) { return (None, false); }
    let mut order: Vec<usize> = (0..lists.len()).collect();
    order.sort_by_key(|&i| lists[i].len());
    let mut sorted: Vec<Vec<(Place, Place, u32)>> = order.iter().map(|&i| { let mut l = lists[i].clone(); l.sort_by_key(|x| (x.2, x.0, x.1)); l }).collect();
    let _ = &mut sorted;
    struct St<'a> { lists: &'a [Vec<(Place, Place, u32)>], best: Option<(u32, Vec<(Place, Place)>)>, tried: u32, fuse: u32, hit: bool }
    fn go(st: &mut St, j: usize, picked: &mut Vec<(Place, Place, u32)>, cost: u32) {
        if st.tried >= st.fuse { st.hit = true; return; }
        st.tried += 1;
        if st.best.as_ref().is_some_and(|b| cost >= b.0) { return; }
        if j == st.lists.len() { st.best = Some((cost, picked.iter().map(|x| (x.0, x.1)).collect())); return; }
        let cands: Vec<(Place, Place, u32)> = st.lists[j].clone();
        for c in cands {
            if picked.iter().any(|p| (p.0, p.1) != (c.0, c.1) && clash((p.0, p.1), (c.0, c.1))) { continue; }
            let shared = picked.iter().any(|p| (p.0, p.1) == (c.0, c.1));
            picked.push(c);
            go(st, j + 1, picked, if shared { cost } else { cost + c.2 });
            picked.pop();
            if st.tried >= st.fuse { st.hit = true; return; }
        }
    }
    let mut st = St { lists: &sorted, best: None, tried: 0, fuse, hit: false };
    go(&mut st, 0, &mut vec![], 0);
    let hit = st.hit;
    (st.best, hit)
}

pub(super) struct Arena<'a, G: Game + cs_game::placed::Placed, J: Judge> {
    pub g: &'a G, pub judge: &'a J, pub prio: &'a dyn Priority, pub board: &'a Static, /** PLAN 79.98: the working memory is LENT to the arena for each session of its use (`lend`, swapped in and out: a placeholder stands here between sessions), so that an arena set aside can be kept beside the decision's other readings */ pub mem: WorkingMemory, /** PLAN 79.98: where a reading is read for a proposal of the decision, the gain and the side of that proposal: an item's key is put on the proposal's scale (`Arena::on_scale`) to be compared with the key of the next proposal; None: the arena yields to nothing */ pub scale: Option<(f64, bool)>,
    pub rd: ReadStats, pub terms: Terms, pub s: G::State, pub idx: FactIndex, pub wide: Rc<Formula>, pub side: Role,
    pub gn: Vec<Gn>, pub mn: Vec<Mn>, pub dn: Vec<Dn>, pub roots: Vec<usize>,
    pub used: u64, pub budget: u64, pub stats: Stats, pub seq: u64, pub reads: usize, pub(super) heap: BinaryHeap<Item>, pub log: Vec<ReadLog>,
    cache: RefCell<HashMap<usize, Vec<Cand>>>, fuse: RefCell<u64>,
    /** the numbers that bound work (limits.rs) */ pub lim: Limits,
    /** PLAN 79.78: the stretch search of the first root, its pictures and positions (stretch.rs) */ pub(super) st: Option<StretchRun<G::State>>,
    /** PLAN 79.83: the end of the game for us at a position, as one goal, where the caller gives it (`Stretching::end_at`): the floor of a stretch for the roots of the end is read against it at the last own move */ pub(super) end_at: Option<&'a dyn Fn(&mut WorkingMemory, &G::State) -> Option<Goal>>,
    /** PLAN 79.86: the gains on offer at a position (our move), as goals, where the caller gives them (`Stretching::gain_at`): the stretch for a root of GAIN reads its last own move against them */ pub(super) gain_at: Option<std::rc::Rc<dyn Fn(&G::State) -> Vec<Goal> + 'a>>, /** PLAN 79.107: the arena OWNS the function, so that the arena of a gain can outlive the call that made it */
    /** PLAN 79.101: the bench's recorder, where `Limits::whole_reading` is on (bench.rs): written to, never read by a decision */ pub bench: Option<Recorder>,
    /** PLAN 79.109: the stretch's positions are opened by proof-number search (stretch.rs `run_proof_number`), which chooses them; the heap then runs the arena's goals and means only and lets the stretch's items go */ pub(super) proof_driven: bool,
    /** PLAN 79.112 (read-only, for the sleep side's mining; no decision reads it): where the stretch was read by proof-number search, what the search says of each node of the tree after the turn (`StretchProblem::verdicts`): `proven`, `disproven_rules`, `disproven_count`, `disproven_path` or `undecided`; the trace (`Arena::trace`) carries it */ pub(super) proof_verdicts: Option<std::collections::HashMap<super::stretch::PNode, &'static str>>,
}

impl<'a, G: Game + cs_game::placed::Placed, J: Judge> Arena<'a, G, J> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(g: &'a G, judge: &'a J, prio: &'a dyn Priority, board: &'a Static, s: G::State, side: Role, roots: &[Goal], limits: Limits) -> Self {
        let mut all: Vec<Formula> = roots.iter().map(|r| r.says.clone()).collect();
        // the rows every reading of this layer asks: who stands where and who bears on what
        all.push(Formula::Lit(Lit::pos(cs_rep::fact::UNIT, &["?o", "?k", "?p"])));
        all.push(Formula::Lit(Lit::pos(cs_game::graph_facts::BEAR, &["?o", "?k", "?p", "?q"])));
        let wide = Rc::new(Formula::And(all));
        let idx = index_of(g, board, &s, &wide);
        Arena { g, judge, prio, board, mem: WorkingMemory::new(), scale: None, rd: ReadStats::default(), terms: Terms::of(g), s, idx, wide, side, gn: vec![], mn: vec![], dn: vec![], roots: vec![], used: 0, budget: limits.nodes, stats: Stats::default(), seq: 0, reads: 0, heap: BinaryHeap::new(), log: vec![], cache: RefCell::new(HashMap::new()), fuse: RefCell::new(0), lim: limits, st: None, end_at: None, gain_at: None, bench: if limits.whole_reading { Some(Recorder::new()) } else { None }, proof_driven: false, proof_verdicts: None }
    }

    /// Layer 1's rows of any board, as far as this analysis reads them.
    pub fn rows_of(&self, st: &G::State) -> FactIndex { index_of(self.g, self.board, st, &self.wide) }

    // ------------------------------------------------------------------------------------------------ bounds

    fn lb_g(&self, i: usize) -> u32 {
        let n = &self.gn[i];
        match n.state {
            Gs::Holds => 0,
            Gs::Unexpanded => 1,
            Gs::Expanded => n.means.iter().map(|&m| self.lb_m(m)).min().unwrap_or(INF),
            Gs::Parts => n.parts.iter().map(|&p| self.lb_g(p)).max().unwrap_or(0),
            _ => INF,
        }
    }
    fn lb_m(&self, m: usize) -> u32 { let n = &self.mn[m]; if n.dead.is_some() || n.over { return INF; } n.defects.iter().fold(n.own, |a, &d| add(a, self.lb_d(d))) }
    fn lb_d(&self, d: usize) -> u32 { let n = &self.dn[d]; if !n.read { return n.lb0; } n.alts.iter().map(|&a| self.lb_g(a)).min().unwrap_or(INF) }

    /// What is above a goal on the chain: for a part of an 'and' the greatest bound of its sisters, else the own moves of the means it serves, the bounds of that means' other defects and what is above that means' goal.
    fn ctx(&self, i: usize) -> u32 {
        match self.gn[i].up {
            Up::Root => 0,
            Up::Part(p) => { let sis = self.gn[p].parts.iter().filter(|&&x| x != i).map(|&x| self.lb_g(x)).max().unwrap_or(0); self.ctx(p).max(sis) }
            Up::Defect(d) => {
                let m = self.dn[d].m;
                let sib = self.mn[m].defects.iter().filter(|&&x| x != d).fold(0, |a, &x| add(a, self.lb_d(x)));
                add(add(self.ctx(self.mn[m].g), self.mn[m].own), sib)
            }
        }
    }
    pub fn root_of(&self, i: usize) -> usize { let mut c = i; loop { match self.gn[c].up { Up::Root => return c, Up::Part(p) => c = p, Up::Defect(d) => c = self.mn[self.dn[d].m].g } } }
    fn depth_of(&self, up: Up) -> u32 { match up { Up::Root => 0, Up::Part(p) => self.gn[p].depth + 1, Up::Defect(d) => self.gn[self.mn[self.dn[d].m].g].depth + 1 } }

    fn open(&self, d: usize) -> Open {
        let m = self.dn[d].m;
        let g = self.mn[m].g;
        let sib = self.mn[m].defects.iter().filter(|&&x| x != d).fold(0, |a, &x| add(a, self.lb_d(x)));
        let moves = add(add(add(self.ctx(g), self.mn[m].own), sib), self.lb_d(d));
        let root = self.root_of(g);
        // PLAN 79.79 STEP 5, the ONE place a defect's distance is set: a defect is counted at the own moves made on the way plus the distance of the GOAL IT SERVES, not at the moves of its own removal; where its root has no whole plan yet and pictures of it are held, that distance is the nearest picture's total (a defect near a far goal is not nearer for being small)
        let (made, distance) = match self.picture_distance(root) { Some(total) if self.exact_g(root).is_none() => (add(self.ctx(g), self.mn[m].own), total), _ => (0, moves) };
        Open { what: Opening::Defect(self.dn[d].defect.kind), alts: self.dn[d].defect.alts.len(), outlook: Outlook::Unread, weight: 1.0, made, distance, depth: self.gn[g].depth, replies: 0, numbers: Numbers::default() }
    }
    /// How far the goal of a defect is, asked of the memory (the goal's entry keeps its start and its best).
    fn far_of(&mut self, g: usize, own_needed: u32) -> HowFar {
        let blank = HowFar { progress: 0.0, own_needed: Some(own_needed), slack: None, at_start: 0.0, best: 0.0, best_at: 0, since: 0, unmet: 0, parts: 0 };
        let Some(e) = self.gn[g].eid else { return blank };
        let says = self.gn[g].goal.says.clone();
        self.mem.how_far(e, &says, &self.idx, Some(own_needed), None, 0).unwrap_or(blank)
    }
    fn push(&mut self, d: usize) {
        let o = self.open(d);
        if o.distance >= INF { return; }
        let g = self.mn[self.dn[d].m].g;
        let far = self.far_of(g, o.distance);
        let k = self.keyed(&o, &far);
        self.seq += 1;
        self.heap.push(Item(k, self.seq, What::Defect(d)));
        self.bench_defect(d, &o, k);
    }

    /// PLAN 79.108: THE ONE PLACE AN ITEM'S KEY IS MADE in the arena: the kind behind the door `priority` makes it (`Priority::key`) and EVERY ITEM CARRIES THE STAKE OF ITS GOAL (`Priority::carry`, with the gain of the proposal the reading is for, one where it has none).
    pub(super) fn keyed(&self, o: &Open, far: &HowFar) -> super::Key {
        self.prio.carry(self.prio.key(o, far), self.scale.map_or(1.0, |s| s.0))
    }

    /// PLAN 79.81: THE KEY OF WHAT A ROOT HAS SETTLED, as the one `Priority` gives it to an item of its stake whose moves are the own moves of the answer (a whole plan, or the stretch found) and nothing still to go; None where the root has no answer yet. An open item with no better key cannot better the answer.
    pub(super) fn settled_key(&self, root: usize) -> Option<super::Key> {
        let cost = match self.exact_g(root) { Some(c) => c, None => match &self.st { Some(st) if st.root == root => st.found.map(|f| f.2)?, _ => return None } };
        let o = Open { what: Opening::Position, alts: 0, outlook: Outlook::Proven, weight: 1.0, made: cost, distance: 0, depth: 0, replies: 0, numbers: Numbers::default() };
        let blank = HowFar { progress: 0.0, own_needed: None, slack: None, at_start: 0.0, best: 0.0, best_at: 0, since: 0, unmet: 0, parts: 0 };
        Some(self.keyed(&o, &blank))
    }

    /// PLAN 79.78: put an open item of a stretch (a picture, a position) into THE heap, with the key the one `Priority` gives it; the far of a stretch item is the memory's blank (no goal entry is read for it).
    pub(super) fn push_item(&mut self, o: &Open, what: What) -> super::Key {
        let blank = HowFar { progress: 0.0, own_needed: None, slack: None, at_start: 0.0, best: 0.0, best_at: 0, since: 0, unmet: 0, parts: 0 };
        let k = self.keyed(o, &blank);
        self.seq += 1;
        self.heap.push(Item(k, self.seq, what));
        k
    }

    // ------------------------------------------------------------------------------------------------ making goals

    fn chain_of(&self, up: Up) -> Vec<EntryId> {
        let mut chain = vec![];
        let mut up = up;
        loop {
            let pg = match up { Up::Root => break, Up::Part(p) => p, Up::Defect(d) => self.mn[self.dn[d].m].g };
            if let Some(pe) = self.gn[pg].eid { chain.push(pe); }
            up = self.gn[pg].up;
        }
        chain
    }

    /// Make a goal node. A goal that holds, is over the limit or needs itself is settled at once; a literal goal is read (its means and their defects from the game, through the memory); an 'and' makes its lacking parts goals of the same arena.
    pub fn make_goal(&mut self, goal: Goal, left: u32, up: Up, read_key: Option<super::Key>, read_order: usize) -> usize {
        let _m = cs_base::meter::span(&crate::meter_points::GOAL_MADE);
        self.forget_above(up);
        self.stats.goals += 1;
        let parsed = parse(self.g, &goal.says);
        let holding: Vec<bool> = parsed.parts.iter().map(|p| p.holds_in(self.g, &self.idx)).collect();
        let others_ok = parsed.others.iter().all(|f| holds(f, &Binding::new(), &self.idx).unwrap_or(false));
        let lacks: Vec<usize> = (0..parsed.parts.len()).filter(|&k| !holding[k]).collect();
        let keeps: Vec<Lit> = (0..parsed.parts.len()).filter(|&k| holding[k]).map(|k| parsed.parts[k].row.clone()).collect();
        let eid = goal_id(&mut self.mem, &goal).ok().map(|x| x.0);
        let chain = self.chain_of(up);
        let circular = match eid { Some(e) => self.mem.ask(e, &chain), None => false };
        if circular { if let Some(e) = eid { self.mem.mark_circular(e); } self.rd.circular += 1; }
        let unread = !others_ok || lacks.iter().any(|&k| parsed.parts[k].shape.is_none());
        let state = if unread { Gs::Unread } else if lacks.is_empty() { Gs::Holds }
            else if left == 0 { self.stats.cut_limit += 1; Gs::CutLimit }
            else if circular { self.stats.loops += 1; Gs::Loop }
            else if lacks.len() >= 2 { Gs::Parts }
            else { Gs::Unexpanded };
        let i = self.gn.len();
        let depth = self.depth_of(up);
        let lack = if lacks.len() == 1 { Some(lacks[0]) } else { None };
        self.gn.push(Gn { goal: goal.clone(), left, depth, up, state, parsed: parsed.clone(), lack, keeps: keeps.clone(), parts: vec![], means: vec![], read_key, read_order, eid, given: vec![], asked: false });
        match state {
            Gs::Unexpanded => if self.used < self.budget { self.open_goal(i) } else { self.stats.cut_budget += 1; },
            Gs::Parts => {
                // the parts: each lacking row with the rows that hold now kept, goals of this arena
                let mut kids = vec![];
                for &k in &lacks {
                    let mut conj = vec![parsed.parts[k].formula(self.g)];
                    conj.extend(keeps.iter().cloned().map(Formula::Lit));
                    let more: Vec<Formula> = linked_rows(&parsed, k).into_iter().map(|x| x.1).filter(|f| !conj.contains(f) && !keeps.iter().any(|kp| Formula::Lit(kp.clone()) == *f)).collect();
                    conj.extend(more);
                    let part = Goal { side: goal.side, says: if conj.len() == 1 { conj.remove(0) } else { Formula::And(conj) } };
                    kids.push(self.make_goal(part, left, Up::Part(i), read_key, read_order));
                }
                self.gn[i].parts = kids;
            }
            _ => {}
        }
        i
    }

    /// Open a literal goal: its means and their defects are read THROUGH THE MEMORY (a goal met again is read once, a marked entry is read again) and the open defects go into the heap.
    fn open_goal(&mut self, i: usize) {
        self.used += 1;
        let goal = self.gn[i].goal.clone();
        let left = self.gn[i].left;
        let Some(k) = self.gn[i].lack else { return };
        let part = self.gn[i].parsed.parts[k].clone();
        let keeps = self.gn[i].keeps.clone();
        let (wide, g, board) = (self.wide.clone(), self.g, self.board);
        let ia = move |st: &G::State| index_of(g, board, st, &wide);
        let (_, rms) = read_goal(&mut self.mem, &mut self.rd, self.g, &self.terms, self.board, &self.s, &self.idx, &goal, &part, &keeps, left, self.judge, &ia).expect("the memory reads a goal");
        let mut read: Vec<(Means, Vec<Defect>, Option<EntryId>, Vec<Option<EntryId>>)> = rms.into_iter().map(|r| (r.means, r.defects.iter().map(|d| d.1.clone()).collect(), Some(r.id), r.defects.iter().map(|d| Some(d.0)).collect())).collect();
        // PLAN 79.82: a means whose stop does not satisfy the rows linked to the part is not a means of the goal
        let linked = linked_rows(&self.gn[i].parsed, k);
        if !linked.is_empty() {
            let names = self.g.place_names();
            read.retain(|(m, _, _, _)| linked.iter().all(|(v, f)| { let mut b = Binding::new(); b.insert(*v, Sym::of(&names[m.stop as usize])); holds(f, &b, &self.idx).unwrap_or(false) }));
        }
        // the two-step means are made only where no one-move means is free of defects (plan 79.71 A); they are not kept in the memory (debt)
        if left >= 2 && !read.iter().any(|(m, d, _, _)| d.is_empty() && matches!(m.how, How::Step)) {
            for m in means_lazy(self.g, &self.s, goal.side, &part, left, true).into_iter().filter(|m| matches!(m.how, How::Far { .. })) {
                let d = defects(self.g, &self.s, &self.idx, goal.side, &part, &keeps, &m, self.judge, &ia);
                self.stats.far_made += 1;
                let n = d.len();
                read.push((m, d, None, vec![None; n]));
            }
        }
        if read.is_empty() { self.gn[i].state = Gs::NoMeans; return; }
        self.stats.means += read.len() as u64;
        let mut made: Vec<usize> = vec![];
        for (m, ds, meid, deids) in read {
            let own: u32 = if matches!(m.how, How::Stay { .. }) { 0 } else { 1 };
            let mi = self.mn.len();
            let mut dead: Option<Cause> = None;
            let mut dis: Vec<usize> = vec![];
            let mut sum = own;
            self.stats.defects += ds.len() as u64;
            for (di, d) in ds.into_iter().enumerate() {
                let lb0 = if d.alts.is_empty() { INF } else if d.alts.iter().any(|a| { let p = parse(self.g, &a.says); !p.parts.is_empty() && p.parts.iter().all(|x| x.holds_in(self.g, &self.idx)) }) { 0 } else { 1 };
                if dead.is_none() && d.alts.is_empty() { dead = Some(Cause { chain: vec![(d.kind, d.at.clone())], leaf: Leaf::NoRemedy }); }
                sum = add(sum, lb0);
                dis.push(self.dn.len());
                self.dn.push(Dn { m: mi, defect: d, alts: vec![], read: false, lb0, eid: deids.get(di).copied().flatten() });
            }
            let over = dead.is_none() && sum > left;
            self.mn.push(Mn { g: i, means: m, own, defects: dis, dead, over, eid: meid });
            made.push(mi);
        }
        self.gn[i].means = made.clone();
        self.gn[i].state = Gs::Expanded;
        for m in made {
            if self.mn[m].dead.is_some() || self.mn[m].over { continue; }
            for d in self.mn[m].defects.clone() { self.push(d); }
        }
    }

    /// A WAY TOGETHER FROM THE PIECE THAT OWNS THE QUESTION, ASKED ONLY WHERE NEEDED (2026-12-10; SYSTEM_SPEC 11 "THE ONE WAY IS A JOINT WAY"). The means compose a way for an 'and' from one means for each part; a part gets its two-move means only where it has no one-move means free of defects when read ALONE, so a way that needs one unit's two moves beside another's one is never composed. Where the heap is read out, a root has no way, and an 'and' under it has a way for each part alone and none together, ARRIVAL is asked once for a way to the rows of the 'and' within its own moves, the other side passing (`race::free_moves_of_goal`, the one walk); its way, played and every row read on the board it leaves, is a way of the 'and' like any other (`Gn::given`, read by `and_cands`). Each asking is counted against the budget of goals. Gives whether a way was added. Called by `run` only.
    fn widen(&mut self) -> bool {
        let mut any = false;
        for g in 0..self.gn.len() {
            if self.gn[g].state != Gs::Parts || self.gn[g].asked || self.gn[g].parts.is_empty() { continue; }
            if self.exact_g(self.root_of(g)).is_some() || !self.gn[g].parts.iter().all(|&p| !self.cands_g(p).is_empty()) || !self.cands_g(g).is_empty() { continue; }
            if self.used >= self.budget { return any; }
            self.used += 1;
            self.gn[g].asked = true;
            let (side, left) = (self.gn[g].goal.side, self.gn[g].left);
            let Ok(Some(plan)) = super::race::free_moves_of_goal(self.g, self.board, &self.s, side, &self.gn[g].goal, left, self.judge) else { continue };
            if plan.is_empty() || plan.len() as u32 > left { continue; }
            let Some(end) = play_plan(self.g, &self.s, side, &plan) else { continue };
            let idx = self.rows_of(&end);
            if !holds(&self.gn[g].goal.says, &Binding::new(), &idx).unwrap_or(false) { continue; }
            // the units of the way: each unit's start and the stop its last move ends on
            let mut units: Vec<(Place, Place)> = vec![];
            for &(f, t) in &plan { match units.iter_mut().find(|u| u.1 == f) { Some(u) => u.1 = t, None => units.push((f, t)) } }
            self.gn[g].given.push(Cand { cost: plan.len() as u32, plan, units, via: None, chain: vec![] });
            self.cache.borrow_mut().remove(&g);
            self.forget_above(self.gn[g].up);
            any = true;
        }
        any
    }

    /// Read one open defect: the goals that would remove it are made (and read while the budget lasts).
    fn read_defect(&mut self, d: usize, key: super::Key) {
        let m = self.dn[d].m;
        let g = self.mn[m].g;
        let sib = self.mn[m].defects.iter().filter(|&&x| x != d).fold(0, |a, &x| add(a, self.lb_d(x)));
        let room = self.gn[g].left.saturating_sub(self.mn[m].own).saturating_sub(sib);
        let order = self.log.len() + 1;
        self.bench_opened(What::Defect(d));
        self.reads += 1;
        self.stats.read += 1;
        self.dn[d].read = true;
        self.log.push(ReadLog { order, end: self.roots.iter().position(|&r| r == self.root_of(g)).unwrap_or(0), what: Opening::Defect(self.dn[d].defect.kind), picture: String::new(), goal: self.gn[g].goal.says_words(), made: 0, distance: key.moves, chance: key.chance });
        let alts = self.dn[d].defect.alts.clone();
        let mut made = vec![];
        for a in alts { made.push(self.make_goal(a, room, Up::Defect(d), Some(key), order)); }
        self.dn[d].alts = made;
        self.forget_above(Up::Defect(d));
    }

    /// PLAN 79.84: THE MEMO OF WAYS IS DROPPED ONLY WHERE IT CAN HAVE CHANGED: a goal's ways depend on the nodes below it alone, so what is made or read below `up` changes the ways of the goals ABOVE it, the chain to the root, and of no other (before, the whole memo was dropped at every opening, and every caller asked every time: the stop of a root and the end at once cost the whole tree per defect read).
    fn forget_above(&self, up: Up) {
        let mut cache = self.cache.borrow_mut();
        if cache.is_empty() { return; }
        let mut up = up;
        loop {
            let g = match up { Up::Root => break, Up::Part(p) => p, Up::Defect(d) => self.mn[self.dn[d].m].g };
            cache.remove(&g);
            up = self.gn[g].up;
        }
    }

    // ------------------------------------------------------------------------------------------------ what is carried out (candidates), asked of the nodes

    /// Whether a defect still stands against the means' step on the board `cur`.
    fn persists(&self, cur: &G::State, m: usize, d: &Defect) -> bool {
        let mn = &self.mn[m];
        let gn = &self.gn[mn.g];
        let Some(k) = gn.lack else { return false };
        let ia = |st: &G::State| self.rows_of(st);
        // the defect stands, or the removal leaves the unit no longer bearing on the target from its stop (a removal that does not leave the aim holding mends nothing)
        reread(self.g, cur, gn.goal.side, &gn.parsed.parts[k], &gn.keeps, &mn.means, self.judge, &ia).iter().any(|x| x.kind == d.kind && (d.kind != DefectKind::LineShut || x.at == d.at)) || !would_bear(self.g, cur, &gn.parsed.parts[k], &mn.means)
    }

    /// The plan of a means: every defect's goal (the cheapest candidate whose steps can be made on the board the earlier ones leave and after which the defect no longer stands), then the means' own step, read again on that board. Mended is not assumed.
    pub(super) fn cand_m(&self, m: usize) -> Option<Cand> {
        let n = &self.mn[m];
        if n.dead.is_some() || n.over { return None; }
        let gn = &self.gn[n.g];
        let side = gn.goal.side;
        let mut cur = self.s.clone();
        let mut plan: Vec<(Place, Place)> = vec![];
        let mut chain: Vec<usize> = vec![];
        for &d in &n.defects {
            let dn = &self.dn[d];
            if !dn.read { return None; }
            let mut options: Vec<Cand> = dn.alts.iter().flat_map(|&a| self.cands_g(a)).collect();
            options.sort_by_key(|c| c.cost);
            let mut done = false;
            for c in options {
                let Some(nb) = play_plan(self.g, &cur, side, &c.plan) else { continue };
                if self.persists(&nb, m, &dn.defect) { continue; }
                cur = nb;
                if self.bench.is_some() { chain.push(d); chain.extend(c.chain.iter().copied()); }
                plan.extend(c.plan);
                done = true;
                break;
            }
            if !done { return None; }
        }
        if !n.defects.is_empty() {
            let Some(k) = gn.lack else { return None };
            let ia = |st: &G::State| self.rows_of(st);
            if !reread(self.g, &cur, side, &gn.parsed.parts[k], &gn.keeps, &n.means, self.judge, &ia).is_empty() { return None; }
        }
        let unit = match n.means.how { How::Step => { plan.push((n.means.from, n.means.stop)); (n.means.from, n.means.stop) } How::Far { via } => { plan.push((via, n.means.stop)); (n.means.from, n.means.stop) } How::Stay { .. } => (n.means.from, n.means.stop) };
        Some(Cand { cost: plan.len() as u32, plan, units: vec![unit], via: Some(m), chain })
    }

    /// THE WAYS A GOAL IS CARRIED OUT, cheapest first (memoised until the arena changes): none where it is not known, one empty way where it holds.
    pub fn cands_g(&self, i: usize) -> Vec<Cand> {
        if let Some(c) = self.cache.borrow().get(&i) { return c.clone(); }
        // PLAN 79.84: no way where none can be had as the arena stands (the cheap necessary condition, `has_way`): the memo is dropped at every opening and every caller (the stop of a root, the end at once) asks every time
        if !self.has_way(i) { return vec![]; }
        let n = &self.gn[i];
        let mut out: Vec<Cand> = match n.state {
            Gs::Holds => vec![Cand { cost: 0, plan: vec![], units: vec![], via: None, chain: vec![] }],
            Gs::Expanded => n.means.iter().filter_map(|&m| self.cand_m(m)).collect(),
            Gs::Parts => self.and_cands(i),
            _ => vec![],
        };
        out.sort_by_key(|c| c.cost);
        out.dedup_by(|a, b| a.plan == b.plan);
        out.truncate(self.lim.cand_keep);
        self.cache.borrow_mut().insert(i, out.clone());
        out
    }
    pub fn exact_g(&self, i: usize) -> Option<u32> { self.cands_g(i).first().map(|c| c.cost) }

    /// AN 'AND' HAD TOGETHER, two ways, both in this arena. (a) A MEANS FOR EACH PART: one means of each lacking part such that a unit goes to one stop and a stop holds one unit (a unit that serves several parts from one stop is counted once); the steps are put in an order in which each is
    /// playable on the board the ones before it leave and has no defect there but a kept row that falls (another part's step may restore it); every row of the goal is then read on the board after the steps. (b) A WAY FOR EACH PART: the ways the parts are carried out alone (their own removals made), put in an order each playable on the board the
    /// ones before it leave, every row read at the end. A fuse names how many assignments are tried.
    fn and_cands(&self, i: usize) -> Vec<Cand> {
        let n = &self.gn[i];
        if n.parts.is_empty() { return vec![]; }
        // the ways arrival gave where the means gave none (`widen`) stand beside what the means compose
        let mut out: Vec<Cand> = n.given.clone();
        // PLAN 79.82: each way of composing has its OWN count against the fuse (the one count was spent by (a) on assignments that cannot stand, and (b) never ran)
        let (mut tried, mut tried_b) = (0u32, 0u32);
        // (a)
        let mean_lists: Vec<Vec<usize>> = n.parts.iter().map(|&p| self.gn[p].means.iter().copied().filter(|&m| self.mn[m].dead.is_none() && !self.mn[m].over).collect()).collect();
        if mean_lists.iter().all(|l| !l.is_empty()) {
            let mut sorted: Vec<Vec<usize>> = mean_lists;
            for l in sorted.iter_mut() { l.sort_by_key(|&m| (self.mn[m].own, m)); }
            let mut pick: Vec<usize> = vec![];
            self.assign(i, &sorted, &mut pick, &mut out, &mut tried);
        }
        // (b)
        let lists: Vec<Vec<Cand>> = n.parts.iter().map(|&p| self.cands_g(p)).collect();
        if !lists.iter().any(|l| l.is_empty()) {
            let mut chosen: Vec<usize> = vec![];
            self.combine(i, &lists, &mut chosen, &mut out, &mut tried_b);
        }
        if tried >= self.lim.assign_fuse || tried_b >= self.lim.assign_fuse { *self.fuse.borrow_mut() += 1; }
        out.sort_by_key(|c| c.cost);
        out
    }

    fn assign(&self, i: usize, lists: &[Vec<usize>], pick: &mut Vec<usize>, out: &mut Vec<Cand>, tried: &mut u32) {
        if *tried >= self.lim.assign_fuse || out.len() >= self.lim.and_keep { return; }
        let j = pick.len();
        if j == lists.len() {
            *tried += 1;
            if let Some(c) = self.compose_direct(i, pick) { out.push(c); }
            return;
        }
        for &m in &lists[j] {
            let me = &self.mn[m].means;
            let clash = pick.iter().any(|&pm| { let o = &self.mn[pm].means; clash((o.from, o.stop), (me.from, me.stop)) });
            if clash { continue; }
            pick.push(m);
            self.assign(i, lists, pick, out, tried);
            pick.pop();
            if *tried >= self.lim.assign_fuse || out.len() >= self.lim.and_keep { return; }
        }
    }

    /// The steps of the assigned means in an order each can be made in (see `and_cands`, (a)); the rows read at the end.
    fn compose_direct(&self, i: usize, pick: &[usize]) -> Option<Cand> {
        let n = &self.gn[i];
        let side = n.goal.side;
        // the steps: (from, to, the means whose last step it is)
        let mut steps: Vec<(Place, Place, Vec<usize>)> = vec![];
        let mut units: Vec<(Place, Place)> = vec![];
        for &m in pick {
            let me = &self.mn[m].means;
            if !units.contains(&(me.from, me.stop)) { units.push((me.from, me.stop)); }
            let seq: Vec<(Place, Place)> = match me.how { How::Step => vec![(me.from, me.stop)], How::Far { via } => vec![(me.from, via), (via, me.stop)], How::Stay { .. } => vec![] };
            for (k, st) in seq.iter().enumerate() {
                let last = k + 1 == seq.len();
                match steps.iter_mut().find(|x| (x.0, x.1) == *st) { Some(x) => if last { x.2.push(m) }, None => steps.push((st.0, st.1, if last { vec![m] } else { vec![] })) }
            }
        }
        if steps.len() as u32 > n.left { return None; }
        let mut plan: Vec<(Place, Place)> = vec![];
        let end = self.order_steps(&self.s, side, &steps, &mut vec![], &mut plan)?;
        let idx = self.rows_of(&end);
        if !n.parsed.parts.iter().all(|p| p.holds_in(self.g, &idx)) || !n.parsed.others.iter().all(|f| holds(f, &Binding::new(), &idx).unwrap_or(false)) || !holds(&n.goal.says, &Binding::new(), &idx).unwrap_or(false) { return None; }
        Some(Cand { cost: plan.len() as u32, plan, units, via: None, chain: vec![] })
    }

    #[allow(clippy::type_complexity)]
    fn order_steps(&self, s: &G::State, side: Role, steps: &[(Place, Place, Vec<usize>)], done: &mut Vec<usize>, plan: &mut Vec<(Place, Place)>) -> Option<G::State> {
        if done.len() == steps.len() { return Some(s.clone()); }
        for k in 0..steps.len() {
            if done.contains(&k) { continue; }
            let (f, t, last) = &steps[k];
            let Some(nb) = play_plan(self.g, s, side, &[(*f, *t)]) else { continue };
            // a last step has no defect on the board before it but a kept row that falls (another step may restore it)
            let ready = last.iter().all(|&m| {
                let mn = &self.mn[m];
                let gn = &self.gn[mn.g];
                let Some(kk) = gn.lack else { return true };
                let Some(before) = start_of(self.g, s, side) else { return false };
                let ia = |st: &G::State| self.rows_of(st);
                reread(self.g, &before, side, &gn.parsed.parts[kk], &gn.keeps, &mn.means, self.judge, &ia).iter().all(|d| d.kind == DefectKind::LetsFall)
            });
            if !ready { continue; }
            done.push(k);
            plan.push((*f, *t));
            if let Some(e) = self.order_steps(&nb, side, steps, done, plan) { return Some(e); }
            plan.pop();
            done.pop();
        }
        None
    }

    fn combine(&self, i: usize, lists: &[Vec<Cand>], chosen: &mut Vec<usize>, out: &mut Vec<Cand>, tried: &mut u32) {
        if *tried >= self.lim.assign_fuse || out.len() >= self.lim.and_keep { return; }
        let j = chosen.len();
        if j == lists.len() {
            *tried += 1;
            if let Some(c) = self.compose(i, lists, chosen) { out.push(c); }
            return;
        }
        for c in 0..lists[j].len() {
            // a unit goes to one stop, a stop holds one unit
            let mine = &lists[j][c].units;
            let clash = chosen.iter().enumerate().any(|(jj, &cc)| lists[jj][cc].units.iter().any(|a| mine.iter().any(|b| clash(*a, *b))));
            if clash { continue; }
            chosen.push(c);
            self.combine(i, lists, chosen, out, tried);
            chosen.pop();
            if *tried >= self.lim.assign_fuse || out.len() >= self.lim.and_keep { return; }
        }
    }

    fn compose(&self, i: usize, lists: &[Vec<Cand>], chosen: &[usize]) -> Option<Cand> {
        let n = &self.gn[i];
        let side = n.goal.side;
        // the plans of the parts without the steps another part already has (a unit that serves two parts from one stop makes one step)
        let mut seen: Vec<(Place, Place)> = vec![];
        let mut plans: Vec<Vec<(Place, Place)>> = vec![];
        let mut units: Vec<(Place, Place)> = vec![];
        for (j, &c) in chosen.iter().enumerate() {
            let cand = &lists[j][c];
            plans.push(cand.plan.iter().copied().filter(|s| { if seen.contains(s) { false } else { seen.push(*s); true } }).collect());
            for u in &cand.units { if !units.contains(u) { units.push(*u); } }
        }
        let mut order: Vec<usize> = vec![];
        let end = self.order_plans(&self.s, side, &plans, &mut order)?;
        let plan: Vec<(Place, Place)> = order.iter().flat_map(|&k| plans[k].iter().copied()).collect();
        if plan.len() as u32 > n.left { return None; }
        // every row of the goal, read on the board after the steps
        let idx = self.rows_of(&end);
        if !n.parsed.parts.iter().all(|p| p.holds_in(self.g, &idx)) || !n.parsed.others.iter().all(|f| holds(f, &Binding::new(), &idx).unwrap_or(false)) || !holds(&n.goal.says, &Binding::new(), &idx).unwrap_or(false) { return None; }
        Some(Cand { cost: plan.len() as u32, plan, units, via: None, chain: if self.bench.is_some() { chosen.iter().enumerate().flat_map(|(j, &c)| lists[j][c].chain.iter().copied()).collect() } else { vec![] } })
    }

    /// An order of the parts' plans in which each can be made on the board the ones before it leave (depth first over the plans left); the board after them.
    fn order_plans(&self, s: &G::State, side: Role, plans: &[Vec<(Place, Place)>], order: &mut Vec<usize>) -> Option<G::State> {
        if order.len() == plans.len() { return Some(s.clone()); }
        for k in 0..plans.len() {
            if order.contains(&k) { continue; }
            let Some(nb) = play_plan(self.g, s, side, &plans[k]) else { continue };
            order.push(k);
            if let Some(e) = self.order_plans(&nb, side, plans, order) { return Some(e); }
            order.pop();
        }
        None
    }

    // ------------------------------------------------------------------------------------------------ the heap

    /// PLAN 79.98: LEND THE WORKING MEMORY. Swaps the caller's memory with the one the arena holds: called once to put the real memory in before a session of the arena's use (`run`, `settle`, the finishing reads) and once to take it out after, so that between sessions the decision's other readings have it. The memory is at the ROOT of the decision between two items (every item that steps the memory goes back before it ends), so a session ends with it there.
    pub fn lend(&mut self, mem: &mut WorkingMemory) { std::mem::swap(&mut self.mem, mem); }

    /// PLAN 79.98: an item's key on the scale of the proposal the reading is for: that proposal's gain times the item's chance over the SINGLE moves of the item's own moves (`single_moves`, the one scale of both sides; no second conversion). Where no scale is set the key stays as it is.
    pub(super) fn on_scale(&self, k: super::Key) -> super::Key {
        match self.scale { Some((gain, ours)) => k.on(gain, super::single_moves(ours, k.moves, false)), None => k }
    }

    /// PLAN 79.98: whether the item of key `k` is to be left for the next proposal: `until` is given and the item's key on the proposal's scale is below it. Returns that key. The ONE test of a yield.
    pub(super) fn yields(&self, k: super::Key, until: Option<super::Key>) -> Option<super::Key> {
        let u = until?;
        self.scale?;
        let on = self.on_scale(k);
        if on < u { Some(on) } else { None }
    }

    /// THE ONE HEAP, READ: the best item of any kind, whichever root and whichever picture, is opened; after every opening the heap gives the next best (a defect of a means, a picture of a root, a position on a stretch), so a search is left for a better item and taken up again. An item whose kind has spent its budget is parked and goes back into the heap at the end (it is counted as left).
    pub fn run(&mut self, asks: &[PictureAsk<'_, G::State>], until: Option<super::Key>) -> Ran {
        let _m = cs_base::meter::span(&crate::meter_points::ARENA_RUN);
        let _t = cs_base::meter::told(&crate::meter_points::ARENA_RUN, || "the tree of goals and means run".into());
        let mut parked: Vec<Item> = vec![];
        let mut ran = Ran::Done;
        // PLAN 79.101: the whole reading (`Limits::whole_reading`): nothing below ends the reading early or drops an item for the key of what is settled
        let whole = self.lim.whole_reading;
        loop {
        while let Some(Item(k, sq, what)) = self.heap.pop() {
            // PLAN 79.89 (SYSTEM_SPEC 11 "The reading stops when a root has its answer"): a stretch asked to be FORCED that has settled has a goal PROVEN with its first step to go: its key is stake, chance one, one move, and no item left in the heap can be above that (the items of its pictures have more moves and an unread chance); nothing is read after it
            if !whole && self.forced_done() { parked.push(Item(k, sq, what)); break; }
            let d = match what {
                What::Defect(d) => d,
                What::Picture(_) | What::Position(_) => {
                    // PLAN 79.109: the stretch is read by proof-number search: its items are not opened from the heap
                    if self.proof_driven { continue; }
                    // PLAN 79.98: a stretch item whose key is below `until` goes back and the run is set aside (`stretch_item` tests it where the item would be opened)
                    if let Some(best) = self.stretch_item(Item(k, sq, what), asks, &mut parked, until) { ran = Ran::Aside { best }; break; }
                    continue;
                }
            };
            if self.dn[d].read { continue; }
            let m = self.dn[d].m;
            if self.mn[m].dead.is_some() || self.mn[m].over { continue; }
            // PLAN 79.81, THE STOP OF THE READING (the stop of a shortest-path search): the key an item was put with only ever gets worse, so an item whose key is no better than the key of what its root has settled cannot better it; it is not read and is counted as left
            if let Some(ks) = self.settled_key(self.root_of(self.mn[m].g)).filter(|_| !whole) {
                if k <= ks { self.stats.stopped += 1; parked.push(Item(k, sq, what)); continue; }
            }
            let o = self.open(d);
            if o.distance >= INF { continue; }
            let g = self.mn[m].g;
            let far = self.far_of(g, o.distance);
            let kf = self.keyed(&o, &far);
            // the key only ever gets worse as the chain above is read: a key worse than the one it was put with goes back
            if kf < k { self.seq += 1; self.heap.push(Item(kf, self.seq, what)); continue; }
            // a plan already found for its root that this chain cannot beat: dropped, counted
            let root = self.root_of(g);
            if let Some(c) = self.exact_g(root).filter(|_| !whole) { if o.moves() >= c { self.stats.pruned += 1; continue; } }
            if self.used >= self.budget { self.seq += 1; let sq = self.seq; parked.push(Item(kf, sq, what)); continue; }
            // PLAN 79.98: the best item's key is below the key of the next proposal: the reading is SET ASIDE, unread (the item goes back into the heap; nothing is written of it)
            if let Some(best) = self.yields(kf, until) { self.seq += 1; self.heap.push(Item(kf, self.seq, what)); ran = Ran::Aside { best }; break; }
            self.read_defect(d, kf);
        }
        // the heap is read out: a way together asked of arrival where an 'and' has none from its means (`widen`); then the run goes on
        if ran != Ran::Done || !self.heap.is_empty() || (!whole && self.forced_done()) || !self.widen() { break; }
        }
        for it in parked { self.heap.push(it); }
        let left: Vec<What> = self.heap.iter().map(|it| it.2).collect();
        self.stats.heap_left = left.iter().filter(|w| match w { What::Defect(d) => { let d = *d; let m = self.dn[d].m; !self.dn[d].read && self.mn[m].dead.is_none() && !self.mn[m].over && self.open(d).distance < INF } _ => false }).count() as u64;
        self.stats.stretch_left = left.iter().filter(|w| !matches!(w, What::Defect(_))).count() as u64;
        self.stats.assign_fuse = *self.fuse.borrow();
        ran
    }

    /// PLAN 79.89: THE KEY OF A ROOT'S CHEAPEST WAY, said once: stake times chance over the single moves of `own_moves` own moves of ours (`single_moves`); nothing was read against the replies of the other side, so its outlook is unread. The answer of `analyse` is the root of the greatest of these (the stretch's settled goal is proven and has its own key, `settled_key`).
    pub(super) fn root_key(&self, root: usize, own_moves: u32) -> super::Key {
        let o = Open { what: Opening::Position, alts: 0, outlook: Outlook::Unread, weight: 1.0, made: 0, distance: super::single_moves(true, own_moves, false), depth: 0, replies: 0, numbers: Numbers::default() };
        let blank = HowFar { progress: 0.0, own_needed: None, slack: None, at_start: 0.0, best: 0.0, best_at: 0, since: 0, unmet: 0, parts: 0 };
        self.keyed(&o, &blank)
    }

    /// PLAN 79.84, THE CHEAP NECESSARY CONDITION OF A WAY (a speed, never a verdict): whether goal `i` can have a way at all as the arena stands, which is when it holds, or some means of it is alive with every defect read and a goal that can have a way among the defect's removals, or every part of it has a live means or can have a way. `cands_g` composes and replays every way and its memo is dropped at every opening, so `won_at_once`, asked after each defect of a root of the stake `Win` is read, asks this first, and the bound `lb_g` (a way of ONE own move has a bound of at most one); it returns false only where `cands_g` would return nothing.
    fn has_way(&self, i: usize) -> bool {
        let n = &self.gn[i];
        match n.state {
            Gs::Holds => true,
            Gs::Expanded => n.means.iter().any(|&m| { let mn = &self.mn[m]; mn.dead.is_none() && !mn.over && mn.defects.iter().all(|&d| self.dn[d].read && self.dn[d].alts.iter().any(|&a| self.has_way(a))) }),
            Gs::Parts => !n.parts.is_empty() && n.parts.iter().all(|&p| self.gn[p].state == Gs::Holds || self.gn[p].means.iter().any(|&m| self.mn[m].dead.is_none() && !self.mn[m].over) || self.has_way(p)),
            _ => false,
        }
    }

    /// PLAN 79.76: the first steps of the means of the whole arena that the rules let be made now: a unit's step onto its stop, or onto the place it first goes through (a far means); a unit that stays has none (the removal of what shuts it is a goal of the arena, with its own means). THE MOVES OF A DROP come from here.
    pub fn first_steps(&self) -> Vec<(Place, Place)> {
        let mut out: Vec<(Place, Place)> = vec![];
        for m in &self.mn {
            let st = match m.means.how { How::Step => (m.means.from, m.means.stop), How::Far { via } => (m.means.from, via), How::Stay { .. } => continue };
            // PLAN 79.81: a step after which the game ends without our win is not a first step (`ends_without_our_win`, the one test)
            let Some(mv) = self.g.find_step(&self.s, st.0, st.1) else { continue };
            if super::reading::ends_without_our_win(self.g, &self.g.apply(&self.s, &mv), self.side).is_some() { continue; }
            if !out.contains(&st) { out.push(st); }
        }
        out
    }

    // ------------------------------------------------------------------------------------------------ PLAN 79.101: the recorder (write only; no decision reads it)

    fn bench_thing(what: What) -> Thing { match what { What::Picture(i) => (0, i), What::Position(i) => (1, i), What::Defect(i) => (2, i) } }

    /// The goal a goal hangs under, as the item whose opening made it: the defect above it (through the parts of an 'and'), None for a root.
    fn bench_parent_goal(&self, i: usize) -> Option<Thing> {
        let mut c = i;
        loop { match self.gn[c].up { Up::Root => return None, Up::Part(p) => c = p, Up::Defect(d) => return Some((2, d)) } }
    }

    /// A defect is put into the heap with key `k`: the item is made.
    pub(super) fn bench_defect(&mut self, d: usize, o: &Open, k: super::Key) {
        if self.bench.is_none() { return; }
        let g = self.mn[self.dn[d].m].g;
        let root = self.root_of(g);
        let parent = self.bench_parent_goal(g);
        let f = Fields { open: o.clone(), root, goal_ours: self.gn[root].goal.side == self.side, to_move_ours: self.gn[g].goal.side == self.side, lacks: None, key: k, stake: self.scale.map(|s| s.0), entry: self.dn[d].eid };
        if let Some(r) = self.bench.as_mut() { r.made((2, d), parent, f); }
    }

    /// An item of the stretch (a picture, a position) is put into the heap with key `k`: the item is made. `parent` is the position above it (the picture's item stands for the picture's root position).
    pub(super) fn bench_item(&mut self, what: What, parent: Option<What>, o: &Open, k: super::Key, lacks: Option<u32>) {
        if self.bench.is_none() { return; }
        let Some(root) = self.st.as_ref().map(|s| s.root) else { return };
        let f = Fields { open: o.clone(), root, goal_ours: self.gn[root].goal.side == self.side, to_move_ours: true, lacks, key: k, stake: self.scale.map(|s| s.0), entry: None };
        if let Some(r) = self.bench.as_mut() { r.made(Self::bench_thing(what), parent.map(Self::bench_thing), f); }
    }

    /// An item comes out of the heap and is opened.
    pub(super) fn bench_opened(&mut self, what: What) { if let Some(r) = self.bench.as_mut() { r.opened(Self::bench_thing(what)); } }

    /// Where the reading of the arena ends: what the reading says of each item, the marks of the three kinds of answer, the items left unread. `chain`: the defects the best whole plan rests on (None where there is none). Returns the recorder's number of this reading.
    pub(super) fn bench_finish(&mut self, chain: Option<&[usize]>) -> Option<u32> {
        let mut rec = self.bench.take()?;
        let mut outlook: HashMap<usize, Outlook> = HashMap::new();
        for d in 0..self.dn.len() {
            let g = self.mn[self.dn[d].m].g;
            let o = match outlook.get(&g) { Some(o) => *o, None => { let o = self.outcome_g(g).outlook; outlook.insert(g, o); o } };
            rec.end_outlook((2, d), o.word());
        }
        for d in chain.unwrap_or(&[]) { rec.mark((2, *d), Answer::Plan); }
        self.bench_stretch(&mut rec);
        rec.left(self.stats.heap_left + self.stats.stretch_left);
        let r = rec.reading();
        self.bench = Some(rec);
        Some(r)
    }

    /// What became of goal `i` (see `Outcome`): the kind from where it hangs in the arena, the numbers its maker or its own form holds, the own moves above it, and the verdict. A picture is had when its stretch settled, not had when its stretch is dead, left when it was not opened or was not settled when the search ended; a root whose whole plan does not exist is had if a stretch of its pictures settled.
    fn outcome_g(&self, i: usize) -> Outcome {
        let n = &self.gn[i];
        let picture = n.state == Gs::Picture;
        let kind = if picture { "picture".to_string() } else { match n.up { Up::Root => "root".to_string(), Up::Part(_) => "part".to_string(), Up::Defect(d) => format!("removal:{}", self.dn[d].defect.kind.word()) } };
        let made = if picture { 0 } else { self.ctx(i).min(INF - 1) };
        let own = self.exact_g(i);
        let numbers = match self.picture_numbers(i) {
            Some(x) => x,
            None => { let (unmet, parts) = parts_count(&n.goal.says, &self.idx); Numbers { unmet, parts, own_needed: own, maker: vec![] } }
        };
        let became = match (own, self.stretch_became(i)) {
            (Some(c), _) => Became::Had { own_moves: c },
            (None, Some(b)) => b,
            (None, None) => if matches!(n.state, Gs::CutLimit | Gs::Unexpanded | Gs::Unread | Gs::Picture) { Became::Left } else { Became::NotHad },
        };
        // PLAN 79.89: what the reading says of the goal (SYSTEM_SPEC 11 "The answer comes out of the key"): proven where a stretch settled it against every reply or it holds now, refuted where no way was found, unread where a whole plan stands that no reply was read against, or where the search was left
        let outlook = match (became, own, self.stretch_became(i)) {
            (Became::Had { .. }, _, Some(_)) => Outlook::Proven,
            (Became::Had { own_moves: 0 }, _, _) => Outlook::Proven,
            (Became::Had { .. }, _, None) => Outlook::Unread,
            (Became::NotHad, _, _) => Outlook::Refuted, // NATURAL: PLAN 79.94: `NotHad` is a goal every way of which ended by the rules or by a reply; where a limit ran out the goal is `Left` (`stretch_became`, the arena's own cut states), so this says unread
            (Became::Left, _, _) => Outlook::Unread,
        };
        Outcome { kind, numbers, made, became, outlook }
    }

    /// After the reading: every goal's dependencies are written into the memory and the verdict with them, and what became of each goal (`Outcome`) is part of its entry.
    pub fn settle(&mut self) {
        let rows: Vec<(Goal, Settle)> = (0..self.gn.len()).map(|i| {
            let n = &self.gn[i];
            let outcome = self.outcome_g(i);
            let verdict: i64 = match outcome.became { Became::Had { own_moves } => own_moves as i64, Became::NotHad => -1, Became::Left => -2 };
            let means = n.means.iter().map(|&m| (self.mn[m].eid, self.mn[m].defects.iter().map(|&d| (self.dn[d].eid, self.dn[d].alts.iter().filter(|&&a| self.gn[a].state != Gs::Loop).map(|&a| self.gn[a].eid).collect())).collect())).collect();
            (n.goal.clone(), Settle { goal: n.eid, means, parts: n.parts.iter().map(|&p| self.gn[p].eid).collect(), verdict, outcome })
        }).collect();
        settle(&mut self.mem, self.g, self.board, &rows);
    }

}
