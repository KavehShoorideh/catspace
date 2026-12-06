//! PLAN 79.75 STEP 3, LAYER 4: THE WALK DOWN A LINE AND NOTHING ELSE (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN" table row "The walk down a line"; ledger rows 82, 75, 74, 81; piece: tactical reasoner). Game-free.
//! PLAN 79.95 (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN", "No depth number", "What is at stake is said in the outcomes of the game"; ledger rows 96, 98, 100): THE WALK CHOOSES NO STEP. At a position where it is our move it asks `roots::decide_through` (the one decision): the walk's goal (the maker's, `EndInstances::made`) and the nearer pictures (`SameButNearer`) are proposals in the one list with the standard ones (`TargetsByGain`, the end's roots), the searcher is the arena's (the walk's stretch) behind the walk's refusal of a step that comes round (the memory's `round_of`: the step is never a candidate), the decider is `ByOutcomes`, and the worth is the caller's. Our step is the decision's answer.
//! The walk keeps what is the walk's: stepping the memory beside the game's, classing the other side's replies for the tree (`subgoal::replies`), the tree's nodes and their print. A node says the plan, the progress, the drop and the verdict as before, read from the `Decision` and the `Analysis` it holds; what a node can no longer say is listed on `OurNode`.
//! INTERFACE.
//!   `Make`   `&dyn Fn(&State, own_moves_left) -> Result<(Goal, String), String>`: the goal at a position and a note on how it was made, or why there is none (the makers of `endpicture` and `drive` give these; the caller wires them).
//!   `Params { k, read_nodes, nodes }`   own moves along a line; the arena's budget for one analysis; the nodes of the walk (`Params::from_limits`: the defaults are limits.rs's).
//!   `Deciding { worth, given, roots }`   what the one decision is given beside the position: the worth door (`shell::Worth`), the given leader and worths (`roots::Given`), the roots' numbers (`roots::Params`; its `k` is replaced at each position by the own moves the walk has left).
//!   `plan_tree_with(game, board, state, side, target, params, judge, show, mem, make, deciding) -> Tree`   `target`: the kind of the unit the goal is about (its step away is labelled kind 3).
//!   `plan_tree_stretch(.., make, stretch, limits, deciding) -> Tree`   (PLAN 79.78) the same where the goal that cannot be had whole asks for a stretch that ends nearer (the pictures of the root are goals of the one heap). `Tree::outcomes`: what became of every goal opened (`subgoal::Outcome`), gathered here from the memory's entries; the driver writes the rows.
//!   `plan_tree_through(.., make, stretch, limits, deciding, gather, change) -> Tree`   with the doors a caller may change (`WalkDoors` is `roots::Doors`: proposer, searcher, decider).
//!   `render(&Tree) -> String`.
//!   Called by: tactics/examples/subgoal_print.rs, decision/examples/subgoal_drive_print.rs, tests/walk_79_75.rs.
use crate::ledger::Judge;
use crate::progress::project;
use crate::subgoal::replies::{replies, Class, Reply as Rep};
use crate::limits::Limits;
use crate::drive::EndInstances;
use crate::roots::{decide_through, Decision, Given, Params as RootParams};
use crate::subgoal::shell::{At, Found, Gathering, Making, Proposal, Proposed, Proposer, Searched, Searcher, TooFar, Worth as WorthDoor};
use crate::subgoal::{change_of, formula_words, outcomes_of, Drop as Dropped, Goal, Outcome, ReadLog, Stretching, Verdict};
use std::cell::RefCell;
use std::rc::Rc;
use cs_base::logic::Formula;
use cs_game::graph::Static;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::working::{HowFar, Visit, WorkingMemory};

pub use crate::subgoal::replies::{Class as ReplyClass, Label};
/// The doors the walk goes through are the decision's own: one type, no second.
pub use crate::roots::Doors as WalkDoors;

#[derive(Debug, Clone, Copy)]
pub struct Params { pub k: u32, pub read_nodes: u64, pub nodes: u64 }

impl Params {
    /// The params a `Limits` gives: its own-move limit and arena budget, and the walk's nodes (the root only: the driver plays the line itself).
    pub fn from_limits(l: &Limits) -> Params { Params { k: l.k, read_nodes: l.nodes, nodes: crate::limits::WALK_NODES } }
}

pub type Make<'a, S> = &'a dyn Fn(&mut WorkingMemory, &S, u32) -> Result<(Goal, String), String>;

#[derive(Debug, Clone)]
pub struct Reply { pub rep: Rep, pub next: Option<Box<OurNode>> }

#[derive(Debug, Clone, Default)]
pub struct Totals { pub nodes: u64, pub analyses: u64, pub spirals: u64, pub not_read: u64, pub does_not_touch: u64, pub named: u64, pub legal: u64, pub ended: u64, pub no_plan: u64, pub limit: u64, pub budget: u64, pub loops: u64, pub not_built: u64, pub dead: u64 }

/// A NODE OF THE TREE. PLAN 79.95: its fields are read from the `Decision` (`decision`) and the `Analysis` the one decision gave back (the reading whose plan the answer is). WHAT A NODE CAN NO LONGER SAY, listed and not filled with a stand-in: (1) `openings` and `Tree::outcomes` hold the chosen reading only (the other readings of the decision are not kept by `decide_through`; their counts are in `Decision::proposals`); (2) the tree's means toward an unmet part are no longer alternatives of the first step (the decision's candidates are the ways the proposals gave); (3) the verdict of a goal read and not chosen is not kept; (4) where no step is answered, the verdict and the progress are those of the LAST reading the decision made, not of the walk's goal.

#[derive(Debug, Clone, Default)]
pub struct OurNode {
    /// PLAN 79.95: the decision that gave the step (None where the walk stopped before asking: the end of the game, the nodes spent, no own moves left)
    pub decision: Option<Decision>,
    pub depth: u32,
    pub own_used: u32,
    pub position: String,
    /// the rules declare the game ended here: the outcome as the rules give it
    pub ended: Option<String>,
    pub end_note: String,
    pub goal_words: String,
    pub progress: Option<f64>,
    /// how far (the memory's `how_far` of the goal's entry: progress, start, best and where, since)
    pub far: Option<HowFar>,
    pub own_needed: Option<u32>,
    pub slack: String,
    pub leaf: Option<String>,
    /// PLAN 79.81: the kind of the verdict of the goal read here (`Verdict::word`): drop, hold, silent, needs ...
    pub verdict: String,
    pub spirals: Vec<String>,
    pub plan_names: Vec<String>,
    pub step_name: Option<String>,
    pub after: Option<String>,
    pub after_ended: Option<String>,
    pub after_progress: Option<f64>,
    pub legal: usize,
    pub replies: Vec<Reply>,
    pub read: String,
    /// PLAN 79.76: the drop asked for the goal (the strategy printed), where the goal could not be had whole
    pub drop_text: String,
    /// the read set of the drop (free of place), and the read set at the last position of its worst line
    pub drop_read: Option<(Vec<String>, Option<Vec<String>>)>,
    /// PLAN 79.77: the visit of the position after our step (the other side to move), recorded in the memory while the walk is below it; a caller that plays the line puts it in the memory too (`WorkingMemory::visit`) so the same two positions coming back are seen
    pub step_visit: Option<Visit>,
    /// PLAN 79.78: the openings of the heap in the order it gave them (a defect, a picture, a position), for a print
    pub openings: Vec<ReadLog>,
    /// PLAN 79.78: the stretch settled for the goal, if one was
    pub settled: Option<Settled>,
}

/// The stretch that was settled: the picture it is toward (a place's name), its own moves, how many of the root's pictures were opened before it settled, the first step's name, and the greatest total it can end at.
#[derive(Debug, Clone)]
pub struct Settled { pub picture: String, pub own_moves: u32, pub pictures_opened: usize, pub first: String, pub worst_total: Option<i64> }

#[derive(Debug, Clone)]
pub struct Tree { pub root: OurNode, pub totals: Totals, pub slack_note: String, /** PLAN 79.78: what became of every goal opened along the walk, read from the memory's entries */ pub outcomes: Vec<Outcome>, /** PLAN 79.91: what the proposer proposed at the first position (the part of it that is kept: the in-game label reads it, `shell::label_in_game`) */ pub proposed: Vec<Proposed> }

const SLACK_NOTE: &str = "slack = the moves the game allows before it calls a draw by its count (Game::moves_before_draw, layer 2) over two, less the own moves the plan needs";

/// WHAT THE ONE DECISION IS GIVEN BESIDE THE POSITION (PLAN 79.95): the worth door (`shell::Worth`: the one function from a state to the outcomes of the game, the caller's), the given leader and worths (`roots::Given`) and the roots' numbers (`roots::Params`: the nodes of an imagined end and of the other side's tree; its `k` is replaced at each position by the own moves the walk has left).
pub struct Deciding<'a, G: Game> { pub worth: &'a dyn WorthDoor<G>, pub given: &'a Given, pub roots: RootParams }

/// What the doors the walk puts around the standard ones saw at one position: the goal the walk's own maker made (and its note), why it made none, and the proposals of the walk's maker (what the in-game label reads).
#[derive(Default)]
struct Seen { walk: Option<(Goal, String)>, why_none: Option<String>, proposed: Vec<Proposed> }

/// A step the walk refused because it comes round (the memory's `round_of`), with the words the tree prints.
struct Refusal { spiral: bool, text: String }

/// THE WALK'S PROPOSER (PLAN 79.95): the walk's goal, from the maker the walk is given (`EndInstances::made`), proposed in the one list with the standard proposals; it writes down what the maker made so that the tree can say it. It chooses nothing.
struct WithWalk<'d, 'p, G: Game + Placed, J: Judge> { inner: Box<dyn Proposer<'p, G, J> + 'd>, walk: EndInstances<'p, G, J>, seen: Rc<RefCell<Seen>> }

impl<'d, 'p, G: Game + Placed, J: Judge> Proposer<'p, G, J> for WithWalk<'d, 'p, G, J> {
    fn name(&self) -> &'static str { "proposers" }
    fn debt(&self) -> Option<&'static str> { None }
    fn top(&self, at: &At<G, J>, mem: &mut WorkingMemory) -> Vec<Proposal<'p, G::State>> {
        let mut all = self.inner.top(at, &mut *mem);
        for p in self.walk.top(at, &mut *mem) {
            {
                let mut seen = self.seen.borrow_mut();
                match (&p.goal, &p.refused) {
                    (Some(goal), _) => { seen.walk = Some((goal.clone(), p.note.clone())); seen.proposed.extend(p.proposed()); }
                    (None, Some(why)) => seen.why_none = Some(why.clone()),
                    _ => {}
                }
            }
            all.push(p);
        }
        all.sort_by(|a, b| b.key.cmp(&a.key));
        all
    }
    fn make(&self, at: &At<G, J>, mem: &mut WorkingMemory, p: Proposal<'p, G::State>) -> Proposal<'p, G::State> {
        if p.aim == Making::Whole && p.by == self.walk.name() { self.walk.make(at, mem, p) } else { self.inner.make(at, mem, p) }
    }
    fn below(&self, at: &At<G, J>, mem: &mut WorkingMemory, goal: &Proposal<'p, G::State>, got: &TooFar) -> Vec<Proposal<'p, G::State>> {
        let mut all = self.inner.below(at, &mut *mem, goal, got);
        all.extend(self.walk.below(at, &mut *mem, goal, got));
        all
    }
}

/// THE WALK'S REFUSAL OF A STEP THAT COMES ROUND (PLAN 79.95; SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN"): a way of the searcher whose first step leads to the same facts as a position on the line (a loop), or to the same projection of its goal with the same mover while the game's count moved on (a spiral), is asked of the memory (`round_of`) where the reading's ways are made, so it is never a candidate of the decision. It is a refusal as the stretch refuses a step that comes round, never a choice among ways: the decision chooses.
struct Refusing<'d, 'p, G: Game + Placed, J: Judge> { inner: Box<dyn Searcher<'p, G, J> + 'd>, log: Rc<RefCell<Vec<Refusal>>>, seen: Rc<RefCell<Seen>> }

impl<'d, 'p, G: Game + Placed, J: Judge> Searcher<'p, G, J> for Refusing<'d, 'p, G, J> {
    fn name(&self) -> &'static str { "round_refusing" }
    fn search(&mut self, at: &At<G, J>, mem: &mut WorkingMemory, p: &Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<Proposal<'p, G::State>>, limits: &Limits) -> Searched {
        let mut s = self.inner.search(at, mem, p, below, limits);
        if let Found::Options(ways) = &mut s.found {
            // the goal the visit is about: the proposal's first goal, else the walk's own
            let goal: Option<Goal> = p.goals().first().map(|g| (*g).clone()).or_else(|| self.seen.borrow().walk.as_ref().map(|w| w.0.clone()));
            let (flat, gname) = match &goal { Some(gl) => (gl.says.clone(), formula_words(&gl.says)), None => (Formula::And(vec![]), String::new()) };
            let own_here = (mem.depth() / 2) as u32;
            ways.retain(|w| {
                let Some(m) = at.g.find_step(at.state, w.first.0, w.first.1) else { return false };
                let s1 = at.g.apply(at.state, &m);
                let pj = project(at.g, at.board, &s1, &flat);
                let v1 = Visit { goal: gname.clone(), facts: pj.whole, proj: pj.key, mover: mover_key(at.g, &s1), count: at.g.moves_before_draw(&s1), own_moves: own_here + 1 };
                let rd = mem.round_of(&v1);
                let refusal = if let Some(sp) = rd.spiral { Some(Refusal { spiral: true, text: format!("a plan whose first step leads to a projection met at node {} on the line, {} own moves before, the game's count {:?} then and {:?} now: that way is refused (the memory says a spiral)", sp.at, sp.own_between, sp.count_then, sp.count_now) }) } else { rd.looped.map(|node| Refusal { spiral: false, text: format!("a plan whose first step leads to the same facts as node {node} on the line (a loop): that way is refused (the memory says a loop)") }) };
                match refusal { Some(r) => { let mut log = self.log.borrow_mut(); if !log.iter().any(|x| x.text == r.text) { log.push(r); } false } None => true }
            });
        }
        s
    }
}

/// Gives a closure the higher-ranked type of a change of the decision's doors.
fn as_change<'p, G: Game + Placed, J: Judge, F: for<'d> Fn(WalkDoors<'d, 'p, G, J>) -> WalkDoors<'d, 'p, G, J>>(f: F) -> F { f }

struct Walker<'a, 'b, 'g, G: Game + Placed + 'b, J: Judge + 'b> {
    g: &'a G, board: &'a Static, judge: &'a J, side: Role, target: Option<Kind>, p: Params,
    show: &'a dyn Fn(&G::State) -> String, totals: Totals, mem: &'a mut WorkingMemory,
    /** PLAN 79.95: the maker of the walk's goal, the stretch the arena reads with, the doors a caller may change, the switch of the gatherer and what the one decision is given */
    make: Make<'b, G::State>, stretch: Option<&'a Stretching<'b, G::State>>, change: &'a dyn for<'d> Fn(WalkDoors<'d, 'b, G, J>) -> WalkDoors<'d, 'b, G, J>, gather: Gathering<'g>, deciding: &'a Deciding<'a, G>,
    limits: Limits, outcomes: Vec<Outcome>, proposed: Vec<Proposed>,
}

fn outcome_words<G: Game>(g: &G, s: &G::State) -> Option<String> {
    let o = g.outcome(s)?;
    let roles = g.roles();
    Some(format!("the rules declare the end: goal values {}", o.iter().enumerate().map(|(i, v)| format!("{} {}", roles[i], v)).collect::<Vec<_>>().join(", ")))
}

fn mover_key<G: Game>(g: &G, s: &G::State) -> u64 { g.mover(s).map_or(u64::MAX, |r| r as u64) }

/// The position with our side to move (the other side's turn passed where it is not ours).
fn sm_of<G: Game + Placed>(g: &G, side: Role, s: &G::State) -> G::State { if g.mover(s) == Some(side) { s.clone() } else { g.pass(s).unwrap_or_else(|| s.clone()) } }


impl<'a, 'b, 'g, G: Game + Placed + 'b, J: Judge + 'b> Walker<'a, 'b, 'g, G, J> {
    /// The slack: the moves the game allows before it calls a draw by its count, less the own moves needed. A goal with negative slack is dead.
    fn slack_of(&self, s: &G::State, needed: Option<u32>) -> (String, bool) {
        match self.g.moves_before_draw(s) {
            None => ("unsaid: the game has no count rule or does not say it".into(), false),
            Some(left) => {
                let own = (left as i64 + 1) / 2;
                match needed { None => (format!("{left} moves left before the count draws ({own} of ours)"), false), Some(n) => { let sl = own - n as i64; (format!("{left} moves left before the count draws ({own} of ours) less {n} own moves needed = {sl}{}", if sl < 0 { " (DEAD)" } else { "" }), sl < 0) } }
            }
        }
    }


    fn our_turn(&mut self, s: &G::State, own_used: u32, depth: u32) -> OurNode {
        let mut n = OurNode { depth, own_used, position: (self.show)(s), slack: self.slack_of(s, None).0, ..OurNode::default() };
        self.totals.nodes += 1;
        if let Some(w) = outcome_words(self.g, s) { n.ended = Some(w); self.totals.ended += 1; return n; }
        let left = self.p.k.saturating_sub(own_used);
        if self.totals.nodes > self.p.nodes { n.leaf = Some("BUDGET: the nodes of the tree are spent".to_string()); self.totals.budget += 1; return n; }
        if left == 0 { n.leaf = Some("LIMIT: no own moves left".to_string()); self.totals.limit += 1; return n; }
        // PLAN 79.95: THE ONE DECISION. The position's goal and its nearer pictures are proposals in the list with the standard ones; the step is the decision's answer
        let sm = sm_of(self.g, self.side, s);
        let lim = Limits { k: left, nodes: self.p.read_nodes, ..self.limits };
        let rp = RootParams { k: left, ..self.deciding.roots };
        let seen = Rc::new(RefCell::new(Seen::default()));
        let log = Rc::new(RefCell::new(Vec::<Refusal>::new()));
        let (make, change) = (self.make, self.change);
        let (seen_in, log_in) = (seen.clone(), log.clone());
        let walk = as_change::<G, J, _>(move |d: WalkDoors<'_, 'b, G, J>| {
            let proposer = WithWalk { inner: d.proposer, walk: EndInstances::made(make), seen: seen_in.clone() };
            let searcher = Refusing { inner: d.searcher, log: log_in.clone(), seen: seen_in.clone() };
            change(WalkDoors { proposer: Box::new(proposer), searcher: Box::new(searcher), decider: d.decider })
        });
        let gather = match &mut self.gather { Gathering::Off => Gathering::Off, Gathering::On(sink) => Gathering::On(&mut **sink) };
        let an = decide_through(self.g, self.board, &sm, self.side, self.deciding.given, &rp, self.judge, self.deciding.worth, lim, &mut *self.mem, self.stretch, gather, &walk);
        self.totals.analyses += an.decision.proposals.iter().filter(|r| r.read.is_some()).count() as u64;
        let walk_goal = seen.borrow().walk.clone();
        if depth == 0 { self.proposed = seen.borrow().proposed.clone(); }
        n.end_note = walk_goal.as_ref().map(|w| w.1.clone()).unwrap_or_default();
        for r in log.borrow().iter() { if r.spiral { self.totals.spirals += 1; } else { self.totals.loops += 1; } n.spirals.push(r.text.clone()); }
        // the goal the answer is read for: the first end of the reading's own roots where it has them, else the walk's goal
        let goal: Option<Goal> = an.roots.iter().find(|r| r.ticked.is_none()).and_then(|r| r.ends.first().cloned()).or_else(|| walk_goal.as_ref().map(|w| w.0.clone()));
        if let Some(gl) = &goal { n.goal_words = formula_words(&gl.says); }
        self.outcomes.extend(outcomes_of(self.mem, &an.read.goals));
        let shown = an.read.shown.first();
        if let Some(sh) = shown {
            n.far = sh.far.clone();
            n.progress = sh.far.as_ref().map(|h| h.progress);
            n.verdict = sh.verdict.word().to_string();
        }
        n.read = format!("{:?}", an.read.read);
        n.openings = an.read.log.clone();
        if let Some(Some(Dropped::Found(f))) = an.read.stretches.first() { n.drop_text = crate::subgoal::drop::render_found(f, &self.g.place_names()); n.drop_read = Some((f.read.clone(), f.last_read.clone())); n.settled = Some(Settled { picture: f.picture.clone(), own_moves: f.own_moves, pictures_opened: f.pictures_opened, first: f.name.clone(), worst_total: f.worst.tuple().and_then(|v| v.first().copied()) }); }
        if let Some(Some(Dropped::Silent { why, stats })) = an.read.stretches.first() { n.drop_text = format!("DROP SILENT: {why}; read: {} positions expanded of {} made, refused {:?}\n", stats.expanded, stats.nodes, stats.refused); }
        if let Some(h) = &an.read.hold { n.drop_text = format!("HOLD: step {} ({}) of picture {}: {}\n", h.name, "the KEEP; the carried target is not changed", h.picture, h.cause); }
        let stop_words = an.decision.stop.word();
        n.decision = Some(an.decision.clone());
        let Some(answer) = an.decision.answer.clone() else {
            // no step is answered: why, in the words the driver reads (the walk's refusals, the goal's verdict, the decision's stop)
            let last = log.borrow().last().map(|r| (r.spiral, r.text.clone()));
            n.leaf = Some(match (&last, shown.map(|sh| &sh.verdict)) {
                (Some((true, _)), _) => "SPIRAL: the means that leads here does not advance (refused, counted)".to_string(),
                (Some((false, _)), _) => "LOOP: the same facts met again on the line (refused, counted)".to_string(),
                (None, Some(Verdict::Holds)) => { self.totals.not_built += 1; "NOT BUILT: the goal's rows all hold at our move and the rules do not declare the end; no means names a waiting step".to_string() }
                (None, Some(v)) => { self.totals.no_plan += 1; format!("NO PLAN within {left} own moves: the decision gave no step ({stop_words}); the goal read last is {}", match v { Verdict::No(c) => format!("no ({})", c.words()), Verdict::Silent { why } => format!("silent (a drop was asked and none was found; not a no): {why}"), v => v.word().to_string() }) }
                (None, None) => { self.totals.no_plan += 1; match &seen.borrow().why_none { Some(why) => format!("NO PLAN: {why}"), None => format!("NO PLAN: the decision read no goal ({stop_words})") } }
            });
            return n;
        };
        let steps: Vec<(Place, Place)> = match &an.read.plan { Some(pl) if pl.steps.first().map(|x| (x.from, x.to)) == Some(answer.step) => pl.steps.iter().map(|x| (x.from, x.to)).collect(), _ => vec![answer.step] };
        n.own_needed = Some(match shown.map(|sh| &sh.verdict) { Some(Verdict::Drop { own_moves, .. }) => *own_moves, _ => steps.len() as u32 });
        let (sl, dead) = self.slack_of(s, Some(steps.len() as u32));
        n.slack = sl;
        if dead { n.leaf = Some("DEAD: the slack is negative: the game calls a draw by its count before the plan can be made".to_string()); self.totals.dead += 1; return n; }
        // the memory is told the walk is here: the position and the position after our step are visits of the line (PLAN 79.77), so that the same positions coming round are seen (a loop, a spiral: asked of the memory in the refusal above)
        let flat: Formula = goal.as_ref().map(|gl| gl.says.clone()).unwrap_or(Formula::And(vec![]));
        let gname = n.goal_words.clone();
        let own_here = (self.mem.depth() / 2) as u32;
        let Some(m) = self.g.find_step(&sm, answer.step.0, answer.step.1) else { n.leaf = Some("NOT BUILT: the plan's first step cannot be made".to_string()); self.totals.not_built += 1; return n; };
        let s1 = self.g.apply(&sm, &m);
        let pr = project(self.g, self.board, &sm, &flat);
        let pj = project(self.g, self.board, &s1, &flat);
        let v1 = Visit { goal: gname.clone(), facts: pj.whole, proj: pj.key, mover: mover_key(self.g, &s1), count: self.g.moves_before_draw(&s1), own_moves: own_here + 1 };
        let v0 = Visit { goal: gname, facts: pr.whole, proj: pr.key, mover: mover_key(self.g, &sm), count: self.g.moves_before_draw(&sm), own_moves: own_here };
        self.mem.visit(v0);
        n.step_name = Some(self.g.move_name(&sm, &m));
        n.plan_names = {
            let mut b = sm.clone();
            let mut names = vec![];
            for &(f, t) in &steps {
                if self.g.mover(&b) != Some(self.side) { match self.g.pass(&b) { Some(x) => b = x, None => break } }
                let Some(mm) = self.g.find_step(&b, f, t) else { break };
                names.push(self.g.move_name(&b, &mm));
                b = self.g.apply(&b, &mm);
            }
            names
        };
        n.after = Some((self.show)(&s1));
        n.after_progress = goal.as_ref().map(|gl| cs_base::logic::progress(&gl.says, &crate::subgoal::index_of(self.g, self.board, &s1, &gl.says)));
        if let Some(w) = outcome_words(self.g, &s1) { n.after_ended = Some(w); self.totals.ended += 1; return n; }
        // the other side's replies: its means toward the negated goal, every legal reply classed once
        let (reps, legal) = match &goal { Some(gl) => replies(self.g, self.board, &s1, gl, &steps[1..], self.target, self.judge), None => (vec![], self.g.moves(&s1).len()) };
        n.legal = legal;
        self.totals.legal += legal as u64;
        for r in &reps { match r.class { Class::Named | Class::NamedNoEffect => self.totals.named += 1, Class::DoesNotTouch => self.totals.does_not_touch += 1, Class::NotRead => self.totals.not_read += 1 } }
        // our step is a step of the memory beside the game's; so is each reply, and back undoes it
        self.mem.step(change_of(self.g, self.board, &sm, &s1));
        // PLAN 79.77: the position after our step is a visit of the line as well as the one before it
        self.mem.visit(v1.clone());
        n.step_visit = Some(v1);
        for r in reps {
            let mut node = Reply { rep: r, next: None };
            if !matches!(node.rep.class, Class::NotRead) && self.totals.nodes <= self.p.nodes {
                if let Some(mv) = self.g.find_move(&s1, &node.rep.name) {
                    let s2 = self.g.apply(&s1, &mv);
                    self.mem.step(change_of(self.g, self.board, &s1, &s2));
                    let sub = self.our_turn(&s2, own_used + 1, depth + 1);
                    self.mem.back();
                    node.next = Some(Box::new(sub));
                }
            }
            n.replies.push(node);
        }
        self.mem.back();
        n
    }
}

/// THE WALK (see the head): the memory is the caller's, left at the depth it had.
#[allow(clippy::too_many_arguments)]
pub fn plan_tree_with<'p, G: Game + Placed + 'p, J: Judge + 'p>(g: &G, board: &Static, state: &G::State, side: Role, target: Option<Kind>, p: Params, judge: &J, show: &dyn Fn(&G::State) -> String, mem: &mut WorkingMemory, make: Make<'p, G::State>, deciding: &Deciding<G>) -> Tree {
    plan_tree_stretch(g, board, state, side, target, p, judge, show, mem, make, None, Limits::new(p.k, p.read_nodes), deciding)
}

/// THE WALK THAT ASKS A STRETCH (PLAN 79.78): as `plan_tree_with`; where the goal cannot be had whole within the own moves left, the root's pictures are goals of the one heap and the search for a stretch that ends nearer is in it (`subgoal::stretch`); the first step of the stretch settled is the plan (the memory carries the target). `limits`: the caller's numbers (limits.rs), of which the walk gives each analysis its own-move limit and budget.
#[allow(clippy::too_many_arguments)]
pub fn plan_tree_stretch<'p, G: Game + Placed + 'p, J: Judge + 'p>(g: &G, board: &Static, state: &G::State, side: Role, target: Option<Kind>, p: Params, judge: &J, show: &dyn Fn(&G::State) -> String, mem: &mut WorkingMemory, make: Make<'p, G::State>, stretch: Option<&Stretching<'p, G::State>>, limits: Limits, deciding: &Deciding<G>) -> Tree {
    plan_tree_through(g, board, state, side, target, p, judge, show, mem, make, stretch, limits, deciding, Gathering::Off, &|d| d)
}

/// THE WALK THROUGH DOORS A CALLER MAY CHANGE (PLAN 79.91, 79.95): `plan_tree_stretch` with the one decision's standard doors, the walk's goal and nearer pictures in the proposer's list and the walk's refusal of a step that comes round around the searcher, and the switch of the gatherer (`Gathering::Off`: nothing is written); `change` is given those three doors (proposer, searcher, decider) and gives back the three to use.
#[allow(clippy::too_many_arguments)]
pub fn plan_tree_through<'p, G: Game + Placed + 'p, J: Judge + 'p>(g: &G, board: &Static, state: &G::State, side: Role, target: Option<Kind>, p: Params, judge: &J, show: &dyn Fn(&G::State) -> String, mem: &mut WorkingMemory, make: Make<'p, G::State>, stretch: Option<&Stretching<'p, G::State>>, limits: Limits, deciding: &Deciding<G>, gather: Gathering<'_>, change: &dyn for<'d> Fn(WalkDoors<'d, 'p, G, J>) -> WalkDoors<'d, 'p, G, J>) -> Tree {
    let mut w = Walker { g, board, judge, side, target, p, show, totals: Totals::default(), mem, make, stretch, change, gather, deciding, limits, outcomes: vec![], proposed: vec![] };
    let start = if g.mover(state) == Some(side) { Some(state.clone()) } else { g.pass(state) };
    let root = match start { Some(s0) => w.our_turn(&s0, 0, 0), None => OurNode { leaf: Some("NOT BUILT: the game has no pass and it is not our move".into()), ..OurNode::default() } };
    Tree { root, totals: w.totals, slack_note: SLACK_NOTE.into(), outcomes: w.outcomes, proposed: w.proposed }
}

// ------------------------------------------------------------------------------------------------------------------------------ printing

fn pct(x: Option<f64>) -> String { x.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()) }

/// The whole tree as text.
pub fn render(t: &Tree) -> String {
    let mut out = String::new();
    render_node(&t.root, 0, &mut out);
    out
}

fn render_node(n: &OurNode, ind: usize, out: &mut String) {
    let pad = "  ".repeat(ind);
    out.push_str(&format!("{pad}OUR MOVE, ply {} (own moves made on this line {}): position {}\n", n.depth + 1, n.own_used, n.position));
    if let Some(e) = &n.ended { out.push_str(&format!("{pad}  END ON THE LINE: {e}\n")); return; }
    if !n.end_note.is_empty() { out.push_str(&format!("{pad}  {}\n", n.end_note)); }
    if !n.goal_words.is_empty() { out.push_str(&format!("{pad}  goal (a formula): {}\n", n.goal_words)); }
    if let Some(h) = &n.far { out.push_str(&format!("{pad}  HOW FAR: progress {:.2}, own moves needed {}, slack {}, at the start {:.2}, best {:.2} at node {}, since the best {} own moves\n", h.progress, n.own_needed.map(|c| c.to_string()).unwrap_or_else(|| "-".into()), h.slack.map(|x| x.to_string()).unwrap_or_else(|| "-".into()), h.at_start, h.best, h.best_at, h.since)); }
    out.push_str(&format!("{pad}  progress {} (the other side's goal, the goal negated: {})  own moves needed {}  slack: {}\n", pct(n.progress), pct(n.progress.map(|p| 1.0 - p)), n.own_needed.map(|c| c.to_string()).unwrap_or_else(|| "-".into()), n.slack));
    for s in &n.spirals { out.push_str(&format!("{pad}  SPIRAL: {s}\n")); }
    if let Some(l) = &n.leaf { out.push_str(&format!("{pad}  LINE ENDS: {l}\n")); return; }
    if !n.drop_text.is_empty() { for l in n.drop_text.lines() { out.push_str(&format!("{pad}  {l}\n")); } }
    out.push_str(&format!("{pad}  plan ({} own moves): {}   [read through the memory: {}]\n", n.own_needed.unwrap_or(0), n.plan_names.join(", "), n.read));
    out.push_str(&format!("{pad}  OUR STEP: {}  ->  position {}  (progress after {})\n", n.step_name.clone().unwrap_or_default(), n.after.clone().unwrap_or_default(), pct(n.after_progress)));
    if let Some(e) = &n.after_ended { out.push_str(&format!("{pad}  END ON THE LINE: {e}\n")); return; }
    out.push_str(&format!("{pad}  THEIR REPLIES: the rules allow {}; classified {}\n", n.legal, n.replies.len()));
    for r in &n.replies {
        let lab: Vec<String> = r.rep.labels.iter().map(|(l, w)| format!("kind {}: {} [{}]", l.kind(), l.word(), w)).collect();
        out.push_str(&format!("{pad}   REPLY {} -- {}{}{}\n", r.rep.name, r.rep.class.word(), if lab.is_empty() { String::new() } else { format!("; {}", lab.join("; ")) }, if r.rep.theirs.is_empty() { String::new() } else { format!("; against it from its side: {:?}", r.rep.theirs.iter().map(|d| d.word()).collect::<Vec<_>>()) }));
        match &r.next { Some(nx) => render_node(nx, ind + 2, out), None => if matches!(r.rep.class, Class::NotRead) { out.push_str(&format!("{pad}     (not continued: not read)\n")); } else { out.push_str(&format!("{pad}     (not continued: budget)\n")); } }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.95 (f): THE DECISION AS A WALK'S STEP WAS MADE

fn three(o: &Option<crate::subgoal::shell::Outcomes>) -> String { match o { Some(o) => format!("win {:.3} draw {:.3} loss {:.3} (score {:.3})", o.win, o.draw, o.loss, o.score()), None => "not had (the worth is unanswered)".into() } }

/// THE EXPLANATION OF ONE OWN MOVE (PLAN 79.95 (f)): the proposals of both sides with their keys and the order they were read in, why the decider stopped and what it left unread, the goals of both sides as the decision read them, every candidate step with p, q, left and the mixture, and the choice. `places`: the game's place names (`Game::place_names`).
pub fn render_decision(d: &Decision, places: &[String]) -> String {
    use crate::roots::{Held, StepRow};
    let held = |h: &Held| format!("{} | {} | reading: {}{} | own moves {} | single moves {} | chance {:.3} | gain {} | first step {}", h.label, if h.end { "the end of the game" } else { "a unit" }, h.outlook.word(), h.read_to.map(|r| format!(" (read to {r} own moves)")).unwrap_or_default(), h.own_moves, h.moves, h.chance, h.gain.map(|g| format!("{g:+.3}")).unwrap_or_else(|| "not had".into()), h.step.map(|(a, b)| format!("{}{}", places[a as usize], places[b as usize])).unwrap_or_else(|| "-".into()));
    let step = |r: &StepRow| format!("step {} | p {:.3} | q {:.3}{} | {} first | single moves {} | left: {} | mixture: {}", r.name, r.p, r.q, if r.q_read { "" } else { " (their end after it not read: the best the step can have)" }, if r.ours_first { "ours" } else { "theirs" }, r.moves, three(&r.left), three(&r.outcomes));
    let mut out = String::new();
    out.push_str(&format!("THE STATE NOW: {}\nTHE PROPOSALS, in the order of their key (chance by nearness times gain over single moves; `read n`: the order they were asked for in):\n", three(&d.now)));
    for r in &d.proposals { out.push_str(&format!("  {} by {} of {} | near {} own moves | asked to {} | gain {} | chance {} | key {} | {}\n", r.aim, r.by, if r.ours { "ours" } else { "theirs" }, r.near, r.within, r.gain.map(|g| format!("{g:+.3}")).unwrap_or_else(|| "not had".into()), r.chance.map(|c| format!("{c:.3}")).unwrap_or_else(|| "-".into()), r.key.map(|k| format!("{k:.4}")).unwrap_or_else(|| "-".into()), r.read.map(|n| format!("read {n}")).unwrap_or_else(|| "not read".into()))); }
    out.push_str(&format!("THE STOP: {}\nLEFT UNREAD ({}): {}\n", d.stop.word(), d.unread.len(), d.unread.iter().map(|r| format!("{} asked to {} (key {})", r.aim, r.within, r.key.map(|k| format!("{k:.4}")).unwrap_or_else(|| "-".into()))).collect::<Vec<_>>().join("; ")));
    out.push_str("GOALS OF OURS READ:\n");
    for h in &d.ours { out.push_str(&format!("  {}\n", held(h))); }
    out.push_str("GOALS OF THE OTHER SIDE, read after the steps looked at:\n");
    for h in &d.theirs { out.push_str(&format!("  {}\n", held(h))); }
    out.push_str("EACH CANDIDATE STEP (p: our end had through it; q: their end had after it):\n");
    for r in &d.steps { out.push_str(&format!("  {}\n", step(r))); }
    if let Some(c) = &d.answer { out.push_str(&format!("THE CHOICE (the greatest score): {}\n", step(&c.row))); }
    if let Some(c) = &d.next { out.push_str(&format!("THE NEXT BEST: {}\n", step(&c.row))); }
    out
}
