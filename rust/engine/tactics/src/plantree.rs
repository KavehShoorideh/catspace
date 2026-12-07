//! PLAN 79.75 STEP 3, LAYER 4: THE WALK DOWN A LINE AND NOTHING ELSE (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN" table row "The walk down a line"; ledger rows 82, 75, 74, 81; piece: tactical reasoner). Game-free.
//! THE WORK. At a position where it is our move: ask the maker for the goal (`Make`: the end of the other side's leader, or the driving goal, as a `Goal`), `subgoal::analyse` it in the caller's working memory, take the first step of its plan, make our step a `step` of the memory beside the game's, read
//! the other side's replies (`subgoal::replies`: its means toward the negated goal, every legal reply classed once), make each reply a `step` of the memory, `analyse` again at the position after it, `back` on the way up. A loop and a spiral are asked of the memory (`round_of`, `visit`), as is how far the goal is (`how_far`).
//! The walk keeps no history of its own and plans nothing: the plan is the analysis's. PLAN 79.100 (2), THE WIDENING: where the stretch was asked and none of its own moves settled, and a line was left unread by the limit of own moves (`Analysis::deeper_could`, the one place of the question), `our_turn` asks it again one own move wider (`Limits::stretch_depth` + 1) until one settles or the budget of positions, the clock, the asking's own cap or the game's own count of moves before a draw ends it; the leaf `NO PLAN` then says from how many to how many own moves it was asked, and `Totals::widened` counts the extra askings. (The decision's agenda widens through the proposer, `Proposer::below`, which asks the goal of a root again at one own move deeper with a lower key; the walk has one goal at a position and no agenda, so it widens in place: the same question, `deeper_could`, one answer.)
//! INTERFACE.
//!   `Make`   `&dyn Fn(&State, own_moves_left) -> Result<(Goal, String), String>`: the goal at a position and a note on how it was made, or why there is none (the makers of `endpicture` and `drive` give these; the caller wires them).
//!   `Params { k, read_nodes, nodes }`   own moves along a line; the arena's budget for one analysis; the nodes of the walk (`Params::from_limits`: the defaults are limits.rs's).
//!   `plan_tree_with(game, board, state, side, target, params, judge, show, mem, make) -> Tree`   `target`: the kind of the unit the goal is about (its step away is labelled kind 3).
//!   `plan_tree_stretch(.., make, stretch, limits) -> Tree`   (PLAN 79.78) the same where the goal that cannot be had whole asks for a stretch that ends nearer (the pictures of the root are goals of the one heap). `Tree::outcomes`: what became of every goal opened (`subgoal::Outcome`), gathered here from the memory's entries; the driver writes the rows.
//!   `render(&Tree) -> String`.
//!   Called by: tactics/examples/subgoal_print.rs, decision/examples/subgoal_drive_print.rs, tests/walk_79_75.rs.
use crate::ledger::Judge;
use crate::progress::project;
use crate::subgoal::replies::{replies, Class, Reply as Rep};
use crate::limits::Limits;
use crate::drive::{EndInstances, SameButNearer};
use crate::subgoal::shell::{At, Gathering, Near, Proposed, Proposer, Proposers, Searcher, TooFar};
use crate::subgoal::searchers::first_proof::FirstProofSearcher;
use crate::subgoal::{change_of, formula_words, outcomes_of, Drop as Dropped, Goal, Outcome, ReadLog, Stretching, Verdict};
use cs_base::logic::Formula;
use cs_game::graph::Static;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::working::{HowFar, Visit, WorkingMemory};

pub use crate::subgoal::replies::{Class as ReplyClass, Label};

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
pub struct Totals { pub nodes: u64, pub analyses: u64, pub spirals: u64, pub not_read: u64, pub does_not_touch: u64, pub named: u64, pub legal: u64, pub ended: u64, pub no_plan: u64, pub limit: u64, pub budget: u64, pub loops: u64, pub not_built: u64, pub dead: u64, /** PLAN 79.100 (2): the askings of a stretch made one own move wider */ pub widened: u64 }

#[derive(Debug, Clone, Default)]
pub struct OurNode {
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
pub struct Settled { pub picture: String, pub own_moves: u32, pub pictures_opened: usize, pub first: String, pub worst_total: Option<i64>, /** PLAN 79.100: the worst value of the measure after the stretch, whole (in words) */ pub worst: String }

#[derive(Debug, Clone)]
pub struct Tree { pub root: OurNode, pub totals: Totals, pub slack_note: String, /** PLAN 79.78: what became of every goal opened along the walk, read from the memory's entries */ pub outcomes: Vec<Outcome>, /** PLAN 79.91: what the proposer proposed at the first position (the part of it that is kept: the in-game label reads it, `shell::label_in_game`) */ pub proposed: Vec<Proposed> }

const SLACK_NOTE: &str = "slack = the moves the game allows before it calls a draw by its count (Game::moves_before_draw, layer 2) over two, less the own moves the plan needs";

struct Walker<'a, 'b, G: Game + Placed, J: Judge> {
    g: &'a G, board: &'a Static, judge: &'a J, side: Role, target: Option<Kind>, p: Params,
    show: &'a dyn Fn(&G::State) -> String, totals: Totals, mem: &'a mut WorkingMemory, /** PLAN 79.91: the doors the walk goes through (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN"): the proposer of the goal and of the nearer pictures, the searcher that reads it */ proposer: &'a dyn Proposer<'b, G, J>, searcher: &'a mut dyn Searcher<'b, G, J>, limits: Limits, outcomes: Vec<Outcome>, proposed: Vec<Proposed>,
}

fn outcome_words<G: Game>(g: &G, s: &G::State) -> Option<String> {
    let o = g.outcome(s)?;
    let roles = g.roles();
    Some(format!("the rules declare the end: goal values {}", o.iter().enumerate().map(|(i, v)| format!("{} {}", roles[i], v)).collect::<Vec<_>>().join(", ")))
}

fn mover_key<G: Game>(g: &G, s: &G::State) -> u64 { g.mover(s).map_or(u64::MAX, |r| r as u64) }

/// The position with our side to move (the other side's turn passed where it is not ours).
fn sm_of<G: Game + Placed>(g: &G, side: Role, s: &G::State) -> G::State { if g.mover(s) == Some(side) { s.clone() } else { g.pass(s).unwrap_or_else(|| s.clone()) } }

impl<'a, 'b, G: Game + Placed, J: Judge> Walker<'a, 'b, G, J> {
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
        if self.totals.nodes > self.p.nodes { n.leaf = Some("BUDGET: the nodes of the tree are spent".into()); self.totals.budget += 1; return n; }
        if left == 0 { n.leaf = Some("LIMIT: no own moves left".into()); self.totals.limit += 1; return n; }
        // PLAN 79.91: the goal of the position is the proposer's (`top`, made where its turn comes); the nearer pictures are its `below`, asked by the searcher where the arena asks for them
        let at = At { g: self.g, board: self.board, judge: self.judge, state: s, side: self.side, left };
        let proposer = self.proposer;
        let tops = { let _m = cs_base::meter::span(&crate::meter_points::PROPOSER_TOP); proposer.top(&at, &mut *self.mem) };
        let Some(top) = tops.into_iter().next() else { n.leaf = Some("NO PLAN: the proposer made no goal".to_string()); self.totals.no_plan += 1; return n; };
        if let Some(why) = &top.refused { n.leaf = Some(format!("NO PLAN: {why}")); self.totals.no_plan += 1; return n; }
        let top = { let _m = cs_base::meter::span(&crate::meter_points::PROPOSER_TOP); proposer.make(&at, &mut *self.mem, top) };
        let Some(goal) = top.goal.clone() else { n.leaf = Some("NO PLAN: the proposer made no goal".to_string()); self.totals.no_plan += 1; return n; };
        n.end_note = top.note.clone();
        n.goal_words = formula_words(&goal.says);
        if depth == 0 { self.proposed = top.proposed(); }
        // the goal is read by the one method, in the caller's memory: a position after a move is a step of the memory, so what the move did not touch is held
        let sm = sm_of(self.g, self.side, s);
        let at_sm = At { state: &sm, ..at };
        let mut lim = Limits { k: left, nodes: self.p.read_nodes, ..self.limits };
        let below = |m: &mut WorkingMemory, x: &G::State| { let _m = cs_base::meter::span(&crate::meter_points::PROPOSER_BELOW); proposer.below(&at_sm.at(x), m, &top, &TooFar { near: Near { moves: left, read: false }, read_to: None, why: "asked with the goal: the arena reads the stretch in the same heap".into() }) };
        let mut searched = { let _m = cs_base::meter::span(&crate::meter_points::SEARCHER_SEARCH); self.searcher.search(&at_sm, self.mem, &top, &below, &lim) };
        self.totals.analyses += 1;
        // PLAN 79.100 (2), THE WIDENING (SYSTEM_SPEC 11 "No depth number bounds a reading"; the literature's enforced hill-climbing: search wider until a strictly better state is found): where the stretch was asked and no stretch of its own moves settled, and a line was left unread by the limit of own moves (`Analysis::deeper_could`, the one place of the question: not the budget of positions nor the clock), it is asked again ONE OWN MOVE WIDER, until one settles or the budget, the clock, the asking's own cap or the game's own count of moves before a draw ends it
        let first_asked = lim.stretch_depth;
        loop {
            let Some(an) = &searched.read else { break };
            if !matches!(an.stretches.first(), Some(Some(Dropped::Silent { .. }))) || !an.deeper_could() { break; }
            // an asking that could not be made wider (a technique's own depth caps it) is not asked again
            if an.stretch_stats.as_ref().is_some_and(|x| x.read_to < lim.stretch_depth) { break; }
            let wider = lim.stretch_depth + 1;
            if self.g.moves_before_draw(&sm).is_some_and(|m| (m as i64 + 1) / 2 < wider as i64) { break; }
            lim.stretch_depth = wider;
            searched = { let _m = cs_base::meter::span(&crate::meter_points::SEARCHER_SEARCH); self.searcher.search(&at_sm, self.mem, &top, &below, &lim) };
            self.totals.analyses += 1;
            self.totals.widened += 1;
        }
        let asked_words = if lim.stretch_depth > first_asked { format!(" (the stretch was asked from {first_asked} to {} own moves)", lim.stretch_depth) } else { String::new() };
        let Some(an) = searched.read else { n.leaf = Some(format!("NO PLAN: the searcher answered {}", searched.found.kind())); self.totals.no_plan += 1; return n; };
        self.outcomes.extend(outcomes_of(self.mem, &an.goals));
        let shown = &an.shown[0];
        n.far = shown.far.clone();
        n.progress = shown.far.as_ref().map(|h| h.progress);
        n.read = format!("{:?}", an.read);
        n.openings = an.log.clone();
        n.verdict = shown.verdict.word().to_string();
        if let Some(Some(Dropped::Found(f))) = an.stretches.first() { n.drop_text = crate::subgoal::drop::render_found(f, &self.g.place_names()); n.drop_read = Some((f.read.clone(), f.last_read.clone())); n.settled = Some(Settled { picture: f.picture.clone(), own_moves: f.own_moves, pictures_opened: f.pictures_opened, first: f.name.clone(), worst_total: f.worst.tuple().and_then(|v| v.first().copied()), worst: f.worst.words() }); }
        if let Some(Some(Dropped::Silent { why, stats })) = an.stretches.first() { n.drop_text = format!("DROP SILENT: {why}; read: {} positions expanded of {} made, refused {:?}\n", stats.expanded, stats.nodes, stats.refused); }
        if let Some(h) = &an.hold { n.drop_text = format!("HOLD: step {} ({}) of picture {}: {}\n", h.name, "the KEEP; the carried target is not changed", h.picture, h.cause); }
        if shown.verdict == Verdict::Holds { n.leaf = Some("NOT BUILT: the goal's rows all hold at our move and the rules do not declare the end; no means names a waiting step".into()); self.totals.not_built += 1; return n; }
        let Some(plan) = an.plan.clone() else {
            n.leaf = Some(format!("NO PLAN within {left} own moves{asked_words}: the goal is {}", match &shown.verdict { Verdict::No(c) => format!("no ({})", c.words()), Verdict::Silent { why } => format!("silent (a drop was asked and none was found; not a no): {why}"), v => v.word().to_string() }));
            self.totals.no_plan += 1;
            return n;
        };
        let mut steps: Vec<(Place, Place)> = plan.steps.iter().map(|x| (x.from, x.to)).collect();
        n.own_needed = Some(match &shown.verdict { Verdict::Drop { own_moves, .. } => *own_moves, _ => steps.len() as u32 });
        let (sl, dead) = self.slack_of(s, Some(steps.len() as u32));
        n.slack = sl;
        if dead { n.leaf = Some("DEAD: the slack is negative: the game calls a draw by its count before the plan can be made".into()); self.totals.dead += 1; return n; }
        // the memory is told the walk is here; the first step must not come round (a loop: the same facts on the path; a spiral: the same projection with the same mover while the count moved on). PLAN 79.77: where the first step of the plan comes round, the NEXT BEST way the tree has is asked, and the one that does not is taken
        let flat: Formula = goal.says.clone();
        let gname = n.goal_words.clone();
        let pr = project(self.g, self.board, &sm, &flat);
        let own_here = (self.mem.depth() / 2) as u32;
        let mut alts: Vec<Vec<(Place, Place)>> = an.plans.clone();
        if !alts.contains(&steps) { alts.insert(0, steps.clone()); }
        // then the first steps of the tree's means toward any unmet part (each legal now), after the ways above
        for &st1 in &an.steps {
            if alts.iter().any(|a| a.first() == Some(&st1)) { continue; }
            // a step after which a unit of ours is lost by the exchange (layer 4's `arrival::exchange`, the one reading of it) is no way
            let Some(mm) = self.g.find_step(&sm, st1.0, st1.1) else { continue };
            let after = self.g.apply(&sm, &mm);
            let kinds = self.g.kind_names();
            if self.g.cells(&after).into_iter().any(|c| c.0 == self.side && crate::arrival::exchange(self.g, &after, c.2, self.judge, &kinds) > 0) { continue; }
            alts.push(vec![st1]);
        }
        let mut chosen: Option<(Vec<(Place, Place)>, G::Move, G::State, Visit)> = None;
        let mut last_why = String::new();
        for alt in alts {
            let (f0, t0) = alt[0];
            let Some(m) = self.g.find_step(&sm, f0, t0) else { continue };
            let s1 = self.g.apply(&sm, &m);
            let pj = project(self.g, self.board, &s1, &flat);
            let v1 = Visit { goal: gname.clone(), facts: pj.whole, proj: pj.key, mover: mover_key(self.g, &s1), count: self.g.moves_before_draw(&s1), own_moves: own_here + 1 };
            let rd = self.mem.round_of(&v1);
            if let Some(sp) = rd.spiral { self.totals.spirals += 1; n.spirals.push(format!("a plan whose first step leads to a projection met at node {} on the line, {} own moves before, the game's count {:?} then and {:?} now: that means is dropped", sp.at, sp.own_between, sp.count_then, sp.count_now)); last_why = "SPIRAL: the means that leads here does not advance (dropped, counted)".into(); continue; }
            if let Some(at) = rd.looped { self.totals.loops += 1; n.spirals.push(format!("a plan whose first step leads to the same facts as node {at} on the line (a loop): that way is dropped, the next best is asked")); last_why = "LOOP: the same facts met again on the line (dropped, counted)".into(); continue; }
            chosen = Some((alt, m, s1, v1));
            break;
        }
        let Some((steps_c, m, s1, v1)) = chosen else { n.leaf = Some(if last_why.is_empty() { "NOT BUILT: the plan's first step cannot be made".into() } else { last_why }); if n.leaf.as_deref().is_some_and(|x| x.starts_with("NOT BUILT")) { self.totals.not_built += 1; } return n; };
        steps = steps_c;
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
        n.after_progress = Some(cs_base::logic::progress(&goal.says, &crate::subgoal::index_of(self.g, self.board, &s1, &goal.says)));
        if let Some(w) = outcome_words(self.g, &s1) { n.after_ended = Some(w); self.totals.ended += 1; return n; }
        // the other side's replies: its means toward the negated goal, every legal reply classed once
        let (reps, legal) = replies(self.g, self.board, &s1, &goal, &steps[1..], self.target, self.judge);
        n.legal = legal;
        self.totals.legal += legal as u64;
        for r in &reps { match r.class { Class::Named | Class::NamedNoEffect => self.totals.named += 1, Class::DoesNotTouch => self.totals.does_not_touch += 1, Class::NotRead => self.totals.not_read += 1 } }
        // our step is a step of the memory beside the game's; so is each reply, and back undoes it
        self.mem.step(change_of(self.g, self.board, &sm, &s1));
        // PLAN 79.77: the position after our step is a visit of the line as well as the one before it, so that the same two positions coming round are seen (a loop asked of the memory)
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
pub fn plan_tree_with<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, target: Option<Kind>, p: Params, judge: &J, show: &dyn Fn(&G::State) -> String, mem: &mut WorkingMemory, make: Make<G::State>) -> Tree {
    plan_tree_stretch(g, board, state, side, target, p, judge, show, mem, make, None, Limits::new(p.k, p.read_nodes))
}

/// THE WALK THAT ASKS A STRETCH (PLAN 79.78): as `plan_tree_with`; where the goal cannot be had whole within the own moves left, the root's pictures are goals of the one heap and the search for a stretch that ends nearer is in it (`subgoal::stretch`); the first step of the stretch settled is the plan (the memory carries the target). `limits`: the caller's numbers (limits.rs), of which the walk gives each analysis its own-move limit and budget.
#[allow(clippy::too_many_arguments)]
pub fn plan_tree_stretch<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, target: Option<Kind>, p: Params, judge: &J, show: &dyn Fn(&G::State) -> String, mem: &mut WorkingMemory, make: Make<G::State>, stretch: Option<&Stretching<G::State>>, limits: Limits) -> Tree {
    plan_tree_through(g, board, state, side, target, p, judge, show, mem, make, stretch, limits, Gathering::Off, &|d| d)
}

/// PLAN 79.91: THE TWO DOORS THE WALK GOES THROUGH (the decider is not one of them: the walk takes the first of the plan's ways that does not come round, a debt said in shell.rs): the proposer of the position's goal and of its nearer pictures, the searcher that reads it.
pub struct WalkDoors<'d, 'p: 'd, G: Game + Placed, J: Judge> {
    pub proposer: Box<dyn Proposer<'p, G, J> + 'd>,
    pub searcher: Box<dyn Searcher<'p, G, J> + 'd>,
}

/// THE WALK THROUGH DOORS A CALLER MAY CHANGE (PLAN 79.91): `plan_tree_stretch` with the standard doors (`EndInstances` over `make`, `SameButNearer` over the stretch's pictures, the arena's searcher) and the switch of the gatherer (`Gathering::Off`: nothing is written); `change` is given the standard two and gives back the two to use.
#[allow(clippy::too_many_arguments)]
pub fn plan_tree_through<'p, G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, target: Option<Kind>, p: Params, judge: &J, show: &dyn Fn(&G::State) -> String, mem: &mut WorkingMemory, make: Make<G::State>, stretch: Option<&Stretching<'p, G::State>>, limits: Limits, gather: Gathering<'_>, change: &dyn for<'d> Fn(WalkDoors<'d, 'p, G, J>) -> WalkDoors<'d, 'p, G, J>) -> Tree {
    let pictures = stretch.map(|s| s.pictures);
    let standard = WalkDoors::<G, J> {
        proposer: Box::new(Proposers::new(vec![Box::new(EndInstances::made(make)), Box::new(SameButNearer::new(pictures))])),
        searcher: Box::new(FirstProofSearcher::<G, J> { record: None, stretch, roots: None, gather }),
    };
    let WalkDoors { proposer, mut searcher } = change(standard);
    let mut w = Walker { g, board, judge, side, target, p, show, totals: Totals::default(), mem, proposer: &*proposer, searcher: &mut *searcher, limits, outcomes: vec![], proposed: vec![] };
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
