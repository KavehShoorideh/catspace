//! PLAN 79.71 PARTS C AND D, LAYER 4: THE PLAN TREE -- OUR STEP, THE OTHER SIDE'S REPLIES READ AS THE MIRROR OF THE END, OUR NEXT STEP, DOWN TO THE END THE RULES DECLARE (SYSTEM_SPEC 11 blocks "The reading under a need is a means-ends search over defects", "The progress of a subgoal is read from the form of the
//! goal"; ledger rows 70, 74, 75; piece: tactical reasoner). Game-free: it names no object of a game; the leader's kind is the caller's (`given`), a position's text is made by the caller's closure.
//!
//! THE WORK. At a position where it is our move, the END is a `Formula` (progress.rs): the lacks of the leader's imagined end, the closed places kept closed, the row that the leader stands where the end puts it. The JOINT PLAN of the end (joint.rs) names our next step. After that step: if the rules declare the game
//! ended, the line ends there and the outcome is the rules'. Else the OTHER SIDE'S GOAL is the MIRROR of the end (`Not` of the formula) and its replies are read from its side with the same `means` and `defects`: for every row of the end's formula (a lack our plan makes hold, a kept row, the leader's own row) and for the
//! next step of the plan, the other side's one-move means of making that row false; each reply is LABELLED from which row it made false and by which unit (a unit of its side leaves a place it held, or steps between to shut a line: kind 1; a bearer of ours is taken, or a place is no longer borne on: kind 2; the leader steps
//! away: kind 3). The legal replies of the rules are listed only to be COUNTED against the named ones: a legal reply the reading did not name that makes a row false is printed "not read" (counted, not continued); a legal reply that makes no row false is printed "does not touch the plan" and the line carries on for it once;
//! a named reply that falsifies no row is the same. A reply of the leader out of the end's picture is a defect of the end: the end is imagined again where the leader then stands. On each reply the analysis goes on at the position after it, with the end kept where the leader still stands there. The line ends when the rules
//! declare the end, when no joint plan is found within the own moves left (with the cause), at the limit of own moves, or at the budget.
//!
//! PROGRESS, SLACK, SPIRAL (part D). At every node: the progress of the end (progress.rs, from the form), the own moves still needed (the joint plan's), the slack (PLAN 79.72 B: `Game::moves_before_draw`, the moves left before the game's count draws, over two, less the own moves needed; negative: the goal is DEAD and the line says so) and, where no end of their leader is within reach, the DRIVING GOAL of drive.rs as the goal of the node. Along each line the walk is a path of the working memory (a `step` for each of our steps and each reply): a joint plan whose first step comes round on that path (the memory's `round_of`: a loop, a spiral) has that means dropped, the next of the heap is taken, and it is counted.
//!
//! INTERFACE (written before the body).
//!   `Params { k, end_nodes, joint_nodes, want, nodes }`   own moves along a line; arrival's budget for an imagined end; the heap's pops for a joint plan; how many joint plans to hold; the nodes of the tree.
//!   `plan_tree(game, board, state, side, leader, params, judge, show) -> Tree`   `state`: the position at our move; `leader`: the leader's kind (given); `show`: the caller's text of a position.
//!   `Tree { root, totals }`; `OurNode` (our step, the position after, the replies, each `Reply` with its labels and, where continued, the node after it).
//!   `render(&Tree, names) -> String`   the whole tree as text for the print driver.
//!   Called by: tactics/examples/subgoal_print.rs (`analyse`), tests/joint_79_71.rs. Nothing in the wake calls it.
use crate::drive::{driving_goal, plan_drive, Driving};
use crate::endpicture::{imagine_end, Ask, EndAsk, Limits as EndLimits, Target};
use crate::joint::{joint_plans, Joint};
use crate::ledger::Judge;
use crate::need::row_words;
use crate::analysis::{change_of, goal_entry};
use crate::progress::{made_false_by, mirror, formula_true, end_formula, index_of, lits_of, progress, project, row_true};
use cs_rep::working::{HowFar, Visit, WorkingMemory};
use crate::roots::end_goals;
use crate::subgoal::{defects, means_lazy, DefectKind, Goal, How, Means};
use cs_base::logic::Formula;
use cs_game::graph::Static;
use cs_game::graph_facts::BEAR;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::lemma::{Arg, Lit};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub struct Params { pub k: u32, pub end_nodes: u64, pub joint_nodes: u64, pub want: usize, pub nodes: u64 }

/// The three kinds of reply, each read from which row was made false and by which unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Label {
    /// kind 1: a unit of its side leaves a place it held (a closed place becomes free)
    LeavesPlace,
    /// kind 1: a unit of its side steps between and shuts a line
    ShutsLine,
    /// kind 2: a bearer of ours (or a unit the plan needs) is taken
    BearerTaken,
    /// kind 2: a place is no longer borne on (the line of the bearer is shut or the bearer cannot bear)
    PlaceLost,
    /// kind 2: the stop of the plan's next step is covered (the exchange there would be lost)
    CoversStop,
    /// kind 3: the leader itself steps away
    LeaderSteps,
}

impl Label {
    pub fn kind(self) -> u8 { match self { Label::LeavesPlace | Label::ShutsLine => 1, Label::BearerTaken | Label::PlaceLost | Label::CoversStop => 2, Label::LeaderSteps => 3 } }
    pub fn word(self) -> &'static str {
        match self {
            Label::LeavesPlace => "a unit of its side leaves a place it held",
            Label::ShutsLine => "a unit of its side steps between and shuts a line",
            Label::BearerTaken => "a unit of ours is taken",
            Label::PlaceLost => "a place is no longer borne on",
            Label::CoversStop => "the stop of the plan's next step is covered",
            Label::LeaderSteps => "the leader steps away",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class { Named, NamedNoEffect, DoesNotTouch, NotRead }

impl Class {
    pub fn word(self) -> &'static str { match self { Class::Named => "named by the reading", Class::NamedNoEffect => "named, but it makes no row false: does not touch the plan", Class::DoesNotTouch => "does not touch the plan", Class::NotRead => "not read (touches the plan, was not named by the reading)" } }
}

#[derive(Debug, Clone)]
pub struct Reply {
    pub name: String,
    pub from: Place,
    pub to: Place,
    pub class: Class,
    /// which row was made false (its words) and the label it gives
    pub labels: Vec<(Label, String)>,
    /// what stands against the reply from its own side (the game's defects of its means), where it was named
    pub theirs: Vec<DefectKind>,
    pub next: Option<Box<OurNode>>,
}

#[derive(Debug, Clone, Default)]
pub struct Totals { pub nodes: u64, pub joint_calls: u64, pub assignments: u64, pub spirals: u64, pub not_read: u64, pub does_not_touch: u64, pub named: u64, pub legal: u64, pub ended: u64, pub no_plan: u64, pub limit: u64, pub budget: u64, pub imagined_again: u64, /** means dropped for a loop (the same facts met on the path) */ pub loops: u64, pub not_built: u64, /** the driving goal was made */ pub drives: u64, /** a plan had negative slack */ pub dead: u64 }

#[derive(Debug, Clone, Default)]
pub struct OurNode {
    pub depth: u32,
    pub own_used: u32,
    pub position: String,
    /// the rules declare the game ended here: the outcome as the rules give it
    pub ended: Option<String>,
    pub end_note: String,
    pub end_rows: Vec<String>,
    pub progress: Option<f64>,
    /** how far (the memory's `how_far` of the goal's entry: progress, start, best and where, since) */
    pub far: Option<HowFar>,
    pub own_needed: Option<u32>,
    pub slack: String,
    pub leaf: Option<String>,
    pub plans_read: usize,
    pub rejected: Vec<String>,
    pub spirals: Vec<String>,
    pub joint: Option<Joint>,
    pub joint_names: Vec<String>,
    pub step_name: Option<String>,
    pub after: Option<String>,
    pub after_ended: Option<String>,
    pub after_progress: Option<f64>,
    pub legal: usize,
    pub replies: Vec<Reply>,
    pub lacks: Vec<String>,
    pub jlines: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Tree { pub root: OurNode, pub totals: Totals, pub slack_note: String }

/// The goal of a node: the end of their leader (`drive` None), or, where no end is within reach, the driving goal (`drive` Some: `formula` is the `Every` form for progress and printing, `flat` the same members as an `And` for the projection and the rows).
struct EndState { lacks: Vec<Goal>, kept: Vec<Lit>, extra: Vec<Lit>, formula: Formula, flat: Formula, at: Place, drive: Option<Driving> }

const SLACK_NOTE: &str = "slack = the moves the game allows before it calls a draw by its count (Game::moves_before_draw, layer 2) over two, less the own moves the plan needs";

struct Walker<'a, G: Game + Placed, J: Judge> {
    g: &'a G, board: &'a Static, judge: &'a J, side: Role, leader: Kind, p: Params,
    show: &'a dyn Fn(&G::State) -> String, totals: Totals, mem: &'a mut WorkingMemory,
}

fn outcome_words<G: Game>(g: &G, s: &G::State) -> Option<String> {
    let o = g.outcome(s)?;
    let roles = g.roles();
    Some(format!("the rules declare the end: goal values {}", o.iter().enumerate().map(|(i, v)| format!("{} {}", roles[i], v)).collect::<Vec<_>>().join(", ")))
}

impl<'a, G: Game + Placed, J: Judge> Walker<'a, G, J> {
    fn foe(&self) -> Role { self.g.other(self.side) }

    fn leader_at(&self, s: &G::State) -> Option<Place> { self.g.cells(s).into_iter().find(|c| c.0 == self.foe() && c.1 == self.leader).map(|c| c.2) }

    /// The end imagined at a position where it is our move: the lacks, the kept rows, the leader's row, as one formula.
    fn make_end(&mut self, s: &G::State, left: u32, at_leader: bool) -> Result<(EndState, String), String> {
        let at_now = self.leader_at(s);
        let list = imagine_end(&EndAsk { game: self.g, board: self.board, state: s, asker: self.side, target: Target { side: self.foe(), kind: self.leader, ask: Ask::Ended }, limits: EndLimits { k: left, nodes: self.p.end_nodes }, judge: self.judge, prior: None, xray: true });
        self.totals.imagined_again += 1;
        let pick = if at_leader { list.ends.iter().find(|e| Some(e.at) == at_now).ok_or_else(|| format!("no end of their leader is imagined at the place it stands within {left} own moves"))? } else { list.ends.iter().find(|e| Some(e.at) == at_now).or(list.ends.first()).ok_or_else(|| format!("no end of their leader is imagined within {left} own moves"))? };
        let _ = end_goals;
        // the lacks that are bear rows (the kind and the source left open, under whatever placeholder names the imagination gave them)
        let lacks: Vec<Goal> = pick.need.unmet[..pick.lack_count].iter().filter(|r| r.relation == BEAR && !r.neg).map(|r| Goal::new(self.side, r.clone())).collect();
        if lacks.is_empty() { return Err("the imagined end has no lack the tree reads".into()); }
        let kept: Vec<Lit> = pick.need.unmet[pick.lack_count..].to_vec();
        let names = (self.g.roles(), self.g.kind_names(), self.g.place_names());
        let extra = vec![Lit::pos(UNIT, &[names.0[self.foe()].as_str(), names.1[self.leader as usize].as_str(), names.2[pick.at as usize].as_str()])];
        let rows: Vec<Lit> = lacks.iter().map(|l| l.row.clone()).chain(kept.iter().cloned()).chain(extra.iter().cloned()).collect();
        let lacks: Vec<Goal> = lacks.into_iter().map(|l| l.keeping(kept.clone())).collect();
        let note = format!("the end imagined: leader at {}, price {} own moves, {} lacks, {} kept rows{}", pick.at_name, pick.price, pick.lack_count, kept.len(), if Some(pick.at) != at_now { " (the leader does not stand there now)" } else { "" });
        let formula = end_formula(&rows);
        Ok((EndState { lacks, kept, extra, flat: formula.clone(), formula, at: pick.at, drive: None }, note))
    }

    /// PLAN 79.72 E: the driving goal where no end is within reach.
    fn make_drive(&mut self, s: &G::State, left: u32) -> Result<(EndState, String), String> {
        let d = driving_goal(self.g, self.board, self.judge, self.side, self.leader, s, left, self.p.end_nodes)?;
        self.totals.drives += 1;
        let pl = self.g.place_names();
        let note = format!("DRIVING GOAL (no end of their leader within {left} own moves): the leader stands on {}, {} steps from the nearest of the {} places where an end can be had [{}]; every one of its places [{}] that is not nearer is to be borne on by us or held by its own side ({} borne on now, {} held by its own side, {} lacking)",
            pl[d.here as usize], d.dist_here, d.set.len(), d.set.iter().take(12).map(|(p, c)| format!("{}:{}", pl[*p as usize], c)).collect::<Vec<_>>().join(" "), d.places.iter().map(|p| pl[*p as usize].as_str()).collect::<Vec<_>>().join(" "), d.covered.len(), d.held.len(), d.lacks.len());
        let es = EndState { lacks: d.lacks.clone(), kept: d.kept.clone(), extra: vec![], formula: d.formula.clone(), flat: d.flat.clone(), at: d.here, drive: Some(d) };
        Ok((es, note))
    }

    /// The slack: the moves the game allows before it calls a draw by its count, less the own moves needed (each side's move counts one; a move the description resets the count by is not read). A goal with negative slack is dead.
    fn slack_of(&self, s: &G::State, needed: Option<u32>) -> (String, bool) {
        match self.g.moves_before_draw(s) {
            None => ("unsaid: the game has no count rule or does not say it".into(), false),
            Some(left) => {
                let own = (left as i64 + 1) / 2;
                match needed { None => (format!("{left} moves left before the count draws ({own} of ours)"), false), Some(n) => { let sl = own - n as i64; (format!("{left} moves left before the count draws ({own} of ours) less {n} own moves needed = {sl}{}", if sl < 0 { " (DEAD)" } else { "" }), sl < 0) } }
            }
        }
    }

    /// `no_end`: the end of their leader was asked at this position and has no joint plan; the goal is the driving goal (or the end where the leader would stand).
    fn our_turn(&mut self, s: &G::State, end: Option<&EndState>, own_used: u32, depth: u32, no_end: bool) -> OurNode {
        let mut n = OurNode { depth, own_used, position: (self.show)(s), slack: self.slack_of(s, None).0, ..OurNode::default() };
        self.totals.nodes += 1;
        if let Some(w) = outcome_words(self.g, s) { n.ended = Some(w); self.totals.ended += 1; return n; }
        let left = self.p.k.saturating_sub(own_used);
        if self.totals.nodes > self.p.nodes { n.leaf = Some("BUDGET: the nodes of the tree are spent".into()); self.totals.budget += 1; return n; }
        // the end: kept where the leader still stands in it, imagined again where it then stands
        let owned;
        let es: &EndState = match end {
            Some(e) if e.drive.is_none() && self.leader_at(s) == Some(e.at) => { n.end_note = "the end of the line so far is kept (the leader stands where it puts it); only what the reply touched is read again".into(); e }
            _ => {
                if left == 0 { n.leaf = Some("LIMIT: no own moves left to imagine an end".into()); self.totals.limit += 1; return n; }
                match if no_end { Err("the end at the leader's place has no joint plan within the own moves".to_string()) } else { self.make_end(s, left, true) } { Ok((e, note)) => { n.end_note = if end.is_some() { format!("the leader left the picture: the end is imagined again where it then stands. {note}") } else { note }; owned = e; &owned } Err(why) => match self.make_drive(s, left) {
                        Ok((e, note)) => { n.end_note = note; owned = e; &owned }
                        // no driving goal: the end where the leader would stand if it stepped (the plan of 79.71), the leader's step being the other side's move
                        Err(why2) => match self.make_end(s, left, false) {
                            Ok((e, note)) => { n.end_note = format!("{note} (no end at the leader's place: {why}; no driving goal: {why2})"); owned = e; &owned }
                            Err(why3) => { n.leaf = Some(format!("NO PLAN: {why}; no driving goal either: {why2}; {why3}")); self.totals.no_plan += 1; return n; }
                        }
                    } }
            }
        };
        n.lacks = es.lacks.iter().map(|l| row_words(&l.row)).collect();
        n.end_rows = match &es.drive { None => lits_of(&es.formula).iter().map(row_words).collect(), Some(d) => { let pl = self.g.place_names(); vec![format!("every q in [{}]: (some k, p: bear(us, k, p, q)) or (some k: unit(them, k, q))", d.places.iter().map(|p| pl[*p as usize].as_str()).collect::<Vec<_>>().join(" "))] } };
        let idx = index_of(self.g, self.board, s, &es.formula);
        // the goal as an entry of the memory; how far it is asked of the memory (layer 0's progress of the formula, its start, its best on the line)
        let gid = goal_entry(self.mem, &es.formula, if es.drive.is_some() { "goal_drive" } else { "goal_end" }, &[]).ok();
        let own_here = (self.mem.depth() / 2) as u32;
        if let Some(id) = gid {
            let slack = self.g.moves_before_draw(s).map(|l| (l as i64 + 1) / 2);
            if let Ok(h) = self.mem.how_far(id, &es.formula, &idx, None, slack, own_here) { n.progress = Some(h.progress); n.far = Some(h); }
        }
        let gname = lits_of(&es.flat).iter().map(row_words).collect::<Vec<_>>().join("&");
        if left == 0 { n.leaf = Some("LIMIT: the own moves allowed are spent".into()); self.totals.limit += 1; return n; }
        if formula_true(&es.formula, &idx) && !es.drive.as_ref().is_some_and(|d| d.ahead.is_some()) { n.leaf = Some("NOT BUILT: the end's rows all hold at our move and the rules do not declare the end; no means names a waiting step".into()); self.totals.not_built += 1; return n; }
        // the joint plans, best first
        self.totals.joint_calls += 1;
        let pr = project(self.g, self.board, s, &es.flat);
        let mut lack_names = n.lacks.clone();
        let jo = match &es.drive {
            None => joint_plans(self.g, self.board, s, self.side, &es.lacks, &es.kept, &es.extra, self.judge, left, self.p.want, self.p.joint_nodes),
            Some(d) => {
                let dp = plan_drive(self.g, self.board, s, self.side, d, self.judge, left, self.p.want, self.p.joint_nodes);
                lack_names = dp.used.iter().map(|l| row_words(&l.row)).collect();
                n.end_note = format!("{}{} -- lacks planned together: {} of {}{}", n.end_note, match (&d.ahead, d.lacks.is_empty()) { (Some(a), true) => format!(" -- THE GOAL HOLDS AT OUR MOVE: the next goal is the end at {} (a place nearer to the set; arrival's price {} own moves), planned for with every row of the goal kept", self.g.place_names()[a.at as usize], a.price), _ => String::new() }, dp.planned.len(), if d.lacks.is_empty() { d.ahead.as_ref().map(|a| a.lacks.len()).unwrap_or(0) } else { d.lacks.len() }, if dp.all_together { String::new() } else { format!(" (all together has no plan within {left} own moves; the largest set found one by one: the places left out are {:?})", dp.left_out.iter().map(|&i| row_words(&d.lacks[i].row)).collect::<Vec<_>>()) });
                dp.out
            }
        };
        n.lacks = lack_names;
        self.totals.assignments += jo.assignments as u64;
        n.plans_read = jo.plans.len();
        n.rejected = jo.rejected.iter().take(4).map(|r| r.why.clone()).collect();
        let mut chosen: Option<(Joint, G::State)> = None;
        for j in jo.plans.iter() {
            // the first step on the board
            let Some(first) = j.steps.first() else { continue };
            let sm = if self.g.mover(s) == Some(self.side) { s.clone() } else { match self.g.pass(s) { Some(x) => x, None => continue } };
            let Some(m) = self.g.find_step(&sm, first.from, first.to) else { continue };
            let s1 = self.g.apply(&sm, &m);
            // the means is dropped where the memory says the walk has come round: the same facts on the path (a loop), or the same projection on what the goal reads with the same mover while the game's count moved on (a spiral)
            let pj = project(self.g, self.board, &s1, &es.flat);
            let v1 = Visit { goal: gname.clone(), facts: pj.whole, proj: pj.key, mover: mover_key(self.g, &s1), count: self.g.moves_before_draw(&s1), own_moves: own_here + 1 };
            let rd = self.mem.round_of(&v1);
            if let Some(sp) = rd.spiral { self.totals.spirals += 1; n.spirals.push(format!("a plan of {} own moves whose first step {} leads to a projection met at node {} on the line, {} own moves before, the game's count {:?} then and {:?} now: that means is dropped, the next is taken", j.cost, first.name, sp.at, sp.own_between, sp.count_then, sp.count_now)); continue; }
            if let Some(at) = rd.looped { self.totals.loops += 1; n.spirals.push(format!("a plan of {} own moves whose first step {} leads to the same facts as node {} on the line (a loop): that means is dropped, the next is taken", j.cost, first.name, at)); continue; }
            chosen = Some((j.clone(), s1));
            break;
        }
        let Some((j, s1)) = chosen else {
            // PLAN 79.72 E: the end that arrival prices within reach but the joint plan cannot make is not within reach: the goal is the driving goal
            if jo.plans.is_empty() && es.drive.is_none() && !no_end {
                self.totals.nodes -= 1;
                let again = self.our_turn(s, None, own_used, depth, true);
                if again.leaf.is_none() || again.ended.is_some() { return again; }
                n.end_note = format!("{} (the driving goal was tried after it and says: {})", n.end_note, again.leaf.clone().unwrap_or_default());
            }
            n.leaf = Some(if jo.plans.is_empty() {
                format!("NO PLAN within {left} own moves: {} assignments read, {} lacks with no candidate{}", jo.assignments, jo.no_candidate.len(), jo.rejected.first().map(|r| format!("; first refusal: {}", r.why)).unwrap_or_default())
            } else { "NO PLAN: every joint plan led to a spiral".into() });
            self.totals.no_plan += 1;
            return n;
        };
        n.own_needed = Some(j.cost);
        let (sl, dead) = self.slack_of(s, Some(j.cost));
        n.slack = sl;
        if dead { n.leaf = Some("DEAD: the slack is negative: the game calls a draw by its count before the plan can be made".into()); self.totals.dead += 1; return n; }
        // this position: the memory is told the walk is here; a spiral at the node itself ends the line
        let v0 = Visit { goal: gname.clone(), facts: pr.whole, proj: pr.key, mover: mover_key(self.g, s), count: self.g.moves_before_draw(s), own_moves: own_here };
        let r0 = self.mem.visit(v0);
        if let Some(sp) = r0.spiral { self.totals.spirals += 1; n.leaf = Some(format!("SPIRAL: the projection on what the goal reads, with the same mover, was met at node {} of the line, {} own moves before, and the game's count moved on ({:?} then, {:?} now); the means that led here does not advance (dropped, counted)", sp.at, sp.own_between, sp.count_then, sp.count_now)); return n; }
        n.step_name = j.steps.first().map(|x| x.name.clone());
        n.joint_names = j.steps.iter().map(|x| x.name.clone()).collect();
        {
            let (pl, kn) = (self.g.place_names(), self.g.kind_names());
            for (i, st) in j.steps.iter().enumerate() {
                let met: Vec<String> = st.met.iter().map(|(d, at)| format!("{} at {:?}", d.word(), at.iter().map(|p| pl[*p as usize].as_str()).collect::<Vec<_>>())).collect();
                let serves: Vec<String> = st.serves.iter().map(|&k| n.lacks.get(k).cloned().unwrap_or_default()).collect();
                let why = match &st.removes { Some((_, d, at)) => format!("a REMOVAL: it takes away {} at {:?} that stood against a later step", d.word(), at.iter().map(|p| pl[*p as usize].as_str()).collect::<Vec<_>>()), None => format!("the unit's last step to its stop; closes the lacks [{}]", serves.join(", ")) };
                n.jlines.push(format!("step {}: {} {} {} -> {} ({}); on the board it is made on the game reads against it: [{}]", i + 1, st.name, kn[st.kind as usize], pl[st.from as usize], pl[st.to as usize], why, met.join(", ")));
            }
        }
        n.after = Some((self.show)(&s1));
        n.after_progress = Some(progress(&es.formula, &index_of(self.g, self.board, &s1, &es.formula)));
        n.joint = Some(j.clone());
        if let Some(w) = outcome_words(self.g, &s1) { n.after_ended = Some(w); self.totals.ended += 1; return n; }
        // the other side's replies
        let rest: Vec<(Place, Place)> = j.steps.iter().skip(1).map(|x| (x.from, x.to)).collect();
        n.replies = self.replies(&s1, es, &rest, &mut n.legal);
        // our step is a step of the memory beside the graph's make; so is each reply, and back undoes it
        let step_change = change_of(self.g, self.board, &sm_of(self.g, self.side, s), &s1);
        self.mem.step(step_change);
        for i in 0..n.replies.len() {
            if matches!(n.replies[i].class, Class::NotRead) { continue; }
            if self.totals.nodes > self.p.nodes { n.replies[i].next = None; continue; }
            let Some(m) = self.g.find_move(&s1, &n.replies[i].name) else { continue };
            let s2 = self.g.apply(&s1, &m);
            let reply_change = change_of(self.g, self.board, &s1, &s2);
            self.mem.step(reply_change);
            let sub = self.our_turn(&s2, if es.drive.is_some() { None } else { Some(es) }, own_used + 1, depth + 1, false);
            self.mem.back();
            n.replies[i].next = Some(Box::new(sub));
        }
        self.mem.back();
        n
    }

    /// THE OTHER SIDE'S REPLIES as the mirror of the end (see the header).
    fn replies(&mut self, s1: &G::State, es: &EndState, rest: &[(Place, Place)], legal_n: &mut usize) -> Vec<Reply> {
        let g = self.g;
        let foe = self.foe();
        let side = self.side;
        let (roles, kinds, places) = (g.roles(), g.kind_names(), g.place_names());
        let unit_neg = |o: &str, k: &str, p: &str| Lit::pos(UNIT, &[o, k, p]).negated();
        // the goals of the other side: for each row of the end's formula that must hold, make it false
        let mut goals: Vec<Goal> = vec![];
        let mut push = |gl: Goal, goals: &mut Vec<Goal>| if !goals.iter().any(|x| x.row == gl.row) { goals.push(gl); };
        let cells1 = g.cells(s1);
        let lines_between = |a: Place, b: Place| -> Vec<Place> { let mut v = vec![]; for l in self.board.board().common_lines(a, b) { for q in self.board.board().strictly_between(l, a, b) { if !cells1.iter().any(|c| c.2 == q) && !v.contains(&q) { v.push(q); } } } v };
        // the other side's goal is the end negated by the Formula's own `Not`; the rows it must make false are read from that form
        let their_goal = mirror(&es.formula);
        let fals: Vec<Lit> = match &es.drive {
            None => made_false_by(&their_goal),
            Some(_) => {
                // the driving goal's mirror: the rows of the goal that hold now (a bear row of ours, a unit of its own side on a place), and the leader's own row: it steps away
                let idx = index_of(g, self.board, s1, &es.formula);
                let mut v: Vec<Lit> = lits_of(&es.flat).into_iter().filter(|l| !l.neg && row_true(l, &idx)).collect();
                if let Some(at) = self.leader_at(s1) { v.push(Lit::pos(UNIT, &[roles[foe].as_str(), kinds[self.leader as usize].as_str(), places[at as usize].as_str()])); }
                v
            }
        };
        for row in fals.clone() {
            if row.relation == UNIT { push(Goal::new(foe, row.negated()), &mut goals); }
            else if row.relation == BEAR {
                let Some(Arg::Const(t)) = row.args.last() else { continue };
                let Some(tp) = places.iter().position(|x| x == t) else { continue };
                for &(o, k, p) in &cells1 {
                    if o != side || !g.bearing_from(s1, o, k, p).contains(&(tp as Place)) { continue; }
                    push(Goal::new(foe, unit_neg("?o", "?k", places[p as usize].as_str())), &mut goals);
                    for q in lines_between(p, tp as Place) { push(Goal::new(foe, Lit::pos(UNIT, &[roles[foe].as_str(), "?k", places[q as usize].as_str()])), &mut goals); }
                }
            }
        }
        for &(nf, nt) in rest.iter().take(1) {
            if let Some(kd) = g.kind_at(s1, nf) { push(Goal::new(foe, unit_neg(roles[side].as_str(), kinds[kd as usize].as_str(), places[nf as usize].as_str())), &mut goals); }
            for q in lines_between(nf, nt) { push(Goal::new(foe, Lit::pos(UNIT, &[roles[foe].as_str(), "?k", places[q as usize].as_str()])), &mut goals); }
            push(Goal::new(foe, Lit::pos(BEAR, &[roles[foe].as_str(), "?k", "?p", places[nt as usize].as_str()])), &mut goals);
        }
        // the named replies: the one-move means of each goal (asked from its side, the same reading)
        let mut named: HashMap<(Place, Place), Vec<DefectKind>> = HashMap::new();
        for gl in &goals {
            for m in means_lazy(g, s1, gl, 1, false) {
                if !matches!(m.how, How::Step) || g.find_step(s1, m.from, m.stop).is_none() { continue; }
                let theirs: Vec<DefectKind> = defects(g, s1, gl, &Means { kind: m.kind, from: m.from, stop: m.stop, how: How::Step }, self.judge).iter().map(|d| d.kind).collect();
                named.entry((m.from, m.stop)).or_insert(theirs);
            }
        }
        // the legal replies of the rules, to be counted against the named ones
        let idx1 = index_of(g, self.board, s1, &es.formula);
        let bearers_of = |row: &Lit| -> Vec<Place> { if let Some(Arg::Const(t)) = row.args.last() { if let Some(tp) = places.iter().position(|x| x == t) { return cells1.iter().filter(|c| c.0 == side && g.bearing_from(s1, c.0, c.1, c.2).contains(&(tp as Place))).map(|c| c.2).collect(); } } vec![] };
        let mut out: Vec<Reply> = vec![];
        let legal = g.moves(s1);
        *legal_n = legal.len();
        self.totals.legal += legal.len() as u64;
        for m in legal {
            let (f, t) = g.move_ends(s1, &m);
            let name = g.move_name(s1, &m);
            let s2 = g.apply(s1, &m);
            let idx2 = index_of(g, self.board, &s2, &es.formula);
            let mover_kind = g.kind_at(s1, f);
            let mut labels: Vec<(Label, String)> = vec![];
            for row in &fals {
                if !row_true(row, &idx1) || row_true(row, &idx2) { continue; }
                let words = row_words(row);
                if row.relation == UNIT {
                    let owner_foe = matches!(row.args.first(), Some(Arg::Const(c)) if *c == roles[foe]);
                    let at = match row.args.last() { Some(Arg::Const(c)) => places.iter().position(|x| x == c).map(|x| x as Place), _ => None };
                    if owner_foe { labels.push((if mover_kind == Some(self.leader) && Some(f) == at { Label::LeaderSteps } else { Label::LeavesPlace }, words)); } else { labels.push((Label::BearerTaken, words)); }
                } else if row.relation == BEAR {
                    let bs = bearers_of(row);
                    if bs.contains(&t) { labels.push((Label::BearerTaken, words)); }
                    else if bs.iter().any(|&b| lines_between_all(self.board, b, row, &places).contains(&t)) { labels.push((Label::ShutsLine, format!("{words}: a place is no longer borne on"))); }
                    else { labels.push((Label::PlaceLost, words)); }
                }
            }
            // the plan's next step, read on the board after the reply
            if let Some(&(nf, nt)) = rest.first() {
                match g.kind_at(&s2, nf) {
                    None => labels.push((Label::BearerTaken, format!("the unit of the next step ({} -> {}) is gone", places[nf as usize], places[nt as usize]))),
                    Some(kd) => {
                        let ds = defects(g, &s2, &Goal::new(side, Lit::pos(UNIT, &[roles[side].as_str(), kinds[kd as usize].as_str(), places[nt as usize].as_str()])), &Means { kind: kd, from: nf, stop: nt, how: How::Step }, self.judge);
                        for d in ds { match d.kind { DefectKind::LineShut => labels.push((Label::ShutsLine, format!("the line of the next step {} -> {} is shut at {:?}", places[nf as usize], places[nt as usize], d.at.iter().map(|p| places[*p as usize].as_str()).collect::<Vec<_>>()))), DefectKind::StopLost => labels.push((Label::CoversStop, format!("the stop {} of the next step is covered", places[nt as usize]))), DefectKind::PlaceTaken | DefectKind::UnitGone | DefectKind::MayNotMove => labels.push((Label::BearerTaken, format!("the next step {} -> {} cannot be made", places[nf as usize], places[nt as usize]))), _ => {} } }
                    }
                }
            }
            let nm = named.get(&(f, t));
            let class = match (nm.is_some(), labels.is_empty()) { (true, false) => Class::Named, (true, true) => Class::NamedNoEffect, (false, true) => Class::DoesNotTouch, (false, false) => Class::NotRead };
            match class { Class::Named | Class::NamedNoEffect => self.totals.named += 1, Class::DoesNotTouch => self.totals.does_not_touch += 1, Class::NotRead => self.totals.not_read += 1 }
            out.push(Reply { name, from: f, to: t, class, labels, theirs: nm.cloned().unwrap_or_default(), next: None });
        }
        out
    }
}

fn mover_key<G: Game>(g: &G, s: &G::State) -> u64 { g.mover(s).map_or(u64::MAX, |r| r as u64) }

/// The position with our side to move (the other side's turn passed where it is not ours).
fn sm_of<G: Game + Placed>(g: &G, side: Role, s: &G::State) -> G::State { if g.mover(s) == Some(side) { s.clone() } else { g.pass(s).unwrap_or_else(|| s.clone()) } }

fn lines_between_all(board: &Static, b: Place, row: &Lit, places: &[String]) -> Vec<Place> {
    let Some(Arg::Const(t)) = row.args.last() else { return vec![] };
    let Some(tp) = places.iter().position(|x| x == t) else { return vec![] };
    let mut v = vec![];
    for l in board.board().common_lines(b, tp as Place) { for q in board.board().strictly_between(l, b, tp as Place) { v.push(q); } }
    v
}

/// THE PLAN TREE (see the header).
#[allow(clippy::too_many_arguments)]
pub fn plan_tree<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, leader: Kind, p: Params, judge: &J, show: &dyn Fn(&G::State) -> String) -> Tree {
    plan_tree_with(g, board, state, side, leader, p, judge, show, &mut WorkingMemory::new())
}

/// PLAN 79.74 J. THE PLAN TREE WALKED IN A WORKING MEMORY (`mem`, the caller's: a driver playing a line keeps it across its moves and steps it by the moves it plays): a plan whose first step comes round on the memory's path (a loop, a spiral) is dropped for the next in the heap; the memory is left at the depth it had.
#[allow(clippy::too_many_arguments)]
pub fn plan_tree_with<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, leader: Kind, p: Params, judge: &J, show: &dyn Fn(&G::State) -> String, mem: &mut WorkingMemory) -> Tree {
    let mut w = Walker { g, board, judge, side, leader, p, show, totals: Totals::default(), mem };
    let start = if g.mover(state) == Some(side) { Some(state.clone()) } else { g.pass(state) };
    let root = match start { Some(s0) => w.our_turn(&s0, None, 0, 0, false), None => OurNode { leaf: Some("NOT BUILT: the game has no pass and it is not our move".into()), ..OurNode::default() } };
    Tree { root, totals: w.totals, slack_note: SLACK_NOTE.into() }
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
    if !n.lacks.is_empty() { out.push_str(&format!("{pad}  end formula (and of): {}\n", n.end_rows.join("; "))); }
    if let Some(h) = &n.far { out.push_str(&format!("{pad}  HOW FAR: progress {:.2}, own moves needed {}, slack {}, at the start {:.2}, best {:.2} at node {}, since the best {} own moves\n", h.progress, n.own_needed.map(|c| c.to_string()).unwrap_or_else(|| "-".into()), h.slack.map(|x| x.to_string()).unwrap_or_else(|| "-".into()), h.at_start, h.best, h.best_at, h.since)); }
    out.push_str(&format!("{pad}  progress {} (the other side's goal, the end negated: {})  own moves needed {}  slack: {}\n", pct(n.progress), pct(n.progress.map(|p| 1.0 - p)), n.own_needed.map(|c| c.to_string()).unwrap_or_else(|| "-".into()), n.slack));
    for s in &n.spirals { out.push_str(&format!("{pad}  SPIRAL: {s}\n")); }
    if let Some(l) = &n.leaf { out.push_str(&format!("{pad}  LINE ENDS: {l}\n")); for r in &n.rejected { out.push_str(&format!("{pad}    refused: {r}\n")); } return; }
    for r in &n.rejected { out.push_str(&format!("{pad}  an assignment refused: {r}\n")); }
    let j = n.joint.as_ref().expect("a plan");
    out.push_str(&format!("{pad}  joint plan ({} own moves, {} plans held): {}\n", j.cost, n.plans_read, n.joint_names.join(", ")));
    for l in &n.jlines { out.push_str(&format!("{pad}    {l}\n")); }
    out.push_str(&format!("{pad}  OUR STEP: {}  ->  position {}  (progress after {})\n", n.step_name.clone().unwrap_or_default(), n.after.clone().unwrap_or_default(), pct(n.after_progress)));
    if let Some(e) = &n.after_ended { out.push_str(&format!("{pad}  END ON THE LINE: {e}\n")); return; }
    out.push_str(&format!("{pad}  THEIR REPLIES: the rules allow {}; classified {}\n", n.legal, n.replies.len()));
    for r in &n.replies {
        let lab: Vec<String> = r.labels.iter().map(|(l, w)| format!("kind {}: {} [{}]", l.kind(), l.word(), w)).collect();
        out.push_str(&format!("{pad}   REPLY {} -- {}{}{}\n", r.name, r.class.word(), if lab.is_empty() { String::new() } else { format!("; {}", lab.join("; ")) }, if r.theirs.is_empty() { String::new() } else { format!("; against it from its side: {:?}", r.theirs.iter().map(|d| d.word()).collect::<Vec<_>>()) }));
        match &r.next { Some(nx) => render_node(nx, ind + 2, out), None => if matches!(r.class, Class::NotRead) { out.push_str(&format!("{pad}     (not continued: not read)\n")); } else { out.push_str(&format!("{pad}     (not continued: budget)\n")); } }
    }
}
