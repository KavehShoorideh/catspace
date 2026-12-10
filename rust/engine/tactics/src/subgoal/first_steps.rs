//! PLAN 79.114, THE FIRST STEPS THE GOALS PROPOSE AT A POSITION, FOR A SIDE, WITH A BUDGET OF THEIR OWN, OUTSIDE THE DECISION'S LOOP (SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method", part "THE OTHER SIDE'S READING, THE FORM DECIDED", and section 12's open item of plan 79.111; ledger row 112; piece: tactical reasoner, layer 4).
//! WHY. The kind `againsts::negamax` needs the forcing moves of a position (what its quiescence reads). The only way to have them was a whole decision of the mover there (`roots::decide_through_assembly`): proposer, searcher, decider, and the question against each step. This is the lighter question: what do the goals propose, and what first step does the searcher settle for each, with no decider, no reading of the other side and no deepening.
//! INTERFACE (written before the body).
//!   TAKES  `first_steps_through_assembly(assembly, g, board, state, side, given, p, judge, worth, limits, budget, mem, stretch) -> FirstSteps`: the same arguments the decision takes, the assembly (the SAME proposer and searcher kinds, made by `Assembly::build`, the one maker: no second proposer), the `limits` of the caller, and the `FirstStepsBudget` (`own_moves`, set into `Limits::k`; `seconds`, the clock of this question).
//!   GIVES  `FirstSteps { steps, proposals, read, unread, seconds }`: `steps` is one `FirstStep { step, goal }` for each first step each proposal's way gave, IN THE PROPOSER'S ORDER (the order of `Proposer::top`, as the decision's agenda starts) and within a proposal in the order the searcher gave its ways; `goal` says the proposal (its maker, its aim, whose goal it is). `distinct()` is the first steps with the repeats removed. `proposals` the proposals there were, `read` how many were read, `unread` those the clock left, `seconds` what was spent.
//!   WHAT IT RUNS. `Proposer::top`, then for each proposal `Proposer::make` and `Searcher::search` once (never `search_until`: that is the decision's, plan 79.98), the `below` door handed to the searcher as the decision hands it. It runs NO decider (no `choose`, `stop`, `beaten`), asks NO `against` (the door is never called), follows NO `Searched::deeper` (no deepening: a goal that came back unread at its limit gives no step), sets nothing aside. A proposal whose searcher answer is `TooFar` or `Uncertain` gives no step.
//!   WHO CALLS. `againsts::negamax` (the forcing moves of a position). WHAT IT DOES NOT TOUCH. The decision's loop is not copied: what both need (the context) is `roots::Cx::new`, lifted out of the loop and used by both.
//!   THE MEMORY. It sets the side the working memory is kept for (`WorkingMemory::set_us`, as a decision does) and restores the side it had.
use crate::assembly::Assembly;
use crate::ledger::Judge;
use crate::limits::{Limits, FIRST_STEPS_OWN_MOVES, MOVE_SECONDS};
use crate::roots::{Cx, Doors, Given, Params, Seat};
use crate::subgoal::shell::{At, Found, Near, Proposal, TooFar, Worth};
use crate::subgoal::Stretching;
use cs_game::graph::Static;
use cs_game::placed::{Place, Placed};
use cs_game::{Game, Role};
use cs_rep::working::WorkingMemory;

/// The budget of one question of the first steps: the own moves a goal may take (set into `Limits::k`) and the seconds of the question. `FirstStepsBudget::given(seconds)` has the named default of own moves (`limits::FIRST_STEPS_OWN_MOVES`, not tuned).
#[derive(Debug, Clone, Copy)]
pub struct FirstStepsBudget { pub own_moves: u32, pub seconds: f64 }
impl FirstStepsBudget {
    /// The default own moves, with the seconds the caller gives (the seconds the move has left, for the kind that asks).
    pub fn given(seconds: f64) -> Self { FirstStepsBudget { own_moves: FIRST_STEPS_OWN_MOVES, seconds } }
}
impl Default for FirstStepsBudget { fn default() -> Self { FirstStepsBudget::given(MOVE_SECONDS) } }

/// One first step and the goal that proposed it.
#[derive(Debug, Clone, PartialEq)]
pub struct FirstStep { pub step: (Place, Place), pub goal: String, /** PLAN 79.115: the goals the proposal said once made (a copy; read by `subgoal::race`, nothing else) */ pub goals: Vec<crate::subgoal::Goal> }

/// The answer (see the head).
#[derive(Debug, Clone, Default)]
pub struct FirstSteps { pub steps: Vec<FirstStep>, pub proposals: usize, pub read: usize, pub unread: usize, pub seconds: f64 }
impl FirstSteps {
    /// The first steps with the repeats removed, in the order first given.
    pub fn distinct(&self) -> Vec<(Place, Place)> { let mut out: Vec<(Place, Place)> = vec![]; for s in &self.steps { if !out.contains(&s.step) { out.push(s.step); } } out }
}

fn goal_text<S>(x: &Proposal<'_, S>) -> String { format!("{} {:?} of {}", x.by, x.aim, if x.ours { "ours" } else { "theirs" }) }

/// THE QUESTION (see the head).
#[allow(clippy::too_many_arguments)]
pub fn first_steps_through_assembly<'p, G: Game + Placed, J: Judge>(assembly: &Assembly, g: &G, board: &Static, state: &G::State, side: Role, given: &Given, p: &Params, judge: &J, worth: &dyn Worth<G>, limits: Limits, budget: FirstStepsBudget, mem: &mut WorkingMemory, stretch: Option<&Stretching<'p, G::State>>) -> FirstSteps {
    let mut out = FirstSteps::default();
    let Some(seat) = Seat::new(g, board, state, side, given, p, judge) else { return out };
    let was = mem.us();
    mem.set_us(side);
    let now = worth.of(g, state, side).ok();
    let started = std::time::Instant::now();
    let until = if budget.seconds.is_finite() { Some(started + std::time::Duration::from_secs_f64(budget.seconds.max(0.0))) } else { None };
    let limits = Limits { k: budget.own_moves, move_seconds: budget.seconds, read_until: until, record: false, to_beat: None, against_all: false, ..limits };
    let priority = assembly.priority(worth.name());
    let aim = assembly.aim();
    let cx = Cx::new(g, board, state, side, given, p, judge, limits, &seat, stretch.is_some(), worth, now, &*priority, &*aim);
    let Doors { proposer, mut searcher, decider: _, setter: _ } = assembly.build(&cx, stretch, crate::subgoal::shell::Gathering::Off);
    let at = At { g, board, judge, state, side, left: limits.k };
    let listed: Vec<Proposal<'p, G::State>> = proposer.top(&at, &mut *mem);
    out.proposals = listed.len();
    for (i, proposal) in listed.into_iter().enumerate() {
        if until.is_some_and(|t| std::time::Instant::now() >= t) { out.unread = out.proposals - i; break; }
        let goal = goal_text(&proposal);
        let mut proposal = proposer.make(&at, &mut *mem, proposal);
        proposal.id = i;
        let goals: Vec<crate::subgoal::Goal> = proposal.goals().into_iter().cloned().collect();
        let below = |m: &mut WorkingMemory, x: &G::State| -> Vec<Proposal<'p, G::State>> { proposer.below(&at.at(x), m, &proposal, &TooFar { near: Near { moves: limits.k, read: false }, read_to: None, why: "asked with the goal: the arena reads the stretch in the same heap".into() }) };
        let searched = searcher.search(&at, mem, &proposal, &below, &limits);
        out.read += 1;
        if let Found::Options(ways) = &searched.found { for w in ways { out.steps.push(FirstStep { step: w.first, goal: goal.clone(), goals: goals.clone() }); } }
    }
    out.seconds = started.elapsed().as_secs_f64();
    if let Some(w) = was { mem.set_us(w); }
    out
}
