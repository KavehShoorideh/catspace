//! PLAN 79.65 PART C, LAYER 4: THE NEED AS A GOAL OF THE SOUND READING (SYSTEM_SPEC 11 block "A need is the rows a frame still lacks", (iv); ledger rows 65, 50, 14; piece: the means-ends reading, the three answers of section 7's future channel: alive, threat now, left of). Game-free.
//!
//! INTERFACE (written before the body).
//!   `ask_need(&NeedAsk) -> NeedAnswer`
//!       takes the game, the board, the state, the need (part A), the side, `k` (the own moves arrival may use, part B), the budget in nodes and the depth in plies of the sound reading (`meansends::ask`), the judge, the history, and whether the ORDER of arrival is offered to the reading (`ordered`).
//!       does: arrival (part B) for each unmet row; then the unmet rows as ONE statement and the whole served statement, two goals asked together of `meansends::ask_ordered`, the first moves of the ways read first at the root. The ways enter only as that order.
//!       returns `NeedAnswer { verdict, cause, arrivals, joint, unmet, whole, nodes, order }` (`arrivals` per unmet row alone, `joint` for all of them at once: the verdict rests on the joint ways, as a need arrives only when all it lacks does) with the VERDICT one of three, each said with its cause, or a gap:
//!         `ByForce { line, plies }`            the reading REACHED the unmet rows (held after every reply within the depth): the line.
//!         `IfLeftAlone { way, stop, line }`    not reached by force, but a way exists with the other side passing (part B) and the reading names the reply that stops it (`stop`: the reply after which the rows bind no more; the line to the position where they bind); `stop` None
//!                                              when the reading names none (said in the cause). Where the reading's own answer is out of reach (no move of ours outlasts the replies), the stopping reply is read by part B again: the first reply to the way's first move after which arrival finds no way within the moves left.
//!         `CannotArrive { k, depth }`          no way within k own moves, and the reading read every line of the depth in full and neither reached nor touched the rows: a statement of those moves only.
//!         `Gap { why }`                        the budget cut the reading, or arrival was not said: a gap, NEVER counted as any of the three.
//!   `ask_need_both(...) -> (ordered, plain, same)`   the same need asked with the order and without it, and whether every answer read in full is the same (the kind of each answer and the plies): an order never changes an answer.
//!   Called by: the tests, the measure of 79.65 and the print script; the wake's door (part F) uses `arrive` and `Need` only.
use crate::arrival::{arrive, arrive_rows, Arrival, Roll, Said, Way};
use crate::ledger::Judge;
use crate::meansends::{ask_ordered, Answer, Goal, Question};
use crate::need::Need;
use crate::reach::NARROWED;
use cs_game::graph::Static;
use cs_game::placed::Placed;
use cs_game::{Game, Role};
use cs_rep::history::Seen;
use std::sync::Arc;

pub struct NeedAsk<'a, G: Game + Placed, J: Judge> {
    pub game: &'a G,
    pub board: &'a Static,
    pub state: &'a G::State,
    pub need: &'a Need,
    pub side: Role,
    pub k: u32,
    pub nodes: u64,
    pub depth: i32,
    pub judge: &'a J,
    pub history: Arc<Seen>,
    pub ordered: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    ByForce { line: Vec<String>, plies: i32 },
    IfLeftAlone { way: Option<Way>, stop: Option<String>, line: Vec<String> },
    CannotArrive { k: u32, depth: i32 },
    Gap { why: String },
}

impl Verdict {
    pub fn word(&self) -> &'static str { match self { Verdict::ByForce { .. } => "by_force", Verdict::IfLeftAlone { .. } => "if_left_alone", Verdict::CannotArrive { .. } => "cannot_arrive", Verdict::Gap { .. } => "gap" } }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NeedAnswer {
    pub verdict: Verdict,
    pub cause: String,
    /// arrival for each unmet row alone (part B), in the order of the rows
    pub arrivals: Vec<Arrival>,
    /// arrival for the unmet rows at once: the ways that make every one hold together (the ways the verdict and the order rest on first)
    pub joint: Arrival,
    pub unmet: Answer,
    pub whole: Answer,
    pub nodes: u64,
    /// the first moves offered to the reading first (empty when not ordered)
    pub order: Vec<String>,
}

/// The first reply of the other side, after the first move of `way`, from whose position arrival finds no way within the moves left for some unmet row (None: none does, or the way has no move). Part B again, not the sound reading.
fn stopping_reply<G: Game + Placed, J: Judge>(a: &NeedAsk<G, J>, way: &Way) -> Option<String> {
    let first = way.moves.first()?;
    let m = a.game.find_move(a.state, first)?;
    let s1 = a.game.apply(a.state, &m);
    for r in a.game.moves(&s1) {
        let s2 = a.game.apply(&s1, &r);
        if a.game.outcome(&s2).is_some() { continue; }
        let left = a.k.saturating_sub(1);
        if matches!(arrive_rows(a.game, a.board, &s2, a.side, &a.need.unmet, left, a.judge, Roll::any()).said, Said::NoWay) { return Some(a.game.move_name(&s1, &r)); }
    }
    None
}

/// The kind of an answer and its plies, for the comparison with and without the order.
pub fn shape(a: &Answer) -> (&'static str, i32) {
    match a { Answer::Reached(r) => ("reached", r.plies), Answer::Touched(t) => ("touched", t.plies), Answer::OutOfReach { depth } => ("out", *depth), Answer::NotSettled { .. } => ("unsettled", 0) }
}

/// THE NEED AS A GOAL (see the header).
pub fn ask_need<G: Game + Placed, J: Judge>(a: &NeedAsk<G, J>) -> NeedAnswer {
    let arrivals: Vec<Arrival> = a.need.unmet.iter().map(|row| arrive(a.game, a.board, a.state, a.side, row, a.k, a.judge, Roll::any())).collect();
    let joint = arrive_rows(a.game, a.board, a.state, a.side, &a.need.unmet, a.k, a.judge, Roll::any());
    let mut order: Vec<String> = vec![];
    for m in joint.first_moves() { if !order.contains(&m) { order.push(m); } }
    for ar in &arrivals { for m in ar.first_moves() { if !order.contains(&m) { order.push(m); } } }
    let offered: Vec<String> = if a.ordered { order.clone() } else { vec![] };
    let goals = [Goal::Holds(a.need.unmet_statement()), Goal::Holds(a.need.whole_statement())];
    let q = Question { game: a.game, board: a.board, state: a.state, judge: a.judge, side: a.side, goals: &goals, nodes: a.nodes, seconds: None, max_depth: a.depth, history: a.history.clone() };
    let r = ask_ordered(&q, NARROWED, &offered);
    let unmet = r.answers[0].clone();
    let whole = r.answers[1].clone();
    let best_way: Option<Way> = joint.ways().iter().filter(|w| !w.moves.is_empty()).min_by_key(|w| (w.price, w.moves.len())).cloned();
    let said_none = matches!(joint.said, Said::NotSaid(_));
    let has_way = best_way.is_some();
    let (verdict, cause) = match &unmet {
        Answer::Reached(l) => (Verdict::ByForce { line: l.line.clone(), plies: l.plies }, format!("the reading holds the unmet rows after every reply within {} plies; line {}", l.plies, l.line.join(" "))),
        Answer::Touched(t) => (Verdict::IfLeftAlone { way: best_way.clone(), stop: Some(t.reply.clone()), line: t.line.clone() },
                               format!("the rows bind after {} but the reply {} unbinds them; {}", t.line.join(" "), t.reply, if has_way { "a way exists with the other side passing" } else { "arrival names no way with the other side passing" })),
        Answer::OutOfReach { depth } => {
            if has_way {
                // the reading names no reply (the rows never bind after a move that outlasts the replies): the reply after which arrival, from the position it makes, finds no way within the moves left, by the first move of the cheapest way
                let stop = best_way.as_ref().and_then(|w| stopping_reply(a, w));
                let cause = match &stop {
                    Some(r) => format!("a way exists with the other side passing ({}); every line of {depth} plies read in full neither holds nor binds the rows after a move of ours that outlasts the replies; after its first move the reply {r} leaves arrival no way within {} own moves", best_way.as_ref().map(|w| w.moves.join(" ")).unwrap_or_default(), a.k.saturating_sub(1)),
                    None => format!("a way exists with the other side passing; every line of {depth} plies read in full neither holds nor binds the rows after a move of ours that outlasts the replies, and no reply of the other side to the way's first move leaves arrival without a way"),
                };
                (Verdict::IfLeftAlone { way: best_way.clone(), stop, line: vec![] }, cause)
            }
            else if said_none { (Verdict::Gap { why: "arrival not said (the game has no pass); the reading found the rows out of reach".into() }, "not said".into()) }
            else { (Verdict::CannotArrive { k: a.k, depth: *depth }, format!("no way within {} own moves with the other side passing, and every line of {} plies read in full neither holds nor binds the rows", a.k, depth)) }
        }
        Answer::NotSettled { depth, .. } => (Verdict::Gap { why: format!("the budget cut the reading at depth {depth}") }, "cut".into()),
    };
    NeedAnswer { verdict, cause, arrivals, joint, unmet, whole, nodes: r.nodes, order }
}

/// The same need asked with the order of arrival offered and without it: (ordered, plain, whether the kind and plies of every answer are the same where neither was cut).
pub fn ask_need_both<G: Game + Placed, J: Judge>(a: &NeedAsk<G, J>) -> (NeedAnswer, NeedAnswer, bool) {
    let with = ask_need(&NeedAsk { ordered: true, history: a.history.clone(), ..*a });
    let without = ask_need(&NeedAsk { ordered: false, history: a.history.clone(), ..*a });
    let cut = |x: &NeedAnswer| matches!(x.unmet, Answer::NotSettled { .. }) || matches!(x.whole, Answer::NotSettled { .. });
    let same = cut(&with) || cut(&without) || (shape(&with.unmet) == shape(&without.unmet) && shape(&with.whole) == shape(&without.whole));
    (with, without, same)
}
