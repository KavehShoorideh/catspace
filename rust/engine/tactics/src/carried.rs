//! PLAN 79.66 PART B, LAYER 4: THE NEED CARRIES ITS FRAME, AND ITS ANSWER SAYS TWO THINGS APART (SYSTEM_SPEC 11 block "A first plain imagining, as a stand-in", (ii); ledger rows 66, 65; piece: the means-ends reading over frames). Game-free: it names no object of a game.
//!
//! INTERFACE (written before the body).
//!   `ask_need_carried(&NeedAsk, Option<&OutcomeKit>) -> Carried { answer, outcome, standing, reached }`
//!       takes what `needask::ask_need` takes and, where the need carries an outcome (`Need::rises`), the handle on layer 3 that `proof` asks it by (`OutcomeKit`: the readings, the name of the one to read, the budget in nodes of the question).
//!       returns `answer` (exactly `ask_need`'s: (1) the unmet rows come to hold after every reply, or if left alone, or cannot, or a gap), `standing` (the standing of the statement the need serves, as the record writes it, or "none"), and
//!       `outcome` (2): the outcome of the frame asked of the sound reading by `proof`'s goal FROM THE POSITION REACHED, apart from (1):
//!         `Follows { plies }`   the reading has risen by the amount within the plies of the frame, read in full, from the position reached;
//!         `DoesNot { depth }`   every line of that depth was read and none rises by it;
//!         `NotSettled`          the budget cut it: a gap, never counted either way;
//!         `NotAsked(why)`       the need carries no outcome, the reading is not given, or no position was reached (the rows cannot arrive, or the reading was cut).
//!       THE POSITION REACHED: for an answer by force, the end of its line; for one if left alone, the end of its way with the other side passing between the moves; if the asker is not to move there, the other side passes once (a game with no pass is asked as it stands).
//!       `reached` is the moves taken to it, in order. The outcome is asked of the reading and is never added to a value: it is said beside the rows, and an order of moves (rule 7) is all the wake takes from a need.
//!   Called by: the tests, the print script of 79.66 and its measure. The wake's door asks the rows only: the wake holds no readings of layer 3.
use crate::ledger::Judge;
use crate::needask::{ask_need, NeedAnswer, NeedAsk, Verdict};
use crate::proof::{fresh, Amounts, Fresh, Settings};
use cs_game::placed::Placed;
use cs_game::{Game, Role};
use cs_value::readings::Readings;

/// How the outcome is asked: the reading of layer 3 (by name) and the budget in nodes of the question.
pub struct OutcomeKit<'a, G: Game> { pub readings: &'a Readings<G>, pub name: &'a str, pub nodes: u64 }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutcomeSaid { Follows { plies: i32 }, DoesNot { depth: i32 }, NotSettled, NotAsked(String) }

impl OutcomeSaid {
    pub fn word(&self) -> &'static str { match self { OutcomeSaid::Follows { .. } => "follows", OutcomeSaid::DoesNot { .. } => "does_not", OutcomeSaid::NotSettled => "not_settled", OutcomeSaid::NotAsked(_) => "not_asked" } }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Carried { pub answer: NeedAnswer, pub outcome: OutcomeSaid, pub standing: String, pub reached: Vec<String> }

/// The position the moves lead to from `state`, by name in order; with `pass_between` the other side passes before each move of the asker that follows another.
fn replay<G: Game + Placed>(g: &G, state: &G::State, side: Role, names: &[String], pass_between: bool) -> Option<G::State> {
    let mut s = state.clone();
    for n in names {
        if pass_between && g.mover(&s) != Some(side) { s = g.pass(&s)?; }
        let m = g.find_move(&s, n)?;
        s = g.apply(&s, &m);
    }
    Some(s)
}

/// THE NEED WITH ITS FRAME (see the header).
pub fn ask_need_carried<G: Game + Placed, J: Judge>(a: &NeedAsk<G, J>, kit: Option<&OutcomeKit<G>>) -> Carried {
    let answer = ask_need(a);
    let standing = a.need.served.as_ref().map(|s| s.standing.to_json().to_string()).unwrap_or_else(|| "none".into());
    let (names, pass): (Vec<String>, bool) = match &answer.verdict {
        Verdict::ByForce { line, .. } => (line.clone(), false),
        Verdict::IfLeftAlone { way: Some(w), .. } => (w.moves.clone(), true),
        Verdict::IfLeftAlone { way: None, line, .. } => (line.clone(), false),
        _ => (vec![], false),
    };
    let said = |outcome: OutcomeSaid, reached: Vec<String>| Carried { answer: answer.clone(), outcome, standing: standing.clone(), reached };
    let Some(rises) = &a.need.rises else { return said(OutcomeSaid::NotAsked("the need carries no outcome".into()), names) };
    let Some(kit) = kit else { return said(OutcomeSaid::NotAsked("no reading is given".into()), names) };
    if matches!(answer.verdict, Verdict::CannotArrive { .. } | Verdict::Gap { .. }) { return said(OutcomeSaid::NotAsked("no position is reached: the rows cannot arrive, or the reading was cut".into()), vec![]); }
    let Some(mut s) = replay(a.game, a.state, a.side, &names, pass) else { return said(OutcomeSaid::NotAsked("the line did not replay".into()), names) };
    if a.game.mover(&s) != Some(a.side) { if let Some(p) = a.game.pass(&s) { s = p; } }
    let am = Amounts { readings: kit.readings, name: kit.name, side: a.side };
    let Some(root) = am.value(a.game, a.state) else { return said(OutcomeSaid::NotAsked("the reading cannot answer at the position".into()), names) };
    let st = Settings { game: a.game, board: a.board, state: &s, judge: a.judge, side: a.side, amounts: vec![rises.amount], root_value: root, read: kit.readings, name: kit.name, nodes: kit.nodes, tree_nodes: 0, max_depth: rises.plies, history: a.history.clone() };
    let outcome = match fresh(&st) { Fresh::Stood(p) => OutcomeSaid::Follows { plies: p }, Fresh::Wrong(d) => OutcomeSaid::DoesNot { depth: d }, Fresh::Gap => OutcomeSaid::NotSettled };
    said(outcome, names)
}
