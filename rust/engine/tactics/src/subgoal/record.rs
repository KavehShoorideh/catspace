//! PLAN 79.102, THE STANDARD RECORD OF EACH FUNCTIONAL PIECE OF A DECISION (SYSTEM_SPEC 11 block "Every functional piece of a decision gives a standard output that can be printed", "THE SHELL, ONE DESIGN"; ledger rows 106, 96; piece: tactical reasoner, layer 4). Game-free: it names no object of a game (a step is a word the caller made from the places' names).
//! A MEASURE: no decision reads a record. A record is made only where the gathering switch of the shell is on (`Gathering::On`; `Limits::record` is the same switch given down to the pieces); off, nothing here is made.
//!
//! INTERFACE (what each takes, returns, who makes it, who calls).
//!   Every form has `to_json() -> Value` (the one set of names) and `words() -> String` (one line of words, every number with its unit).
//!   `WorthRecord { name, asked_of, counts, outcomes, score, gap }`      made by `shell::Worth::record` (the worth door), asked of a state: now, after a step, the end of a line.
//!   `ProposalRecord { goal, ours, near_own_moves, single_moves, gain, chance, key, read_as, asked_to, by }`   made by the proposer (`roots::Cx::proposal`, carried on `shell::Proposal::record`); `read_as` is set by the loop that takes the proposal.
//!   `SearchRecord { goal, asked_to, verdict, returned, tried }`   made by the searcher (`subgoal::searchers::first_proof::FirstProofSearcher::record_of`, shared by the kind by bounds, taken from it by `Searcher::take_record`); `tried` lists EVERY first step the reading met for the goal, with what became of it and why (`Tried`), not only the one returned. The stretch makes the `Tried` of the steps it read (`stretch.rs`, `DropStats::tried`); the searcher adds the outcomes the worst line leaves where its door holds them.
//!   `Tried { first_step, toward, became, why, worst, net, left, bounds, own_moves, positions_opened }`   PLAN 79.103: `bounds` (`shell::Bounds`, with the words of what each side rests on) where the searcher gives them; `Fate::Closed`: closed by the cut.
//!   PLAN 79.103: `SearchRecord` also says the searcher's KIND (`kind`), the positions of the stretch it opened (`opened`, with their keys in `opened_keys`, counted only for the print) and whether it answered from what the working memory kept (`from_kept`); `DecisionRecord` also counts the candidates and the readings of the other side made and skipped (`their_readings`, `their_skipped`).
//!   `DecisionRecord { candidates, chosen, next_best, stop, seconds }`   the candidates by the decider (`roots::ByOutcomes::choose`), the stop and the clock by the loop that owns them (`roots::decide_through`).
//!   `DecisionTrace { worth_now, proposals, searches, decision }`   the one value a decision gives when asked for it: `roots::Decision::trace` (Some only where gathering is on). Called by: the example driver `explain_print` (and nothing else).
use super::shell::{Bounds, Outcomes};
use cs_rep::serde_json::{json, Value};

/// A step said in words from the names of its two places.
pub fn step_name(places: &[String], step: (u16, u16)) -> String { format!("{}{}", places[step.0 as usize], places[step.1 as usize]) }

fn o3(o: &Option<Outcomes>) -> Value { match o { Some(o) => json!({"win": o.win, "draw": o.draw, "loss": o.loss, "score": o.score()}), None => Value::Null } }
fn o_words(o: &Option<Outcomes>) -> String { match o { Some(o) => format!("win {:.3} draw {:.3} loss {:.3} (score {:.3})", o.win, o.draw, o.loss, o.score()), None => "not had".into() } }
fn bounds_json(b: &Option<Bounds>) -> Value {
    match b {
        Some(b) => { let (l, m) = b.sound_from(); json!({"least_net": b.least_net, "least": o3(&Some(b.least)), "most": o3(&Some(b.most)), "met": b.met(), "ends_by_rules": b.ends_by_rules, "against_replies": b.against, "least_rests_on": l, "most_rests_on": m}) }
        None => Value::Null,
    }
}
/// The bounds in words: the net proven (the measure), the outcomes of the least (an estimate unless the rules end the game) and of the most.
pub fn bounds_words(b: &Option<Bounds>) -> String {
    match b {
        Some(b) => format!("least net {} ; least {} ; most {} ; {}", b.least_net.map(|n| n.to_string()).unwrap_or_else(|| "(the rules)".into()), o_words(&Some(b.least)), o_words(&Some(b.most)), if b.met() { "met" } else { "not met" }),
        None => "no bounds".into(),
    }
}
fn f_or(x: Option<f64>, dec: usize) -> String { x.map(|v| format!("{v:.dec$}")).unwrap_or_else(|| "-".into()) }

/// What the worth gave for one state, and what it read to give it.
#[derive(Debug, Clone, Default)]
pub struct WorthRecord { pub name: String, /** the state it was asked of, in words: the position now, after a step with the exchange played out, the end of a line the stretch proved */ pub asked_of: String, /** what it read of the state (the counts of each kind of unit, ours and theirs, for the table of units) */ pub counts: String, pub outcomes: Option<Outcomes>, pub score: Option<f64>, /** why it did not answer */ pub gap: Option<String> }

impl WorthRecord {
    pub fn to_json(&self) -> Value { json!({"worth": self.name, "asked_of": self.asked_of, "counts": self.counts, "outcomes": o3(&self.outcomes), "score": self.score, "gap": self.gap}) }
    pub fn words(&self) -> String { format!("worth {} of {}: read {}; {}{}", self.name, self.asked_of, if self.counts.is_empty() { "(not said)" } else { &self.counts }, o_words(&self.outcomes), self.gap.as_ref().map(|u| format!("; gap: {u}")).unwrap_or_default()) }
}

/// One proposal as the proposer made it.
#[derive(Debug, Clone, Default)]
pub struct ProposalRecord { pub goal: String, pub by: String, pub ours: bool, pub near_own_moves: u32, pub single_moves: u32, pub gain: Option<f64>, pub chance: Option<f64>, pub key: Option<f64>, /** the order it was read in (1 first); None: not read */ pub read_as: Option<usize>, /** the own moves it is asked to be read to (0: not read by a depth) */ pub asked_to: u32 }

impl ProposalRecord {
    pub fn to_json(&self) -> Value { json!({"goal": self.goal, "by": self.by, "ours": self.ours, "near_own_moves": self.near_own_moves, "single_moves": self.single_moves, "gain": self.gain, "chance": self.chance, "key": self.key, "read_as": self.read_as, "asked_to_own_moves": self.asked_to}) }
    pub fn words(&self) -> String { format!("{} of {} (by {}) | near {} own moves | {} single moves | gain {} | chance {} | key {} | {} | asked to {} own moves", self.goal, if self.ours { "ours" } else { "theirs" }, self.by, self.near_own_moves, self.single_moves, f_or(self.gain, 3), f_or(self.chance, 3), f_or(self.key, 4), self.read_as.map(|n| format!("read as {n}")).unwrap_or_else(|| "not read".into()), self.asked_to) }
}

/// What a searcher says of the goal it was asked: PROVEN (a way was had against every reply), REFUTED (every way was read and none had), UNREAD (nothing was read against the replies, or the reading was left), TOO FAR with the cause.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum SearchVerdict { Proven, Refuted, #[default] Unread, TooFar(String) }

impl SearchVerdict {
    pub fn word(&self) -> String { match self { SearchVerdict::Proven => "proven".into(), SearchVerdict::Refuted => "refuted".into(), SearchVerdict::Unread => "unread".into(), SearchVerdict::TooFar(why) => format!("too far: {why}") } }
}

/// What became of a first step the reading met.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fate { /** the line of the step was settled: forced against every reply */ Settled, /** PLAN 79.103: closed by the cut: a reply read leaves it a net no greater than the best proven so far */ Closed, /** the step was not read to its end: the rules or the stretch's own tests refused it */ Refused, /** a reply broke it */ Dead, #[default] /** the reading ended before it was settled */ NotRead }

impl Fate {
    pub fn word(self) -> &'static str { match self { Fate::Settled => "settled", Fate::Closed => "closed by the cut", Fate::Refused => "refused", Fate::Dead => "dead", Fate::NotRead => "not read" } }
}

/// ONE FIRST STEP the reading of a goal met: what became of it, why (the piece's own words: the reply that refutes it, the limit that ran out, "another step settled first"), what its worst line leaves (the net gain where the stretch is for a gain, the outcomes where the worth was asked of the end of the line), the own moves of its line and the positions the reading opened below it.
#[derive(Debug, Clone, Default)]
pub struct Tried { pub first_step: String, /** the picture (the place the stretch aims at) the step was met under */ pub toward: String, pub became: Fate, pub why: String, /** the worst line in words */ pub worst: String, /** the net gain of the worst line, in the given worth (None: not a stretch for a gain, or the line ends the game) */ pub net: Option<i64>, /** the outcomes the worst line leaves (the worth asked of the end of that line); None where the searcher did not ask */ pub left: Option<Outcomes>, /** PLAN 79.103: the bounds of the step where the searcher gives them */ pub bounds: Option<Bounds>, pub own_moves: Option<u32>, pub positions_opened: u64, /** whether it is the step the searcher returned to the decider */ pub returned: bool }

impl Tried {
    pub fn to_json(&self) -> Value { json!({"first_step": self.first_step, "toward": self.toward, "became": self.became.word(), "why": self.why, "worst": self.worst, "net_gain": self.net, "left": o3(&self.left), "bounds": bounds_json(&self.bounds), "own_moves": self.own_moves, "positions_opened": self.positions_opened, "returned": self.returned}) }
    pub fn words(&self) -> String { format!("{}{} toward {} | {} | worst: {}{} | {} own moves | {} positions opened | {}", self.first_step, if self.returned { " [RETURNED]" } else { "" }, if self.toward.is_empty() { "-" } else { &self.toward }, self.became.word(), self.worst, self.left.map(|l| format!(" ; left {}", o_words(&Some(l)))).unwrap_or_default(), self.own_moves.map(|n| n.to_string()).unwrap_or_else(|| "-".into()), self.positions_opened, self.why) }
}

/// What a searcher gave for one proposal.
#[derive(Debug, Clone, Default)]
pub struct SearchRecord { pub goal: String, pub asked_to: u32, pub verdict: SearchVerdict, /** the first step given to the decider (None: none) */ pub returned: Option<String>, pub tried: Vec<Tried>, /** PLAN 79.103: the kind of searcher that answered (`first_proof`, `by_bounds`) */ pub kind: String, /** the positions of the stretch this reading expanded (count; 0 where it answered from what was kept), and their keys (for the print of the positions several readings of one decision open) */ pub opened: u64, pub opened_keys: Vec<u64>, /** the reading was answered from the settled first steps kept in the working memory (no stretch was read) */ pub from_kept: bool, /** PLAN 79.106: the reading CONTINUED a reading kept of the same goal (`opened` is then the positions this turn opened) */ pub continued: bool, /** PLAN 79.112 (read-only; set by the kind `proof_number` for the end only; read by the sleep side's mining and by no decision): the stretch's tree as the arena holds it after the turn, every position opened and every step with its status */ pub stretch: Option<super::StretchTrace> }

impl SearchRecord {
    pub fn to_json(&self) -> Value { json!({"goal": self.goal, "asked_to_own_moves": self.asked_to, "verdict": self.verdict.word(), "returned": self.returned, "kind": self.kind, "opened": self.opened, "from_kept": self.from_kept, "continued": self.continued, "tried": self.tried.iter().map(Tried::to_json).collect::<Vec<_>>()}) }
    pub fn words(&self) -> String { format!("{} | by {} | asked to {} own moves | {} | returned {} | {} first step(s) tried", self.goal, self.kind, self.asked_to, self.verdict.word(), self.returned.clone().unwrap_or_else(|| "none".into()), self.tried.len()) }
}

/// PLAN 79.105: WHAT STOOD AGAINST A CANDIDATE STEP, as the door `against` answered (SYSTEM_SPEC 11 block "The other side is read by the same decision ...", (g)): the kind that read it, the other side's best step, the outcomes for the other side and for us (turned), the bound given down and whether it stopped the reading, and the inner decision's own trace.
#[derive(Debug, Clone, Default)]
pub struct AgainstRecord { pub kind: String, pub their_step: Option<String>, /** the outcomes for the other side its step leaves */ pub theirs: Option<Outcomes>, /** the same turned to our seat */ pub ours: Option<Outcomes>, /** the bound to beat given down (a score for the other side) */ pub to_beat: Option<f64>, pub stopped_by_bound: bool, pub trace: Option<Box<DecisionTrace>>, /** PLAN 79.111: the kind's own line about its reading (value, kind of bound, depth, table counts) */ pub reading: Option<String> }

impl AgainstRecord {
    pub fn to_json(&self) -> Value { json!({"kind": self.kind, "their_step": self.their_step, "their_outcomes": o3(&self.theirs), "our_outcomes": o3(&self.ours), "to_beat": self.to_beat, "stopped_by_bound": self.stopped_by_bound, "reading": self.reading, "trace": self.trace.as_ref().map(|t| t.to_json())}) }
    pub fn words(&self) -> String { format!("stands against it (by {}): their step {} | for them {} | for us, turned {} | bound to beat {}{}", self.kind, self.their_step.clone().unwrap_or_else(|| "none".into()), o_words(&self.theirs), o_words(&self.ours), f_or(self.to_beat, 3), if self.stopped_by_bound { " | STOPPED BY THE BOUND" } else { "" }) + &self.reading.as_ref().map(|r| format!(" | reading: {r}")).unwrap_or_default() }
}

/// One candidate step as the decider read it.
#[derive(Debug, Clone, Default)]
pub struct CandidateRecord { pub step: String, /** the goals of ours it serves (label, outlook) */ pub from_goals: Vec<String>, /** what the outcomes of the state it leaves were asked of: the end of the proven line, or after the step with the exchange played out */ pub left_asked_of: String, pub left: Option<Outcomes>, /** p: the chance our end is had through it; q: the chance their end is had after it, and whether their reading after it was made */ pub p: f64, pub q: f64, pub q_read: bool, /** the goals of theirs read after it */ pub their_goals: Vec<String>, pub outcomes: Option<Outcomes>, pub score: Option<f64>, /** PLAN 79.105: what stood against it (None: the door was not asked of it) */ pub against: Option<AgainstRecord> }

impl CandidateRecord {
    pub fn to_json(&self) -> Value { json!({"step": self.step, "from_goals": self.from_goals, "left_asked_of": self.left_asked_of, "left": o3(&self.left), "p": self.p, "q": self.q, "q_read": self.q_read, "their_goals": self.their_goals, "outcomes": o3(&self.outcomes), "score": self.score, "against": self.against.as_ref().map(|a| a.to_json())}) }
    pub fn words(&self) -> String { format!("{} | from {} | left ({}) {} | p {:.3} | q {:.3}{} | their goals {} | mixture {}", self.step, if self.from_goals.is_empty() { "-".to_string() } else { self.from_goals.join("; ") }, self.left_asked_of, o_words(&self.left), self.p, self.q, if self.q_read { "" } else { " (their end after it not read)" }, if self.their_goals.is_empty() { "-".to_string() } else { self.their_goals.join("; ") }, o_words(&self.outcomes)) }
}

/// What the decider gave: every candidate, the choice and the next best, why the reading stopped, the seconds.
#[derive(Debug, Clone, Default)]
pub struct DecisionRecord { pub candidates: Vec<CandidateRecord>, /** PLAN 79.103: the readings of the other side's goals after a candidate that were made, and those skipped because the candidate's `most` was below the best `least` standing (counts) */ pub their_readings: usize, pub their_skipped: usize, pub chosen: Option<String>, pub next_best: Option<String>, /** why the reading stopped: proven, nothing_left, clock */ pub stop: String, pub seconds: f64 }

impl DecisionRecord {
    pub fn to_json(&self) -> Value { json!({"candidates": self.candidates.iter().map(CandidateRecord::to_json).collect::<Vec<_>>(), "candidates_count": self.candidates.len(), "their_readings": self.their_readings, "their_skipped": self.their_skipped, "chosen": self.chosen, "next_best": self.next_best, "stop": self.stop, "seconds": self.seconds}) }
    pub fn words(&self) -> String { format!("chosen {} | next best {} | stop: {} | {:.2} s", self.chosen.clone().unwrap_or_else(|| "none".into()), self.next_best.clone().unwrap_or_else(|| "none".into()), self.stop, self.seconds) }
}

/// THE ONE VALUE A DECISION GIVES WHEN ASKED FOR IT.
#[derive(Debug, Clone, Default)]
pub struct DecisionTrace { pub worth_now: WorthRecord, pub proposals: Vec<ProposalRecord>, pub searches: Vec<SearchRecord>, pub decision: DecisionRecord }

impl DecisionTrace {
    pub fn to_json(&self) -> Value { json!({"worth_now": self.worth_now.to_json(), "proposals": self.proposals.iter().map(ProposalRecord::to_json).collect::<Vec<_>>(), "searches": self.searches.iter().map(SearchRecord::to_json).collect::<Vec<_>>(), "decision": self.decision.to_json()}) }
}
