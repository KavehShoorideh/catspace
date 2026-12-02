//! PLAN 79.08 C, THE DECISION LOG (SYSTEM_SPEC 7 "Calculation and estimate, decided together" points 3, 5 and 6: the wake hands the last layer, for each candidate move, what was calculated and the several estimates, and logs those inputs a decision; its inputs stay readable; piece: the wake).
//! ONE RECORD A DECISION, returned by `wake::decide` and written by the caller (this crate writes nothing to disk): for every candidate move at the root what was calculated (the search's value as the null window reads it, held equal or not, how its line ended, whether its own line was read and how it stood), the goal it serves
//! (it is a fix of) or answers (it answers a threat of theirs), and each estimate (the chance of the goal it serves from the table, the reasons' score of the move); with the goals, the threat rows, the named moves and the reason for the choice, all in WORDS (units as "owner kind place" in the game's own words, which the
//! game gave; nothing of any game is named here). This is the learned chooser's training data later; until then the fixed rule of rule.rs decides. Game-free.
//!
//! INTERFACE. `DecisionLog` (below) and `DecisionLog::to_json()`; built by `wake::decide`; read by the binding (`cs_engine`'s wake binding turns it into JSON) and by the tests.
use serde_json::{json, Value};

/// One candidate move at the root.
#[derive(Debug, Clone, Default)]
pub struct MoveLog {
    pub mv: String,
    /// the search's answer at the finished depth to "at least the best?" for this move (a null window), None where the clock stopped before it was asked
    pub value: Option<i64>,
    pub equal: bool,
    /// the table's best line from this move and how it ended (the search's own reading)
    pub line: Vec<String>, pub ended: String,
    /// named to the search (read first and in full) and, if its own line was read, how it stood: the verdict word and the net
    pub named: bool, pub own_read: Option<(String, i64, String)>,
    /// the goals this move is a fix of ("fix of <target> (<fact>)") and the threats of theirs it answers
    pub serves: Vec<String>, pub answers: Vec<String>,
    /// the chance of the best goal it serves, from the table (None: no table, or it serves none) and the reasons' score and how many reasons it carries (None: no reasons given)
    pub chance: Option<f64>, pub reasons_score: Option<f64>, pub reasons_carried: Option<usize>,
    /// PLAN 79.10 A: what their goals say after this move (None: not read; the clock did not reach it)
    pub their_after: Option<TheirAfterLog>,
}

/// PLAN 79.10 A: the other side's goals on the position after one move of ours, in words: the target at the top of their chain of the highest stake (None: no chain of theirs stands after the move), the things in the way of its nearest goal before (None: no such chain stood before) and after, the units the move took out of its way
/// and put in its way, the fixes of theirs named at that position (read first and in full), and the fact in one sentence. A fact about the move: it adds to no value.
#[derive(Debug, Clone, Default)]
pub struct TheirAfterLog { pub top: Option<String>, pub before: Option<usize>, pub after: usize, pub took_out: Vec<String>, pub put_in: Vec<String>, pub names: Vec<String>, pub said: String }

/// A goal in words, with what stops it, its fixes and its estimate.
#[derive(Debug, Clone, Default)]
pub struct GoalLog {
    pub side: String, pub target: String, pub source: String, pub depth: u8, pub parent: Option<String>, pub via: Option<String>, pub unmet: Vec<String>, pub stoppers: Vec<String>, pub fixes: Vec<(String, Vec<String>)>,
    pub in_the_way: usize, pub chance: Option<(f64, u32, String)>, pub chosen: bool, pub goal_unit: bool,
}

/// A row of the threat list in words.
#[derive(Debug, Clone, Default)]
pub struct RowLog { pub list: String, pub unit: String, pub class: String, pub verdict: String, pub net: Option<i64>, pub ended: String, pub line: Vec<String>, pub responses: Vec<(String, String, i64)>, pub carried: bool }

/// PLAN 79.65 PART F (SYSTEM_SPEC 11, a need): one need the door read in this decision, in words: its unmet rows, its answer (`by_force`, `if_left_alone`, `cannot_arrive`, `gap`, or `skipped`) with the cause, the first moves of its ways named to the search (read first), the nodes of the reading. A fact about the decision: it adds to no value.
#[derive(Debug, Clone, Default)]
pub struct NeedLog { pub id: String, pub side: String, pub unmet: Vec<String>, pub verdict: String, pub cause: String, pub named: Vec<String>, pub nodes: u64,
    /// PLAN 79.66 E: for a need or a frame the imagining made: the frame's id, its standing as the record writes it, the binding of its places (empty for a need given by the caller)
    pub frame: String, pub standing: String, pub binding: String }

/// PLAN 79.66 PART E (SYSTEM_SPEC 11, the plain imagining): what the imagining made at this decision and what the door read of it: the frames given, the needs made, the frames that hold now, the bindings that did not make a need, the matcher steps spent and whether the budget cut them, the needs asked and the needs the clock left unasked. Counts and seconds only; it adds to no value.
#[derive(Debug, Clone, Default)]
pub struct ImagineLog { pub frames: usize, pub made: usize, pub holds_now: usize, pub unbound: usize, pub elsewhere: usize, pub absent_false: usize, pub steps: u64, pub cut: bool, pub unread: usize, pub asked: usize, pub unasked_clock: usize, pub nodes: u64, pub seconds: f64,
    /// PLAN 79.66 addendum (strict door): needs with a way that stands where it ends; needs skipped before the reading because none does, by the cause of their first way (no way at all, a left-out row, the absent part, a price); needs asked whose answer was cannot_arrive and so named nothing
    pub passing: usize, pub skipped: usize, pub no_way: usize, pub fail_left_out: usize, pub fail_absent: usize, pub fail_price: usize, pub cannot_unnamed: usize }

/// The one record of a decision.
#[derive(Debug, Clone, Default)]
pub struct DecisionLog {
    pub moves: Vec<MoveLog>, pub chosen: Option<String>, pub why: String,
    pub chosen_goal: Option<GoalLog>, pub far_goal: Option<String>, pub their_threat: Option<String>,
    pub goals: Vec<GoalLog>, pub rows: Vec<RowLog>,
    pub named_mine: Vec<(String, String, i64, String)>, pub named_theirs: Vec<(String, String, i64, String)>, pub refuted: Vec<(String, bool, String)>, pub unlisted: Vec<(String, bool)>,
    /// what is missing and said so: a piece asked for with nothing to read (no table, no reasons, no learned seeds)
    pub notes: Vec<String>,
    /// PLAN 79.10 A: the moves of ours whose child position the clock did not reach (their goals after them were not read: a gap)
    pub after_not_asked: Vec<String>,
    /// PLAN 79.12 A: the equal reading kept the search's first move (None: the reading did not run: the game was decided, the clock cut it, or no move was first) and, where it did not, what its null-window reading was and by how much the best was above it (None: unknown)
    pub first_held: Option<bool>, pub first_lowered_by: Option<i64>,
    /// PLAN 79.12 A: the wall of each step of the decision (step, what it was, seconds), in the order they ran
    pub step_seconds: Vec<(u8, String, f64)>,
    /// PLAN 79.12 B: the last layer's rows (None: no chooser given)
    pub chooser: Option<ChooserLog>,
    /// PLAN 79.15 B (the wall kept): how the search's first move stood at the equal reading ("probe": its null-window answer was below the value; "verification": the probe held and the verification dropped it; None: not lowered), whether the moves held equal are held by their first reading only (the clock cut the verification),
    /// and what the set was made from ("as_before" | "verified" | "probe_only" | "highest_probe")
    pub first_lowered: Option<String>, pub equal_unverified: bool, pub equal_from: String,
    /// PLAN 79.15 A: the deepening's reads of the search (depth, finished, nodes, seconds), the last one the clock may have cut
    pub depth_reads: Vec<(i32, bool, u64, f64)>,
    /// PLAN 79.15 A: the diagnosis of a lowered first move (only where the measure asks for it: the piece `diag_first`; never in play)
    pub first_diag: Option<FirstDiag>,
    /// PLAN 79.16 A: the search's reading on of a failed first move (None: the first move was not asked again: it finished its depth and held, the switch is off, or the game was decided)
    pub failed_first: Option<FailedFirstLog>,
    /// PLAN 79.17 D: the held goal of the measure of progress in this decision (None: no goal given)
    pub measure: Option<MeasureLog>,
    /// PLAN 79.51 (SYSTEM_SPEC 7, future prediction; ledger row 50): the statements of the future channel read beside this decision (None: not asked). Read by nobody in the decision.
    pub future: Option<crate::future::FutureRead>,
    /// PLAN 79.65 PART F: the needs the door read (empty: the door was off, which is the default)
    pub needs: Vec<NeedLog>,
    /// PLAN 79.66 PART E: what the plain imagining made and the door read of it (None: no frames were given, the default)
    pub imagined: Option<ImagineLog>,
}

/// PLAN 79.17 D (SYSTEM_SPEC 7; ledger rows 13, 24): what the held goal did in one decision. `value_now` the term's value in the position, `held_before` the lowest value held before it, `reached` the event of ledger row 24 (the value is lower than held: a subgoal reached, logged with the position's key), `first` the first move of a line
/// within `d` of our moves after which the term is lower against every reply (None: none, or the clock cut the question), `moves` how many of our moves that line takes, `played_toward` whether that move was played (it is played only where the calculation holds it equal), `dropped` the cause the goal was dropped for in this decision.
#[derive(Debug, Clone, Default)]
pub struct MeasureLog { pub term: String, pub d: u32, pub value_now: Vec<i64>, pub held_before: Option<Vec<i64>>, pub held_after: Option<Vec<i64>>, pub reached: bool, pub key: u64, pub reached_total: u32, pub since: u32,
    pub first: Option<String>, pub moves: Option<u32>, pub game_end: bool, pub cut: bool, pub nodes: u64, pub seconds: f64, pub played_toward: bool, pub dropped: Option<String>, pub said: String,
    /// PLAN 79.18: the move named is a recovery (below the value now, not below the lowest held); the goal sleeps (the search holds the end of the game) and why; it was woken at this decision; the decisions in a row without a line within d; the totals of recoveries, times asleep and times woken
    pub recovery: bool, pub asleep: Option<String>, pub woke: bool, pub without_line: u32, pub recovered_total: u32, pub slept_total: u32, pub woken_total: u32 }

/// PLAN 79.16 A: the reading on of a first move that the clock stopped at depth `depth` (the answer of `from_depth` is the one asked about): the first move's null-window answer at `depth` (None: cut before it ended), the value it was asked to hold, how it ended ("first_held", "other_held", "all_failed", "cut"), what it cost and what it was allowed.
#[derive(Debug, Clone, Default)]
pub struct FailedFirstLog { pub from_depth: i32, pub depth: i32, pub first_value: Option<i64>, pub goal: i64, pub outcome: String, pub seconds: f64, pub nodes: u64, pub allowed: f64 }

/// PLAN 79.15 A (SYSTEM_SPEC 8 the wall; piece: the wake): WHY THE PROBE AND THE SEARCH DISAGREE about a first move, read after the decision: the first move's null-window answer and the search's value, whether the first move asked again with the late-move reduction and the null move off (a fresh table) holds the value
/// (None: the reading was cut), and its null-window answer at the next depths (the same value asked of a longer reading; the table kept).
#[derive(Debug, Clone, Default)]
pub struct FirstDiag { pub probe: i64, pub value: i64, pub unreduced_holds: Option<bool>, pub deeper: Vec<(i32, Option<i64>)> }

/// PLAN 79.12 B: what the last layer saw and did in one decision: the mode, the seed, the names of the inputs, the candidates (the moves held equal that the layer may pick among) with their rows and weighted sums, the move the rule would pick, the move played, the propensity of the move played.
#[derive(Debug, Clone, Default)]
pub struct ChooserLog { pub mode: String, pub seed: u64, pub inputs: Vec<String>, pub candidates: Vec<(String, Vec<f64>, f64)>, pub fixed_pick: Option<String>, pub played: Option<String>, pub propensity: f64, pub applied: bool }

fn kept(v: &[(String, String, i64, String)]) -> Value { json!(v.iter().map(|k| json!({"move": k.0, "verdict": k.1, "net": k.2, "ended": k.3})).collect::<Vec<_>>()) }

fn goal_json(x: &GoalLog) -> Value {
    json!({"side": x.side, "target": x.target, "source": x.source, "depth": x.depth, "parent": x.parent, "via": x.via, "unmet": x.unmet, "stoppers": x.stoppers,
           "fixes": x.fixes.iter().map(|f| json!({"kind": f.0, "moves": f.1})).collect::<Vec<_>>(), "in_the_way": x.in_the_way, "chance": x.chance.as_ref().map(|c| json!({"chance": c.0, "n": c.1, "source": c.2})), "chosen": x.chosen, "goal_unit": x.goal_unit})
}

fn measure_json(m: &MeasureLog) -> Value {
    let mut v = json!({"term": m.term, "d": m.d, "value_now": m.value_now, "held_before": m.held_before, "held_after": m.held_after, "reached": m.reached, "key": m.key.to_string(), "reached_total": m.reached_total, "since": m.since});
    let w = json!({"first": m.first, "moves": m.moves, "game_end": m.game_end, "cut": m.cut, "nodes": m.nodes, "seconds": m.seconds, "played_toward": m.played_toward, "dropped": m.dropped, "said": m.said, "recovery": m.recovery, "asleep": m.asleep, "woke": m.woke, "without_line": m.without_line, "recovered_total": m.recovered_total, "slept_total": m.slept_total, "woken_total": m.woken_total});
    if let (Some(a), Some(b)) = (v.as_object_mut(), w.as_object()) { for (k, x) in b { a.insert(k.clone(), x.clone()); } }
    v
}

impl DecisionLog {
    /// The record as JSON (words only): the caller writes it where it wants.
    pub fn to_json(&self) -> Value {
        let mut v = json!({
            "chosen": self.chosen, "why": self.why, "chosen_goal": self.chosen_goal.as_ref().map(goal_json), "far_goal": self.far_goal, "their_threat": self.their_threat,
            "moves": self.moves.iter().map(|m| json!({"move": m.mv, "value": m.value, "equal": m.equal, "line": m.line, "ended": m.ended, "named": m.named,
                "own_read": m.own_read.as_ref().map(|r| json!({"verdict": r.0, "net": r.1, "ended": r.2})), "serves": m.serves, "answers": m.answers, "chance": m.chance, "reasons_score": m.reasons_score, "reasons_carried": m.reasons_carried,
                "their_after": m.their_after.as_ref().map(|a| json!({"top": a.top, "before": a.before, "after": a.after, "took_out": a.took_out, "put_in": a.put_in, "names": a.names, "said": a.said}))})).collect::<Vec<_>>(),
            "goals": self.goals.iter().map(goal_json).collect::<Vec<_>>(),
            "rows": self.rows.iter().map(|r| json!({"list": r.list, "unit": r.unit, "class": r.class, "verdict": r.verdict, "net": r.net, "ended": r.ended, "line": r.line, "carried": r.carried,
                "responses": r.responses.iter().map(|x| json!({"move": x.0, "state": x.1, "net": x.2})).collect::<Vec<_>>()})).collect::<Vec<_>>(),
            "named_mine": kept(&self.named_mine), "named_theirs": kept(&self.named_theirs),
            "refuted": self.refuted.iter().map(|r| json!({"move": r.0, "theirs": r.1, "ended": r.2})).collect::<Vec<_>>(),
            "unlisted": self.unlisted.iter().map(|r| json!({"move": r.0, "theirs": r.1})).collect::<Vec<_>>(),
            "notes": self.notes, "after_not_asked": self.after_not_asked,
            "first_held": self.first_held, "first_lowered_by": self.first_lowered_by,
            "first_lowered": self.first_lowered, "equal_unverified": self.equal_unverified, "equal_from": self.equal_from,
            "depth_reads": self.depth_reads.iter().map(|x| json!({"depth": x.0, "finished": x.1, "nodes": x.2, "seconds": x.3})).collect::<Vec<_>>(),
            "first_diag": self.first_diag.as_ref().map(|d| json!({"probe": d.probe, "value": d.value, "unreduced_holds": d.unreduced_holds, "deeper": d.deeper.iter().map(|x| json!({"depth": x.0, "probe": x.1})).collect::<Vec<_>>()})),
            "failed_first": self.failed_first.as_ref().map(|f| json!({"from_depth": f.from_depth, "depth": f.depth, "first_value": f.first_value, "goal": f.goal, "outcome": f.outcome, "seconds": f.seconds, "nodes": f.nodes, "allowed": f.allowed})),
            "measure": self.measure.as_ref().map(measure_json),
            "step_seconds": self.step_seconds.iter().map(|x| json!({"step": x.0, "piece": x.1, "seconds": x.2})).collect::<Vec<_>>(),
            "chooser": self.chooser.as_ref().map(|c| json!({"mode": c.mode, "seed": c.seed, "inputs": c.inputs, "candidates": c.candidates.iter().map(|x| json!({"move": x.0, "row": x.1, "sum": x.2})).collect::<Vec<_>>(),
                "fixed_pick": c.fixed_pick, "played": c.played, "propensity": c.propensity, "applied": c.applied})),
        });
        if let Some(f) = &self.future { v["future"] = f.to_json(); }
        if !self.needs.is_empty() { v["needs"] = json!(self.needs.iter().map(|n| json!({"id": n.id, "side": n.side, "unmet": n.unmet, "verdict": n.verdict, "cause": n.cause, "named": n.named, "nodes": n.nodes, "frame": n.frame, "standing": n.standing, "binding": n.binding})).collect::<Vec<_>>()); }
        if let Some(i) = &self.imagined { v["imagined"] = json!({"frames": i.frames, "made": i.made, "holds_now": i.holds_now, "unbound": i.unbound, "elsewhere": i.elsewhere, "absent_false": i.absent_false, "steps": i.steps, "cut": i.cut, "unread": i.unread, "asked": i.asked, "unasked_clock": i.unasked_clock, "nodes": i.nodes, "seconds": i.seconds, "passing": i.passing, "skipped": i.skipped, "no_way": i.no_way, "fail_left_out": i.fail_left_out, "fail_absent": i.fail_absent, "fail_price": i.fail_price, "cannot_unnamed": i.cannot_unnamed}); }
        v
    }
}
