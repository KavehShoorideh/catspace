//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep": INTERFACE, REVISED AFTER TWO SWEEPS (iii) and (v), THE FRAMEWORK OF THE CHECKS, THE FRAMEWORK
//! REVISED 1 to 7, THE BUILD; ledger row 118; piece: the sleep). THE RUNNER. Builder D of PLAN 80.
//!
//! The only writer of the ledger and the only opener of a sealed set. It asks the checks of a profile and writes what they said. It knows no check by name,
//! nothing of any game, and reads no clock (`at` is handed in).
//!
//! THE INTERFACE (what it takes, what it returns, who calls it):
//!   `now_of(profile, choosing, measure, keys) -> Now`   the hashes as they are now: `checks` the (name, hash) of the profile's checks whose card is `Gating`, the
//!                                  keys of the choosing set and the measure, and `keys` as given. Read by whoever asks `Ledger::standing`.
//!   `judge(subject, kept, choosing, measure, profile, limits, ledger, at) -> Result<Verdict, String>`   called by the round of proposals of the sleep. BEFORE
//!                                  ANY CHECK IS ASKED it is an error, and nothing is asked, when the profile holds a retired check, or when `Ledger::admits`
//!                                  refuses the row's shape (two checks of one name; the key has a verdict standing on these terms: THE DECISION IS FINAL). Then
//!                                  the checks are asked in the profile's order with `Asked.stream = ledger.stream(choosing.key)`. An advisory answer is recorded
//!                                  and decides nothing. A gating failure refuses (the check, its reason, what it rules out) and a gating `NotDecided` leaves
//!                                  the verdict not decided; either way no later check is asked and each is recorded `NotAsked`. FAIL CLOSED: `Kept` only when
//!                                  every gating check passed; a profile with no gating check gives `NotDecided`. A waiver in force for (key, check) under the
//!                                  check's hash of now: the check is still asked; a failure or a gap is recorded and counts as a pass; A PASS LIFTS THE WAIVER:
//!                                  a `Row::Lifted` is appended (the check passed without the waiver) and the check's `Passed` answer is recorded. Exactly one
//!                                  `Row::Verdict` is appended, holding every check of the profile; an error of an append is returned.
//!   `ask_alone(subject, check, kept, choosing, measure, limits, ledger, at) -> Result<Outcome, String>`   one check asked of a key whose latest verdict is kept
//!                                  (a check added, mended or made gating since); one `Row::Asked` appended. Called by the reader of a kept thing whose
//!                                  standing names a check not asked. An error, asking nothing, when the check is retired or `Ledger::admits` refuses the row's
//!                                  shape.
//!   `waive(ledger, key, check, reason, rests_on, at) -> Result<(), String>`   one `Row::Waiver` (the ledger refuses an empty reason). Called by a person.
//!   `lift(ledger, key, check, reason, at) -> Result<(), String>`   one `Row::Lifted`, ending the waivers of (key, check) (the ledger refuses an empty reason, and a
//!                                  lift with no waiver of it in force by the rows). Called by a person, and by `judge` when a waived check passes.
//!   `audit(kept, sealed, measure, limits, ledger, at) -> Result<Score, String>`   THE ONLY OPENER OF A SEALED SET: the measure scores `kept` on its games with
//!                                  `limits.seed`, one `Row::Audit` (the sealed set's key, the measure's key, the kept keys, positions right, of how many) is
//!                                  appended before the score is returned. If the measure errs, or answers for other games or positions than the sealed set's,
//!                                  nothing is appended and the error is returned.
//!   `report(ledger, now) -> String`  a few plain lines for a person: rows by kind, verdicts by value, the waivers in force and those lifted, and each check's
//!                                  worth.
//!
//! ADMISSION IS THE LEDGER'S. `Ledger::admits` is the one statement of what `append` accepts; the runner decides no admission itself. It hands `admits` the shape
//! of the row it will write before asking any check, so that nothing is asked whose answer could not be written (why the answers not yet had do not matter to
//! admission is said at `verdict_row` and `asked_shape`).
//!
//! "A WAIVER IS AN ERROR ONCE THE CHECK WOULD PASS WITHOUT IT" (SYSTEM_SPEC 9, THE FRAMEWORK REVISED 3), in an append-only file: a stale waiver cannot be struck
//! out, and it cannot stay in force either. So when a waived check passes, `judge` writes a `Row::Lifted` that ends the waiver and goes on with the pass; from
//! that row on the waiver covers nothing, and a failure of that check later refuses as any failure does. A new waiver must be written for it to count again.
//!
//! THE KEYS A WAIVER MAY REST ON, IN `judge` (a choice of builder D, accepted 2026-12-14). A waiver is in force while its check gates under the same hash and every
//! key it rests on is valid now. `judge` is handed no list of the keys valid now, so it takes as valid: the subject's key, the keys the subject rests on, the keys
//! of what is kept, the choosing set's key and the measure's key.
use std::collections::BTreeSet;

use serde_json::Value;

use super::ledger::Ledger;
use super::limits::Limits;
use super::registry::profile_hash_of;
use super::{
    Answer, Asked, Candidate, Check, CheckAnswer, CheckCard, CheckState, Choosing, Measure, Now, Outcome, Profile, Row, Score, Sealed, Verdict,
};

// ------------------------------------------------------------------------------------------------------------------------------ the public surface

/// The hashes as they are now: the (name, hash) of the profile's gating checks, the keys of the choosing set and the measure, and the keys valid now as given.
pub fn now_of<P>(profile: &Profile<P>, choosing: &Choosing<P>, measure: &dyn Measure<P>, keys: Vec<String>) -> Now {
    now_from(&hashed(profile), &choosing.key, measure.key(), keys)
}

/// Judges one candidate under one profile and writes one verdict row (see the head of the file).
#[allow(clippy::too_many_arguments)]
pub fn judge<P>(
    subject: &dyn Candidate<P>,
    kept: &[&dyn Candidate<P>],
    choosing: &Choosing<P>,
    measure: &dyn Measure<P>,
    profile: &Profile<P>,
    limits: &Limits,
    ledger: &mut Ledger,
    at: &str,
) -> Result<Verdict, String> {
    let cards = sound(profile)?;
    let key = subject.key();
    let name = subject.name();
    let rests_on = subject.rests_on();
    let measure_key = measure.key();
    let terms = Terms { at, name: &name, key: &key, rests_on: &rests_on, profile, cards: &cards, choosing: &choosing.key, measure: &measure_key };

    // THE DECISION IS FINAL: the ledger is handed the shape of the row before any check is asked (see `verdict_row` for why the answers do not matter to it)
    let unasked: Vec<CheckAnswer> = cards.iter().map(|(card, hash)| answer_of(card, hash, Answer::NotAsked, Value::Null)).collect();
    let shape = verdict_row(&terms, Verdict::NotDecided { check: String::new(), why: "not asked yet".into() }, unasked);
    ledger.admits(&shape).map_err(|e| format!("{e}; no check was asked"))?;

    // the waivers in force for this key; a waiver rests on keys valid now: the subject, what it rests on, what is kept, the choosing set and the measure
    let mut valid: Vec<String> = vec![key.clone()];
    valid.extend(rests_on.iter().cloned());
    valid.extend(kept.iter().map(|k| k.key()));
    valid.push(choosing.key.clone());
    valid.push(measure_key.clone());
    let now = now_from(&cards, &choosing.key, measure_key.clone(), valid);
    let waived: BTreeSet<String> = ledger
        .waivers_in_force(&now)
        .into_iter()
        .filter_map(|row| match row {
            Row::Waiver { key: k, check, .. } if *k == key => Some(check.clone()),
            _ => None,
        })
        .collect();

    // what is kept never holds the subject itself; each check is handed its own stream
    let kept: Vec<&dyn Candidate<P>> = kept.iter().copied().filter(|k| k.key() != key).collect();
    let mut asked = Asked { kept: &kept, choosing, measure, stream: crate::gate::Stream::default(), limits };
    let mut answers: Vec<CheckAnswer> = Vec::with_capacity(cards.len());
    let mut decided: Option<Verdict> = None;
    for (check, (card, hash)) in profile.checks.iter().zip(&cards) {
        if decided.is_some() {
            answers.push(answer_of(card, hash, Answer::NotAsked, Value::Null));
            continue;
        }
        let gating = card.state == CheckState::Gating;
        let waiver = gating && waived.contains(card.name);
        asked.stream = ledger.stream_of(&choosing.key, card.name);
        match check.ask(subject, &asked) {
            Outcome::Passed { evidence } => {
                if waiver {
                    // the waiver would be an error from here on: it is lifted, and the pass stands as any pass
                    lift(ledger, &key, card.name, WAIVER_NOT_NEEDED, at)?;
                }
                answers.push(answer_of(card, hash, Answer::Passed, evidence));
            }
            Outcome::Failed { reason, rules_out, evidence } => {
                if gating && !waiver {
                    decided = Some(Verdict::Refused { check: card.name.to_string(), reason: reason.to_string(), rules_out });
                }
                answers.push(answer_of(card, hash, Answer::Failed(reason.to_string()), evidence));
            }
            Outcome::NotDecided { why, evidence } => {
                if gating && !waiver {
                    decided = Some(Verdict::NotDecided { check: card.name.to_string(), why: why.clone() });
                }
                answers.push(answer_of(card, hash, Answer::NotDecided(why), evidence));
            }
        }
    }
    // FAIL CLOSED: kept only when every gating check passed (or was waived), and there was one
    let verdict = match decided {
        Some(v) => v,
        None if cards.iter().any(|(card, _)| card.state == CheckState::Gating) => Verdict::Kept,
        None => Verdict::NotDecided {
            check: String::new(),
            why: format!("the profile {} holds no gating check: nothing is kept without one (fail closed)", profile.name),
        },
    };

    ledger.append(verdict_row(&terms, verdict.clone(), answers))?;
    Ok(verdict)
}

/// Asks one check alone of a key whose latest verdict is kept, and writes one asked row.
#[allow(clippy::too_many_arguments)]
pub fn ask_alone<P>(
    subject: &dyn Candidate<P>,
    check: &dyn Check<P>,
    kept: &[&dyn Candidate<P>],
    choosing: &Choosing<P>,
    measure: &dyn Measure<P>,
    limits: &Limits,
    ledger: &mut Ledger,
    at: &str,
) -> Result<Outcome, String> {
    let card = check.card();
    if card.state == CheckState::Retired {
        return Err(format!("the check {} is retired: a retired check is not asked", card.name));
    }
    let hash = card.hash();
    let key = subject.key();
    ledger.admits(&asked_shape(at, &key, &card, &hash)).map_err(|e| format!("{e}; the check was not asked"))?;
    let kept: Vec<&dyn Candidate<P>> = kept.iter().copied().filter(|k| k.key() != key).collect();
    let asked = Asked { kept: &kept, choosing, measure, stream: ledger.stream_of(&choosing.key, card.name), limits };
    let outcome = check.ask(subject, &asked);
    let (answer, evidence) = match &outcome {
        Outcome::Passed { evidence } => (Answer::Passed, evidence.clone()),
        Outcome::Failed { reason, evidence, .. } => (Answer::Failed(reason.to_string()), evidence.clone()),
        Outcome::NotDecided { why, evidence } => (Answer::NotDecided(why.clone()), evidence.clone()),
    };
    ledger.append(Row::Asked { at: at.to_string(), key, answer: answer_of(&card, &hash, answer, evidence) })?;
    Ok(outcome)
}

/// Waives one check for one key, with the reason and what the waiver rests on. The ledger refuses an empty reason.
pub fn waive(ledger: &mut Ledger, key: &str, check: &CheckCard, reason: &str, rests_on: Vec<String>, at: &str) -> Result<(), String> {
    ledger.append(Row::Waiver {
        at: at.to_string(),
        key: key.to_string(),
        check: check.name.to_string(),
        check_hash: check.hash(),
        reason: reason.to_string(),
        rests_on,
    })
}

/// Lifts the waivers of one check for one key, with the reason. The ledger refuses an empty reason, and a lift when no waiver of (key, check) is in force by the
/// rows (none written, or already lifted).
pub fn lift(ledger: &mut Ledger, key: &str, check: &str, reason: &str, at: &str) -> Result<(), String> {
    ledger.append(Row::Lifted { at: at.to_string(), key: key.to_string(), check: check.to_string(), reason: reason.to_string() })
}

/// Scores what is kept on a sealed set and writes one audit row before the score is handed back. The only opener of a sealed set.
pub fn audit<P>(kept: &[&dyn Candidate<P>], sealed: &Sealed<P>, measure: &dyn Measure<P>, limits: &Limits, ledger: &mut Ledger, at: &str) -> Result<Score, String> {
    let games = sealed.open();
    let score = measure.score(kept, games, limits.seed).map_err(|e| format!("audit on the sealed set {}: the measure failed: {e}", sealed.name()))?;
    // the score is of these games, in their order, position by position
    if score.by_game.len() != games.len() {
        return Err(format!("audit on the sealed set {}: the measure scored {} games of {}", sealed.name(), score.by_game.len(), games.len()));
    }
    for (game, scored) in games.iter().zip(&score.by_game) {
        if scored.game != game.id || scored.right.len() != game.positions.len() {
            return Err(format!(
                "audit on the sealed set {}: the measure answered for the game {} with {} positions where the set holds the game {} with {}",
                sealed.name(),
                scored.game,
                scored.right.len(),
                game.id,
                game.positions.len()
            ));
        }
    }
    let right = score.by_game.iter().map(|g| g.right.iter().filter(|r| **r).count() as u64).sum();
    let of = score.by_game.iter().map(|g| g.right.len() as u64).sum();
    ledger.append(Row::Audit {
        at: at.to_string(),
        sealed: sealed.key().to_string(),
        measure: measure.key(),
        kept: kept.iter().map(|k| k.key()).collect(),
        right,
        of,
    })?;
    Ok(score)
}

/// A few plain lines for a person: the rows by kind, the verdicts by value, the waivers in force now and the waivers lifted, and the worth of each check (from
/// the ledger, and every gating check of now the ledger has not seen), marked "never refused" where it has never failed.
pub fn report(ledger: &Ledger, now: &Now) -> String {
    let (mut verdicts, mut asked, mut waivers, mut lifted, mut audits) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut kept, mut refused, mut not_decided) = (0u64, 0u64, 0u64);
    for row in ledger.rows() {
        match row {
            Row::Verdict { verdict, .. } => {
                verdicts += 1;
                match verdict {
                    Verdict::Kept => kept += 1,
                    Verdict::Refused { .. } => refused += 1,
                    Verdict::NotDecided { .. } => not_decided += 1,
                }
            }
            Row::Asked { .. } => asked += 1,
            Row::Waiver { .. } => waivers += 1,
            Row::Lifted { .. } => lifted += 1,
            Row::Audit { .. } => audits += 1,
        }
    }
    let mut out = vec![
        format!("ledger: {} rows (verdict {verdicts}, asked alone {asked}, waiver {waivers}, lifted {lifted}, audit {audits})", ledger.rows().len()),
        format!("verdicts: kept {kept}, refused {refused}, not decided {not_decided}"),
        format!("waivers: in force {}, lifted {lifted}", ledger.waivers_in_force(now).len()),
    ];
    let worth = ledger.worth();
    for w in &worth {
        let mark = if w.ever_failed { "" } else { ", never refused" };
        out.push(format!("check {}: asked {}, failed {}, overturned {}{mark}", w.check, w.asked, w.failed, w.overturned));
    }
    for (check, _) in &now.checks {
        if !worth.iter().any(|w| &w.check == check) {
            out.push(format!("check {check}: asked 0, failed 0, overturned 0, never refused"));
        }
    }
    let mut text = out.join("\n");
    text.push('\n');
    text
}

// ------------------------------------------------------------------------------------------------------------------------------ private

/// Each check's card with its hash, in the profile's order.
fn hashed<P>(profile: &Profile<P>) -> Vec<(CheckCard, String)> {
    profile.checks.iter().map(|c| {
        let card = c.card();
        let hash = card.hash();
        (card, hash)
    }).collect()
}

/// `hashed`, refusing a profile that holds a retired check (two checks of one name are refused by `Ledger::admits`, the shape of the row naming one twice).
fn sound<P>(profile: &Profile<P>) -> Result<Vec<(CheckCard, String)>, String> {
    let cards = hashed(profile);
    if let Some((card, _)) = cards.iter().find(|(card, _)| card.state == CheckState::Retired) {
        return Err(format!("the profile {} holds the check {}, which is retired: a retired check is not asked; leave it out of the profile with its reason", profile.name, card.name));
    }
    Ok(cards)
}

/// The reason of a lift written by `judge`.
const WAIVER_NOT_NEEDED: &str = "the check passed without the waiver";

/// The terms of one judging: everything of its verdict row but the verdict and the answers.
struct Terms<'a, P> {
    at: &'a str,
    name: &'a str,
    key: &'a str,
    rests_on: &'a [String],
    profile: &'a Profile<P>,
    cards: &'a [(CheckCard, String)],
    choosing: &'a str,
    measure: &'a str,
}

/// THE VERDICT ROW of one judging, made in one place for its shape before asking and for the row written after, so that the two hold the same terms, check
/// names, hashes and states. WHY THE ANSWERS DO NOT MATTER TO ADMISSION: `Ledger::admits` reads of a new verdict row its key, choosing set, measure and
/// `rests_on`, and of each answer only the check's name, hash and state (to refuse a name given twice, and to compare hashes and the refusing check's state with
/// the verdict standing on the same terms); it reads no answer and no evidence. Of the verdict it reads only that a refusal names its check among the answers,
/// which a refusal made by `judge` always does. So the shape, every answer `NotAsked` and the verdict not decided, is admitted exactly when the row the checks
/// give is.
fn verdict_row<P>(terms: &Terms<P>, verdict: Verdict, answers: Vec<CheckAnswer>) -> Row {
    let names: Vec<&str> = terms.cards.iter().map(|(card, _)| card.name).collect();
    let cards: Vec<CheckCard> = terms.cards.iter().map(|(card, _)| *card).collect();
    Row::Verdict {
        at: terms.at.to_string(),
        name: terms.name.to_string(),
        key: terms.key.to_string(),
        rests_on: terms.rests_on.to_vec(),
        verdict,
        answers,
        profile: terms.profile.name.to_string(),
        profile_hash: profile_hash_of(terms.profile.name, &names, &cards),
        full: terms.profile.full,
        choosing: terms.choosing.to_string(),
        measure: terms.measure.to_string(),
    }
}

/// THE SHAPE OF AN ASKED ROW before the check is asked. WHY THE ANSWER NOT YET HAD DOES NOT MATTER TO ADMISSION: `Ledger::admits` reads of a new asked row its key,
/// the check's name and hash, and of the answer only that it is not `NotAsked`; the three answers a check can give (passed, failed, not decided) are admitted
/// alike. So the shape carries `NotDecided` in place of the answer, and is admitted exactly when the row the check gives is.
fn asked_shape(at: &str, key: &str, card: &CheckCard, hash: &str) -> Row {
    Row::Asked { at: at.to_string(), key: key.to_string(), answer: answer_of(card, hash, Answer::NotDecided("not asked yet".into()), Value::Null) }
}

fn now_from(cards: &[(CheckCard, String)], choosing: &str, measure: String, keys: Vec<String>) -> Now {
    Now {
        checks: cards.iter().filter(|(card, _)| card.state == CheckState::Gating).map(|(card, hash)| (card.name.to_string(), hash.clone())).collect(),
        choosing: choosing.to_string(),
        measure,
        keys,
    }
}

fn answer_of(card: &CheckCard, hash: &str, answer: Answer, evidence: Value) -> CheckAnswer {
    CheckAnswer { check: card.name.to_string(), check_hash: hash.to_string(), state: card.state, answer, evidence }
}

// ------------------------------------------------------------------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::json;

    use super::*;
    use crate::gate::{Cost, GameOf, GameScore, Reading, RulesOut, StandingNow, Stream};

    // ---------------------------------------------------------------------------------------------------------------------- made-up things

    /// A ledger file in the temporary folder, unique to one use, removed when dropped.
    struct Tmp(PathBuf);
    impl Tmp {
        fn new(tag: &str) -> Tmp {
            static N: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::SeqCst);
            let p = std::env::temp_dir().join(format!("cs_learn_gate_runner_{tag}_{}_{n}.jsonl", std::process::id()));
            let _ = std::fs::remove_file(&p);
            Tmp(p)
        }
        fn ledger(&self) -> Ledger { Ledger::open(&self.0).unwrap() }
    }
    impl Drop for Tmp {
        fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
    }

    /// A made-up candidate on positions that are numbers.
    struct Cand { key: &'static str, rests: Vec<&'static str> }
    impl Candidate<u32> for Cand {
        fn name(&self) -> String { format!("made-up {}", self.key) }
        fn key(&self) -> String { self.key.to_string() }
        fn rests_on(&self) -> Vec<String> { self.rests.iter().map(|s| s.to_string()).collect() }
        fn read(&self, position: &u32) -> Result<Reading, String> { Ok(Reading::Value(i64::from(position % 2))) }
    }
    fn cand(key: &'static str) -> Cand { Cand { key, rests: vec!["base"] } }

    /// A made-up measure: a position is right when it and the count kept are of one parity. `fails`: it errs.
    struct Meas { key: &'static str, fails: bool, short: bool }
    impl Measure<u32> for Meas {
        fn key(&self) -> String { self.key.to_string() }
        fn score(&self, kept: &[&dyn Candidate<u32>], games: &[GameOf<u32>], _seed: u64) -> Result<Score, String> {
            if self.fails { return Err("made-up failure of the measure".into()); }
            let mut by_game: Vec<GameScore> = games.iter().map(|g| GameScore {
                game: g.id.clone(),
                right: g.positions.iter().map(|p| (*p as usize + kept.len()) % 2 == 0).collect(),
            }).collect();
            if self.short { by_game.pop(); }
            Ok(Score { by_game })
        }
    }
    fn meas(key: &'static str) -> Meas { Meas { key, fails: false, short: false } }

    fn games(ids: &[(&str, &[u32])]) -> Vec<GameOf<u32>> {
        ids.iter().map(|(id, ps)| GameOf { id: id.to_string(), twin: None, positions: ps.to_vec() }).collect()
    }
    fn choosing(key: &str) -> Choosing<u32> { Choosing { name: format!("set {key}"), key: key.to_string(), games: games(&[("g1", &[1, 2, 3]), ("g2", &[4, 5])]) } }

    #[derive(Clone, Copy)]
    enum Says { Pass, Fail(&'static str, RulesOut), Undecided(&'static str) }

    /// A made-up check: it says what it is told, counts how often it is asked, and keeps each stream it is handed.
    struct Made { card: CheckCard, says: Says, calls: Rc<Cell<u32>>, streams: Rc<RefCell<Vec<Stream>>> }
    impl Check<u32> for Made {
        fn card(&self) -> CheckCard { self.card }
        fn ask(&self, subject: &dyn Candidate<u32>, asked: &Asked<u32>) -> Outcome {
            self.calls.set(self.calls.get() + 1);
            self.streams.borrow_mut().push(asked.stream);
            let read = asked.choosing.games.iter().flat_map(|g| &g.positions).filter(|p| subject.read(p).is_ok()).count();
            match self.says {
                Says::Pass => Outcome::Passed { evidence: json!({ "read": read }) },
                Says::Fail(reason, rules_out) => Outcome::Failed { reason, rules_out, evidence: json!({ "made_up_marker": 7 }) },
                Says::Undecided(why) => Outcome::NotDecided { why: why.to_string(), evidence: json!({ "too_few": true }) },
            }
        }
    }
    fn card(name: &'static str, state: CheckState) -> CheckCard {
        CheckCard { name, guards: "a made-up failure", source: "made up for a test", reasons: &["made_up_reason"], cost: Cost::Cheap, state, why_state: "made up", src: "text" }
    }
    fn made(name: &'static str, state: CheckState, says: Says) -> Made {
        Made { card: card(name, state), says, calls: Rc::new(Cell::new(0)), streams: Rc::new(RefCell::new(vec![])) }
    }
    fn gating(name: &'static str, says: Says) -> Made { made(name, CheckState::Gating, says) }
    fn advisory(name: &'static str, says: Says) -> Made { made(name, CheckState::Advisory, says) }
    fn calls(m: &Made) -> Rc<Cell<u32>> { m.calls.clone() }

    fn profile(checks: Vec<Made>) -> Profile<u32> {
        Profile { name: "made_up", checks: checks.into_iter().map(|c| Box::new(c) as Box<dyn Check<u32>>).collect(), left_out: vec![], full: true }
    }

    /// Judges `subject` with nothing kept under the default limits.
    fn judge_one(subject: &Cand, ch: &Choosing<u32>, m: &Meas, p: &Profile<u32>, l: &mut Ledger, at: &str) -> Result<Verdict, String> {
        judge(subject, &[], ch, m, p, &Limits::default(), l, at)
    }

    fn last_answers(l: &Ledger) -> Vec<(String, Answer)> {
        match l.rows().last() {
            Some(Row::Verdict { answers, .. }) => answers.iter().map(|a| (a.check.clone(), a.answer.clone())).collect(),
            other => panic!("the last row is no verdict: {other:?}"),
        }
    }
    fn pair(check: &str, answer: Answer) -> (String, Answer) { (check.to_string(), answer) }

    // ---------------------------------------------------------------------------------------------------------------------- judge

    #[test]
    fn kept_only_when_every_gating_check_passes() {
        let t = Tmp::new("kept");
        let mut l = t.ledger();
        let p = profile(vec![gating("a", Says::Pass), advisory("b", Says::Pass), gating("c", Says::Pass)]);
        assert_eq!(judge_one(&cand("k"), &choosing("A"), &meas("M"), &p, &mut l, "t1"), Ok(Verdict::Kept));
        assert_eq!(last_answers(&l), vec![pair("a", Answer::Passed), pair("b", Answer::Passed), pair("c", Answer::Passed)]);
        let Some(Row::Verdict { name, key, rests_on, profile: pr, full, choosing: c, measure, at, answers, .. }) = l.rows().last() else { panic!() };
        assert_eq!((name.as_str(), key.as_str(), rests_on.clone(), pr.as_str(), *full, c.as_str(), measure.as_str(), at.as_str()),
                   ("made-up k", "k", vec!["base".to_string()], "made_up", true, "A", "M", "t1"));
        assert_eq!(answers[0].evidence, json!({ "read": 5 }), "the evidence is kept as the check gave it");
        assert_eq!(answers[1].state, CheckState::Advisory);
        // one gating check failing among passes is no keep
        let p2 = profile(vec![gating("a", Says::Pass), gating("c", Says::Fail("made_up_reason", RulesOut::Nothing))]);
        assert!(matches!(judge_one(&cand("j"), &choosing("A"), &meas("M"), &p2, &mut l, "t2"), Ok(Verdict::Refused { .. })));
    }

    #[test]
    fn a_gating_failure_refuses_with_its_reason_and_asks_nothing_after() {
        let t = Tmp::new("refused");
        let mut l = t.ledger();
        let (a, b, c, d) = (gating("a", Says::Pass), gating("b", Says::Fail("degenerate", RulesOut::Narrower)), gating("c", Says::Pass), advisory("d", Says::Pass));
        let (ca, cb, cc, cd) = (calls(&a), calls(&b), calls(&c), calls(&d));
        let p = profile(vec![a, b, c, d]);
        let v = judge_one(&cand("k"), &choosing("A"), &meas("M"), &p, &mut l, "t1").unwrap();
        assert_eq!(v, Verdict::Refused { check: "b".into(), reason: "degenerate".into(), rules_out: RulesOut::Narrower });
        assert_eq!((ca.get(), cb.get(), cc.get(), cd.get()), (1, 1, 0, 0), "no check after the refusal is called, advisory or gating");
        assert_eq!(last_answers(&l), vec![pair("a", Answer::Passed), pair("b", Answer::Failed("degenerate".into())), pair("c", Answer::NotAsked), pair("d", Answer::NotAsked)]);
        let Some(Row::Verdict { verdict, .. }) = l.rows().last() else { panic!() };
        assert_eq!(verdict, &v, "the row holds the verdict returned");
    }

    #[test]
    fn a_gating_not_decided_leaves_the_verdict_not_decided() {
        let t = Tmp::new("undecided");
        let mut l = t.ledger();
        let (a, b) = (gating("a", Says::Undecided("too few games")), gating("b", Says::Pass));
        let cb = calls(&b);
        let p = profile(vec![a, b]);
        assert_eq!(judge_one(&cand("k"), &choosing("A"), &meas("M"), &p, &mut l, "t1"), Ok(Verdict::NotDecided { check: "a".into(), why: "too few games".into() }));
        assert_eq!(cb.get(), 0);
        assert_eq!(last_answers(&l), vec![pair("a", Answer::NotDecided("too few games".into())), pair("b", Answer::NotAsked)]);
    }

    #[test]
    fn an_advisory_failure_or_gap_changes_nothing_and_is_recorded() {
        let t = Tmp::new("advisory");
        let mut l = t.ledger();
        let (a, b, c) = (advisory("a", Says::Fail("degenerate", RulesOut::Wider)), advisory("b", Says::Undecided("nothing to compare")), gating("c", Says::Pass));
        let cc = calls(&c);
        let p = profile(vec![a, b, c]);
        assert_eq!(judge_one(&cand("k"), &choosing("A"), &meas("M"), &p, &mut l, "t1"), Ok(Verdict::Kept));
        assert_eq!(cc.get(), 1, "the gating check after them is asked");
        assert_eq!(last_answers(&l), vec![pair("a", Answer::Failed("degenerate".into())), pair("b", Answer::NotDecided("nothing to compare".into())), pair("c", Answer::Passed)]);
        let Some(Row::Verdict { answers, .. }) = l.rows().last() else { panic!() };
        assert_eq!(answers[0].evidence, json!({ "made_up_marker": 7 }));
        assert_eq!(answers[1].evidence, json!({ "too_few": true }));
    }

    #[test]
    fn a_profile_with_no_gating_check_keeps_nothing() {
        let t = Tmp::new("no_gating");
        let mut l = t.ledger();
        let a = advisory("a", Says::Pass);
        let ca = calls(&a);
        let v = judge_one(&cand("k"), &choosing("A"), &meas("M"), &profile(vec![a]), &mut l, "t1").unwrap();
        let Verdict::NotDecided { why, .. } = &v else { panic!("{v:?}") };
        assert!(why.contains("no gating check"), "{why}");
        assert_eq!(ca.get(), 1, "the advisory check is still asked and recorded");
        assert_eq!(last_answers(&l), vec![pair("a", Answer::Passed)]);
        let v = judge_one(&cand("j"), &choosing("A"), &meas("M"), &profile(vec![]), &mut l, "t2").unwrap();
        assert!(matches!(v, Verdict::NotDecided { .. }), "an empty profile keeps nothing");
        assert_eq!(l.rows().len(), 2);
    }

    #[test]
    fn a_profile_with_a_retired_check_or_a_name_twice_is_an_error_and_asks_nothing() {
        let t = Tmp::new("unsound");
        let mut l = t.ledger();
        let (a, r) = (gating("a", Says::Pass), made("r", CheckState::Retired, Says::Pass));
        let (ca, cr) = (calls(&a), calls(&r));
        let e = judge_one(&cand("k"), &choosing("A"), &meas("M"), &profile(vec![a, r]), &mut l, "t1").unwrap_err();
        assert!(e.contains("retired"), "{e}");
        let (a2, a3) = (gating("a", Says::Pass), advisory("a", Says::Pass));
        let (c2, c3) = (calls(&a2), calls(&a3));
        let e = judge_one(&cand("k"), &choosing("A"), &meas("M"), &profile(vec![a2, a3]), &mut l, "t1").unwrap_err();
        assert!(e.contains("names the check a twice") && e.contains("no check was asked"), "{e}");
        assert_eq!((ca.get(), cr.get(), c2.get(), c3.get()), (0, 0, 0, 0));
        assert!(l.rows().is_empty());
    }

    #[test]
    fn judging_again_under_the_same_terms_is_an_error_and_no_check_is_called() {
        let t = Tmp::new("final");
        let mut l = t.ledger();
        let a = gating("a", Says::Pass);
        let ca = calls(&a);
        let p = profile(vec![a]);
        judge_one(&cand("k"), &choosing("A"), &meas("M"), &p, &mut l, "t1").unwrap();
        let e = judge_one(&cand("k"), &choosing("A"), &meas("M"), &p, &mut l, "t2").unwrap_err();
        assert!(e.contains("the decision is final") && e.contains("kept at t1"), "{e}");
        assert_eq!((ca.get(), l.rows().len()), (1, 1));
        // a refusal is final too
        let b = gating("b", Says::Fail("made_up_reason", RulesOut::Nothing));
        let cb = calls(&b);
        let q = profile(vec![b]);
        judge_one(&cand("r"), &choosing("A"), &meas("M"), &q, &mut l, "t3").unwrap();
        assert!(judge_one(&cand("r"), &choosing("A"), &meas("M"), &q, &mut l, "t4").unwrap_err().contains("refused at t3"));
        assert_eq!((cb.get(), l.rows().len()), (1, 2));
        // judging on another set between does not open the first again
        judge_one(&cand("k"), &choosing("B"), &meas("M"), &p, &mut l, "t5").unwrap();
        assert!(judge_one(&cand("k"), &choosing("A"), &meas("M"), &p, &mut l, "t6").is_err());
        assert_eq!((ca.get(), l.rows().len()), (2, 3));
    }

    #[test]
    fn judging_again_after_the_measure_changes_is_allowed() {
        let t = Tmp::new("measure");
        let mut l = t.ledger();
        let a = gating("a", Says::Pass);
        let ca = calls(&a);
        let p = profile(vec![a]);
        judge_one(&cand("k"), &choosing("A"), &meas("M1"), &p, &mut l, "t1").unwrap();
        assert_eq!(judge_one(&cand("k"), &choosing("A"), &meas("M2"), &p, &mut l, "t2"), Ok(Verdict::Kept));
        assert_eq!((ca.get(), l.rows().len()), (2, 2));
        // and after a mended check
        let mended = Made { card: CheckCard { src: "text, mended", ..card("a", CheckState::Gating) }, ..gating("a", Says::Pass) };
        assert_eq!(judge_one(&cand("k"), &choosing("A"), &meas("M2"), &profile(vec![mended]), &mut l, "t3"), Ok(Verdict::Kept));
        assert_eq!(l.rows().len(), 3);
    }

    #[test]
    fn the_stream_handed_to_a_check_counts_its_own_earlier_answers_on_its_choosing_set() {
        let t = Tmp::new("stream");
        let mut l = t.ledger();
        let seen = gating("seen", Says::Pass);
        let (streams, cs) = (seen.streams.clone(), calls(&seen));
        let p = profile(vec![seen]);
        let refusing = profile(vec![gating("x", Says::Fail("made_up_reason", RulesOut::Nothing))]);
        judge_one(&cand("c1"), &choosing("A"), &meas("M"), &p, &mut l, "t1").unwrap();
        judge_one(&cand("c2"), &choosing("A"), &meas("M"), &refusing, &mut l, "t2").unwrap();
        judge_one(&cand("c3"), &choosing("B"), &meas("M"), &p, &mut l, "t3").unwrap();
        judge_one(&cand("c4"), &choosing("A"), &meas("M"), &p, &mut l, "t4").unwrap();
        assert_eq!(cs.get(), 3);
        assert_eq!(*streams.borrow(), vec![Stream { judged: 0, kept: 0 }, Stream { judged: 0, kept: 0 }, Stream { judged: 1, kept: 1 }]); // the verdict of a profile that never asked it (c2) takes no place of its stream
    }

    #[test]
    fn one_row_per_call_of_judge_and_an_error_of_the_append_is_returned() {
        let t = Tmp::new("one_row");
        let mut l = t.ledger();
        let p = profile(vec![gating("a", Says::Pass), advisory("b", Says::Fail("made_up_reason", RulesOut::Nothing))]);
        for (i, k) in ["k1", "k2", "k3"].into_iter().enumerate() {
            judge_one(&cand(k), &choosing("A"), &meas("M"), &p, &mut l, "t").unwrap();
            assert_eq!(l.rows().len(), i + 1);
            assert!(matches!(l.rows()[i], Row::Verdict { .. }));
        }
        assert!(judge_one(&cand("k1"), &choosing("A"), &meas("M"), &p, &mut l, "t").is_err());
        assert_eq!(l.rows().len(), 3, "a refused call writes nothing");
        // a second writer: the append refuses and its error is returned
        let mut stale = t.ledger();
        judge_one(&cand("k4"), &choosing("A"), &meas("M"), &p, &mut l, "t").unwrap();
        let e = judge_one(&cand("k5"), &choosing("A"), &meas("M"), &p, &mut stale, "t").unwrap_err();
        assert!(e.contains("another writer"), "{e}");
        assert_eq!(t.ledger().rows().len(), 4);
    }

    #[test]
    fn the_rows_profile_hash_is_the_registrys() {
        let t = Tmp::new("hash");
        let mut l = t.ledger();
        let (a, b) = (gating("a", Says::Pass), advisory("b", Says::Pass));
        let cards = [a.card, CheckCard { src: "text of b", ..b.card }];
        let b = Made { card: cards[1], ..b };
        let p = Profile { full: false, ..profile(vec![a, b]) };
        judge_one(&cand("k"), &choosing("A"), &meas("M"), &p, &mut l, "t1").unwrap();
        let Some(Row::Verdict { profile_hash, full, answers, .. }) = l.rows().last() else { panic!() };
        assert_eq!(profile_hash, &profile_hash_of("made_up", &["a", "b"], &cards));
        assert_ne!(profile_hash, &profile_hash_of("made_up", &["b", "a"], &cards));
        assert!(!full);
        assert_eq!(answers[1].check_hash, cards[1].hash(), "each answer carries its check's own hash");
    }

    // ---------------------------------------------------------------------------------------------------------------------- waivers

    #[test]
    fn a_waiver_in_force_covers_a_failing_or_undecided_gating_check() {
        let t = Tmp::new("waiver");
        let mut l = t.ledger();
        let (a, b, c) = (gating("a", Says::Pass), gating("b", Says::Fail("made_up_reason", RulesOut::Nothing)), gating("c", Says::Undecided("too few games")));
        let (cards, cb, cc) = ([a.card, b.card, c.card], calls(&b), calls(&c));
        assert!(waive(&mut l, "k", &cards[1], "  ", vec![], "t0").unwrap_err().contains("reason"));
        assert!(l.rows().is_empty(), "an empty reason writes nothing");
        waive(&mut l, "k", &cards[1], "judged by hand", vec!["base".into()], "t0").unwrap();
        waive(&mut l, "k", &cards[2], "judged by hand", vec!["base".into()], "t0").unwrap();
        let p = profile(vec![a, b, c]);
        assert_eq!(judge_one(&cand("k"), &choosing("A"), &meas("M"), &p, &mut l, "t1"), Ok(Verdict::Kept));
        assert_eq!((cb.get(), cc.get()), (1, 1), "a waived check is still asked");
        assert_eq!(last_answers(&l), vec![pair("a", Answer::Passed), pair("b", Answer::Failed("made_up_reason".into())), pair("c", Answer::NotDecided("too few games".into()))]);
        let now = now_of(&p, &choosing("A"), &meas("M"), vec!["base".into()]);
        assert_eq!(l.standing("k", &now), StandingNow::Kept { full: true, not_asked: vec![] });
        // a waiver for another key, or one resting on a key not valid now, covers nothing
        waive(&mut l, "j", &cards[1], "judged by hand", vec!["gone".into()], "t2").unwrap();
        assert!(matches!(judge_one(&cand("j"), &choosing("A"), &meas("M"), &p, &mut l, "t3"), Ok(Verdict::Refused { .. })));
        assert!(matches!(judge_one(&cand("i"), &choosing("A"), &meas("M"), &p, &mut l, "t4"), Ok(Verdict::Refused { .. })));
    }

    #[test]
    fn a_waived_check_that_passes_lifts_its_waiver_and_the_pass_stands() {
        let t = Tmp::new("waiver_passes");
        let mut l = t.ledger();
        let (a, b) = (gating("a", Says::Pass), gating("b", Says::Pass));
        let (cb, card_b) = (calls(&b), b.card);
        waive(&mut l, "k", &card_b, "judged by hand", vec!["base".into()], "t0").unwrap();
        let p = profile(vec![a, b]);
        assert_eq!(judge_one(&cand("k"), &choosing("A"), &meas("M"), &p, &mut l, "t1"), Ok(Verdict::Kept));
        assert_eq!(cb.get(), 1, "the waived check was asked");
        assert_eq!(l.rows().len(), 3, "the waiver, its lifting, the verdict");
        assert_eq!(l.rows()[1], Row::Lifted { at: "t1".into(), key: "k".into(), check: "b".into(), reason: WAIVER_NOT_NEEDED.into() });
        assert_eq!(last_answers(&l), vec![pair("a", Answer::Passed), pair("b", Answer::Passed)]);
        let now = now_of(&p, &choosing("A"), &meas("M"), vec!["base".into()]);
        assert!(l.waivers_in_force(&now).is_empty(), "the stale waiver is not in force");
        // from the lift on, a failure of that check refuses as any failure does
        let failing = profile(vec![gating("a", Says::Pass), gating("b", Says::Fail("made_up_reason", RulesOut::Nothing))]);
        assert!(matches!(judge_one(&cand("k"), &choosing("A"), &meas("M2"), &failing, &mut l, "t2"), Ok(Verdict::Refused { check, .. }) if check == "b"));
        // a person may lift a waiver too; the ledger refuses a lift with nothing to lift, or with no reason
        waive(&mut l, "j", &card_b, "judged by hand", vec![], "t3").unwrap();
        assert!(lift(&mut l, "j", "b", " ", "t4").unwrap_err().contains("reason"));
        lift(&mut l, "j", "b", "no longer needed", "t4").unwrap();
        assert!(lift(&mut l, "j", "b", "no longer needed", "t5").unwrap_err().contains("already lifted"));
        assert!(lift(&mut l, "i", "b", "no longer needed", "t5").unwrap_err().contains("nothing to lift"));
        assert_eq!(t.ledger().rows(), l.rows());
    }

    // ---------------------------------------------------------------------------------------------------------------------- ask_alone

    #[test]
    fn a_check_asked_alone_writes_an_asked_row_that_changes_the_standing() {
        let t = Tmp::new("alone");
        let mut l = t.ledger();
        let (ch, m, lim) = (choosing("A"), meas("M"), Limits::default());
        let k = cand("k");
        // not kept: nothing is asked
        let early = gating("g2", Says::Pass);
        assert!(ask_alone(&k, &early, &[], &ch, &m, &lim, &mut l, "t0").unwrap_err().contains("no verdict"));
        assert_eq!(early.calls.get(), 0);
        judge_one(&k, &ch, &m, &profile(vec![gating("g1", Says::Pass)]), &mut l, "t1").unwrap();
        // a gating check added since: the standing names it not asked, until it is asked alone
        let (g2, g3) = (gating("g2", Says::Pass), gating("g3", Says::Fail("made_up_reason", RulesOut::Nothing)));
        let wider = profile(vec![gating("g1", Says::Pass), gating("g2", Says::Pass)]);
        let now = now_of(&wider, &ch, &m, vec!["base".into()]);
        assert_eq!(l.standing("k", &now), StandingNow::Kept { full: true, not_asked: vec!["g2".into()] });
        assert_eq!(ask_alone(&k, &g2, &[], &ch, &m, &lim, &mut l, "t2"), Ok(Outcome::Passed { evidence: json!({ "read": 5 }) }));
        assert_eq!(l.rows().len(), 2);
        let Some(Row::Asked { at, key, answer }) = l.rows().last() else { panic!() };
        assert_eq!((at.as_str(), key.as_str(), answer.check.as_str(), &answer.answer, answer.state), ("t2", "k", "g2", &Answer::Passed, CheckState::Gating));
        assert_eq!(l.standing("k", &now), StandingNow::Kept { full: true, not_asked: vec![] });
        // asked again under the same hash: an error, and the check is not called
        assert!(ask_alone(&k, &g2, &[], &ch, &m, &lim, &mut l, "t3").unwrap_err().contains("gating again is refused"));
        assert_eq!((g2.calls.get(), l.rows().len()), (1, 2));
        // a gating check asked alone that fails makes the standing refused
        assert!(matches!(ask_alone(&k, &g3, &[], &ch, &m, &lim, &mut l, "t4"), Ok(Outcome::Failed { .. })));
        let now3 = Now { checks: [now.checks.clone(), vec![("g3".into(), g3.card.hash())]].concat(), ..now.clone() };
        assert_eq!(l.standing("k", &now3), StandingNow::Refused { check: "g3".into(), reason: "made_up_reason".into() });
        // a retired check is not asked
        let r = made("r", CheckState::Retired, Says::Pass);
        assert!(ask_alone(&k, &r, &[], &ch, &m, &lim, &mut l, "t5").unwrap_err().contains("retired"));
        assert_eq!((r.calls.get(), l.rows().len()), (0, 3));
    }

    // ---------------------------------------------------------------------------------------------------------------------- audit

    #[test]
    fn an_audit_writes_its_row_and_its_counts_are_the_scores() {
        let t = Tmp::new("audit");
        let mut l = t.ledger();
        let sealed = Sealed::seal("S".into(), "sealed-S".into(), games(&[("s1", &[1, 2, 3, 4]), ("s2", &[6, 8, 9])]));
        let (k1, k2) = (cand("k1"), cand("k2"));
        let kept: [&dyn Candidate<u32>; 2] = [&k1, &k2];
        let score = audit(&kept, &sealed, &meas("M"), &Limits::default(), &mut l, "t1").unwrap();
        let right: u64 = score.by_game.iter().map(|g| g.right.iter().filter(|r| **r).count() as u64).sum();
        assert_eq!(right, 4, "with two kept: the even positions 2, 4, 6, 8");
        assert_eq!(l.rows(), &[Row::Audit { at: "t1".into(), sealed: "sealed-S".into(), measure: "M".into(), kept: vec!["k1".into(), "k2".into()], right, of: 7 }]);
        // the row is written even when the caller drops the score
        let _ = audit(&kept[..1], &sealed, &meas("M"), &Limits::default(), &mut l, "t2");
        assert_eq!(l.rows().len(), 2);
        assert!(matches!(&l.rows()[1], Row::Audit { right: 3, of: 7, .. }));
        // a measure that errs, or scores other games, writes nothing
        let e = audit(&kept, &sealed, &Meas { fails: true, ..meas("M") }, &Limits::default(), &mut l, "t3").unwrap_err();
        assert!(e.contains("made-up failure of the measure"), "{e}");
        assert!(audit(&kept, &sealed, &Meas { short: true, ..meas("M") }, &Limits::default(), &mut l, "t4").unwrap_err().contains("1 games of 2"));
        assert_eq!(l.rows().len(), 2);
        assert_eq!(t.ledger().rows().len(), 2);
    }

    // ---------------------------------------------------------------------------------------------------------------------- now, report

    #[test]
    fn now_holds_the_gating_checks_only() {
        let p = profile(vec![gating("a", Says::Pass), advisory("b", Says::Pass), made("r", CheckState::Retired, Says::Pass)]);
        let now = now_of(&p, &choosing("A"), &meas("M"), vec!["base".into()]);
        assert_eq!(now.checks, vec![("a".to_string(), card("a", CheckState::Gating).hash())]);
        assert_eq!((now.choosing.as_str(), now.measure.as_str(), now.keys.clone()), ("A", "M", vec!["base".to_string()]));
    }

    #[test]
    fn the_report_counts_rows_verdicts_waivers_and_the_worth_of_each_check() {
        let t = Tmp::new("report");
        let mut l = t.ledger();
        let p = profile(vec![gating("a", Says::Pass), advisory("b", Says::Fail("made_up_reason", RulesOut::Nothing))]);
        judge_one(&cand("k1"), &choosing("A"), &meas("M"), &p, &mut l, "t1").unwrap();
        judge_one(&cand("k2"), &choosing("A"), &meas("M"), &profile(vec![gating("a", Says::Undecided("few"))]), &mut l, "t2").unwrap();
        waive(&mut l, "k3", &card("a", CheckState::Gating), "judged by hand", vec![], "t3").unwrap();
        waive(&mut l, "k4", &card("a", CheckState::Gating), "judged by hand", vec![], "t3").unwrap();
        lift(&mut l, "k4", "a", "no longer needed", "t3").unwrap();
        let sealed = Sealed::seal("S".into(), "sealed-S".into(), games(&[("s1", &[2])]));
        audit(&[], &sealed, &meas("M"), &Limits::default(), &mut l, "t4").unwrap();
        let wider = profile(vec![gating("a", Says::Pass), gating("z", Says::Pass)]);
        let text = report(&l, &now_of(&wider, &choosing("A"), &meas("M"), vec![]));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines, vec![
            "ledger: 6 rows (verdict 2, asked alone 0, waiver 2, lifted 1, audit 1)",
            "verdicts: kept 1, refused 0, not decided 1",
            "waivers: in force 1, lifted 1",
            "check a: asked 2, failed 0, overturned 0, never refused",
            "check b: asked 1, failed 1, overturned 0",
            "check z: asked 0, failed 0, overturned 0, never refused",
        ], "{text}");
    }

    // ---------------------------------------------------------------------------------------------------------------------- admission is the ledger's

    /// The shape of the verdict row `judge` hands `Ledger::admits` before asking, made as `judge` makes it.
    fn verdict_shape(subject: &Cand, p: &Profile<u32>, ch: &Choosing<u32>, m: &Meas, at: &str) -> Row {
        let cards = hashed(p);
        let (key, name, rests_on, measure) = (subject.key(), subject.name(), subject.rests_on(), m.key());
        let terms = Terms { at, name: &name, key: &key, rests_on: &rests_on, profile: p, cards: &cards, choosing: &ch.key, measure: &measure };
        let unasked = cards.iter().map(|(card, hash)| answer_of(card, hash, Answer::NotAsked, Value::Null)).collect();
        verdict_row(&terms, Verdict::NotDecided { check: String::new(), why: "not asked yet".into() }, unasked)
    }

    /// Whenever `Ledger::admits` refuses the shape of the row, the runner asks no check, writes nothing, and returns the ledger's reason; where it admits the
    /// shape, the checks are asked and the row is written.
    #[test]
    fn the_runner_asks_nothing_when_the_ledger_refuses_the_rows_shape() {
        let t = Tmp::new("admits");
        let mut l = t.ledger();
        let (ch, m, lim) = (choosing("A"), meas("M"), Limits::default());
        let (k, r, fresh) = (cand("k"), cand("r"), cand("fresh"));
        let a = gating("a", Says::Pass);
        let ca = calls(&a);
        let p = profile(vec![a]);
        judge_one(&k, &ch, &m, &p, &mut l, "t1").unwrap();
        judge_one(&r, &ch, &m, &profile(vec![gating("x", Says::Fail("made_up_reason", RulesOut::Nothing))]), &mut l, "t2").unwrap();
        assert_eq!(ca.get(), 1);

        // judge: the same terms again (final), and a profile naming one check twice
        let (a2, a3) = (gating("a", Says::Pass), advisory("a", Says::Pass));
        let (c2, c3) = (calls(&a2), calls(&a3));
        let twice = profile(vec![a2, a3]);
        for (subject, prof) in [(&k, &p), (&fresh, &twice)] {
            let rows = l.rows().len();
            let said = l.admits(&verdict_shape(subject, prof, &ch, &m, "t3")).unwrap_err();
            let e = judge_one(subject, &ch, &m, prof, &mut l, "t3").unwrap_err();
            assert!(e.starts_with(&said) && e.contains("no check was asked"), "the runner said {e:?} where the ledger said {said:?}");
            assert_eq!(l.rows().len(), rows);
        }
        assert_eq!((ca.get(), c2.get(), c3.get()), (1, 0, 0), "no check was asked");

        // ask_alone: a key with no verdict, a key refused, a check already passed in the verdict under this hash
        let (g, g_card) = { let g = gating("g", Says::Pass); let c = g.card; (g, c) };
        let a_again = gating("a", Says::Pass);
        let cases: [(&Cand, &Made); 3] = [(&fresh, &g), (&r, &g), (&k, &a_again)];
        for (subject, check) in cases {
            let card = check.card;
            let said = l.admits(&asked_shape("t4", &subject.key(), &card, &card.hash())).unwrap_err();
            let e = ask_alone(subject, check, &[], &ch, &m, &lim, &mut l, "t4").unwrap_err();
            assert!(e.starts_with(&said) && e.contains("the check was not asked"), "the runner said {e:?} where the ledger said {said:?}");
        }
        assert_eq!((g.calls.get(), a_again.calls.get(), l.rows().len()), (0, 0, 2));

        // where the ledger admits the shape, the check is asked and the row written
        assert_eq!(l.admits(&asked_shape("t5", "k", &g_card, &g_card.hash())), Ok(()));
        assert!(ask_alone(&k, &g, &[], &ch, &m, &lim, &mut l, "t5").is_ok());
        assert_eq!((g.calls.get(), l.rows().len()), (1, 3));
        assert_eq!(l.admits(&verdict_shape(&k, &p, &ch, &meas("M2"), "t6")), Ok(()));
        judge_one(&k, &ch, &meas("M2"), &p, &mut l, "t6").unwrap();
        assert_eq!((ca.get(), l.rows().len()), (2, 4));
    }

    // ---------------------------------------------------------------------------------------------------------------------- the sealed set

    /// A sealed set is opened in this file only, and here once (in `audit`). Every source file under `gate/` is read, listed by hand; whitespace is taken out so
    /// that no form of the call escapes by a line break. The needles are put together at run time so that this test does not find itself.
    #[test]
    fn a_sealed_set_is_opened_in_the_runner_only() {
        let files: [(&str, &str); 11] = [
            ("mod.rs", include_str!("mod.rs")),
            ("ledger.rs", include_str!("ledger.rs")),
            ("limits.rs", include_str!("limits.rs")),
            ("planted.rs", include_str!("planted.rs")),
            ("registry.rs", include_str!("registry.rs")),
            ("runner.rs", include_str!("runner.rs")),
            ("checks/mod.rs", include_str!("checks/mod.rs")),
            ("checks/gain.rs", include_str!("checks/gain.rs")),
            ("checks/not_a_repeat.rs", include_str!("checks/not_a_repeat.rs")),
            ("checks/runs.rs", include_str!("checks/runs.rs")),
            ("checks/two_instances.rs", include_str!("checks/two_instances.rs")),
        ];
        let open = "open";
        let needles = [format!(".{open}()"), format!("Sealed::{open}("), format!(">::{open}(")];
        for (name, src) in files {
            let flat: String = src.chars().filter(|c| !c.is_whitespace()).collect();
            let found: usize = needles.iter().map(|n| flat.matches(n.as_str()).count()).sum();
            let expected = if name == "runner.rs" { 1 } else { 0 };
            assert_eq!(found, expected, "{name} opens a sealed set {found} times; only `runner::audit` may, once");
        }
    }
}
