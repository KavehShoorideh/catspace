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
//!                                  ANY CHECK IS ASKED it is an error, and nothing is asked, when the profile holds a retired check or two checks of one name, or
//!                                  when the ledger would refuse the row because the key has a verdict standing on these terms (THE DECISION IS FINAL). Then the
//!                                  checks are asked in the profile's order with `Asked.stream = ledger.stream(choosing.key)`. An advisory answer is recorded
//!                                  and decides nothing. A gating failure refuses (the check, its reason, what it rules out) and a gating `NotDecided` leaves
//!                                  the verdict not decided; either way no later check is asked and each is recorded `NotAsked`. FAIL CLOSED: `Kept` only when
//!                                  every gating check passed; a profile with no gating check gives `NotDecided`. A waiver in force for (key, check) under the
//!                                  check's hash of now: the check is still asked; a pass is an error (the waiver is no longer needed) and nothing is written;
//!                                  a failure or a gap is recorded and counts as a pass. Exactly one `Row::Verdict` is appended, holding every check of the
//!                                  profile; an error of the append is returned.
//!   `ask_alone(subject, check, kept, choosing, measure, limits, ledger, at) -> Result<Outcome, String>`   one check asked of a key whose latest verdict is kept
//!                                  (a check added, mended or made gating since); one `Row::Asked` appended. Called by the reader of a kept thing whose
//!                                  standing names a check not asked. An error, asking nothing, when the check is retired or the ledger would refuse the row.
//!   `waive(ledger, key, check, reason, rests_on, at) -> Result<(), String>`   one `Row::Waiver`; an empty reason is an error. Called by a person.
//!   `audit(kept, sealed, measure, limits, ledger, at) -> Result<Score, String>`   THE ONLY OPENER OF A SEALED SET: the measure scores `kept` on its games with
//!                                  `limits.seed`, one `Row::Audit` (the sealed set's key, the measure's key, the kept keys, positions right, of how many) is
//!                                  appended before the score is returned. If the measure errs, or answers for other games or positions than the sealed set's,
//!                                  nothing is appended and the error is returned.
//!   `report(ledger, now) -> String`  a few plain lines for a person: rows by kind, verdicts by value, the waivers in force, and each check's worth.
//!
//! THE RULE OF THE FINAL DECISION IS THE LEDGER'S (`ledger.rs`, `append`). The ledger has no public dry run of `append`, so the runner reads the same rule off
//! `Ledger::rows()` before asking (`verdict_refusal`, `asked_refusal` below; a test holds them to `append` case by case). `append` stays the authority: were the
//! two ever to differ, the row would still be refused there.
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
    let rests_on = subject.rests_on();
    let measure_key = measure.key();

    // THE DECISION IS FINAL: whether the ledger would refuse this row does not hang on what the checks answer, so it is read before any is asked
    let unasked: Vec<CheckAnswer> = cards.iter().map(|(card, hash)| answer_of(card, hash, Answer::NotAsked, Value::Null)).collect();
    if let Some(why) = verdict_refusal(ledger.rows(), &key, &choosing.key, &measure_key, &rests_on, &unasked) {
        return Err(why);
    }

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

    let asked = Asked { kept, choosing, measure, stream: ledger.stream(&choosing.key), limits };
    let mut answers: Vec<CheckAnswer> = Vec::with_capacity(cards.len());
    let mut decided: Option<Verdict> = None;
    for (check, (card, hash)) in profile.checks.iter().zip(&cards) {
        if decided.is_some() {
            answers.push(answer_of(card, hash, Answer::NotAsked, Value::Null));
            continue;
        }
        let gating = card.state == CheckState::Gating;
        let waiver = gating && waived.contains(card.name);
        match check.ask(subject, &asked) {
            Outcome::Passed { evidence } => {
                if waiver {
                    return Err(format!(
                        "the waiver of the check {} for {key} is an error: the check passes without it; nothing was written (SYSTEM_SPEC 9, THE FRAMEWORK REVISED 3)",
                        card.name
                    ));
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

    let names: Vec<&str> = cards.iter().map(|(card, _)| card.name).collect();
    let card_list: Vec<CheckCard> = cards.iter().map(|(card, _)| *card).collect();
    ledger.append(Row::Verdict {
        at: at.to_string(),
        name: subject.name(),
        key,
        rests_on,
        verdict: verdict.clone(),
        answers,
        profile: profile.name.to_string(),
        profile_hash: profile_hash_of(profile.name, &names, &card_list),
        full: profile.full,
        choosing: choosing.key.clone(),
        measure: measure_key,
    })?;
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
    if let Some(why) = asked_refusal(ledger.rows(), &key, card.name, &hash) {
        return Err(why);
    }
    let asked = Asked { kept, choosing, measure, stream: ledger.stream(&choosing.key), limits };
    let outcome = check.ask(subject, &asked);
    let (answer, evidence) = match &outcome {
        Outcome::Passed { evidence } => (Answer::Passed, evidence.clone()),
        Outcome::Failed { reason, evidence, .. } => (Answer::Failed(reason.to_string()), evidence.clone()),
        Outcome::NotDecided { why, evidence } => (Answer::NotDecided(why.clone()), evidence.clone()),
    };
    ledger.append(Row::Asked { at: at.to_string(), key, answer: answer_of(&card, &hash, answer, evidence) })?;
    Ok(outcome)
}

/// Waives one check for one key, with the reason and what the waiver rests on. An empty reason is an error.
pub fn waive(ledger: &mut Ledger, key: &str, check: &CheckCard, reason: &str, rests_on: Vec<String>, at: &str) -> Result<(), String> {
    if reason.trim().is_empty() {
        return Err(format!("a waiver of the check {} for {key} needs a reason", check.name));
    }
    ledger.append(Row::Waiver {
        at: at.to_string(),
        key: key.to_string(),
        check: check.name.to_string(),
        check_hash: check.hash(),
        reason: reason.to_string(),
        rests_on,
    })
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

/// A few plain lines for a person: the rows by kind, the verdicts by value, the waivers in force now, and the worth of each check (from the ledger, and every
/// gating check of now the ledger has not seen), marked "never refused" where it has never failed.
pub fn report(ledger: &Ledger, now: &Now) -> String {
    let (mut verdicts, mut asked, mut waivers, mut audits) = (0u64, 0u64, 0u64, 0u64);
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
            Row::Audit { .. } => audits += 1,
        }
    }
    let mut out = vec![
        format!("ledger: {} rows (verdict {verdicts}, asked alone {asked}, waiver {waivers}, audit {audits})", ledger.rows().len()),
        format!("verdicts: kept {kept}, refused {refused}, not decided {not_decided}"),
        format!("waivers in force: {}", ledger.waivers_in_force(now).len()),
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

/// `hashed`, refusing a profile that holds a retired check or two checks of one name.
fn sound<P>(profile: &Profile<P>) -> Result<Vec<(CheckCard, String)>, String> {
    let cards = hashed(profile);
    for (i, (card, _)) in cards.iter().enumerate() {
        if card.state == CheckState::Retired {
            return Err(format!("the profile {} holds the check {}, which is retired: a retired check is not asked; leave it out of the profile with its reason", profile.name, card.name));
        }
        if cards[..i].iter().any(|(earlier, _)| earlier.name == card.name) {
            return Err(format!("the profile {} holds two checks named {}", profile.name, card.name));
        }
    }
    Ok(cards)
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

/// Whether the ledger would refuse a verdict row of `key` on these terms (THE RULE OF THE FINAL DECISION of `ledger.rs`, read before asking): the key's latest
/// verdict on the same choosing set and measure is kept or refused and still stands under the new row's terms: the same `rests_on` as sets; the same hash for
/// every check that verdict answered and the new row names; and, for a refusal, the refusing check gating in the new row under the same hash. The new row's
/// answers are read only for their names, hashes and states, so a row of `NotAsked` answers stands for the row the checks will give. `Some(why)` if refused.
fn verdict_refusal(rows: &[Row], key: &str, choosing: &str, measure: &str, rests_on: &[String], answers: &[CheckAnswer]) -> Option<String> {
    let (at, verdict, old_rests, old_answers) = rows.iter().rev().find_map(|row| match row {
        Row::Verdict { at, key: k, choosing: c, measure: m, verdict, rests_on, answers, .. } if k == key && c == choosing && m == measure => {
            Some((at, verdict, rests_on, answers))
        }
        _ => None,
    })?;
    if matches!(verdict, Verdict::NotDecided { .. }) {
        return None;
    }
    fn as_set(keys: &[String]) -> BTreeSet<&str> { keys.iter().map(String::as_str).collect() }
    if as_set(old_rests) != as_set(rests_on) {
        return None;
    }
    let new_of = |check: &str| answers.iter().find(|b| b.check == check);
    for a in old_answers.iter().filter(|a| a.answer != Answer::NotAsked) {
        if new_of(a.check.as_str()).is_some_and(|b| b.check_hash != a.check_hash) {
            return None;
        }
    }
    if let Verdict::Refused { check, .. } = verdict {
        let then = old_answers.iter().find(|a| &a.check == check).map(|a| a.check_hash.as_str());
        match new_of(check.as_str()) {
            Some(b) if Some(b.check_hash.as_str()) == then && b.state == CheckState::Gating => {}
            _ => return None,
        }
    }
    let was = if *verdict == Verdict::Kept { "kept" } else { "refused" };
    Some(format!(
        "the decision is final: {key} was {was} at {at} on the same choosing set, measure, rests_on and check hashes; it is not judged again and no check was asked (docs/LOOP.md)"
    ))
}

/// Whether the ledger would refuse an asked row of `key` for the check under `hash` (the rule of `ledger.rs` for `Row::Asked`, read before asking): the key's
/// latest verdict is not kept, or that check under that hash was already answered `Passed` by it, or `Passed` or `Failed` by an asked row after it.
fn asked_refusal(rows: &[Row], key: &str, check: &str, hash: &str) -> Option<String> {
    let Some((i, at, verdict, answers)) = rows.iter().enumerate().rev().find_map(|(i, row)| match row {
        Row::Verdict { at, key: k, verdict, answers, .. } if k == key => Some((i, at, verdict, answers)),
        _ => None,
    }) else {
        return Some(format!("{key} has no verdict: a check is asked alone only of a key whose latest verdict is kept; nothing was asked"));
    };
    if *verdict != Verdict::Kept {
        return Some(format!("the latest verdict of {key}, at {at}, is not kept: a check is asked alone only of a key whose latest verdict is kept; nothing was asked"));
    }
    let same = |a: &CheckAnswer| a.check == check && a.check_hash == hash;
    if answers.iter().any(|a| same(a) && a.answer == Answer::Passed) {
        return Some(format!("the decision is final: {key} passed the check {check} under this hash in its verdict at {at}; nothing was asked"));
    }
    for row in &rows[i + 1..] {
        if let Row::Asked { at, key: k, answer } = row {
            if k == key && same(answer) && matches!(answer.answer, Answer::Passed | Answer::Failed(_)) {
                return Some(format!("the decision is final: {key} was answered by the check {check} under this hash, asked alone at {at}; nothing was asked"));
            }
        }
    }
    None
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
        assert!(e.contains("two checks named a"), "{e}");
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
    fn the_stream_handed_to_a_check_counts_the_earlier_verdicts_of_its_choosing_set() {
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
        assert_eq!(*streams.borrow(), vec![Stream { judged: 0, kept: 0 }, Stream { judged: 0, kept: 0 }, Stream { judged: 2, kept: 1 }]);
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
    fn a_waiver_on_a_check_that_now_passes_is_an_error_and_nothing_is_written() {
        let t = Tmp::new("waiver_passes");
        let mut l = t.ledger();
        let (a, b) = (gating("a", Says::Pass), gating("b", Says::Pass));
        let (cb, card_b) = (calls(&b), b.card);
        waive(&mut l, "k", &card_b, "judged by hand", vec!["base".into()], "t0").unwrap();
        let e = judge_one(&cand("k"), &choosing("A"), &meas("M"), &profile(vec![a, b]), &mut l, "t1").unwrap_err();
        assert!(e.contains("waiver") && e.contains("passes without it"), "{e}");
        assert_eq!(cb.get(), 1, "the waived check was asked");
        assert_eq!(l.rows().len(), 1, "only the waiver row: no verdict was written");
        assert_eq!(t.ledger().rows().len(), 1);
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
        assert!(ask_alone(&k, &g2, &[], &ch, &m, &lim, &mut l, "t3").unwrap_err().contains("the decision is final"));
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
        let sealed = Sealed::seal("S".into(), "sealed-S".into(), games(&[("s1", &[2])]));
        audit(&[], &sealed, &meas("M"), &Limits::default(), &mut l, "t4").unwrap();
        let wider = profile(vec![gating("a", Says::Pass), gating("z", Says::Pass)]);
        let text = report(&l, &now_of(&wider, &choosing("A"), &meas("M"), vec![]));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines, vec![
            "ledger: 4 rows (verdict 2, asked alone 0, waiver 1, audit 1)",
            "verdicts: kept 1, refused 0, not decided 1",
            "waivers in force: 1",
            "check a: asked 2, failed 0, overturned 0, never refused",
            "check b: asked 1, failed 1, overturned 0",
            "check z: asked 0, failed 0, overturned 0, never refused",
        ], "{text}");
    }

    // ---------------------------------------------------------------------------------------------------------------------- the rule read before asking

    /// The rule read before asking agrees with `Ledger::append`, case by case: for each probe, a fresh ledger holding the same rows refuses it exactly when the
    /// runner's reading says it would.
    #[test]
    fn the_rule_read_before_asking_agrees_with_the_ledgers_append() {
        fn ans(check: &str, hash: &str, state: CheckState, answer: Answer) -> CheckAnswer {
            CheckAnswer { check: check.into(), check_hash: hash.into(), state, answer, evidence: Value::Null }
        }
        let g = CheckState::Gating;
        let pass = |c: &str, h: &str| ans(c, h, g, Answer::Passed);
        let fail = |c: &str, h: &str| ans(c, h, g, Answer::Failed("r".into()));
        let unasked = |c: &str, h: &str| ans(c, h, g, Answer::NotAsked);
        let verdict = |key: &str, ch: &str, m: &str, rests: &[&str], v: Verdict, answers: Vec<CheckAnswer>| Row::Verdict {
            at: "t".into(), name: key.into(), key: key.into(), rests_on: rests.iter().map(|s| s.to_string()).collect(), verdict: v, answers,
            profile: "p".into(), profile_hash: "ph".into(), full: true, choosing: ch.into(), measure: m.into(),
        };
        let refused = || Verdict::Refused { check: "b".into(), reason: "r".into(), rules_out: RulesOut::Nothing };
        let undecided = || Verdict::NotDecided { check: "b".into(), why: "w".into() };
        let asked = |key: &str, a: CheckAnswer| Row::Asked { at: "t".into(), key: key.into(), answer: a };
        let base = vec![
            verdict("k", "A", "M", &["x"], Verdict::Kept, vec![pass("a", "h1"), pass("b", "h2")]),
            verdict("r", "A", "M", &["x"], refused(), vec![pass("a", "h1"), fail("b", "h2"), unasked("c", "h3")]),
            verdict("n", "A", "M", &["x"], undecided(), vec![pass("a", "h1"), ans("b", "h2", g, Answer::NotDecided("w".into()))]),
            verdict("s", "A", "M", &["x"], Verdict::Kept, vec![pass("a", "h1")]),
            verdict("s", "B", "M", &["x"], Verdict::Kept, vec![pass("a", "h1")]),
            verdict("q", "A", "M", &["x"], Verdict::Kept, vec![pass("a", "h1"), ans("b", "h2", g, Answer::NotDecided("w".into()))]),
            asked("q", fail("c", "h3")),
        ];
        let probes = vec![
            verdict("k", "A", "M", &["x"], Verdict::Kept, vec![unasked("a", "h1"), unasked("b", "h2")]),
            verdict("k", "A", "M", &["x"], Verdict::Kept, vec![unasked("a", "h1"), unasked("b", "h2"), unasked("z", "h9")]),
            verdict("k", "A", "M", &["x"], Verdict::Kept, vec![unasked("a", "h1")]),
            verdict("k", "A", "M2", &["x"], Verdict::Kept, vec![unasked("a", "h1"), unasked("b", "h2")]),
            verdict("k", "B", "M", &["x"], Verdict::Kept, vec![unasked("a", "h1"), unasked("b", "h2")]),
            verdict("k", "A", "M", &["x", "y"], Verdict::Kept, vec![unasked("a", "h1"), unasked("b", "h2")]),
            verdict("k", "A", "M", &["x"], Verdict::Kept, vec![unasked("a", "h1"), unasked("b", "h2b")]),
            verdict("r", "A", "M", &["x"], undecided(), vec![unasked("a", "h1"), unasked("b", "h2"), unasked("c", "h3b")]),
            verdict("r", "A", "M", &["x"], undecided(), vec![unasked("a", "h1"), ans("b", "h2", CheckState::Advisory, Answer::NotAsked)]),
            verdict("r", "A", "M", &["x"], undecided(), vec![unasked("a", "h1")]),
            verdict("r", "A", "M", &["x"], undecided(), vec![unasked("a", "h1"), unasked("b", "h2b")]),
            verdict("n", "A", "M", &["x"], undecided(), vec![unasked("a", "h1"), unasked("b", "h2")]),
            verdict("s", "A", "M", &["x"], Verdict::Kept, vec![unasked("a", "h1")]),
            verdict("new", "A", "M", &["x"], Verdict::Kept, vec![unasked("a", "h1")]),
            asked("k", pass("a", "h1")),
            asked("k", pass("a", "h1b")),
            asked("k", pass("c", "h3")),
            asked("r", pass("c", "h3")),
            asked("n", pass("c", "h3")),
            asked("new", pass("c", "h3")),
            asked("q", pass("b", "h2")),
            asked("q", pass("c", "h3")),
            asked("q", pass("c", "h3b")),
        ];
        let (mut refusals, mut admissions) = (0, 0);
        for probe in probes {
            let read = match &probe {
                Row::Verdict { key, choosing, measure, rests_on, answers, .. } => verdict_refusal(&base, key, choosing, measure, rests_on, answers),
                Row::Asked { key, answer, .. } => asked_refusal(&base, key, &answer.check, &answer.check_hash),
                _ => unreachable!(),
            };
            let t = Tmp::new("agree");
            let mut l = t.ledger();
            for row in &base { l.append(row.clone()).unwrap(); }
            let appended = l.append(probe.clone());
            assert_eq!(read.is_some(), appended.is_err(), "the runner read {read:?} where the ledger said {appended:?} for {probe:?}");
            if read.is_some() { refusals += 1 } else { admissions += 1 }
        }
        assert!(refusals >= 8 && admissions >= 8, "both sides are covered: {refusals} refused, {admissions} admitted");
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
