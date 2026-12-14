//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep": INTERFACE, REVISED AFTER TWO SWEEPS (i) and (v), THE FRAMEWORK REVISED 2 to 6; ledger row
//! 118; piece: the sleep). THE LEDGER: the append-only file of verdicts, waivers and audits (`gate::Row`), one JSON object a line. Builder A of PLAN 80.
//!
//! THE INTERFACE (what it takes, what it returns, who calls it):
//!   `Ledger::open(path)`           the file, created if absent, and every row in it. A line that does not parse, a line not ended by a newline (a write cut
//!                                  short), or a row the ledger would have refused on `append`, is an ERROR naming its line: nothing is skipped (fail closed).
//!   `append(row)`                  called by `runner` only. One line written in append mode, flushed and synced; the file is never truncated or rewritten. A
//!                                  file that grew under this handle (a second writer) is an error. THE DECISION IS FINAL (the idea loop of 2026-10-05,
//!                                  `docs/LOOP.md`): a verdict row for a key whose latest verdict still stands under the new row's own terms is refused with
//!                                  "gating again is refused". It still stands when the two rows have the same choosing set, the same measure, the same
//!                                  `rests_on` (as sets), and the same hash for every check both rows name (a check the earlier row did NOT ask, `NotAsked`,
//!                                  gave no answer and is not compared); and, for a refusal, when the new row names the refusing check, gating, under the
//!                                  same hash. A verdict whose latest earlier one was `NotDecided` may always be judged again.
//!   `rows()`                       every row, in the order written. Read by anyone.
//!   `stream(choosing)`             `Stream { judged, kept }`: the verdict rows on that choosing set and those of them kept. Read by `runner` for `Asked`.
//!   `standing(key, now)`           `StandingNow`, computed when read and never stored. The latest verdict row of the key decides. `Unknown` if none.
//!                                  `Expired` if its choosing set or measure is not `now`'s, if one of its `rests_on` is not in `now.keys`, or, for a
//!                                  refusal, if the refusing check does not gate now or gates under another hash. A kept row is `Kept { full, not_asked }`,
//!                                  `not_asked` naming every check of `now.checks` the row has no `Passed` for under that same hash and no waiver in force
//!                                  for. A waiver is in force while its check hash is the one in `now.checks` and every key it rests on is in `now.keys`.
//!   `refused(choosing)`            `Vec<Refusal>`: what the proposer is handed, one per key whose latest verdict on that choosing set is a refusal: its name,
//!                                  key, the check, the reason and what it rules out. No evidence and no number.
//!   `worth()`                      `Vec<CheckWorth>`, one per check name over every verdict row, by name: how often asked (an answer other than `NotAsked`),
//!                                  how often failed (gating or advisory), how many keys it refused that have a LATER kept verdict, whether it ever failed.
//!   `waivers_in_force(now)`        the waiver rows in force now, the latest one for each (key, check), in the order written.
//!   `row_to_json`, `row_from_json` the form of one line, every variant and every nested enum, the round trip exact. The reader is strict: a missing field, an
//!                                  unknown field, a value of the wrong type or an unknown tag is an error.
//! It reads no clock (a row's `at` is the caller's), asks no check, knows no profile and nothing of any game.
//!
//! THE FORM OF A LINE. A row: `{"row": "verdict" | "waiver" | "audit", ...the fields of `gate::Row` by their names}`. A verdict: `{"is": "kept"}`,
//! `{"is": "refused", "check", "reason", "rules_out"}`, `{"is": "not_decided", "check", "why"}`. An answer: `{"is": "passed"}`, `{"is": "failed", "reason"}`,
//! `{"is": "not_decided", "why"}`, `{"is": "not_asked"}`. A check's state and what a refusal rules out are lower-case words ("advisory", "gating", "retired";
//! "nothing", "narrower", "wider"). The evidence is kept as given.
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use super::{Answer, CheckAnswer, CheckState, Now, Row, RulesOut, StandingNow, Stream, Verdict};

// ------------------------------------------------------------------------------------------------------------------------------ the public surface

/// The ledger: its file and every row read from it or appended through this handle.
#[derive(Debug)]
pub struct Ledger {
    path: PathBuf,
    rows: Vec<Row>,
    /// the bytes of the file this handle has read or written; a file of another length was touched by another writer
    len: u64,
}

/// What the proposer is handed for one refused key. No evidence and no number: the choosing set returns little.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal { pub name: String, pub key: String, pub check: String, pub reason: String, pub rules_out: RulesOut }

/// The worth of one check, counted over every verdict row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckWorth { pub check: String, pub asked: u64, pub failed: u64, pub overturned: u64, pub ever_failed: bool }

impl Ledger {
    /// Opens the ledger at `path`, creating the file (and its folder) if absent, and reads every row. Fails closed: a line that does not parse, a last line not
    /// ended by a newline, or a row that `append` would have refused, is an error naming the line.
    pub fn open(path: &Path) -> Result<Ledger, String> {
        let at = path.display();
        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() {
                fs::create_dir_all(dir).map_err(|e| format!("ledger {at}: cannot make its folder: {e}"))?;
            }
        }
        // created if absent; append mode, so an existing file is never truncated
        OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("ledger {at}: cannot open: {e}"))?;
        let bytes = fs::read(path).map_err(|e| format!("ledger {at}: cannot read: {e}"))?;
        let len = bytes.len() as u64;
        let text = String::from_utf8(bytes).map_err(|e| format!("ledger {at}: not UTF-8: {e}"))?;
        let mut rows = Vec::new();
        if !text.is_empty() {
            let Some(body) = text.strip_suffix('\n') else {
                let n = text.split('\n').count();
                return Err(format!("ledger {at}: line {n} is not ended by a newline (a write cut short?)"));
            };
            for (i, line) in body.split('\n').enumerate() {
                let n = i + 1;
                let value: Value = serde_json::from_str(line).map_err(|e| format!("ledger {at}: line {n} is not JSON: {e}"))?;
                let row = row_from_json(&value).map_err(|e| format!("ledger {at}: line {n}: {e}"))?;
                admit(&rows, &row).map_err(|e| format!("ledger {at}: line {n}: {e}"))?;
                rows.push(row);
            }
        }
        Ok(Ledger { path: path.to_path_buf(), rows, len })
    }

    /// Appends one row: one line in append mode, flushed and synced. Refuses a malformed verdict row and a verdict that would gate again (see the head of the
    /// file); refuses to write when the file is not the length this handle knows.
    pub fn append(&mut self, row: Row) -> Result<(), String> {
        let at = self.path.display();
        admit(&self.rows, &row)?;
        let on_disk = fs::metadata(&self.path).map_err(|e| format!("ledger {at}: cannot read its length: {e}"))?.len();
        if on_disk != self.len {
            return Err(format!("ledger {at}: the file is {on_disk} bytes where this handle knows {}; another writer has touched it, open it again", self.len));
        }
        let mut line = serde_json::to_string(&row_to_json(&row)).map_err(|e| format!("ledger {at}: cannot write the row: {e}"))?;
        line.push('\n');
        let mut file = OpenOptions::new().append(true).open(&self.path).map_err(|e| format!("ledger {at}: cannot open to append: {e}"))?;
        file.write_all(line.as_bytes()).map_err(|e| format!("ledger {at}: cannot append: {e}"))?;
        file.flush().map_err(|e| format!("ledger {at}: cannot flush: {e}"))?;
        file.sync_data().map_err(|e| format!("ledger {at}: cannot sync: {e}"))?;
        self.len += line.len() as u64;
        self.rows.push(row);
        Ok(())
    }

    pub fn rows(&self) -> &[Row] { &self.rows }

    /// The verdict rows on one choosing set, and how many of them kept their candidate.
    pub fn stream(&self, choosing_key: &str) -> Stream {
        let mut s = Stream::default();
        for v in self.verdicts().filter(|v| v.choosing == choosing_key) {
            s.judged += 1;
            if *v.verdict == Verdict::Kept { s.kept += 1; }
        }
        s
    }

    /// The standing of a key as `now` reads it. Computed here, never stored.
    pub fn standing(&self, key: &str, now: &Now) -> StandingNow {
        let Some(v) = self.latest(key) else { return StandingNow::Unknown };
        if v.choosing != now.choosing {
            return StandingNow::Expired { what: format!("choosing set: judged on {}, now {}", v.choosing, now.choosing) };
        }
        if v.measure != now.measure {
            return StandingNow::Expired { what: format!("measure: judged by {}, now {}", v.measure, now.measure) };
        }
        if let Some(k) = v.rests_on.iter().find(|k| !now.keys.contains(k)) {
            return StandingNow::Expired { what: format!("rests on {k}, which is not valid now") };
        }
        match v.verdict {
            Verdict::Kept => {
                let not_asked = now.checks.iter()
                    .filter(|(check, hash)| {
                        let passed = v.answers.iter().any(|a| &a.check == check && &a.check_hash == hash && a.answer == Answer::Passed);
                        !passed && !self.waived(key, check, now)
                    })
                    .map(|(check, _)| check.clone())
                    .collect();
                StandingNow::Kept { full: v.full, not_asked }
            }
            Verdict::Refused { check, reason, .. } => {
                let then = hash_in(v.answers, check);
                match now_hash(now, check) {
                    None => StandingNow::Expired { what: format!("refused by the check {check}, which does not gate now") },
                    Some(h) if Some(h) != then => StandingNow::Expired {
                        what: format!("refused by the check {check} under hash {}, which gates now under {h}", then.unwrap_or("(none)")),
                    },
                    Some(_) => StandingNow::Refused { check: check.clone(), reason: reason.clone() },
                }
            }
            Verdict::NotDecided { .. } => StandingNow::NotDecided,
        }
    }

    /// What the proposer is handed: one refusal per key whose latest verdict on this choosing set is a refusal, in the order of those rows.
    pub fn refused(&self, choosing_key: &str) -> Vec<Refusal> {
        let mut latest: BTreeMap<&str, usize> = BTreeMap::new();
        for (i, row) in self.rows.iter().enumerate() {
            if let Some(v) = verdict_of(row) {
                if v.choosing == choosing_key { latest.insert(v.key, i); }
            }
        }
        let mut at: Vec<usize> = latest.into_values().collect();
        at.sort_unstable();
        at.into_iter()
            .filter_map(|i| {
                let v = verdict_of(&self.rows[i])?;
                match v.verdict {
                    Verdict::Refused { check, reason, rules_out } => Some(Refusal {
                        name: v.name.to_string(), key: v.key.to_string(), check: check.clone(), reason: reason.clone(), rules_out: *rules_out,
                    }),
                    _ => None,
                }
            })
            .collect()
    }

    /// The worth of every check named in a verdict row, by check name.
    pub fn worth(&self) -> Vec<CheckWorth> {
        let mut by: BTreeMap<&str, CheckWorth> = BTreeMap::new();
        let mut last_kept: BTreeMap<&str, usize> = BTreeMap::new();
        for (i, row) in self.rows.iter().enumerate() {
            let Some(v) = verdict_of(row) else { continue };
            if *v.verdict == Verdict::Kept { last_kept.insert(v.key, i); }
            for a in v.answers {
                let w = by.entry(a.check.as_str()).or_insert_with(|| CheckWorth { check: a.check.clone(), asked: 0, failed: 0, overturned: 0, ever_failed: false });
                if a.answer != Answer::NotAsked { w.asked += 1; }
                if matches!(a.answer, Answer::Failed(_)) { w.failed += 1; w.ever_failed = true; }
            }
        }
        let mut overturned: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        for (i, row) in self.rows.iter().enumerate() {
            let Some(v) = verdict_of(row) else { continue };
            if let Verdict::Refused { check, .. } = v.verdict {
                if last_kept.get(v.key).is_some_and(|&k| k > i) { overturned.entry(check.as_str()).or_default().insert(v.key); }
            }
        }
        for (check, keys) in overturned {
            if let Some(w) = by.get_mut(check) { w.overturned = keys.len() as u64; }
        }
        by.into_values().collect()
    }

    /// The waiver rows in force now (their check gates under the same hash and every key they rest on is valid), the latest one for each (key, check), in the
    /// order written.
    pub fn waivers_in_force(&self, now: &Now) -> Vec<&Row> {
        let mut seen: BTreeSet<(&str, &str)> = BTreeSet::new();
        let mut out: Vec<&Row> = Vec::new();
        for row in self.rows.iter().rev() {
            if let Row::Waiver { key, check, .. } = row {
                if in_force(row, now) && seen.insert((key.as_str(), check.as_str())) { out.push(row); }
            }
        }
        out.reverse();
        out
    }

    // -------------------------------------------------------------------------------------------------------------------------- private

    fn verdicts(&self) -> impl Iterator<Item = V<'_>> { self.rows.iter().filter_map(verdict_of) }

    fn latest(&self, key: &str) -> Option<V<'_>> { self.rows.iter().rev().filter_map(verdict_of).find(|v| v.key == key) }

    fn waived(&self, key: &str, check: &str, now: &Now) -> bool {
        self.rows.iter().any(|row| matches!(row, Row::Waiver { key: k, check: c, .. } if k == key && c == check) && in_force(row, now))
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the rule of the final decision

/// A verdict row seen through borrowed fields.
struct V<'a> {
    at: &'a str,
    name: &'a str,
    key: &'a str,
    rests_on: &'a [String],
    verdict: &'a Verdict,
    answers: &'a [CheckAnswer],
    full: bool,
    choosing: &'a str,
    measure: &'a str,
}

fn verdict_of(row: &Row) -> Option<V<'_>> {
    match row {
        Row::Verdict { at, name, key, rests_on, verdict, answers, full, choosing, measure, .. } => Some(V {
            at, name, key, rests_on, verdict, answers, full: *full, choosing, measure,
        }),
        _ => None,
    }
}

fn hash_in<'a>(answers: &'a [CheckAnswer], check: &str) -> Option<&'a str> {
    answers.iter().find(|a| a.check == check).map(|a| a.check_hash.as_str())
}

fn now_hash<'a>(now: &'a Now, check: &str) -> Option<&'a str> {
    now.checks.iter().find(|(c, _)| c == check).map(|(_, h)| h.as_str())
}

fn in_force(row: &Row, now: &Now) -> bool {
    match row {
        Row::Waiver { check, check_hash, rests_on, .. } => {
            now_hash(now, check) == Some(check_hash.as_str()) && rests_on.iter().all(|k| now.keys.contains(k))
        }
        _ => false,
    }
}

fn as_set(keys: &[String]) -> BTreeSet<&str> { keys.iter().map(String::as_str).collect() }

/// Whether the earlier verdict `old` still stands under the terms of the new row `new` (see the head of the file).
fn still_stands(old: &V, new: &V) -> bool {
    if old.choosing != new.choosing || old.measure != new.measure || as_set(old.rests_on) != as_set(new.rests_on) { return false; }
    for a in old.answers.iter().filter(|a| a.answer != Answer::NotAsked) {
        if let Some(b) = new.answers.iter().find(|b| b.check == a.check) {
            if b.check_hash != a.check_hash { return false; }
        }
    }
    if let Verdict::Refused { check, .. } = old.verdict {
        let then = hash_in(old.answers, check);
        match new.answers.iter().find(|b| &b.check == check) {
            Some(b) if Some(b.check_hash.as_str()) == then && b.state == CheckState::Gating => {}
            _ => return false,
        }
    }
    true
}

/// Whether `row` may follow `rows`: a verdict row names each check once, a refusal names its check among its answers, and the decision is final.
fn admit(rows: &[Row], row: &Row) -> Result<(), String> {
    let Some(new) = verdict_of(row) else { return Ok(()) };
    let mut named: BTreeSet<&str> = BTreeSet::new();
    for a in new.answers {
        if !named.insert(a.check.as_str()) { return Err(format!("the verdict row of {} names the check {} twice", new.key, a.check)); }
    }
    if let Verdict::Refused { check, .. } = new.verdict {
        if !named.contains(check.as_str()) { return Err(format!("the verdict row of {} is refused by {check} but holds no answer of it", new.key)); }
    }
    if let Some(old) = rows.iter().rev().filter_map(verdict_of).find(|v| v.key == new.key) {
        if !matches!(old.verdict, Verdict::NotDecided { .. }) && still_stands(&old, &new) {
            let was = if *old.verdict == Verdict::Kept { "kept" } else { "refused" };
            return Err(format!(
                "gating again is refused: {} was {was} at {} on the same choosing set, measure, rests_on and check hashes; the decision is final (docs/LOOP.md)",
                new.key, old.at
            ));
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------------------------------------ the form of a line

pub fn row_to_json(row: &Row) -> Value {
    match row {
        Row::Verdict { at, name, key, rests_on, verdict, answers, profile, profile_hash, full, choosing, measure } => json!({
            "row": "verdict", "at": at, "name": name, "key": key, "rests_on": rests_on, "verdict": verdict_to_json(verdict),
            "answers": answers.iter().map(check_answer_to_json).collect::<Vec<Value>>(),
            "profile": profile, "profile_hash": profile_hash, "full": full, "choosing": choosing, "measure": measure,
        }),
        Row::Waiver { at, key, check, check_hash, reason, rests_on } => json!({
            "row": "waiver", "at": at, "key": key, "check": check, "check_hash": check_hash, "reason": reason, "rests_on": rests_on,
        }),
        Row::Audit { at, sealed, measure, kept, right, of } => json!({
            "row": "audit", "at": at, "sealed": sealed, "measure": measure, "kept": kept, "right": right, "of": of,
        }),
    }
}

pub fn row_from_json(v: &Value) -> Result<Row, String> {
    let m = obj(v, "a row")?;
    match tag(m, "row", "a row")? {
        "verdict" => {
            fields(m, &["row", "at", "name", "key", "rests_on", "verdict", "answers", "profile", "profile_hash", "full", "choosing", "measure"], "a verdict row")?;
            let answers = field(m, "answers")?.as_array().ok_or("the field \"answers\" is not a list")?;
            Ok(Row::Verdict {
                at: text(m, "at")?,
                name: text(m, "name")?,
                key: text(m, "key")?,
                rests_on: texts(m, "rests_on")?,
                verdict: verdict_from_json(field(m, "verdict")?)?,
                answers: answers.iter().map(check_answer_from_json).collect::<Result<Vec<_>, _>>()?,
                profile: text(m, "profile")?,
                profile_hash: text(m, "profile_hash")?,
                full: flag(m, "full")?,
                choosing: text(m, "choosing")?,
                measure: text(m, "measure")?,
            })
        }
        "waiver" => {
            fields(m, &["row", "at", "key", "check", "check_hash", "reason", "rests_on"], "a waiver row")?;
            Ok(Row::Waiver {
                at: text(m, "at")?,
                key: text(m, "key")?,
                check: text(m, "check")?,
                check_hash: text(m, "check_hash")?,
                reason: text(m, "reason")?,
                rests_on: texts(m, "rests_on")?,
            })
        }
        "audit" => {
            fields(m, &["row", "at", "sealed", "measure", "kept", "right", "of"], "an audit row")?;
            Ok(Row::Audit {
                at: text(m, "at")?,
                sealed: text(m, "sealed")?,
                measure: text(m, "measure")?,
                kept: texts(m, "kept")?,
                right: count(m, "right")?,
                of: count(m, "of")?,
            })
        }
        other => Err(format!("a row of unknown kind {other:?}")),
    }
}

fn verdict_to_json(v: &Verdict) -> Value {
    match v {
        Verdict::Kept => json!({ "is": "kept" }),
        Verdict::Refused { check, reason, rules_out } => json!({ "is": "refused", "check": check, "reason": reason, "rules_out": rules_out_word(*rules_out) }),
        Verdict::NotDecided { check, why } => json!({ "is": "not_decided", "check": check, "why": why }),
    }
}

fn verdict_from_json(v: &Value) -> Result<Verdict, String> {
    let m = obj(v, "a verdict")?;
    match tag(m, "is", "a verdict")? {
        "kept" => { fields(m, &["is"], "a kept verdict")?; Ok(Verdict::Kept) }
        "refused" => {
            fields(m, &["is", "check", "reason", "rules_out"], "a refused verdict")?;
            Ok(Verdict::Refused { check: text(m, "check")?, reason: text(m, "reason")?, rules_out: rules_out_from(&text(m, "rules_out")?)? })
        }
        "not_decided" => {
            fields(m, &["is", "check", "why"], "a verdict not decided")?;
            Ok(Verdict::NotDecided { check: text(m, "check")?, why: text(m, "why")? })
        }
        other => Err(format!("a verdict of unknown kind {other:?}")),
    }
}

fn check_answer_to_json(a: &CheckAnswer) -> Value {
    json!({ "check": a.check, "check_hash": a.check_hash, "state": state_word(a.state), "answer": answer_to_json(&a.answer), "evidence": a.evidence })
}

fn check_answer_from_json(v: &Value) -> Result<CheckAnswer, String> {
    let m = obj(v, "a check's answer")?;
    fields(m, &["check", "check_hash", "state", "answer", "evidence"], "a check's answer")?;
    Ok(CheckAnswer {
        check: text(m, "check")?,
        check_hash: text(m, "check_hash")?,
        state: state_from(&text(m, "state")?)?,
        answer: answer_from_json(field(m, "answer")?)?,
        evidence: field(m, "evidence")?.clone(),
    })
}

fn answer_to_json(a: &Answer) -> Value {
    match a {
        Answer::Passed => json!({ "is": "passed" }),
        Answer::Failed(reason) => json!({ "is": "failed", "reason": reason }),
        Answer::NotDecided(why) => json!({ "is": "not_decided", "why": why }),
        Answer::NotAsked => json!({ "is": "not_asked" }),
    }
}

fn answer_from_json(v: &Value) -> Result<Answer, String> {
    let m = obj(v, "an answer")?;
    match tag(m, "is", "an answer")? {
        "passed" => { fields(m, &["is"], "a passed answer")?; Ok(Answer::Passed) }
        "failed" => { fields(m, &["is", "reason"], "a failed answer")?; Ok(Answer::Failed(text(m, "reason")?)) }
        "not_decided" => { fields(m, &["is", "why"], "an answer not decided")?; Ok(Answer::NotDecided(text(m, "why")?)) }
        "not_asked" => { fields(m, &["is"], "an answer not asked")?; Ok(Answer::NotAsked) }
        other => Err(format!("an answer of unknown kind {other:?}")),
    }
}

fn state_word(s: CheckState) -> &'static str {
    match s { CheckState::Advisory => "advisory", CheckState::Gating => "gating", CheckState::Retired => "retired" }
}

fn state_from(w: &str) -> Result<CheckState, String> {
    match w {
        "advisory" => Ok(CheckState::Advisory),
        "gating" => Ok(CheckState::Gating),
        "retired" => Ok(CheckState::Retired),
        other => Err(format!("a check state of unknown kind {other:?}")),
    }
}

fn rules_out_word(r: RulesOut) -> &'static str {
    match r { RulesOut::Nothing => "nothing", RulesOut::Narrower => "narrower", RulesOut::Wider => "wider" }
}

fn rules_out_from(w: &str) -> Result<RulesOut, String> {
    match w {
        "nothing" => Ok(RulesOut::Nothing),
        "narrower" => Ok(RulesOut::Narrower),
        "wider" => Ok(RulesOut::Wider),
        other => Err(format!("a rules_out of unknown kind {other:?}")),
    }
}

fn obj<'a>(v: &'a Value, what: &str) -> Result<&'a Map<String, Value>, String> {
    v.as_object().ok_or_else(|| format!("{what} is not an object: {v}"))
}

/// Every field named is present and no other is.
fn fields(m: &Map<String, Value>, names: &[&str], what: &str) -> Result<(), String> {
    if let Some(k) = m.keys().find(|k| !names.contains(&k.as_str())) { return Err(format!("{what} has an unknown field {k:?}")); }
    if let Some(n) = names.iter().find(|n| !m.contains_key(**n)) { return Err(format!("{what} lacks the field {n:?}")); }
    Ok(())
}

fn field<'a>(m: &'a Map<String, Value>, k: &str) -> Result<&'a Value, String> { m.get(k).ok_or_else(|| format!("the field {k:?} is missing")) }

fn tag<'a>(m: &'a Map<String, Value>, k: &str, what: &str) -> Result<&'a str, String> {
    field(m, k)?.as_str().ok_or_else(|| format!("{what}: the field {k:?} is not a string"))
}

fn text(m: &Map<String, Value>, k: &str) -> Result<String, String> {
    field(m, k)?.as_str().map(str::to_string).ok_or_else(|| format!("the field {k:?} is not a string"))
}

fn texts(m: &Map<String, Value>, k: &str) -> Result<Vec<String>, String> {
    let list = field(m, k)?.as_array().ok_or_else(|| format!("the field {k:?} is not a list"))?;
    list.iter().map(|x| x.as_str().map(str::to_string).ok_or_else(|| format!("the field {k:?} holds a value that is not a string: {x}"))).collect()
}

fn flag(m: &Map<String, Value>, k: &str) -> Result<bool, String> { field(m, k)?.as_bool().ok_or_else(|| format!("the field {k:?} is not true or false")) }

fn count(m: &Map<String, Value>, k: &str) -> Result<u64, String> {
    field(m, k)?.as_u64().ok_or_else(|| format!("the field {k:?} is not a whole number from 0"))
}

// ------------------------------------------------------------------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    /// A file in the temporary folder, unique to one test, removed when the test ends.
    struct Tmp(PathBuf);
    impl Tmp {
        fn new(test: &str) -> Tmp {
            let p = std::env::temp_dir().join(format!("cs_learn_gate_ledger_{test}_{}.jsonl", std::process::id()));
            let _ = fs::remove_file(&p);
            Tmp(p)
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) { let _ = fs::remove_file(&self.0); }
    }

    fn ans(check: &str, hash: &str, state: CheckState, answer: Answer, evidence: Value) -> CheckAnswer {
        CheckAnswer { check: check.into(), check_hash: hash.into(), state, answer, evidence }
    }
    fn passed(check: &str, hash: &str) -> CheckAnswer { ans(check, hash, CheckState::Gating, Answer::Passed, json!({ "gain": 3 })) }
    fn failed(check: &str, hash: &str, reason: &str) -> CheckAnswer {
        ans(check, hash, CheckState::Gating, Answer::Failed(reason.into()), json!({ "evidence_marker": 4217, "games": [1, 2] }))
    }
    fn not_asked(check: &str, hash: &str) -> CheckAnswer { ans(check, hash, CheckState::Gating, Answer::NotAsked, Value::Null) }

    /// One judging, with defaults: kept on choosing set A by measure M, resting on `base`, having passed g1 under h1, under the full profile.
    #[derive(Clone)]
    struct J { at: &'static str, key: &'static str, verdict: Verdict, answers: Vec<CheckAnswer>, full: bool, choosing: &'static str, measure: &'static str, rests_on: Vec<&'static str> }
    impl J {
        fn kept(key: &'static str) -> J {
            J { at: "t1", key, verdict: Verdict::Kept, answers: vec![passed("g1", "h1")], full: true, choosing: "A", measure: "M", rests_on: vec!["base"] }
        }
        /// Refused by g2 (no gain) after passing g1; g3 not asked.
        fn refused(key: &'static str) -> J {
            J {
                verdict: Verdict::Refused { check: "g2".into(), reason: "no_gain".into(), rules_out: RulesOut::Nothing },
                answers: vec![passed("g1", "h1"), failed("g2", "h2", "no_gain"), not_asked("g3", "h3")],
                ..J::kept(key)
            }
        }
        fn not_decided(key: &'static str) -> J {
            J {
                verdict: Verdict::NotDecided { check: "g2".into(), why: "too few games".into() },
                answers: vec![passed("g1", "h1"), ans("g2", "h2", CheckState::Gating, Answer::NotDecided("too few games".into()), Value::Null)],
                ..J::kept(key)
            }
        }
        fn row(&self) -> Row {
            Row::Verdict {
                at: self.at.into(),
                name: format!("the candidate {}", self.key),
                key: self.key.into(),
                rests_on: self.rests_on.iter().map(|s| s.to_string()).collect(),
                verdict: self.verdict.clone(),
                answers: self.answers.clone(),
                profile: "core".into(),
                profile_hash: "p1".into(),
                full: self.full,
                choosing: self.choosing.into(),
                measure: self.measure.into(),
            }
        }
    }

    fn now(checks: &[(&str, &str)]) -> Now {
        Now { checks: checks.iter().map(|(c, h)| (c.to_string(), h.to_string())).collect(), choosing: "A".into(), measure: "M".into(), keys: vec!["base".into()] }
    }

    fn waiver(key: &str, check: &str, hash: &str, rests_on: &[&str]) -> Row {
        Row::Waiver {
            at: "t5".into(), key: key.into(), check: check.into(), check_hash: hash.into(), reason: "judged by hand".into(),
            rests_on: rests_on.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn ledger_with(t: &Tmp, rows: &[Row]) -> Ledger {
        let mut l = Ledger::open(&t.0).unwrap();
        for r in rows { l.append(r.clone()).unwrap(); }
        l
    }

    #[test]
    fn round_trip_of_every_variant_is_exact() {
        let evidence = json!({ "f": 0.1, "neg": -7, "big": u64::MAX, "nested": { "list": [true, null, "x", 2.5e-300] } });
        let every_answer = vec![
            ans("a", "ha", CheckState::Gating, Answer::Passed, evidence.clone()),
            ans("b", "hb", CheckState::Advisory, Answer::Failed("degenerate".into()), json!([1, 2, 3])),
            ans("c", "hc", CheckState::Retired, Answer::NotDecided("budget spent".into()), Value::Null),
            ans("d", "hd", CheckState::Gating, Answer::NotAsked, json!("")),
        ];
        let mut rows = vec![J { answers: every_answer.clone(), full: false, ..J::kept("k") }.row(), J::not_decided("k").row()];
        for r in [RulesOut::Nothing, RulesOut::Narrower, RulesOut::Wider] {
            rows.push(J { verdict: Verdict::Refused { check: "b".into(), reason: "degenerate".into(), rules_out: r }, answers: every_answer.clone(), ..J::kept("k") }.row());
        }
        rows.push(waiver("k", "b", "hb", &["base", "other"]));
        rows.push(Row::Audit { at: "t9".into(), sealed: "S".into(), measure: "M".into(), kept: vec!["k".into(), "j".into()], right: u64::MAX, of: u64::MAX });
        rows.push(Row::Audit { at: "".into(), sealed: "S".into(), measure: "M".into(), kept: vec![], right: 0, of: 0 });
        for row in rows {
            assert_eq!(row_from_json(&row_to_json(&row)).unwrap(), row);
            let line = serde_json::to_string(&row_to_json(&row)).unwrap();
            assert!(!line.contains('\n'));
            assert_eq!(row_from_json(&serde_json::from_str(&line).unwrap()).unwrap(), row);
        }
    }

    #[test]
    fn the_reader_is_strict() {
        let good = row_to_json(&J::kept("k").row());
        let mut missing = good.clone();
        missing.as_object_mut().unwrap().remove("measure");
        assert!(row_from_json(&missing).unwrap_err().contains("measure"));
        let mut extra = good.clone();
        extra.as_object_mut().unwrap().insert("score".into(), json!(1));
        assert!(row_from_json(&extra).unwrap_err().contains("score"));
        let mut kind = good.clone();
        kind["row"] = json!("verdicts");
        assert!(row_from_json(&kind).is_err());
        let mut typed = good.clone();
        typed["full"] = json!("yes");
        assert!(row_from_json(&typed).is_err());
        let mut nested = good;
        nested["answers"][0]["answer"] = json!({ "is": "passed", "why": "x" });
        assert!(row_from_json(&nested).is_err());
        assert!(row_from_json(&json!([1])).is_err());
    }

    #[test]
    fn appends_keep_the_old_bytes_as_a_prefix_and_a_reopened_ledger_reads_the_same_rows() {
        let t = Tmp::new("prefix");
        let mut l = Ledger::open(&t.0).unwrap();
        assert!(t.0.exists());
        assert!(l.rows().is_empty());
        l.append(J::kept("k1").row()).unwrap();
        let before = fs::read(&t.0).unwrap();
        l.append(J::refused("k2").row()).unwrap();
        l.append(waiver("k1", "g2", "h2", &["base"])).unwrap();
        l.append(Row::Audit { at: "t9".into(), sealed: "S".into(), measure: "M".into(), kept: vec!["k1".into()], right: 3, of: 4 }).unwrap();
        let after = fs::read(&t.0).unwrap();
        assert!(after.len() > before.len() && after.starts_with(&before));
        assert_eq!(after.iter().filter(|b| **b == b'\n').count(), 4);
        let again = Ledger::open(&t.0).unwrap();
        assert_eq!(again.rows(), l.rows());
        assert_eq!(fs::read(&t.0).unwrap(), after, "opening rewrites nothing");
    }

    #[test]
    fn a_broken_line_is_an_error_naming_it() {
        let t = Tmp::new("broken");
        let good = serde_json::to_string(&row_to_json(&J::kept("k1").row())).unwrap();
        let other = serde_json::to_string(&row_to_json(&J::kept("k2").row())).unwrap();
        fs::write(&t.0, format!("{good}\n{{not json\n{other}\n")).unwrap();
        assert!(Ledger::open(&t.0).unwrap_err().contains("line 2"));
        fs::write(&t.0, format!("{good}\n{{\"row\": \"verdict\"}}\n")).unwrap();
        assert!(Ledger::open(&t.0).unwrap_err().contains("line 2"));
        fs::write(&t.0, format!("{good}\n\n{other}\n")).unwrap();
        assert!(Ledger::open(&t.0).unwrap_err().contains("line 2"));
        fs::write(&t.0, format!("{good}\n{other}")).unwrap();
        assert!(Ledger::open(&t.0).unwrap_err().contains("line 2"), "a last line not ended is a write cut short");
        // a file holding a second judging that the rule would refuse is refused on reading too
        fs::write(&t.0, format!("{good}\n{good}\n")).unwrap();
        let e = Ledger::open(&t.0).unwrap_err();
        assert!(e.contains("line 2") && e.contains("gating again is refused"), "{e}");
    }

    #[test]
    fn gating_again_is_refused_and_judging_again_after_expiry_or_not_decided_is_allowed() {
        let t = Tmp::new("final");
        let mut l = Ledger::open(&t.0).unwrap();
        l.append(J::kept("k").row()).unwrap();
        let e = l.append(J { at: "t2", ..J::kept("k") }.row()).unwrap_err();
        assert!(e.contains("gating again is refused"), "{e}");
        // the same terms with another outcome are still gating again
        assert!(l.append(J::refused("k").row()).unwrap_err().contains("gating again is refused"));
        // a check the earlier row did not name changes nothing
        let wider = J { answers: vec![passed("g1", "h1"), passed("g9", "h9")], ..J::kept("k") };
        assert!(l.append(wider.row()).unwrap_err().contains("gating again is refused"));
        // expired: by the measure, then by the choosing set, then by rests_on, then by a mended check
        l.append(J { measure: "M2", ..J::kept("k") }.row()).unwrap();
        l.append(J { measure: "M2", choosing: "B", ..J::kept("k") }.row()).unwrap();
        l.append(J { measure: "M2", choosing: "B", rests_on: vec!["base", "k0"], ..J::kept("k") }.row()).unwrap();
        l.append(J { measure: "M2", choosing: "B", rests_on: vec!["k0", "base"], answers: vec![passed("g1", "h1b")], ..J::kept("k") }.row()).unwrap();
        assert!(l.append(J { measure: "M2", choosing: "B", rests_on: vec!["k0", "base"], answers: vec![passed("g1", "h1b")], ..J::kept("k") }.row()).is_err());
        // not decided may be judged again, once
        l.append(J::not_decided("n").row()).unwrap();
        l.append(J::not_decided("n").row()).unwrap();
        l.append(J::kept("n").row()).unwrap();
        assert!(l.append(J::kept("n").row()).unwrap_err().contains("gating again is refused"));
        // a refusal stands while its check is asked again gating under the same hash; it is judged again once that check no longer gates or is mended
        l.append(J::refused("r").row()).unwrap();
        assert!(l.append(J::refused("r").row()).is_err());
        let advisory = J { answers: vec![passed("g1", "h1"), ans("g2", "h2", CheckState::Advisory, Answer::Failed("no_gain".into()), Value::Null)], ..J::kept("r") };
        l.append(advisory.row()).unwrap();
        l.append(J::refused("s").row()).unwrap();
        l.append(J { answers: vec![passed("g1", "h1"), passed("g2", "h2b")], ..J::kept("s") }.row()).unwrap();
        // a malformed verdict row is refused
        assert!(l.append(J { answers: vec![passed("g1", "h1"), passed("g1", "h1")], ..J::kept("m") }.row()).unwrap_err().contains("twice"));
        assert!(l.append(J { answers: vec![passed("g1", "h1")], ..J::refused("m") }.row()).is_err());
        // what the handle holds is what is on the disk
        assert_eq!(Ledger::open(&t.0).unwrap().rows(), l.rows());
    }

    #[test]
    fn a_second_writer_is_detected() {
        let t = Tmp::new("writers");
        let mut a = Ledger::open(&t.0).unwrap();
        let mut b = Ledger::open(&t.0).unwrap();
        a.append(J::kept("k").row()).unwrap();
        assert!(b.append(J::kept("k").row()).unwrap_err().contains("another writer"));
        assert_eq!(Ledger::open(&t.0).unwrap().rows().len(), 1);
    }

    #[test]
    fn standing_kept_with_nothing_missing() {
        let t = Tmp::new("kept_full");
        let l = ledger_with(&t, &[J::kept("k").row()]);
        assert_eq!(l.standing("k", &now(&[("g1", "h1")])), StandingNow::Kept { full: true, not_asked: vec![] });
        let t2 = Tmp::new("kept_lesser");
        let l2 = ledger_with(&t2, &[J { full: false, ..J::kept("k") }.row()]);
        assert_eq!(l2.standing("k", &now(&[("g1", "h1")])), StandingNow::Kept { full: false, not_asked: vec![] });
    }

    #[test]
    fn standing_kept_with_a_new_gating_check_not_asked() {
        let t = Tmp::new("kept_new_check");
        let l = ledger_with(&t, &[J::kept("k").row()]);
        assert_eq!(l.standing("k", &now(&[("g1", "h1"), ("g2", "h2")])), StandingNow::Kept { full: true, not_asked: vec!["g2".into()] });
        // an answer other than passed is no pass: a check advisory then, gating now, is not asked
        let t2 = Tmp::new("kept_advisory_then");
        let then = J { answers: vec![passed("g1", "h1"), ans("g2", "h2", CheckState::Advisory, Answer::NotDecided("few".into()), Value::Null)], ..J::kept("k") };
        let l2 = ledger_with(&t2, &[then.row()]);
        assert_eq!(l2.standing("k", &now(&[("g1", "h1"), ("g2", "h2")])), StandingNow::Kept { full: true, not_asked: vec!["g2".into()] });
    }

    #[test]
    fn standing_kept_with_a_mended_check() {
        let t = Tmp::new("kept_mended");
        let l = ledger_with(&t, &[J { answers: vec![passed("g1", "h1"), passed("g2", "h2")], ..J::kept("k") }.row()]);
        assert_eq!(l.standing("k", &now(&[("g1", "h1"), ("g2", "h2-mended")])), StandingNow::Kept { full: true, not_asked: vec!["g2".into()] });
    }

    #[test]
    fn standing_a_waiver_covers_a_check_while_in_force() {
        let t = Tmp::new("waiver");
        let l = ledger_with(&t, &[J::kept("k").row(), waiver("k", "g2", "h2", &["base"]), waiver("k", "g2", "h2", &["base"]), waiver("j", "g2", "h2", &["gone"])]);
        let n = now(&[("g1", "h1"), ("g2", "h2")]);
        assert_eq!(l.standing("k", &n), StandingNow::Kept { full: true, not_asked: vec![] });
        let in_force = l.waivers_in_force(&n);
        assert_eq!(in_force.len(), 1, "the latest waiver for (k, g2) only; j's rests on a key not valid now");
        assert!(std::ptr::eq(in_force[0], &l.rows()[2]));
        // the waived check mended: the waiver is no longer in force
        let mended = now(&[("g1", "h1"), ("g2", "h2b")]);
        assert_eq!(l.standing("k", &mended), StandingNow::Kept { full: true, not_asked: vec!["g2".into()] });
        assert!(l.waivers_in_force(&mended).is_empty());
        // what the waiver rests on no longer valid: not in force either
        let t2 = Tmp::new("waiver_rests");
        let l2 = ledger_with(&t2, &[J::kept("k").row(), waiver("k", "g2", "h2", &["base", "w"])]);
        assert_eq!(l2.standing("k", &n), StandingNow::Kept { full: true, not_asked: vec!["g2".into()] });
        let mut with_w = n.clone();
        with_w.keys.push("w".into());
        assert_eq!(l2.standing("k", &with_w), StandingNow::Kept { full: true, not_asked: vec![] });
        assert_eq!(l2.waivers_in_force(&with_w).len(), 1);
    }

    #[test]
    fn standing_expired_by_measure_by_choosing_and_by_rests_on() {
        let t = Tmp::new("expired");
        let l = ledger_with(&t, &[J::kept("k").row()]);
        let n = now(&[("g1", "h1")]);
        assert!(matches!(l.standing("k", &Now { measure: "M2".into(), ..n.clone() }), StandingNow::Expired { what } if what.contains("measure")));
        assert!(matches!(l.standing("k", &Now { choosing: "B".into(), ..n.clone() }), StandingNow::Expired { what } if what.contains("choosing")));
        assert!(matches!(l.standing("k", &Now { keys: vec!["other".into()], ..n.clone() }), StandingNow::Expired { what } if what.contains("base")));
    }

    #[test]
    fn standing_of_a_refusal_expires_with_its_checks_hash() {
        let t = Tmp::new("refusal");
        let l = ledger_with(&t, &[J::refused("r").row()]);
        let n = now(&[("g1", "h1"), ("g2", "h2"), ("g3", "h3")]);
        assert_eq!(l.standing("r", &n), StandingNow::Refused { check: "g2".into(), reason: "no_gain".into() });
        // another check mended: the refusal stands
        assert_eq!(l.standing("r", &now(&[("g1", "h1b"), ("g2", "h2"), ("g3", "h3b")])), StandingNow::Refused { check: "g2".into(), reason: "no_gain".into() });
        // the refusing check mended
        assert!(matches!(l.standing("r", &now(&[("g1", "h1"), ("g2", "h2b")])), StandingNow::Expired { what } if what.contains("g2") && what.contains("h2b")));
        // the refusing check gating no more
        assert!(matches!(l.standing("r", &now(&[("g1", "h1")])), StandingNow::Expired { what } if what.contains("does not gate")));
    }

    #[test]
    fn standing_unknown_and_not_decided() {
        let t = Tmp::new("unknown");
        let l = ledger_with(&t, &[J::not_decided("n").row(), waiver("w", "g1", "h1", &[])]);
        let n = now(&[("g1", "h1")]);
        assert_eq!(l.standing("nobody", &n), StandingNow::Unknown);
        assert_eq!(l.standing("w", &n), StandingNow::Unknown, "a waiver is no verdict");
        assert_eq!(l.standing("n", &n), StandingNow::NotDecided);
    }

    #[test]
    fn stream_counts_the_verdicts_of_one_choosing_set() {
        let t = Tmp::new("stream");
        let l = ledger_with(&t, &[
            J::kept("a").row(), J::refused("b").row(), J::not_decided("c").row(),
            J { choosing: "B", ..J::kept("d") }.row(), waiver("a", "g2", "h2", &[]),
        ]);
        assert_eq!(l.stream("A"), Stream { judged: 3, kept: 1 });
        assert_eq!(l.stream("B"), Stream { judged: 1, kept: 1 });
        assert_eq!(l.stream("C"), Stream::default());
    }

    #[test]
    fn refused_hands_the_reason_and_no_evidence() {
        let t = Tmp::new("refused");
        let narrower = J {
            verdict: Verdict::Refused { check: "g2".into(), reason: "degenerate".into(), rules_out: RulesOut::Narrower },
            answers: vec![passed("g1", "h1"), failed("g2", "h2", "degenerate")],
            ..J::kept("b")
        };
        let l = ledger_with(&t, &[
            J::refused("a").row(), narrower.row(), J { choosing: "B", ..J::refused("c") }.row(),
            // a, refused, is judged again after g2 is mended and kept: the proposer is no longer handed its refusal
            J { answers: vec![passed("g1", "h1"), passed("g2", "h2b")], ..J::kept("a") }.row(),
        ]);
        let got = l.refused("A");
        assert_eq!(got, vec![Refusal { name: "the candidate b".into(), key: "b".into(), check: "g2".into(), reason: "degenerate".into(), rules_out: RulesOut::Narrower }]);
        let printed = format!("{got:?}");
        assert!(!printed.contains("4217") && !printed.contains("evidence"), "{printed}");
        assert_eq!(l.refused("B").len(), 1);
        assert!(l.refused("C").is_empty());
    }

    #[test]
    fn worth_counts_asked_failed_and_an_overturned_refusal() {
        let t = Tmp::new("worth");
        let l = ledger_with(&t, &[
            J::refused("a").row(),
            J::refused("b").row(),
            J::kept("c").row(),
            // a is judged again after g2 is mended, and kept: one refusal of g2 overturned
            J { at: "t3", answers: vec![passed("g1", "h1"), passed("g2", "h2b"), passed("g3", "h3")], ..J::kept("a") }.row(),
        ]);
        let w = l.worth();
        let by = |c: &str| w.iter().find(|x| x.check == c).unwrap().clone();
        assert_eq!(w.iter().map(|x| x.check.as_str()).collect::<Vec<_>>(), vec!["g1", "g2", "g3"]);
        assert_eq!(by("g1"), CheckWorth { check: "g1".into(), asked: 4, failed: 0, overturned: 0, ever_failed: false });
        assert_eq!(by("g2"), CheckWorth { check: "g2".into(), asked: 3, failed: 2, overturned: 1, ever_failed: true });
        assert_eq!(by("g3"), CheckWorth { check: "g3".into(), asked: 1, failed: 0, overturned: 0, ever_failed: false });
    }
}
