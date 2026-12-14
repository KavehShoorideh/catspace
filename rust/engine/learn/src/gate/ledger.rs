//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep": INTERFACE, REVISED AFTER TWO SWEEPS (i) and (v), THE FRAMEWORK REVISED 2 to 6; ledger row
//! 118; piece: the sleep). THE LEDGER: the append-only file of verdicts, checks asked alone, waivers, the lifting of waivers and audits (`gate::Row`), one JSON
//! object a line. Builder A of PLAN 80; `admits` and `Row::Lifted` added by builder D (the follow-up of the runner).
//!
//! THE INTERFACE (what it takes, what it returns, who calls it):
//!   `Ledger::open(path)`           the file, created if absent, and every row in it. A line that does not parse, a line not ended by a newline (a write cut
//!                                  short), or a row `admits` would have refused after the lines before it, is an ERROR naming its line: nothing is skipped
//!                                  (fail closed).
//!   `admits(row)`                  THE ONE STATEMENT of what `append` accepts after the rows held: `Ok` or the reason it is refused. It writes nothing. Called by
//!                                  `append` and `open`, and by `runner` before it asks any check, so that nothing is asked whose answer could not be written.
//!                                  Nothing else decides admission. THE DECISION IS FINAL (the idea loop of 2026-10-05, `docs/LOOP.md`), and a row that would
//!                                  decide again is refused with "gating again is refused":
//!                                  - A VERDICT ROW names each check once, a refusal names its check among its answers, and it is refused when the key's latest
//!                                    verdict ON THE SAME choosing set and measure still stands under the new row's own terms: the same `rests_on` (as sets),
//!                                    and the same hash for every check both rows name (a check the earlier row did NOT ask, `NotAsked`, gave no answer and is
//!                                    not compared); and, for a refusal, the new row names the refusing check, gating, under the same hash. A verdict whose
//!                                    earlier one there was `NotDecided` may always be judged again.
//!                                  - AN ASKED ROW (one check asked alone, `Row::Asked`) is admitted only for a key whose latest verdict is kept, must carry an
//!                                    answer (not `NotAsked`), and is refused when that check under that hash was already answered `Passed` by the verdict, or
//!                                    `Passed` or `Failed` by an asked row written after it.
//!                                  - A WAIVER ROW needs a reason that is not empty.
//!                                  - A LIFTED ROW (`Row::Lifted`, the end of a waiver) needs a reason that is not empty and a waiver of that (key, check) in
//!                                    force BY THE ROWS ALONE: one written, and none lifted since the latest of them (no hash and no `now` are read).
//!   `append(row)`                  called by `runner` only. `admits`, then one line written in append mode, flushed and synced; the file is never truncated or
//!                                  rewritten. A file that grew under this handle (a second writer) is an error.
//!   `rows()`                       every row, in the order written. Read by anyone.
//!   `stream(choosing)`             `Stream { judged, kept }`: the verdict rows on that choosing set and those of them kept (an asked row is no verdict and is
//!                                  not counted). Read by `runner` for `Asked`.
//!   `standing(key, now)`           `StandingNow`, computed when read and never stored. The latest verdict row of the key decides (an asked row is no verdict).
//!                                  `Unknown` if none. `Expired` if its choosing set or measure is not `now`'s, if one of its `rests_on` is not in `now.keys`,
//!                                  or, for a refusal, if the refusing check does not gate now or gates under another hash. For a kept row, each check of
//!                                  `now.checks` has an answer in force: the latest, under the hash of now, among the verdict's own answer and the asked rows
//!                                  written after the verdict. A waiver in force covers the check whatever that answer; else `Passed` covers it; else a
//!                                  `Failed` in force from an asked row makes the standing `Refused { check, reason }` (the first such asked row in the file);
//!                                  else the check is named in `not_asked` of `Kept { full, not_asked }`. A waiver is in force while its check hash is the one
//!                                  in `now.checks`, every key it rests on is in `now.keys`, and no `Lifted` row of its (key, check) was written after it (a
//!                                  waiver written after a lift is in force again).
//!   `refused(choosing)`            `Vec<Refusal>`: what the proposer is handed, one per key whose latest verdict on that choosing set is a refusal, or is kept and
//!                                  was then refused by a gating check asked alone (for each check, the latest asked row after that verdict and before the key's
//!                                  next verdict; `rules_out` `Nothing`, since an asked row carries none): its name, key, the check, the reason and what it
//!                                  rules out. No evidence and no number. In the order of the rows that refused.
//!   `worth()`                      `Vec<CheckWorth>`, one per check name over every verdict row and asked row, by name: how often asked (an answer other than
//!                                  `NotAsked`), how often failed (gating or advisory), how many keys it refused (a refused verdict, or a gating `Failed` asked
//!                                  alone) that have a LATER kept verdict or a later `Passed` of that check asked alone, whether it ever failed. A waiver and
//!                                  its lifting count for nothing here.
//!   `waivers_in_force(now)`        the waiver rows in force now (lifted ones are not), the latest one for each (key, check), in the order written.
//!   `row_to_json`, `row_from_json` the form of one line, every variant and every nested enum, the round trip exact. The reader is strict: a missing field, an
//!                                  unknown field, a value of the wrong type or an unknown tag is an error.
//! It reads no clock (a row's `at` is the caller's), asks no check, knows no profile and nothing of any game.
//!
//! THE FORM OF A LINE. A row: `{"row": "verdict" | "asked" | "waiver" | "lifted" | "audit", ...the fields of `gate::Row` by their names}`; the `answer` of an asked row
//! is a check's answer in the form of an entry of a verdict's `answers`: `{"check", "check_hash", "state", "answer", "evidence"}`. A verdict: `{"is": "kept"}`,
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
    /// ended by a newline, or a row that `admits` refuses after the lines before it, is an error naming the line.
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
        let mut ledger = Ledger { path: path.to_path_buf(), rows: Vec::new(), len };
        if !text.is_empty() {
            let Some(body) = text.strip_suffix('\n') else {
                let n = text.split('\n').count();
                return Err(format!("ledger {at}: line {n} is not ended by a newline (a write cut short?)"));
            };
            for (i, line) in body.split('\n').enumerate() {
                let n = i + 1;
                let value: Value = serde_json::from_str(line).map_err(|e| format!("ledger {at}: line {n} is not JSON: {e}"))?;
                let row = row_from_json(&value).map_err(|e| format!("ledger {at}: line {n}: {e}"))?;
                ledger.admits(&row).map_err(|e| format!("ledger {at}: line {n}: {e}"))?;
                ledger.rows.push(row);
            }
        }
        Ok(ledger)
    }

    /// THE ONE STATEMENT of what `append` accepts after the rows held (see the head of the file): `Ok`, or the reason the row is refused. It writes nothing.
    pub fn admits(&self, row: &Row) -> Result<(), String> {
        match row {
            Row::Verdict { .. } => admit_verdict(&self.rows, row),
            Row::Asked { key, answer, .. } => admit_asked(&self.rows, key, answer),
            Row::Waiver { key, check, reason, .. } => {
                if reason.trim().is_empty() { return Err(format!("a waiver of the check {check} for {key} needs a reason")); }
                Ok(())
            }
            Row::Lifted { key, check, reason, .. } => admit_lifted(&self.rows, key, check, reason),
            Row::Audit { .. } => Ok(()),
        }
    }

    /// Appends one row: `admits`, then one line in append mode, flushed and synced; refuses to write when the file is not the length this handle knows.
    pub fn append(&mut self, row: Row) -> Result<(), String> {
        let at = self.path.display();
        self.admits(&row)?;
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

    /// THE STREAM OF ONE CHECK on one choosing set (see `Stream`): its answers there, in verdict rows on that set and in rows asked alone of a key whose latest
    /// verdict before the row is on that set, and how many of them passed. `NotAsked` is no answer.
    pub fn stream_of(&self, choosing_key: &str, check: &str) -> Stream {
        let mut s = Stream::default();
        let mut set_of: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
        let count = |a: &Answer, s: &mut Stream| match a {
            Answer::NotAsked => {}
            Answer::Passed => { s.judged += 1; s.kept += 1; }
            _ => s.judged += 1,
        };
        for row in &self.rows {
            match row {
                Row::Verdict { key, choosing, answers, .. } => {
                    set_of.insert(key.as_str(), choosing.as_str());
                    if choosing == choosing_key {
                        for a in answers.iter().filter(|a| a.check == check) { count(&a.answer, &mut s); }
                    }
                }
                Row::Asked { key, answer, .. } if answer.check == check && set_of.get(key.as_str()) == Some(&choosing_key) => count(&answer.answer, &mut s),
                _ => {}
            }
        }
        s
    }

    /// The standing of a key as `now` reads it. Computed here, never stored.
    pub fn standing(&self, key: &str, now: &Now) -> StandingNow {
        let Some((i, v)) = latest_in(&self.rows, key) else { return StandingNow::Unknown };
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
                let asked: Vec<(usize, &str, &CheckAnswer)> = asked_in(&self.rows, key, i + 1, self.rows.len()).collect();
                let mut not_asked = Vec::new();
                let mut refused_by: Option<(usize, &CheckAnswer)> = None;
                for (check, hash) in &now.checks {
                    if self.waived(key, check, now) { continue; }
                    let under_now = |a: &CheckAnswer| &a.check == check && &a.check_hash == hash;
                    // the answer in force: the latest under the hash of now, an asked row written after the verdict before the verdict's own answer
                    let in_force = asked.iter().rev().find(|(_, _, a)| under_now(a)).map(|(j, _, a)| (Some(*j), *a))
                        .or_else(|| v.answers.iter().find(|a| under_now(a)).map(|a| (None, a)));
                    match in_force {
                        Some((_, a)) if a.answer == Answer::Passed => {}
                        Some((Some(j), a)) if matches!(a.answer, Answer::Failed(_)) => {
                            if refused_by.map_or(true, |(first, _)| j < first) { refused_by = Some((j, a)); }
                        }
                        _ => not_asked.push(check.clone()),
                    }
                }
                match refused_by {
                    Some((_, CheckAnswer { check, answer: Answer::Failed(reason), .. })) => StandingNow::Refused { check: check.clone(), reason: reason.clone() },
                    _ => StandingNow::Kept { full: v.full, not_asked },
                }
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

    /// What the proposer is handed: one refusal per key whose latest verdict on this choosing set is a refusal, or is kept and was then refused by a gating
    /// check asked alone; in the order of the rows that refused.
    pub fn refused(&self, choosing_key: &str) -> Vec<Refusal> {
        let mut latest: BTreeMap<&str, usize> = BTreeMap::new();
        for (i, row) in self.rows.iter().enumerate() {
            if let Some(v) = verdict_of(row) {
                if v.choosing == choosing_key { latest.insert(v.key, i); }
            }
        }
        let mut out: Vec<(usize, Refusal)> = Vec::new();
        for (key, i) in latest {
            let Some(v) = verdict_of(&self.rows[i]) else { continue };
            match v.verdict {
                Verdict::Refused { check, reason, rules_out } => out.push((i, Refusal {
                    name: v.name.to_string(), key: key.to_string(), check: check.clone(), reason: reason.clone(), rules_out: *rules_out,
                })),
                Verdict::Kept => {
                    // for each check, the latest asked row after this verdict and before the key's next one
                    let mut last: BTreeMap<&str, (usize, &CheckAnswer)> = BTreeMap::new();
                    for (j, _, a) in asked_in(&self.rows, key, i + 1, next_verdict(&self.rows, key, i)) { last.insert(a.check.as_str(), (j, a)); }
                    let first = last.into_values()
                        .filter(|(_, a)| a.state == CheckState::Gating && matches!(a.answer, Answer::Failed(_)))
                        .min_by_key(|(j, _)| *j);
                    if let Some((j, CheckAnswer { check, answer: Answer::Failed(reason), .. })) = first {
                        out.push((j, Refusal { name: v.name.to_string(), key: key.to_string(), check: check.clone(), reason: reason.clone(), rules_out: RulesOut::Nothing }));
                    }
                }
                Verdict::NotDecided { .. } => {}
            }
        }
        out.sort_by_key(|(i, _)| *i);
        out.into_iter().map(|(_, r)| r).collect()
    }

    /// The worth of every check named in a verdict row or an asked row, by check name.
    pub fn worth(&self) -> Vec<CheckWorth> {
        fn tally<'a>(by: &mut BTreeMap<&'a str, CheckWorth>, a: &'a CheckAnswer) {
            let w = by.entry(a.check.as_str()).or_insert_with(|| CheckWorth { check: a.check.clone(), asked: 0, failed: 0, overturned: 0, ever_failed: false });
            if a.answer != Answer::NotAsked { w.asked += 1; }
            if matches!(a.answer, Answer::Failed(_)) { w.failed += 1; w.ever_failed = true; }
        }
        let mut by: BTreeMap<&str, CheckWorth> = BTreeMap::new();
        let mut last_kept: BTreeMap<&str, usize> = BTreeMap::new();
        let mut last_passed_alone: BTreeMap<(&str, &str), usize> = BTreeMap::new();
        // (row, key, check) of every refusal: a refused verdict, or a gating failure asked alone
        let mut refusals: Vec<(usize, &str, &str)> = Vec::new();
        for (i, row) in self.rows.iter().enumerate() {
            if let Some(v) = verdict_of(row) {
                match v.verdict {
                    Verdict::Kept => { last_kept.insert(v.key, i); }
                    Verdict::Refused { check, .. } => refusals.push((i, v.key, check.as_str())),
                    Verdict::NotDecided { .. } => {}
                }
                for a in v.answers { tally(&mut by, a); }
            } else if let Row::Asked { key, answer, .. } = row {
                tally(&mut by, answer);
                match answer.answer {
                    Answer::Passed => { last_passed_alone.insert((key.as_str(), answer.check.as_str()), i); }
                    Answer::Failed(_) if answer.state == CheckState::Gating => refusals.push((i, key.as_str(), answer.check.as_str())),
                    _ => {}
                }
            }
        }
        let mut overturned: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        for (i, key, check) in refusals {
            let later = |at: Option<&usize>| at.is_some_and(|&k| k > i);
            if later(last_kept.get(key)) || later(last_passed_alone.get(&(key, check))) { overturned.entry(check).or_default().insert(key); }
        }
        for (check, keys) in overturned {
            if let Some(w) = by.get_mut(check) { w.overturned = keys.len() as u64; }
        }
        by.into_values().collect()
    }

    /// The waiver rows in force now (their check gates under the same hash, every key they rest on is valid, and no lifting of their (key, check) was written
    /// after them), the latest one for each (key, check), in the order written.
    pub fn waivers_in_force(&self, now: &Now) -> Vec<&Row> {
        let mut seen: BTreeSet<(&str, &str)> = BTreeSet::new();
        let mut out: Vec<&Row> = Vec::new();
        for (i, row) in self.rows.iter().enumerate().rev() {
            if let Row::Waiver { key, check, .. } = row {
                if in_force(&self.rows, i, now) && seen.insert((key.as_str(), check.as_str())) { out.push(row); }
            }
        }
        out.reverse();
        out
    }

    // -------------------------------------------------------------------------------------------------------------------------- private

    fn verdicts(&self) -> impl Iterator<Item = V<'_>> { self.rows.iter().filter_map(verdict_of) }

    fn waived(&self, key: &str, check: &str, now: &Now) -> bool {
        self.rows.iter().enumerate().any(|(i, row)| matches!(row, Row::Waiver { key: k, check: c, .. } if k == key && c == check) && in_force(&self.rows, i, now))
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

/// The latest verdict row of a key, with its place in the rows. An asked row is no verdict.
fn latest_in<'a>(rows: &'a [Row], key: &str) -> Option<(usize, V<'a>)> {
    rows.iter().enumerate().rev().find_map(|(i, r)| verdict_of(r).filter(|v| v.key == key).map(|v| (i, v)))
}

/// The place of the key's first verdict row after `after`, or the end of the rows.
fn next_verdict(rows: &[Row], key: &str, after: usize) -> usize {
    (after + 1..rows.len()).find(|&j| verdict_of(&rows[j]).is_some_and(|v| v.key == key)).unwrap_or(rows.len())
}

/// The asked rows of a key among `rows[from..to]`: their place, their `at` and their answer.
fn asked_in<'a>(rows: &'a [Row], key: &'a str, from: usize, to: usize) -> impl Iterator<Item = (usize, &'a str, &'a CheckAnswer)> + 'a {
    rows.iter().enumerate().take(to).skip(from).filter_map(move |(j, r)| match r {
        Row::Asked { at, key: k, answer } if k == key => Some((j, at.as_str(), answer)),
        _ => None,
    })
}

fn hash_in<'a>(answers: &'a [CheckAnswer], check: &str) -> Option<&'a str> {
    answers.iter().find(|a| a.check == check).map(|a| a.check_hash.as_str())
}

fn now_hash<'a>(now: &'a Now, check: &str) -> Option<&'a str> {
    now.checks.iter().find(|(c, _)| c == check).map(|(_, h)| h.as_str())
}

/// Whether the waiver row `rows[i]` is in force now: its check gates under its hash, every key it rests on is valid, and it was not lifted since.
fn in_force(rows: &[Row], i: usize, now: &Now) -> bool {
    match &rows[i] {
        Row::Waiver { key, check, check_hash, rests_on, .. } => {
            now_hash(now, check) == Some(check_hash.as_str()) && rests_on.iter().all(|k| now.keys.contains(k)) && !lifted_after(rows, i, key, check)
        }
        _ => false,
    }
}

/// Whether a `Lifted` row of (key, check) was written after `rows[i]`.
fn lifted_after(rows: &[Row], i: usize, key: &str, check: &str) -> bool {
    rows[i + 1..].iter().any(|r| matches!(r, Row::Lifted { key: k, check: c, .. } if k == key && c == check))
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

/// Whether the verdict row `row` may follow `rows`: it names each check once, a refusal names its check among its answers, and the decision is final.
fn admit_verdict(rows: &[Row], row: &Row) -> Result<(), String> {
    let Some(new) = verdict_of(row) else { return Ok(()) };
    let mut named: BTreeSet<&str> = BTreeSet::new();
    for a in new.answers {
        if !named.insert(a.check.as_str()) { return Err(format!("the verdict row of {} names the check {} twice", new.key, a.check)); }
    }
    if let Verdict::Refused { check, .. } = new.verdict {
        if !named.contains(check.as_str()) { return Err(format!("the verdict row of {} is refused by {check} but holds no answer of it", new.key)); }
    }
    // the key's latest verdict on the same choosing set and measure, not only its latest verdict: judging on another set between does not open the first again
    let same_terms = rows.iter().rev().filter_map(verdict_of).find(|v| v.key == new.key && v.choosing == new.choosing && v.measure == new.measure);
    if let Some(old) = same_terms {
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

/// Whether one check may be asked alone of `key`: its latest verdict is kept, the row carries an answer, and that check under that hash has not already been
/// answered `Passed` by the verdict or `Passed` or `Failed` by an asked row after it.
fn admit_asked(rows: &[Row], key: &str, answer: &CheckAnswer) -> Result<(), String> {
    if answer.answer == Answer::NotAsked { return Err(format!("the asked row of {key} for the check {} carries no answer", answer.check)); }
    let Some((i, v)) = latest_in(rows, key) else {
        return Err(format!("{key} has no verdict: a check is asked alone only of a key whose latest verdict is kept"));
    };
    if *v.verdict != Verdict::Kept {
        return Err(format!("the latest verdict of {key}, at {}, is not kept: a check is asked alone only of a key whose latest verdict is kept", v.at));
    }
    let same = |a: &CheckAnswer| a.check == answer.check && a.check_hash == answer.check_hash;
    if v.answers.iter().any(|a| same(a) && a.answer == Answer::Passed) {
        return Err(format!("gating again is refused: {key} passed {} under hash {} in its verdict at {}", answer.check, answer.check_hash, v.at));
    }
    if let Some((_, at, _)) = asked_in(rows, key, i + 1, rows.len()).find(|(_, _, a)| same(a) && matches!(a.answer, Answer::Passed | Answer::Failed(_))) {
        return Err(format!("gating again is refused: {key} was answered by {} under hash {} asked alone at {at}", answer.check, answer.check_hash));
    }
    Ok(())
}

/// Whether a waiver of (key, check) may be lifted: the reason is not empty and a waiver of it is in force by the rows alone (one was written and none has been
/// lifted since the latest of them).
fn admit_lifted(rows: &[Row], key: &str, check: &str, reason: &str) -> Result<(), String> {
    if reason.trim().is_empty() { return Err(format!("the lifting of the waiver of the check {check} for {key} needs a reason")); }
    let latest = rows.iter().rposition(|r| matches!(r, Row::Waiver { key: k, check: c, .. } if k == key && c == check));
    match latest {
        None => Err(format!("no waiver of the check {check} for {key} was written: there is nothing to lift")),
        Some(i) if lifted_after(rows, i, key, check) => Err(format!("the waiver of the check {check} for {key} is already lifted: there is nothing to lift")),
        Some(_) => Ok(()),
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the form of a line

pub fn row_to_json(row: &Row) -> Value {
    match row {
        Row::Verdict { at, name, key, rests_on, verdict, answers, profile, profile_hash, full, choosing, measure } => json!({
            "row": "verdict", "at": at, "name": name, "key": key, "rests_on": rests_on, "verdict": verdict_to_json(verdict),
            "answers": answers.iter().map(check_answer_to_json).collect::<Vec<Value>>(),
            "profile": profile, "profile_hash": profile_hash, "full": full, "choosing": choosing, "measure": measure,
        }),
        Row::Asked { at, key, answer } => json!({ "row": "asked", "at": at, "key": key, "answer": check_answer_to_json(answer) }),
        Row::Waiver { at, key, check, check_hash, reason, rests_on } => json!({
            "row": "waiver", "at": at, "key": key, "check": check, "check_hash": check_hash, "reason": reason, "rests_on": rests_on,
        }),
        Row::Lifted { at, key, check, reason } => json!({ "row": "lifted", "at": at, "key": key, "check": check, "reason": reason }),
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
        "asked" => {
            fields(m, &["row", "at", "key", "answer"], "an asked row")?;
            Ok(Row::Asked { at: text(m, "at")?, key: text(m, "key")?, answer: check_answer_from_json(field(m, "answer")?)? })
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
        "lifted" => {
            fields(m, &["row", "at", "key", "check", "reason"], "a lifted row")?;
            Ok(Row::Lifted { at: text(m, "at")?, key: text(m, "key")?, check: text(m, "check")?, reason: text(m, "reason")? })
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

    /// One check asked alone, gating.
    fn asked(key: &str, check: &str, hash: &str, answer: Answer) -> Row {
        Row::Asked { at: "t4".into(), key: key.into(), answer: ans(check, hash, CheckState::Gating, answer, json!({ "evidence_marker": 4217 })) }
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
        for a in &every_answer { rows.push(Row::Asked { at: "t4".into(), key: "k".into(), answer: a.clone() }); }
        rows.push(waiver("k", "b", "hb", &["base", "other"]));
        rows.push(Row::Lifted { at: "t6".into(), key: "k".into(), check: "b".into(), reason: "the check passed without the waiver".into() });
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
        let asked = row_to_json(&asked("k", "g2", "h2", Answer::Passed));
        let mut no_answer = asked.clone();
        no_answer.as_object_mut().unwrap().remove("answer");
        assert!(row_from_json(&no_answer).unwrap_err().contains("answer"));
        let mut extra = asked.clone();
        extra.as_object_mut().unwrap().insert("verdict".into(), json!({ "is": "kept" }));
        assert!(row_from_json(&extra).unwrap_err().contains("verdict"));
        let mut no_evidence = asked;
        no_evidence["answer"].as_object_mut().unwrap().remove("evidence");
        assert!(row_from_json(&no_evidence).unwrap_err().contains("evidence"));
        let lifted = row_to_json(&Row::Lifted { at: "t6".into(), key: "k".into(), check: "g2".into(), reason: "passed".into() });
        let mut no_reason = lifted.clone();
        no_reason.as_object_mut().unwrap().remove("reason");
        assert!(row_from_json(&no_reason).unwrap_err().contains("reason"));
        let mut extra = lifted.clone();
        extra.as_object_mut().unwrap().insert("check_hash".into(), json!("h2"));
        assert!(row_from_json(&extra).unwrap_err().contains("check_hash"));
        let mut typed = lifted;
        typed["key"] = json!(3);
        assert!(row_from_json(&typed).is_err());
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

    #[test]
    fn an_asked_row_needs_a_kept_verdict_and_is_not_asked_again() {
        let t = Tmp::new("asked_append");
        let mut l = Ledger::open(&t.0).unwrap();
        assert!(l.append(asked("k", "g2", "h2", Answer::Passed)).unwrap_err().contains("no verdict"));
        l.append(J::refused("r").row()).unwrap();
        assert!(l.append(asked("r", "g3", "h3", Answer::Passed)).unwrap_err().contains("not kept"));
        l.append(J::not_decided("n").row()).unwrap();
        assert!(l.append(asked("n", "g3", "h3", Answer::Passed)).unwrap_err().contains("not kept"));
        l.append(J::kept("k").row()).unwrap();
        assert!(l.append(asked("k", "g2", "h2", Answer::NotAsked)).unwrap_err().contains("no answer"));
        // not decided may be asked again; a pass is final
        l.append(asked("k", "g2", "h2", Answer::NotDecided("few".into()))).unwrap();
        l.append(asked("k", "g2", "h2", Answer::Passed)).unwrap();
        assert!(l.append(asked("k", "g2", "h2", Answer::Passed)).unwrap_err().contains("gating again is refused"));
        // passed in the verdict itself under the same hash: final; under a mended hash: asked
        assert!(l.append(asked("k", "g1", "h1", Answer::Passed)).unwrap_err().contains("gating again is refused"));
        l.append(asked("k", "g1", "h1b", Answer::Passed)).unwrap();
        // a failure asked alone is final too
        l.append(asked("k", "g3", "h3", Answer::Failed("no_gain".into()))).unwrap();
        assert!(l.append(asked("k", "g3", "h3", Answer::Passed)).unwrap_err().contains("gating again is refused"));
        // an asked row is no verdict: the stream does not count it and the latest verdict is still the kept one
        assert_eq!(l.stream("A"), Stream { judged: 3, kept: 1 });
        assert!(l.append(J::kept("k").row()).unwrap_err().contains("gating again is refused"));
        // once a later verdict of the key is not kept, nothing is asked alone of it
        l.append(J { measure: "M2", ..J::refused("k") }.row()).unwrap();
        assert!(l.append(asked("k", "g4", "h4", Answer::Passed)).unwrap_err().contains("not kept"));
        assert_eq!(Ledger::open(&t.0).unwrap().rows(), l.rows());
    }

    #[test]
    fn standing_reads_the_checks_asked_alone() {
        let t = Tmp::new("asked_standing");
        let mut l = ledger_with(&t, &[J::kept("k").row()]);
        let n = now(&[("g1", "h1"), ("g2", "h2"), ("g3", "h3")]);
        let kept = |missing: &[&str]| StandingNow::Kept { full: true, not_asked: missing.iter().map(|s| s.to_string()).collect() };
        assert_eq!(l.standing("k", &n), kept(&["g2", "g3"]));
        l.append(asked("k", "g2", "h2", Answer::NotDecided("few".into()))).unwrap();
        assert_eq!(l.standing("k", &n), kept(&["g2", "g3"]), "not decided leaves it not asked");
        l.append(asked("k", "g2", "h2", Answer::Passed)).unwrap();
        assert_eq!(l.standing("k", &n), kept(&["g3"]));
        assert_eq!(l.standing("k", &now(&[("g1", "h1"), ("g2", "h2b"), ("g3", "h3")])), kept(&["g2", "g3"]), "asked under a hash that is not now's");
        l.append(asked("k", "g3", "h3", Answer::Failed("degenerate".into()))).unwrap();
        assert_eq!(l.standing("k", &n), StandingNow::Refused { check: "g3".into(), reason: "degenerate".into() });
        assert_eq!(l.standing("k", &now(&[("g1", "h1"), ("g2", "h2"), ("g3", "h3b")])), kept(&["g3"]), "the failing check mended");
        assert_eq!(l.standing("k", &now(&[("g1", "h1"), ("g2", "h2")])), kept(&[]), "the failing check gating no more");
        l.append(waiver("k", "g3", "h3", &["base"])).unwrap();
        assert_eq!(l.standing("k", &n), kept(&[]), "a waiver in force covers a failure asked alone");
        // the verdict's own failure (advisory then) leaves the check not asked, and it may be asked alone
        let m = J { answers: vec![passed("g1", "h1"), ans("g2", "h2", CheckState::Advisory, Answer::Failed("no_gain".into()), Value::Null)], ..J::kept("m") };
        l.append(m.row()).unwrap();
        assert_eq!(l.standing("m", &now(&[("g1", "h1"), ("g2", "h2")])), kept(&["g2"]));
        l.append(asked("m", "g2", "h2", Answer::Passed)).unwrap();
        assert_eq!(l.standing("m", &now(&[("g1", "h1"), ("g2", "h2")])), kept(&[]));
        // what was asked of an earlier verdict does not carry to a later one
        l.append(asked("m", "g3", "h3", Answer::Passed)).unwrap();
        l.append(J { measure: "M2", ..J::kept("m") }.row()).unwrap();
        assert_eq!(l.standing("m", &Now { measure: "M2".into(), ..now(&[("g1", "h1"), ("g3", "h3")]) }), kept(&["g3"]));
    }

    #[test]
    fn worth_counts_the_checks_asked_alone() {
        let t = Tmp::new("asked_worth");
        let advisory_fail = Row::Asked { at: "t4".into(), key: "b".into(), answer: ans("g4", "h4", CheckState::Advisory, Answer::Failed("slow".into()), Value::Null) };
        let l = ledger_with(&t, &[
            J::kept("a").row(),
            asked("a", "g2", "h2", Answer::Failed("no_gain".into())),
            asked("a", "g2", "h2b", Answer::Passed), // g2 mended and asked again: its refusal of a overturned
            J::kept("b").row(),
            asked("b", "g3", "h3", Answer::Failed("degenerate".into())), // never overturned
            advisory_fail, // failed, but refused nothing
            J::kept("c").row(),
            asked("c", "g3", "h3", Answer::Failed("degenerate".into())),
            J { measure: "M2", ..J::kept("c") }.row(), // c judged again on another measure and kept: g3's refusal of c overturned
        ]);
        let w = l.worth();
        let by = |c: &str| w.iter().find(|x| x.check == c).unwrap().clone();
        assert_eq!(by("g1"), CheckWorth { check: "g1".into(), asked: 4, failed: 0, overturned: 0, ever_failed: false });
        assert_eq!(by("g2"), CheckWorth { check: "g2".into(), asked: 2, failed: 1, overturned: 1, ever_failed: true });
        assert_eq!(by("g3"), CheckWorth { check: "g3".into(), asked: 2, failed: 2, overturned: 1, ever_failed: true });
        assert_eq!(by("g4"), CheckWorth { check: "g4".into(), asked: 1, failed: 1, overturned: 0, ever_failed: true });
    }

    #[test]
    fn refused_hands_a_key_refused_by_a_check_asked_alone() {
        let t = Tmp::new("asked_refused");
        let l = ledger_with(&t, &[
            J::kept("a").row(),
            asked("a", "g3", "h3", Answer::Failed("degenerate".into())),
            J::kept("b").row(),
            asked("b", "g3", "h3", Answer::Failed("degenerate".into())),
            asked("b", "g3", "h3b", Answer::Passed), // g3 mended: b no longer refused
            J { choosing: "B", ..J::kept("c") }.row(),
            asked("c", "g3", "h3", Answer::Failed("degenerate".into())),
            J::kept("d").row(),
            Row::Asked { at: "t4".into(), key: "d".into(), answer: ans("g4", "h4", CheckState::Advisory, Answer::Failed("slow".into()), Value::Null) },
            J::refused("e").row(),
        ]);
        let refusal = |name: &str, key: &str, check: &str, reason: &str, rules_out| Refusal { name: name.into(), key: key.into(), check: check.into(), reason: reason.into(), rules_out };
        assert_eq!(l.refused("A"), vec![
            refusal("the candidate a", "a", "g3", "degenerate", RulesOut::Nothing),
            refusal("the candidate e", "e", "g2", "no_gain", RulesOut::Nothing),
        ]);
        assert_eq!(l.refused("B"), vec![refusal("the candidate c", "c", "g3", "degenerate", RulesOut::Nothing)]);
        assert!(!format!("{:?}", l.refused("A")).contains("4217"));
    }

    #[test]
    fn gating_again_compares_with_the_latest_verdict_on_the_same_set_and_measure() {
        let t = Tmp::new("same_terms");
        let mut l = Ledger::open(&t.0).unwrap();
        l.append(J::kept("k").row()).unwrap();
        l.append(J { choosing: "B", ..J::kept("k") }.row()).unwrap();
        assert!(l.append(J::kept("k").row()).unwrap_err().contains("gating again is refused"), "judging on B between does not open A again");
        l.append(J { measure: "M2", ..J::refused("k") }.row()).unwrap();
        assert!(l.append(J::refused("k").row()).unwrap_err().contains("gating again is refused"), "nor does another measure between");
        // standing still reads the latest verdict row
        assert!(matches!(l.standing("k", &now(&[("g1", "h1")])), StandingNow::Expired { what } if what.contains("measure")));
        // not decided on the same set and measure may be judged again, whatever came between
        l.append(J::not_decided("n").row()).unwrap();
        l.append(J { choosing: "B", ..J::kept("n") }.row()).unwrap();
        l.append(J::kept("n").row()).unwrap();
        assert!(l.append(J::kept("n").row()).is_err());
    }

    fn lifted(key: &str, check: &str, reason: &str) -> Row { Row::Lifted { at: "t7".into(), key: key.into(), check: check.into(), reason: reason.into() } }

    #[test]
    fn admits_is_what_append_accepts_and_writes_nothing() {
        let t = Tmp::new("admits");
        let mut l = ledger_with(&t, &[J::kept("k").row(), J::refused("r").row(), J::not_decided("n").row(), waiver("k", "g2", "h2", &["base"])]);
        let rows = vec![
            J::kept("k").row(),                                                     // gating again
            J { measure: "M2", ..J::kept("k") }.row(),                              // another measure
            J::refused("r").row(),                                                  // gating again
            J::kept("n").row(),                                                     // after not decided
            J { answers: vec![passed("g1", "h1"), passed("g1", "h1")], ..J::kept("m") }.row(), // a check twice
            asked("k", "g1", "h1", Answer::Passed),                                 // passed in its verdict
            asked("k", "g2", "h2", Answer::Passed),
            asked("r", "g3", "h3", Answer::Passed),                                 // not kept
            Row::Waiver { at: "t5".into(), key: "k".into(), check: "g3".into(), check_hash: "h3".into(), reason: " ".into(), rests_on: vec![] }, // no reason
            waiver("k", "g3", "h3", &[]),
            lifted("k", "g2", ""),                                                  // no reason
            lifted("k", "g9", "passed"),                                            // no waiver of it
            lifted("k", "g2", "passed"),
            lifted("k", "g2", "passed"),                                            // already lifted
            Row::Audit { at: "t9".into(), sealed: "S".into(), measure: "M".into(), kept: vec![], right: 0, of: 0 },
        ];
        let (mut refused, mut admitted) = (0, 0);
        for row in rows {
            let before = (fs::read(&t.0).unwrap(), l.rows().len());
            let said = l.admits(&row);
            assert_eq!((fs::read(&t.0).unwrap(), l.rows().len()), before, "admits writes nothing");
            let done = l.append(row.clone());
            assert_eq!(said, done, "admits and append differ on {row:?}");
            if said.is_ok() { admitted += 1 } else { refused += 1 }
        }
        assert_eq!((refused, admitted), (9, 6));
        assert_eq!(Ledger::open(&t.0).unwrap().rows(), l.rows(), "a ledger written through admits opens again");
    }

    #[test]
    fn a_lift_ends_a_waiver_and_a_waiver_written_after_it_is_in_force_again() {
        let t = Tmp::new("lift");
        let mut l = ledger_with(&t, &[J::kept("k").row(), waiver("k", "g2", "h2", &["base"]), waiver("j", "g2", "h2", &["base"])]);
        let n = now(&[("g1", "h1"), ("g2", "h2")]);
        let kept = |missing: &[&str]| StandingNow::Kept { full: true, not_asked: missing.iter().map(|s| s.to_string()).collect() };
        assert_eq!(l.standing("k", &n), kept(&[]));
        let worth_before = l.worth();
        l.append(lifted("k", "g2", "the check passed without the waiver")).unwrap();
        assert_eq!(l.standing("k", &n), kept(&["g2"]), "the lifted waiver covers nothing");
        assert_eq!(l.waivers_in_force(&n).len(), 1, "only j's waiver is still in force");
        assert!(matches!(l.waivers_in_force(&n)[0], Row::Waiver { key, .. } if key == "j"));
        assert_eq!(l.worth(), worth_before, "a lifting counts for nothing in the worth of a check");
        assert!(l.append(lifted("k", "g2", "again")).unwrap_err().contains("already lifted"));
        // a waiver written after the lift is in force again, and may be lifted again
        l.append(waiver("k", "g2", "h2", &["base"])).unwrap();
        assert_eq!(l.standing("k", &n), kept(&[]));
        assert_eq!(l.waivers_in_force(&n).len(), 2);
        l.append(lifted("k", "g2", "passed again")).unwrap();
        assert_eq!(l.standing("k", &n), kept(&["g2"]));
        // the same in a ledger opened again
        let again = Ledger::open(&t.0).unwrap();
        assert_eq!(again.rows(), l.rows());
        assert_eq!(again.standing("k", &n), kept(&["g2"]));
        // a lift is read by the rows alone: a waiver not in force now (written under another hash, resting on a key not valid) may still be lifted
        l.append(waiver("i", "g2", "h2-old", &["gone"])).unwrap();
        assert_eq!(l.waivers_in_force(&n).len(), 1, "j's only: i's is not in force now");
        l.append(lifted("i", "g2", "no longer needed")).unwrap();
        l.append(lifted("j", "g2", "no longer needed")).unwrap();
        assert!(l.waivers_in_force(&n).is_empty());
    }

    #[test]
    fn a_file_holding_a_lift_with_nothing_to_lift_does_not_open() {
        let t = Tmp::new("lift_file");
        let good = serde_json::to_string(&row_to_json(&waiver("k", "g2", "h2", &[]))).unwrap();
        let lift = serde_json::to_string(&row_to_json(&lifted("k", "g2", "passed"))).unwrap();
        fs::write(&t.0, format!("{good}\n{lift}\n")).unwrap();
        assert_eq!(Ledger::open(&t.0).unwrap().rows().len(), 2);
        fs::write(&t.0, format!("{good}\n{lift}\n{lift}\n")).unwrap();
        let e = Ledger::open(&t.0).unwrap_err();
        assert!(e.contains("line 3") && e.contains("already lifted"), "{e}");
        fs::write(&t.0, format!("{lift}\n")).unwrap();
        assert!(Ledger::open(&t.0).unwrap_err().contains("line 1"));
    }
}
