//! PLAN 80 THE GATE (SYSTEM_SPEC 9, "The gate and the ledger of the sleep"; ledger row 118; piece: the sleep). THE ONE OWNER of the question "is this candidate kept",
//! for every kind of learned thing. THIS FILE IS THE INTERFACE: the types every piece of the gate talks through. It was written before any body (AGENTS.md rule 12) and a
//! builder of one piece does not change it; a builder who finds it wrong stops and says so.
//!
//! THE GATE KNOWS NOTHING OF THE ENGINE. It is generic over `P`, the position, which it never looks into. It sees a learned thing only through `Candidate<P>` and the
//! target only through `Measure<P>`. A new kind of learned thing is admitted by writing `Candidate` for it, never by a new gate (the idea loop of 2026-10-05 was left
//! behind when what it gated was replaced). No file under `gate/` names an object of any game, a layer, a teacher or a student.
//!
//! THE PIECES, one file each, and who calls whom:
//!   `ledger`    the append-only file of rows (`Row`). Written by `runner` only; read by anyone.
//!   `checks/*`  one check a file: `Check<P>` with its card. A check knows no other check, no ledger file and no profile.
//!   `registry`  the profiles (named assemblies of checks, cheapest first) and the text of `docs/GATES.md`, made from the cards.
//!   `runner`    `judge` (asks the checks of a profile, writes one verdict row) and `audit` (the only reader of a sealed set, writes one audit row).
//!   `planted`   a made-up world with candidates whose truth is known; the gate's own tests are run on it. It is written by no builder of a check.
//!   `limits`    every number of the gate, named.
//!
//! FAIL CLOSED: `NotAsked` and `NotDecided` are never read as passed. Only `Verdict::Kept` under the full profile gives a standing that play may read.
pub mod checks;
pub mod ledger;
pub mod limits;
pub mod planted;
pub mod registry;
pub mod runner;

use std::collections::HashMap;

use serde_json::Value;

// ------------------------------------------------------------------------------------------------------------------------------ the subject and the target

/// What a candidate says of one position. `Absent`: it says nothing there (it does not fire). A candidate is never handed a label, so a reading cannot restate one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Reading { Absent, Value(i64) }

/// A learned thing as the gate sees it.
pub trait Candidate<P> {
    /// Its name, for a reader. Not its identity.
    fn name(&self) -> String;
    /// Its identity: a hash of its definition and of the keys of everything it rests on. Two candidates with one key are one candidate.
    fn key(&self) -> String;
    /// The keys of what it rests on (other kept things, a fact language, a file). A kept row stands only while these are unchanged.
    fn rests_on(&self) -> Vec<String>;
    /// Its value on one position, from the position only. `Err`: it could not be read there (the check `runs` fails it).
    fn read(&self, position: &P) -> Result<Reading, String>;
    /// Whether its card claims a truth an outside engine can refute by one counterexample (the check `hard_claim`, not in the first build).
    fn hard_claim(&self) -> bool { false }
}

/// One game's positions. THE GAME IS THE UNIT OF COUNTING: positions of one game are not independent cases. `twin` names the game with the colours reversed, where
/// there is one; a game and its twin are counted as one unit.
#[derive(Clone, Debug)]
pub struct GameOf<P> { pub id: String, pub twin: Option<String>, pub positions: Vec<P> }

/// The root of `x` in a forest of parents, halving the path on the way.
fn root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// THE COUNTING UNITS of some games: for each game, in the order given, the index of its unit (from 0, in the order units are first met). A game and the game
/// its `twin` names are one unit, and so is a twin of a twin, so that a twin named from one side only still joins.
pub fn units_of<P>(games: &[GameOf<P>]) -> Vec<usize> {
    let mut index: HashMap<&str, usize> = HashMap::new();
    for g in games {
        for id in std::iter::once(g.id.as_str()).chain(g.twin.as_deref()) {
            let next = index.len();
            index.entry(id).or_insert(next);
        }
    }
    let mut parent: Vec<usize> = (0..index.len()).collect();
    for g in games {
        if let Some(t) = &g.twin {
            let (a, b) = (root(&mut parent, index[g.id.as_str()]), root(&mut parent, index[t.as_str()]));
            if a != b { parent[a.max(b)] = a.min(b); }
        }
    }
    let mut compact: HashMap<usize, usize> = HashMap::new();
    games
        .iter()
        .map(|g| {
            let r = root(&mut parent, index[g.id.as_str()]);
            let next = compact.len();
            *compact.entry(r).or_insert(next)
        })
        .collect()
}

/// The set a candidate is judged on. `key` is a hash of what is in it; a verdict records it. It returns little: the proposer is told kept or refused with the named
/// reason, and no number.
#[derive(Clone, Debug)]
pub struct Choosing<P> { pub name: String, pub key: String, pub games: Vec<GameOf<P>> }

/// The set no check and no proposer reads. Only `runner::audit` opens it, and every opening is a ledger row, since each look spends the set.
pub struct Sealed<P> { name: String, key: String, games: Vec<GameOf<P>> }

impl<P> Sealed<P> {
    pub fn seal(name: String, key: String, games: Vec<GameOf<P>>) -> Self { Sealed { name, key, games } }
    pub fn name(&self) -> &str { &self.name }
    pub fn key(&self) -> &str { &self.key }
    /// The games. Called by `runner::audit` and by nothing else (a test of the runner scans the source for any other caller).
    pub(in crate::gate) fn open(&self) -> &[GameOf<P>] { &self.games }
}

/// What the measure says of some games: for each game, in the order given, for each of its positions, whether the student got it right. Kept by position so that
/// what a candidate newly gets right and what it newly gets wrong are counted apart, never only their difference. (A `Grade` is the same with a degree in [0, 1].)
#[derive(Clone, Debug, PartialEq)]
pub struct Score { pub by_game: Vec<GameScore> }
#[derive(Clone, Debug, PartialEq)]
pub struct GameScore { pub game: String, pub right: Vec<bool> }

/// PLAN 88 stage S19 (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games", piece 2: A GRADE, NOT ONLY RIGHT OR WRONG). What
/// the measure grades of some games: for each game, in the order given, for each of its positions, a number in [0, 1], 1 the best that could be had there. It
/// mirrors `Score` position by position; A SCORE IS ITS SPECIAL CASE, right read as 1 and wrong as 0 (`Grade::of_score`), which is what `Measure::grade` gives by
/// default. Who reads it: the check `gain`. What it does not say: how a measure comes to its number; that is the measure's card, in its key.
#[derive(Clone, Debug, PartialEq)]
pub struct Grade { pub by_game: Vec<GameGrade> }
#[derive(Clone, Debug, PartialEq)]
pub struct GameGrade { pub game: String, pub grade: Vec<f64> }

impl Grade {
    /// A score read as a grade: right 1.0, wrong 0.0, game by game and position by position in the score's order.
    pub fn of_score(score: &Score) -> Grade {
        Grade { by_game: score.by_game.iter().map(|g| GameGrade { game: g.game.clone(), grade: g.right.iter().map(|r| if *r { 1.0 } else { 0.0 }).collect() }).collect() }
    }
}

/// THE FROZEN TARGET. It is fixed before a round of proposals; no proposer can write it. `score` fits the student that reads `kept` on the measure's OWN fitting games
/// (which it holds and which are no part of any choosing or sealed set) and says, position by position, whether that student is right on `games`. Judged by the move
/// chosen, not by the fit of a worth. The same arguments and seed give the same score.
/// THE ORDER OF `kept` MAY MATTER to a student (one may drop the latest first where its support is thin): a subject is always scored as `kept` followed by the subject.
pub trait Measure<P> {
    /// A hash of the measure: its definition, its fitting games, its labels. A verdict records it and expires when it changes.
    fn key(&self) -> String;
    fn score(&self, kept: &[&dyn Candidate<P>], games: &[GameOf<P>], seed: u64) -> Result<Score, String>;
    /// PLAN 88 stage S19 (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games", piece 2): THE GRADE, position by position, of
    /// what reads `kept` on `games`, each in [0, 1] (1 the best that could be had there), under the same contract as `score` (the measure's own fitting games, the
    /// same arguments and seed give the same grade, a subject graded as `kept` followed by the subject). Called by the check `gain`; `runner::audit` reads `score`.
    /// THE DEFAULT is `score` read as 0 and 1 (`Grade::of_score`), so every measure written before the grade answers as it did. A measure whose positions have
    /// a degree (how much of the best was had) writes its own, and then writes `score` as the grade being 1.
    fn grade(&self, kept: &[&dyn Candidate<P>], games: &[GameOf<P>], seed: u64) -> Result<Grade, String> { self.score(kept, games, seed).map(|s| Grade::of_score(&s)) }
}

// ------------------------------------------------------------------------------------------------------------------------------ a check

/// The answer of one check. `reason` is a fixed name from the check's card (one check may have several), so that refusals can be counted and handed back.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Passed { evidence: Value },
    Failed { reason: &'static str, rules_out: RulesOut, evidence: Value },
    /// The check could not say (too few games, nothing to compare against, the budget of false keeps is spent). A gap, never a refusal and never a pass.
    NotDecided { why: String, evidence: Value },
}

/// What a refusal lets the proposer prune: a refusal for being degenerate rules out every narrower form, one by counterexample every wider form, one for no gain nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RulesOut { Nothing, Narrower, Wider }

/// Advisory: it runs, its answer is recorded, it decides nothing. Gating: a failure refuses. Retired: it is not asked. A new check is advisory first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckState { Advisory, Gating, Retired }

/// What asking costs: a pass over the readings, a fit of the student, a call of an outside engine. A profile asks the cheaper first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Cost { Cheap, Fit, Outside }

/// The card of a check, in code beside it. `docs/GATES.md` is printed from the cards. A check with no card is in no profile.
#[derive(Clone, Copy, Debug)]
pub struct CheckCard {
    pub name: &'static str,
    /// the failure it guards against, in one line
    pub guards: &'static str,
    /// where it comes from: the paper, or our own incident with its date
    pub source: &'static str,
    /// the reasons it may fail with
    pub reasons: &'static [&'static str],
    pub cost: Cost,
    pub state: CheckState,
    /// why it stands in that state
    pub why_state: &'static str,
    /// the text of its own source file (`include_str!`), from which its hash is taken: mending a check expires only the answers that check gave
    pub src: &'static str,
}

impl CheckCard {
    pub fn hash(&self) -> String { cs_rep::sha::sha256_hex(self.src.as_bytes()) }
}

/// THE STREAM OF ONE CHECK on one choosing set: how many times that check has answered there so far (`judged`: passed, failed or not decided, in a verdict or asked
/// alone) and how many of those answers were `Passed` (`kept`). Read from the ledger by the runner for each check before it is asked. The check of the gain spends
/// its budget of false keeps by these: every asking of it takes its own place, and only its own passes count (found by its builder: counting verdicts gave two
/// askings one place and counted keeps of profiles that never asked it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Stream { pub judged: u64, pub kept: u64 }

/// What a check is handed besides the subject.
pub struct Asked<'a, P> {
    /// what is kept, WITHOUT the subject itself (the runner leaves it out when a kept candidate is asked a check alone)
    pub kept: &'a [&'a dyn Candidate<P>],
    pub choosing: &'a Choosing<P>,
    pub measure: &'a dyn Measure<P>,
    /// the stream of THE CHECK BEING ASKED on this choosing set (set by the runner before each asking)
    pub stream: Stream,
    pub limits: &'a limits::Limits,
}

/// A CHECK: a kind behind the door `check`. It does one thing.
pub trait Check<P> {
    fn card(&self) -> CheckCard;
    fn ask(&self, subject: &dyn Candidate<P>, asked: &Asked<P>) -> Outcome;
}

/// A named assembly of checks, in the order they are asked. A check left out is left out HERE with its reason; no flag turns a check off for one run.
pub struct Profile<P> {
    pub name: &'static str,
    pub checks: Vec<Box<dyn Check<P>>>,
    pub left_out: Vec<(&'static str, &'static str)>,
    /// whether a keep under it gives the standing that play may read (only the full profile)
    pub full: bool,
}

// ------------------------------------------------------------------------------------------------------------------------------ the verdict and the ledger's rows

#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    Kept,
    Refused { check: String, reason: String, rules_out: RulesOut },
    NotDecided { check: String, why: String },
}

/// What one check answered for one candidate, as the ledger keeps it.
#[derive(Clone, Debug, PartialEq)]
pub enum Answer { Passed, Failed(String), NotDecided(String), NotAsked }

#[derive(Clone, Debug, PartialEq)]
pub struct CheckAnswer { pub check: String, pub check_hash: String, pub state: CheckState, pub answer: Answer, pub evidence: Value }

/// One row of the ledger. `at` is given by the caller (the gate reads no clock).
#[derive(Clone, Debug, PartialEq)]
pub enum Row {
    /// One judging of one candidate: written whether it was kept, refused or not decided.
    Verdict { at: String, name: String, key: String, rests_on: Vec<String>, verdict: Verdict, answers: Vec<CheckAnswer>, profile: String, profile_hash: String, full: bool, choosing: String, measure: String },
    /// One check waived for one candidate, with the reason. It expires when what it rests on changes, and it is an error once the check would pass without it.
    Waiver { at: String, key: String, check: String, check_hash: String, reason: String, rests_on: Vec<String> },
    /// One check asked ALONE of a candidate that already has a verdict (a check added, mended or made gating since): the candidate is not judged again whole. For a
    /// kept key, a `Passed` under the check's hash of now takes the check out of `not_asked`; a `Failed` by a gating check makes the key's standing `Refused`.
    Asked { at: String, key: String, answer: CheckAnswer },
    /// The end of a waiver: every earlier waiver of this check for this key is no longer in force. Written when the check passes without it.
    Lifted { at: String, key: String, check: String, reason: String },
    /// One opening of a sealed set.
    Audit { at: String, sealed: String, measure: String, kept: Vec<String>, right: u64, of: u64 },
}

/// The hashes as they are now, against which a row's standing is read.
#[derive(Clone, Debug, Default)]
pub struct Now { pub checks: Vec<(String, String)>, pub choosing: String, pub measure: String, pub keys: Vec<String> }

/// The standing of a key, computed when read, never stored.
#[derive(Clone, Debug, PartialEq)]
pub enum StandingNow {
    /// kept and still standing; `not_asked` names the gating checks whose answer it lacks (a check added or mended since): it is asked them when next read
    Kept { full: bool, not_asked: Vec<String> },
    Refused { check: String, reason: String },
    NotDecided,
    /// its last verdict rested on something that has changed; it is judged again
    Expired { what: String },
    Unknown,
}
