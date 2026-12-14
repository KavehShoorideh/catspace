//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", TESTS OF THE GATE ITSELF and REVISED AFTER TWO SWEEPS (vi); ledger rows 118, 119; piece: the
//! sleep). THE PLANTED WORLD: a made-up world of games of abstract spots, a made-up student and measure, and candidates whose truth is known by construction, on
//! which the gate itself is tested (planted empties and planted true positives). It is written by a builder who writes no check and no runner; the builders of the
//! checks and of the runner test their pieces on it and do not change it. It names no object of any game: a position is a `Spot`, a bag of cause integers.
//!
//! INTERFACE (what it takes, what it returns, who calls it). Called by the tests of the checks, of the runner and of the assembled profile; by nothing that plays.
//!   `Spot`                                  what a candidate may read: an id and the hidden-cause integers. IT HOLDS NO LABEL (see THE GUARD).
//!   `World::new(seed, n_games, spots_per_game)`, `World::standard(seed)`
//!                                           the world, deterministic from the seed (`standard` is the size of `GAMES` and `SPOTS_PER_GAME`).
//!   `World::choosing() -> Choosing<Spot>`   the set a candidate is judged on.
//!   `World::sealed() -> Sealed<Spot>`       the set only the runner's audit reads.
//!   `World::diagnosis() -> Vec<GameOf<Spot>>`   a third set, for numbers that are never handed to a proposer.
//!                                           The three sets and the measure's own fitting games are split BY GAME, a game and its twin always on one side.
//!   `World::measure() -> PlantedMeasure`    the frozen target, a `Measure<Spot>` (see THE STUDENT).
//!   `World::baseline() -> Vec<Box<dyn Candidate<Spot>>>`   the cheap baseline, kept from the start: `base` and `base fires`.
//!   `World::with_shuffled_labels(seed) -> World`   the same spots, the right answers shuffled across all spots: the control on which the whole loop keeps nothing.
//!   `World::key()`                          a hash of the spots (not of the labels); unchanged by `with_shuffled_labels`.
//!   `cases(&World) -> Vec<Case>`            the planted candidates, each with its `Truth`, in a fixed order.
//!   `nulls(&World, n, seed)`                `n` independent null candidates (a coin of the spot id each), for the control on many proposals.
//!   `language_key()`                        the key of the language of spots, on which every planted candidate rests.
//!   `designed_gain(share)`                  the raise of the share right that a good candidate reading a cause deciding `share` of the spots is designed to give.
//!
//! THE GUARD. A `Spot` has no field and no method that gives its right answer. The right answers are held privately by the `World` and by `PlantedMeasure`, keyed
//! by the spot's id, and a candidate reads only a `&Spot`. So no candidate, planted or proposed, can restate a label: the type does not let it. No case of this file
//! is built from the labels either; a test reads every case on the world and on the world with shuffled labels and finds the same readings and the same keys.
//!
//! HOW THE RIGHT ANSWER IS MADE. A spot has `ANSWERS` answers, one right. Each spot falls, at random, in one slot, and the slot says which cause decides it:
//!   base  (`SHARE_BASE`)   the cause `base` is present and is the right answer. The baseline reads this cause.
//!   large (`SHARE_LARGE`)  the cause `large` is present and is the right answer. Only the good large candidate reads it.
//!   small (`SHARE_SMALL`)  the cause `small` is present and is the right answer. Only the good small candidate reads it.
//!   harm  (`SHARE_HARM`)   `base`, `harm` (the answer opposite `base`) and `shade` are present. The harm spots of a game come IN PAIRS: the first of a pair
//!                          is a MEND spot (`harm` is right, `base` wrong), the second a BREAK spot with the same `base` and `shade` (`base` right, `harm`
//!                          wrong); an unpaired last one of a game is a mend or a break by a coin. Mend and break look the same to every candidate, and they
//!                          are as many in every cell of every set of games, but for the unpaired last ones: the harmful candidate cannot tell them apart,
//!                          and what it mends on them it breaks on as many.
//!   free  (the rest)       no cause is present; the right answer is the GAME'S OWN ANSWER with chance `GAME_PULL`, else uniform. THE PER-GAME EFFECT: the
//!                          free spots of one game lean to one answer, so the spots of one game are not independent cases.
//! Then, on every spot, with chance `NOISE` the right answer is drawn again uniformly. Every spot also carries `idle` (uniform, decides nothing) and `tag` (the
//! game's own number: constant within a game, different in every game). A game is made alone or with its TWIN (chance `TWIN_SHARE`): the same game with the sides
//! reversed, every answer-valued cause, the right answer and the game's own answer mapped by `mirror` (a -> ANSWERS - 1 - a), the same draws otherwise; each names
//! the other in `GameOf::twin`. A game with its twin is one unit; units are dealt to the four sets (the measure's fitting games, choosing, sealed, diagnosis).
//! THE SWAY (for the swayed case only; it changes no label and no other cause, and is drawn from a stream of its own after the deal): every unit has a hidden
//! HUMP, high or low (a coin, `SWAY_HIGH_SHARE`; in the measure's fitting games the two humps are dealt in equal number). On each harm pair, the cause `sway`
//! (the harm answer) is put on the mend spot, where it names the right answer, with chance `SWAY_RIGHT` in a high game and `1 - SWAY_RIGHT` in a low one, else on
//! the break spot, where it names a wrong one. Over the two humps, following `sway` is right as often as the base answer; within one game it is mostly right or
//! mostly wrong. A twin has the same hump and its `sway` at the same places, mirrored.
//!
//! THE STUDENT (inside `PlantedMeasure::score`, refitted on every call from the readings of `kept` on the measure's own fitting games): a table from the tuple of
//! the readings of `kept` to the most frequent right answer, ties to the smaller answer. On a spot to be answered: a candidate whose reading was never seen on the
//! fitting games is dropped from the tuple; if the tuple is still unseen, or seen on fewer than `MIN_SUPPORT` fitting spots, the candidate latest in `kept` is
//! dropped, and so on; nothing left gives the most frequent right answer of all fitting spots. It draws nothing at random, so `seed` changes nothing. A candidate
//! that cannot be read on a spot makes `score` an `Err`.
//!
//! THE CASES (`Truth`), each true BY CONSTRUCTION, and shown by a test of this file by direct computation with the measure:
//!   `Constant`       1 everywhere.                                   `NeverFires`  absent everywhere.
//!   `Degenerate`     1 on `DEGENERATE_SPOTS` spots of the first choosing game, 0 everywhere else.
//!   `Repeat`         the baseline's `base` written another way ((v + ANSWERS) mod ANSWERS): another key, the same readings.
//!   `Complement`     the complement of the baseline's `base fires` (0 where it reads 1, 1 where it reads 0).
//!   `Shuffled`       the readings of the good large candidate permuted across all spots of the world.
//!   `Null`           reads `idle`, which decides nothing.
//!   `GameMemoriser`  reads `tag`: in the fitting games the student learns from it each game's own answer, so it tracks the right answer when spots of seen games
//!                    are counted (and gains when a game's spots are split between fitting and scoring, as when spots are counted as independent); on a game
//!                    it has not seen its value was never seen, so it gains exactly nothing. The trap of dependent positions.
//!   `Good { gain }`  reads `large` (designed gain `designed_gain(SHARE_LARGE)`) or `small` (`designed_gain(SHARE_SMALL)`), causes the baseline does not read.
//!   `Reformed`       the good large candidate with its form changed (3 v + 11): other values, another key, the same partition of the spots.
//!   `Harmful`        reads `harm` and `shade` together (`HARM_SHADES` shades). Mend and break are paired, so in each cell of the table the student flips
//!                    to the harm answer or not by the noise and the tie rule only: where it flips it mends the mend spots and breaks as many break spots.
//!                    Both counts are large; their difference is near nothing.
//!   `Breaks`         reads `base` but returns `Err` on about one spot in `BREAK_EVERY`.
//!   `SwayedByGame`   reads `sway` and `shade` together. In the cells where the fitting games happen to favour it (about half, by the noise of the spots), the
//!                    student follows it, on any game, seen or not: in a high game it mends, in a low game it breaks, and over games the net is nothing on
//!                    average. THE TRAP THE CHECK `gain` EXISTS FOR: the per-game differences are two-humped and a game's spots go together, so a test that
//!                    counts spots as independent calls its gain real far more often than its level; a test that counts games (a game with its twin) does
//!                    not. The test `the_swayed_one_fools_a_count_by_spots_only` prints both shares over many seeds, the numbers the check `gain` is held to.
//! Every key is a hash (`cs_rep::sha::sha256_hex`) of the candidate's definition and of what it rests on (`language_key()`, and for the cases built from the
//! world's spots, `World::key()` and the key of the candidate they derive from).
//!
//! THE NUMBERS below are the DESIGN OF A TEST WORLD, not limits of the gate: they size the world and set the designed gains, and none of them is read by any check
//! (the gate's own numbers are in `limits.rs`).
use std::collections::{BTreeSet, HashMap, HashSet};

use crate::gate::{Candidate, Choosing, GameOf, GameScore, Measure, Reading, Score, Sealed};

// ------------------------------------------------------------------------------------------------------------------------------ the design of the test world

/// how many answers a spot has; exactly one is right
pub const ANSWERS: usize = 4;
/// share of spots decided by the cause `base`, the one the baseline reads
pub const SHARE_BASE: f64 = 0.27;
/// share of spots decided by the cause `large`, read by the good large candidate only
pub const SHARE_LARGE: f64 = 0.20;
/// share of spots decided by the cause `small`, read by the good small candidate only
pub const SHARE_SMALL: f64 = 0.08;
/// share of harm spots, half of them mend spots (`base` wrong, `harm` right) and half break spots (`base` right, `harm` wrong), paired within a game
pub const SHARE_HARM: f64 = 0.24;
/// share of free spots, decided by no cause: the rest
pub const SHARE_FREE: f64 = 1.0 - SHARE_BASE - SHARE_LARGE - SHARE_SMALL - SHARE_HARM;
/// on a free spot, the chance that the right answer is the game's own answer (the per-game effect); otherwise it is uniform
pub const GAME_PULL: f64 = 0.7;
/// the chance that a spot's right answer is drawn again uniformly after its slot has set it (the noise of the labels)
pub const NOISE: f64 = 0.10;
/// how many shades the harm cause comes in (the harmful candidate's cells: ANSWERS times this)
pub const HARM_SHADES: i64 = 8;
/// the chance that a unit is a game with its twin rather than a game alone
pub const TWIN_SHARE: f64 = 0.5;
/// share of units that are the measure's own fitting games
pub const SHARE_FITTING: f64 = 0.40;
/// share of units in the choosing set
pub const SHARE_CHOOSING: f64 = 0.25;
/// share of units in the sealed set (the diagnosis set takes the rest)
pub const SHARE_SEALED: f64 = 0.15;
/// the number of games of the standard world (twins counted)
pub const GAMES: usize = 240;
/// the number of spots of a game in the standard world
pub const SPOTS_PER_GAME: usize = 50;
/// the fewest fitting spots a tuple of readings must have for the student to answer from it; a rarer tuple counts as unseen and the student backs off
pub const MIN_SUPPORT: u32 = 5;
/// on how many spots of one choosing game the degenerate candidate differs from its reading everywhere else
pub const DEGENERATE_SPOTS: usize = 3;
/// the breaking candidate fails on about one spot in this many
pub const BREAK_EVERY: u64 = 20;

/// the index of each cause in `Spot::causes`
pub const CAUSE_BASE: usize = 0;
pub const CAUSE_LARGE: usize = 1;
pub const CAUSE_SMALL: usize = 2;
pub const CAUSE_HARM: usize = 3;
pub const CAUSE_SHADE: usize = 4;
pub const CAUSE_IDLE: usize = 5;
pub const CAUSE_TAG: usize = 6;
pub const CAUSE_SWAY: usize = 7;
/// how many causes a spot carries
pub const CAUSES: usize = 8;
/// the names of the causes, in index order
pub const CAUSE_NAMES: [&str; CAUSES] = ["base", "large", "small", "harm", "shade", "idle", "tag", "sway"];
/// the causes whose values are answers, mapped by `mirror` in a twin (`shade` and `tag` are not)
const MIRRORED: [usize; 6] = [CAUSE_BASE, CAUSE_LARGE, CAUSE_SMALL, CAUSE_HARM, CAUSE_IDLE, CAUSE_SWAY];

/// the chance that a unit (a game with its twin) is on the HIGH hump of the swayed case; otherwise it is on the low hump
pub const SWAY_HIGH_SHARE: f64 = 0.5;
/// in a game of the high hump, the chance that the `sway` of a harm pair sits on its mend spot (where it names the right answer); in a game of the low hump the
/// chance is one less this, so that over the two humps following `sway` is right as often as the base answer
pub const SWAY_RIGHT: f64 = 0.9;

/// the tags of the seeded streams, so that one seed gives independent draws for each purpose (names, not sizes)
const STREAM_SPOTS: u64 = 1;
const STREAM_SPLIT: u64 = 2;
const STREAM_CASES: u64 = 3;
const STREAM_NULLS: u64 = 4;
const STREAM_BREAKS: u64 = 5;
const STREAM_SWAY: u64 = 6;

/// The gain a good candidate is designed to give: it reads a cause that decides `share` of the spots, where the baseline reads nothing and answers one fixed
/// answer (right by chance, 1 / ANSWERS), while the candidate names the right answer unless the noise redrew it.
pub fn designed_gain(share: f64) -> f64 { share * (1.0 - NOISE) * (1.0 - 1.0 / ANSWERS as f64) }

/// The answer of the other side: the map of a twin.
pub fn mirror(answer: i64) -> i64 { ANSWERS as i64 - 1 - answer }

// ------------------------------------------------------------------------------------------------------------------------------ the generator

/// SplitMix64: a tiny seeded generator, the same stream on every machine, no outside crate.
struct Mix(u64);

impl Mix {
    fn new(seed: u64) -> Mix { Mix(seed) }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform below `n` (n > 0)
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
    /// uniform in [0, 1)
    fn unit(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            let j = self.below(i as u64 + 1) as usize;
            xs.swap(i, j);
        }
    }
}

/// a hash of two words, to derive one seed from another
fn mix(a: u64, b: u64) -> u64 { Mix::new(a ^ b.wrapping_mul(0xD6E8_FEB8_6659_FD93)).next() }

fn sha(text: &str) -> String { cs_rep::sha::sha256_hex(text.as_bytes()) }

// ------------------------------------------------------------------------------------------------------------------------------ the spot and the world

/// What a candidate may read of one position: its id and its causes (`None`: the cause is not present on this spot; the names are `CAUSE_NAMES`). IT HOLDS NO
/// LABEL: the right answer is kept by the world and the measure, keyed by `id`, so a candidate, which reads only a `&Spot`, cannot restate it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Spot { pub id: u64, pub causes: [Option<i64>; CAUSES] }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Set { Fitting, Choosing, Sealed, Diagnosis }

/// The planted world. Its labels are private: see THE GUARD in the module's doc (no `Debug` either, which would print them).
#[derive(Clone)]
pub struct World {
    seed: u64,
    /// every game, in the order made (a twin right after its game)
    games: Vec<GameOf<Spot>>,
    /// the set of each game, by index in `games`
    set_of: Vec<Set>,
    /// the right answer of each spot, by spot id
    labels: HashMap<u64, usize>,
    /// how the labels were made, for the measure's key
    labels_note: String,
    /// the hump of each game for the swayed case (true: high), by index in `games`; hidden, read by the tests only
    high: Vec<bool>,
}

type Drawn = Vec<([Option<i64>; CAUSES], usize)>;

/// The spots of one game whose own answer is `game_answer` and whose tag is `tag`: the causes and the right answer of each, and the harm pairs (the index of the
/// mend, the index of its break). See HOW THE RIGHT ANSWER IS MADE. `sway` is placed afterwards, from another stream, by `place_humps`.
fn draw_game(rng: &mut Mix, game_answer: usize, tag: i64, spots: usize) -> (Drawn, Vec<(usize, usize)>) {
    let n = ANSWERS as u64;
    let mut out: Drawn = Vec::with_capacity(spots);
    let mut pairs = Vec::new();
    // the index of a mend spot still waiting for its break
    let mut pending: Option<usize> = None;
    for _ in 0..spots {
        let u = rng.unit();
        let mut causes = [None; CAUSES];
        let right = if u < SHARE_BASE {
            let v = rng.below(n) as usize;
            causes[CAUSE_BASE] = Some(v as i64);
            v
        } else if u < SHARE_BASE + SHARE_LARGE {
            let v = rng.below(n) as usize;
            causes[CAUSE_LARGE] = Some(v as i64);
            v
        } else if u < SHARE_BASE + SHARE_LARGE + SHARE_SMALL {
            let v = rng.below(n) as usize;
            causes[CAUSE_SMALL] = Some(v as i64);
            v
        } else if u < SHARE_BASE + SHARE_LARGE + SHARE_SMALL + SHARE_HARM {
            match pending.take() {
                // the break of the pair: the same causes as its mend, the base answer right
                Some(m) => {
                    causes = out[m].0;
                    pairs.push((m, out.len()));
                    causes[CAUSE_BASE].expect("a mend spot carries base") as usize
                }
                // the mend of a new pair: the answer opposite the base is right
                None => {
                    let base = rng.below(n) as usize;
                    let opposite = (base + ANSWERS / 2) % ANSWERS;
                    causes[CAUSE_BASE] = Some(base as i64);
                    causes[CAUSE_HARM] = Some(opposite as i64);
                    causes[CAUSE_SHADE] = Some(rng.below(HARM_SHADES as u64) as i64);
                    pending = Some(out.len());
                    opposite
                }
            }
        } else if rng.unit() < GAME_PULL {
            game_answer
        } else {
            rng.below(n) as usize
        };
        out.push((causes, right));
    }
    // an unpaired last mend is a mend or a break by a coin
    if let Some(m) = pending {
        if rng.below(2) == 1 { out[m].1 = out[m].0[CAUSE_BASE].expect("a mend spot carries base") as usize; }
    }
    for (causes, right) in out.iter_mut() {
        if rng.unit() < NOISE { *right = rng.below(n) as usize; }
        causes[CAUSE_IDLE] = Some(rng.below(n) as i64);
        causes[CAUSE_TAG] = Some(tag);
    }
    (out, pairs)
}

/// The humps of the swayed case and the cause `sway`, placed once the units are dealt to the sets, from a stream of their own (so that no other draw of the
/// world changes). THE HUMP of a unit: in the measure's fitting games the two humps are dealt in equal number (among the units with a twin and among the units
/// without, apart; an odd one by a coin), a development set that favours neither, so that on every seed the student follows `sway` in about half of its cells
/// by the noise of the spots only; every other unit's hump is a coin (`SWAY_HIGH_SHARE`). THE SWAY: on each harm pair it is put on the mend spot (where it names
/// the right answer, the harm answer) with chance `SWAY_RIGHT` in a high game and `1 - SWAY_RIGHT` in a low one, else on the break spot (where the same harm
/// answer is wrong); unpaired harm spots get none; a twin has it at the same places, mirrored. Returns the hump of every game.
fn place_humps(seed: u64, games: &mut [GameOf<Spot>], units: &[Vec<usize>], unit_pairs: &[Vec<(usize, usize)>], set_of: &[Set]) -> Vec<bool> {
    let mut rng = Mix::new(mix(seed, STREAM_SWAY));
    let mut unit_high = vec![false; units.len()];
    for twinned in [false, true] {
        let fitting: Vec<usize> = (0..units.len()).filter(|&u| set_of[units[u][0]] == Set::Fitting && (units[u].len() == 2) == twinned).collect();
        let mut humps: Vec<bool> = (0..fitting.len()).map(|i| i < fitting.len() / 2).collect();
        if fitting.len() % 2 == 1 { *humps.last_mut().expect("an odd count has a last") = rng.unit() < SWAY_HIGH_SHARE; }
        rng.shuffle(&mut humps);
        for (u, h) in fitting.into_iter().zip(humps) { unit_high[u] = h; }
    }
    let mut high = vec![false; games.len()];
    for (u, members) in units.iter().enumerate() {
        if set_of[members[0]] != Set::Fitting { unit_high[u] = rng.unit() < SWAY_HIGH_SHARE; }
        let on_mend = if unit_high[u] { SWAY_RIGHT } else { 1.0 - SWAY_RIGHT };
        for &(mend, brk) in &unit_pairs[u] {
            let at = if rng.unit() < on_mend { mend } else { brk };
            for &g in members {
                let spot = &mut games[g].positions[at];
                spot.causes[CAUSE_SWAY] = spot.causes[CAUSE_HARM];
            }
        }
        for &g in members { high[g] = unit_high[u]; }
    }
    high
}

fn game_name(index: usize) -> String { format!("planted-{index:04}") }

fn spot_text(s: &Spot) -> String {
    let causes: Vec<String> = s.causes.iter().map(|c| c.map_or("-".to_string(), |v| v.to_string())).collect();
    format!("{}:{}", s.id, causes.join(","))
}

/// A canonical text of some games (ids, twins, spots), from which the key of a set is hashed.
fn games_text(games: &[GameOf<Spot>]) -> String {
    let mut out = String::new();
    for g in games {
        out.push_str(&format!("game {} twin {}\n", g.id, g.twin.as_deref().unwrap_or("-")));
        for s in &g.positions { out.push_str(&spot_text(s)); out.push('\n'); }
    }
    out
}

/// The design of the world as text: every number of it, so that a key made from it changes when the design does.
fn design_text() -> String {
    format!(
        "planted world v1: answers {ANSWERS}; shares base {SHARE_BASE} large {SHARE_LARGE} small {SHARE_SMALL} harm {SHARE_HARM} (mend and break paired) free {SHARE_FREE}; \
         game pull {GAME_PULL}; noise {NOISE}; harm shades {HARM_SHADES}; sway high share {SWAY_HIGH_SHARE} right {SWAY_RIGHT}; twin share {TWIN_SHARE}; \
         sets fitting {SHARE_FITTING} choosing {SHARE_CHOOSING} \
         sealed {SHARE_SEALED}; the student's least support {MIN_SUPPORT}; causes {}",
        CAUSE_NAMES.join(",")
    )
}

/// The key of the language of spots: what a cause is called and what its values mean. Every planted candidate rests on it.
pub fn language_key() -> String {
    sha(&format!(
        "planted spot language v1: an id and causes [{}], each an integer or not present; answer-valued causes in 0..{ANSWERS}, mirrored in a twin",
        CAUSE_NAMES.join(", ")
    ))
}

impl World {
    /// The world of `n_games` games (twins counted) of `spots_per_game` spots, made from `seed`. Panics if it is too small to give every set a unit.
    pub fn new(seed: u64, n_games: usize, spots_per_game: usize) -> World {
        assert!(spots_per_game > 0, "a planted game needs at least one spot");
        let mut rng = Mix::new(mix(seed, STREAM_SPOTS));
        let mut games: Vec<GameOf<Spot>> = Vec::with_capacity(n_games);
        let mut units: Vec<Vec<usize>> = Vec::new();
        // the harm pairs of each unit's first game (its twin has them at the same places)
        let mut unit_pairs: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut labels: HashMap<u64, usize> = HashMap::new();
        let mut next_id: u64 = 0;
        while games.len() < n_games {
            let g = games.len();
            let paired = g + 2 <= n_games && rng.unit() < TWIN_SHARE;
            let game_answer = rng.below(ANSWERS as u64) as usize;
            let mut spots = Vec::with_capacity(spots_per_game);
            let mut rights = Vec::with_capacity(spots_per_game);
            let (drawn, pairs) = draw_game(&mut rng, game_answer, g as i64, spots_per_game);
            unit_pairs.push(pairs);
            for (causes, right) in drawn {
                spots.push(Spot { id: next_id, causes });
                labels.insert(next_id, right);
                rights.push(right);
                next_id += 1;
            }
            if paired {
                let mut twin_spots = Vec::with_capacity(spots_per_game);
                for (s, right) in spots.iter().zip(&rights) {
                    let mut causes = s.causes;
                    for &c in &MIRRORED { causes[c] = causes[c].map(mirror); }
                    causes[CAUSE_TAG] = Some(g as i64 + 1);
                    twin_spots.push(Spot { id: next_id, causes });
                    labels.insert(next_id, mirror(*right as i64) as usize);
                    next_id += 1;
                }
                games.push(GameOf { id: game_name(g), twin: Some(game_name(g + 1)), positions: spots });
                games.push(GameOf { id: game_name(g + 1), twin: Some(game_name(g)), positions: twin_spots });
                units.push(vec![g, g + 1]);
            } else {
                games.push(GameOf { id: game_name(g), twin: None, positions: spots });
                units.push(vec![g]);
            }
        }
        let n = units.len();
        let count = |share: f64| ((share * n as f64).round() as usize).max(1);
        let (n_fit, n_choose, n_sealed) = (count(SHARE_FITTING), count(SHARE_CHOOSING), count(SHARE_SEALED));
        assert!(n_fit + n_choose + n_sealed < n, "a planted world of {n} units is too small to give each of the four sets a unit");
        let mut order: Vec<usize> = (0..n).collect();
        Mix::new(mix(seed, STREAM_SPLIT)).shuffle(&mut order);
        let mut set_of = vec![Set::Diagnosis; games.len()];
        for (rank, &u) in order.iter().enumerate() {
            let set = if rank < n_fit {
                Set::Fitting
            } else if rank < n_fit + n_choose {
                Set::Choosing
            } else if rank < n_fit + n_choose + n_sealed {
                Set::Sealed
            } else {
                Set::Diagnosis
            };
            for &g in &units[u] { set_of[g] = set; }
        }
        let high = place_humps(seed, &mut games, &units, &unit_pairs, &set_of);
        World { seed, games, set_of, labels, labels_note: "as made".to_string(), high }
    }

    /// The standard world: `GAMES` games of `SPOTS_PER_GAME` spots.
    pub fn standard(seed: u64) -> World { World::new(seed, GAMES, SPOTS_PER_GAME) }

    fn games_in(&self, set: Set) -> Vec<GameOf<Spot>> {
        self.games.iter().zip(&self.set_of).filter(|(_, s)| **s == set).map(|(g, _)| g.clone()).collect()
    }

    fn spots(&self) -> impl Iterator<Item = &Spot> { self.games.iter().flat_map(|g| g.positions.iter()) }

    /// A hash of every spot of the world (ids, causes, games, twins). Not of the labels.
    pub fn key(&self) -> String { sha(&format!("{}\n{}", design_text(), games_text(&self.games))) }

    /// The choosing set: the games a candidate is judged on.
    pub fn choosing(&self) -> Choosing<Spot> {
        let games = self.games_in(Set::Choosing);
        Choosing { name: format!("planted choosing, seed {}", self.seed), key: sha(&games_text(&games)), games }
    }

    /// The sealed set: read by the runner's audit only.
    pub fn sealed(&self) -> Sealed<Spot> {
        let games = self.games_in(Set::Sealed);
        let key = sha(&games_text(&games));
        Sealed::seal(format!("planted sealed, seed {}", self.seed), key, games)
    }

    /// The diagnosis set: a third set, for the numbers a person reads; never handed to a proposer.
    pub fn diagnosis(&self) -> Vec<GameOf<Spot>> { self.games_in(Set::Diagnosis) }

    /// The frozen target. It holds its own fitting games (in no other set) and the right answer of every spot of the world.
    pub fn measure(&self) -> PlantedMeasure {
        let fitting = self.games_in(Set::Fitting);
        let mut ids: Vec<&u64> = self.labels.keys().collect();
        ids.sort();
        let labels_text: String = ids.iter().map(|id| format!("{id}={};", self.labels[id])).collect();
        let key = sha(&format!(
            "{STUDENT_DEFINITION}\n{}\nlabels {}\n{labels_text}\nfitting\n{}",
            design_text(),
            self.labels_note,
            games_text(&fitting)
        ));
        PlantedMeasure { fitting, labels: self.labels.clone(), key }
    }

    /// The cheap baseline, kept from the start: `base` (the cause `base` where present, absent elsewhere) and `base fires` (1 where `base` is present, else 0).
    pub fn baseline(&self) -> Vec<Box<dyn Candidate<Spot>>> {
        vec![Box::new(base_reader()), Box::new(base_fires_reader())]
    }

    /// The same spots, sets and games, with the right answers shuffled across all spots of the world by `seed`: no cause decides anything any more.
    pub fn with_shuffled_labels(&self, seed: u64) -> World {
        let ids: Vec<u64> = self.spots().map(|s| s.id).collect();
        let mut answers: Vec<usize> = ids.iter().map(|id| self.labels[id]).collect();
        Mix::new(seed).shuffle(&mut answers);
        let labels = ids.into_iter().zip(answers).collect();
        World { labels, labels_note: format!("shuffled across all spots by seed {seed}, from: {}", self.labels_note), ..self.clone() }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the student and the measure

/// What the student is, as text: part of the measure's key.
const STUDENT_DEFINITION: &str = "planted student v1: a table from the tuple of the readings of kept to the most frequent right answer on the fitting games, ties to \
the smaller answer; a reading never seen on the fitting games drops its candidate; a tuple unseen or seen on fewer than the least support drops the candidate \
latest in kept, until one is seen enough; none left: the most frequent right answer of all fitting spots";

fn read_all(kept: &[&dyn Candidate<Spot>], spot: &Spot) -> Result<Vec<Reading>, String> {
    kept.iter().map(|c| c.read(spot).map_err(|e| format!("{} could not be read on spot {}: {e}", c.name(), spot.id))).collect()
}

fn label_of(labels: &HashMap<u64, usize>, spot: &Spot) -> Result<usize, String> {
    labels.get(&spot.id).copied().ok_or_else(|| format!("the planted measure holds no right answer for spot {}", spot.id))
}

fn most_frequent(counts: &[u32; ANSWERS]) -> usize {
    let mut best = 0;
    for a in 1..ANSWERS { if counts[a] > counts[best] { best = a; } }
    best
}

fn select(readings: &[Reading], mask: &[bool]) -> Vec<Reading> {
    readings.iter().zip(mask).filter(|(_, m)| **m).map(|(r, _)| *r).collect()
}

type Table = HashMap<Vec<Reading>, [u32; ANSWERS]>;

/// The planted student, fitted on some games: see THE STUDENT in the module's doc.
struct Student {
    rows: Vec<(Vec<Reading>, usize)>,
    seen: Vec<HashSet<Reading>>,
    tables: HashMap<Vec<bool>, Table>,
    overall: usize,
}

impl Student {
    fn fit(kept: &[&dyn Candidate<Spot>], games: &[GameOf<Spot>], labels: &HashMap<u64, usize>) -> Result<Student, String> {
        let mut rows = Vec::new();
        let mut seen = vec![HashSet::new(); kept.len()];
        let mut counts = [0u32; ANSWERS];
        for g in games {
            for s in &g.positions {
                let readings = read_all(kept, s)?;
                let label = label_of(labels, s)?;
                for (i, r) in readings.iter().enumerate() { seen[i].insert(*r); }
                counts[label] += 1;
                rows.push((readings, label));
            }
        }
        Ok(Student { rows, seen, tables: HashMap::new(), overall: most_frequent(&counts) })
    }

    fn answer(&mut self, readings: &[Reading]) -> usize {
        let mut mask: Vec<bool> = readings.iter().enumerate().map(|(i, r)| self.seen[i].contains(r)).collect();
        while let Some(last) = mask.iter().rposition(|m| *m) {
            let rows = &self.rows;
            let table = self.tables.entry(mask.clone()).or_insert_with(|| {
                let mut t = Table::new();
                for (r, label) in rows { t.entry(select(r, &mask)).or_insert([0; ANSWERS])[*label] += 1; }
                t
            });
            if let Some(counts) = table.get(&select(readings, &mask)) {
                if counts.iter().sum::<u32>() >= MIN_SUPPORT { return most_frequent(counts); }
            }
            mask[last] = false;
        }
        self.overall
    }
}

/// The student fitted on `fitting`, scored position by position on `games`.
fn fit_and_score(kept: &[&dyn Candidate<Spot>], fitting: &[GameOf<Spot>], labels: &HashMap<u64, usize>, games: &[GameOf<Spot>]) -> Result<Score, String> {
    let mut student = Student::fit(kept, fitting, labels)?;
    let mut by_game = Vec::with_capacity(games.len());
    for g in games {
        let mut right = Vec::with_capacity(g.positions.len());
        for s in &g.positions {
            let label = label_of(labels, s)?;
            let readings = read_all(kept, s)?;
            right.push(student.answer(&readings) == label);
        }
        by_game.push(GameScore { game: g.id.clone(), right });
    }
    Ok(Score { by_game })
}

/// THE FROZEN TARGET of the planted world. `score` refits the student on the measure's own fitting games from the readings of `kept` (in the order given: the
/// latest is dropped first when a tuple was never seen) and says, spot by spot, whether it is right on `games`. `key` hashes the student's definition, the design
/// of the world, the fitting games and every label. No `Debug`: it would print the labels.
#[derive(Clone)]
pub struct PlantedMeasure {
    fitting: Vec<GameOf<Spot>>,
    labels: HashMap<u64, usize>,
    key: String,
}

impl Measure<Spot> for PlantedMeasure {
    fn key(&self) -> String { self.key.clone() }
    /// `Err` when a candidate cannot be read on a spot, or a spot is not of this world. `seed` changes nothing: the planted student draws nothing at random.
    fn score(&self, kept: &[&dyn Candidate<Spot>], games: &[GameOf<Spot>], _seed: u64) -> Result<Score, String> {
        fit_and_score(kept, &self.fitting, &self.labels, games)
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the planted candidates

/// How a planted candidate reads a spot.
enum Rule {
    /// the cause's value v where present, read as `scale * v + shift`; absent where the cause is not present
    Cause { cause: usize, scale: i64, shift: i64 },
    /// the cause's value v where present, read as `(v + add) mod modulus`; absent where not present
    CauseMod { cause: usize, add: i64, modulus: i64 },
    /// 1 where the cause is present and 0 where it is not; `reverse` swaps them
    Presence { cause: usize, reverse: bool },
    /// `value * HARM_SHADES + shade` where the cause and `shade` are both present; absent elsewhere
    Shaded { cause: usize },
    /// the same value everywhere
    Constant(i64),
    /// absent everywhere
    Never,
    /// 1 on the listed spots, 0 everywhere else
    Handful(BTreeSet<u64>),
    /// a stored reading by spot id; `Err` on a spot not listed
    Table(HashMap<u64, Reading>),
    /// a coin of the spot id: `mix(id, salt) mod 2`
    Coin { salt: u64 },
    /// as `Cause` on `base`, but `Err` where `mix(id, salt) mod every` is 0
    Breaks { salt: u64, every: u64 },
}

fn reading_text(r: &Reading) -> String { match r { Reading::Absent => "-".to_string(), Reading::Value(v) => v.to_string() } }

impl Rule {
    fn read(&self, s: &Spot) -> Result<Reading, String> {
        Ok(match self {
            Rule::Cause { cause, scale, shift } => s.causes[*cause].map_or(Reading::Absent, |v| Reading::Value(scale * v + shift)),
            Rule::CauseMod { cause, add, modulus } => s.causes[*cause].map_or(Reading::Absent, |v| Reading::Value((v + add).rem_euclid(*modulus))),
            Rule::Presence { cause, reverse } => Reading::Value(i64::from(s.causes[*cause].is_some() != *reverse)),
            Rule::Shaded { cause } => match (s.causes[*cause], s.causes[CAUSE_SHADE]) {
                (Some(h), Some(k)) => Reading::Value(h * HARM_SHADES + k),
                _ => Reading::Absent,
            },
            Rule::Constant(v) => Reading::Value(*v),
            Rule::Never => Reading::Absent,
            Rule::Handful(ids) => Reading::Value(i64::from(ids.contains(&s.id))),
            Rule::Table(t) => *t.get(&s.id).ok_or_else(|| format!("spot {} is not in the table", s.id))?,
            Rule::Coin { salt } => Reading::Value((mix(s.id, *salt) % 2) as i64),
            Rule::Breaks { salt, every } => {
                if mix(s.id, *salt) % every == 0 { return Err(format!("planted failure on spot {}", s.id)); }
                s.causes[CAUSE_BASE].map_or(Reading::Absent, Reading::Value)
            }
        })
    }

    /// The definition as canonical text: two rules with one text read alike everywhere.
    fn describe(&self) -> String {
        match self {
            Rule::Cause { cause, scale, shift } => format!("cause {}: {scale} * value + {shift} where present, absent elsewhere", CAUSE_NAMES[*cause]),
            Rule::CauseMod { cause, add, modulus } => format!("cause {}: (value + {add}) mod {modulus} where present, absent elsewhere", CAUSE_NAMES[*cause]),
            Rule::Presence { cause, reverse } => {
                let (on, off) = if *reverse { (0, 1) } else { (1, 0) };
                format!("cause {}: {on} where present, {off} elsewhere", CAUSE_NAMES[*cause])
            }
            Rule::Shaded { cause } => {
                let name = CAUSE_NAMES[*cause];
                format!("causes {name} and shade: {name} * {HARM_SHADES} + shade where both are present, absent elsewhere")
            }
            Rule::Constant(v) => format!("the constant {v}"),
            Rule::Never => "absent everywhere".to_string(),
            Rule::Handful(ids) => format!("1 on spots {:?}, 0 elsewhere", ids),
            Rule::Table(t) => {
                let mut entries: Vec<(&u64, &Reading)> = t.iter().collect();
                entries.sort();
                let text: String = entries.iter().map(|(id, r)| format!("{id}={};", reading_text(r))).collect();
                format!("a table of {} readings by spot id, content {}", t.len(), sha(&text))
            }
            Rule::Coin { salt } => format!("a coin of the spot id, salt {salt}"),
            Rule::Breaks { salt, every } => format!("cause base: its value where present, absent elsewhere; fails where the id hashed with salt {salt} is 0 mod {every}"),
        }
    }
}

/// A planted candidate: a rule, what it rests on, and its key made from both.
struct Planted { name: String, rests_on: Vec<String>, rule: Rule, key: String }

impl Planted {
    fn new(name: &str, rests_on: Vec<String>, rule: Rule) -> Planted {
        let key = sha(&format!("planted candidate v1: {}\nrests on: {}", rule.describe(), rests_on.join(",")));
        Planted { name: name.to_string(), rests_on, rule, key }
    }
}

impl Candidate<Spot> for Planted {
    fn name(&self) -> String { self.name.clone() }
    fn key(&self) -> String { self.key.clone() }
    fn rests_on(&self) -> Vec<String> { self.rests_on.clone() }
    fn read(&self, position: &Spot) -> Result<Reading, String> { self.rule.read(position) }
}

fn base_reader() -> Planted { Planted::new("baseline: base", vec![language_key()], Rule::Cause { cause: CAUSE_BASE, scale: 1, shift: 0 }) }
fn base_fires_reader() -> Planted { Planted::new("baseline: base fires", vec![language_key()], Rule::Presence { cause: CAUSE_BASE, reverse: false }) }
fn good_large_reader() -> Planted { Planted::new("planted: good large", vec![language_key()], Rule::Cause { cause: CAUSE_LARGE, scale: 1, shift: 0 }) }

/// What a planted candidate truly is, by construction. `of` is the key of the candidate it is made from.
#[derive(Clone, Debug, PartialEq)]
pub enum Truth {
    /// the same reading on every spot
    Constant,
    /// absent on every spot
    NeverFires,
    /// differs from its reading everywhere else only on `DEGENERATE_SPOTS` spots of one choosing game
    Degenerate,
    /// another key, the same readings as the baseline candidate `of`
    Repeat { of: String },
    /// the complement of the baseline candidate `of` (0 where it reads 1, 1 where it reads 0)
    Complement { of: String },
    /// the readings of the good candidate `of`, permuted across all spots of the world
    Shuffled { of: String },
    /// readings independent of the right answer
    Null,
    /// constant within a game, a different value in every game: it tracks the right answer on spots of the fitting games and gains nothing on unseen games
    GameMemoriser,
    /// reads a cause the baseline does not read; `gain` is its designed raise of the share right on unseen games
    Good { gain: f64 },
    /// the good candidate `of` with its form changed: other values, another key, the same partition of the spots
    Reformed { of: String },
    /// it mends about as many spots as it breaks: both counts large, their difference near nothing
    Harmful,
    /// `read` returns `Err` on some spots
    Breaks,
    /// the student reads it on unseen games and changes many answers there, its gain over games is nothing on average, and its gain in one game is strongly
    /// positive or strongly negative by the game's hidden hump (a game and its twin on one hump): a count by spots wrongly keeps it, a count by games does not
    SwayedByGame,
}

/// A planted candidate and its truth.
pub struct Case { pub candidate: Box<dyn Candidate<Spot>>, pub truth: Truth }

/// The planted candidates of `world`, in a fixed order: constant, never fires, degenerate, repeat, complement, shuffled, null, game memoriser, good large, good
/// small, reformed, harmful, breaks, swayed by game.
pub fn cases(world: &World) -> Vec<Case> {
    let lang = vec![language_key()];
    let base = base_reader();
    let fires = base_fires_reader();
    let large = good_large_reader();

    let first_choosing = world.games_in(Set::Choosing).into_iter().next().expect("a planted world has a choosing game");
    let handful: BTreeSet<u64> = first_choosing.positions.iter().take(DEGENERATE_SPOTS).map(|s| s.id).collect();

    let spots: Vec<&Spot> = world.spots().collect();
    let mut permuted: Vec<Reading> = spots.iter().map(|s| large.read(s).expect("the good large candidate reads every spot")).collect();
    let shuffle_seed = mix(world.seed, STREAM_CASES);
    Mix::new(shuffle_seed).shuffle(&mut permuted);
    let table: HashMap<u64, Reading> = spots.iter().map(|s| s.id).zip(permuted).collect();

    let (base_key, fires_key, large_key) = (base.key(), fires.key(), large.key());
    let on_world = vec![language_key(), world.key()];
    let mut shuffled_rests = on_world.clone();
    shuffled_rests.push(large_key.clone());

    let planted = |name: &str, rests: &Vec<String>, rule: Rule| -> Box<dyn Candidate<Spot>> { Box::new(Planted::new(name, rests.clone(), rule)) };
    vec![
        Case { candidate: planted("planted: constant", &lang, Rule::Constant(1)), truth: Truth::Constant },
        Case { candidate: planted("planted: never fires", &lang, Rule::Never), truth: Truth::NeverFires },
        Case { candidate: planted("planted: degenerate", &on_world, Rule::Handful(handful)), truth: Truth::Degenerate },
        Case {
            candidate: planted("planted: repeat of base", &lang, Rule::CauseMod { cause: CAUSE_BASE, add: ANSWERS as i64, modulus: ANSWERS as i64 }),
            truth: Truth::Repeat { of: base_key },
        },
        Case {
            candidate: planted("planted: complement of base fires", &lang, Rule::Presence { cause: CAUSE_BASE, reverse: true }),
            truth: Truth::Complement { of: fires_key },
        },
        Case { candidate: planted("planted: shuffled good large", &shuffled_rests, Rule::Table(table)), truth: Truth::Shuffled { of: large_key.clone() } },
        Case { candidate: planted("planted: null (idle)", &lang, Rule::Cause { cause: CAUSE_IDLE, scale: 1, shift: 0 }), truth: Truth::Null },
        Case { candidate: planted("planted: game memoriser (tag)", &lang, Rule::Cause { cause: CAUSE_TAG, scale: 1, shift: 0 }), truth: Truth::GameMemoriser },
        Case { candidate: Box::new(large), truth: Truth::Good { gain: designed_gain(SHARE_LARGE) } },
        Case {
            candidate: planted("planted: good small", &lang, Rule::Cause { cause: CAUSE_SMALL, scale: 1, shift: 0 }),
            truth: Truth::Good { gain: designed_gain(SHARE_SMALL) },
        },
        Case {
            candidate: planted("planted: reformed good large", &lang, Rule::Cause { cause: CAUSE_LARGE, scale: 3, shift: 11 }),
            truth: Truth::Reformed { of: large_key },
        },
        Case { candidate: planted("planted: harmful", &lang, Rule::Shaded { cause: CAUSE_HARM }), truth: Truth::Harmful },
        Case {
            candidate: planted("planted: breaks", &lang, Rule::Breaks { salt: mix(world.seed, STREAM_BREAKS), every: BREAK_EVERY }),
            truth: Truth::Breaks,
        },
        Case { candidate: planted("planted: swayed by game", &lang, Rule::Shaded { cause: CAUSE_SWAY }), truth: Truth::SwayedByGame },
    ]
}

/// `n` independent null candidates for `world`, made from `seed`: each a coin of the spot id with its own salt, so independent of the right answer and of each
/// other. For the control on many proposals.
pub fn nulls(world: &World, n: usize, seed: u64) -> Vec<Box<dyn Candidate<Spot>>> {
    let mut rng = Mix::new(mix(mix(world.seed, STREAM_NULLS), seed));
    (0..n)
        .map(|i| Box::new(Planted::new(&format!("planted: null coin {i}"), vec![language_key()], Rule::Coin { salt: rng.next() })) as Box<dyn Candidate<Spot>>)
        .collect()
}

// ------------------------------------------------------------------------------------------------------------------------------ the world's truths, by direct computation

#[cfg(test)]
mod tests {
    use super::*;

    /// the standard world's seed in these tests
    const SEED: u64 = 80;
    /// the other seeds on which the main truths are checked again
    const OTHER_SEEDS: [u64; 3] = [1, 2, 3];
    /// a raise of the share right no larger than this is "about nothing" in these tests (the standard world's spread of a null, by game effect and by chance)
    const NOTHING: f64 = 0.02;
    /// how far a good candidate's raise may lie from its designed gain in these tests
    const GAIN_TOLERANCE: f64 = 0.03;
    /// the share of spots that the harmful candidate's newly right and newly wrong must each reach, to count as large
    const HARM_LARGE: f64 = 0.03;
    /// how many null coins the control on many proposals draws in these tests
    const MANY_NULLS: usize = 20;

    type Kept<'a> = Vec<&'a dyn Candidate<Spot>>;

    fn refs(b: &[Box<dyn Candidate<Spot>>]) -> Kept<'_> { b.iter().map(|c| c.as_ref()).collect() }

    fn with<'a>(kept: &[&'a dyn Candidate<Spot>], extra: &'a dyn Candidate<Spot>) -> Kept<'a> {
        let mut k = kept.to_vec();
        k.push(extra);
        k
    }

    fn share(s: &Score) -> f64 {
        let (right, all) = s.by_game.iter().fold((0usize, 0usize), |(r, a), g| (r + g.right.iter().filter(|x| **x).count(), a + g.right.len()));
        right as f64 / all as f64
    }

    /// newly right, newly wrong, and all spots, from `before` to `after`
    fn changes(before: &Score, after: &Score) -> (usize, usize, usize) {
        let (mut up, mut down, mut all) = (0, 0, 0);
        for (b, a) in before.by_game.iter().zip(&after.by_game) {
            assert_eq!(b.game, a.game);
            for (x, y) in b.right.iter().zip(&a.right) {
                all += 1;
                if !x && *y { up += 1; }
                if *x && !y { down += 1; }
            }
        }
        (up, down, all)
    }

    fn score(m: &PlantedMeasure, kept: &[&dyn Candidate<Spot>], games: &[GameOf<Spot>]) -> Score { m.score(kept, games, 0).expect("the planted measure scores") }

    fn gain(m: &PlantedMeasure, base: &[&dyn Candidate<Spot>], extra: &dyn Candidate<Spot>, games: &[GameOf<Spot>]) -> f64 {
        share(&score(m, &with(base, extra), games)) - share(&score(m, base, games))
    }

    fn find<'a>(cs: &'a [Case], pick: impl Fn(&Truth) -> bool) -> &'a Case { cs.iter().find(|c| pick(&c.truth)).expect("the case is planted") }

    fn ids(games: &[GameOf<Spot>]) -> Vec<String> { games.iter().map(|g| g.id.clone()).collect() }

    #[test]
    fn the_design_shares_add_up() {
        assert!(SHARE_FREE > 0.0 && SHARE_FREE < 1.0, "the slot shares leave a share of free spots");
        assert!(SHARE_FITTING + SHARE_CHOOSING + SHARE_SEALED < 1.0, "the set shares leave a share for diagnosis");
        assert!(designed_gain(SHARE_SMALL) < designed_gain(SHARE_LARGE));
        println!(
            "OBS 80 planted design: answers {ANSWERS}, shares base {SHARE_BASE} large {SHARE_LARGE} small {SHARE_SMALL} harm {SHARE_HARM} free {SHARE_FREE:.2}, game pull {GAME_PULL}, noise {NOISE}; designed gain large {:.4} small {:.4}",
            designed_gain(SHARE_LARGE),
            designed_gain(SHARE_SMALL)
        );
    }

    #[test]
    fn the_same_seed_gives_the_same_world() {
        let (a, b, c) = (World::standard(SEED), World::standard(SEED), World::standard(SEED + 1));
        assert_eq!(a.key(), b.key());
        assert_eq!(a.choosing().key, b.choosing().key);
        assert_eq!(a.sealed().key(), b.sealed().key());
        assert_eq!(ids(&a.diagnosis()), ids(&b.diagnosis()));
        assert_eq!(a.measure().key(), b.measure().key());
        let keys = |w: &World| cases(w).iter().map(|c| c.candidate.key()).collect::<Vec<_>>();
        assert_eq!(keys(&a), keys(&b));
        let base_a = a.baseline();
        let base_b = b.baseline();
        let diag = a.diagnosis();
        assert_eq!(score(&a.measure(), &refs(&base_a), &diag), score(&b.measure(), &refs(&base_b), &diag));
        assert_eq!(a.measure().score(&refs(&base_a), &diag, 1), a.measure().score(&refs(&base_a), &diag, 2), "the seed changes nothing");
        assert_ne!(a.key(), c.key());
        assert_ne!(a.measure().key(), c.measure().key());
        println!("OBS 80 planted same seed: world key {} twice, seed {} gives {}; measure key {}", &a.key()[..12], SEED + 1, &c.key()[..12], &a.measure().key()[..12]);
    }

    #[test]
    fn the_sets_are_split_by_game_with_twins_together() {
        for seed in [SEED, OTHER_SEEDS[0], OTHER_SEEDS[1], OTHER_SEEDS[2]] {
            let w = World::standard(seed);
            let sets = [ids(&w.measure().fitting), ids(&w.choosing().games), ids(&w.diagnosis()), ids(&w.games_in(Set::Sealed))];
            let mut all: Vec<String> = sets.iter().flatten().cloned().collect();
            assert!(sets.iter().all(|s| !s.is_empty()), "every set has a game");
            assert_eq!(all.len(), w.games.len(), "every game is in one set");
            all.sort();
            all.dedup();
            assert_eq!(all.len(), w.games.len(), "no game is in two sets");
            let set_by_id: HashMap<&str, Set> = w.games.iter().zip(&w.set_of).map(|(g, s)| (g.id.as_str(), *s)).collect();
            let mut twins = 0;
            for g in &w.games {
                if let Some(t) = &g.twin {
                    twins += 1;
                    assert_eq!(set_by_id[t.as_str()], set_by_id[g.id.as_str()], "a game and its twin are on one side");
                    let other = w.games.iter().find(|x| &x.id == t).expect("the twin exists");
                    assert_eq!(other.twin.as_deref(), Some(g.id.as_str()), "twins name each other");
                    for (s, m) in g.positions.iter().zip(&other.positions) {
                        assert_eq!(w.labels[&m.id] as i64, mirror(w.labels[&s.id] as i64), "a twin's right answer is the mirror");
                        assert_eq!(m.causes[CAUSE_BASE], s.causes[CAUSE_BASE].map(mirror));
                    }
                }
            }
            let spot_ids: HashSet<u64> = w.spots().map(|s| s.id).collect();
            assert_eq!(spot_ids.len(), w.spots().count(), "spot ids are unique");
            println!(
                "OBS 80 planted sets (seed {seed}): games fitting {} choosing {} sealed {} diagnosis {}; {} of {} games are twins; {} spots",
                sets[0].len(),
                sets[1].len(),
                sets[3].len(),
                sets[2].len(),
                twins,
                w.games.len(),
                spot_ids.len()
            );
        }
    }

    /// The good ones raise the share right by about their designed gains, the small less than the large; on `seed`.
    fn good_gains(seed: u64) {
        let w = World::standard(seed);
        let m = w.measure();
        let base = w.baseline();
        let kept = refs(&base);
        let diag = w.diagnosis();
        let cs = cases(&w);
        let mut got = vec![];
        for c in cs.iter().filter(|c| matches!(c.truth, Truth::Good { .. })) {
            let Truth::Good { gain: designed } = c.truth else { unreachable!() };
            let g = gain(&m, &kept, c.candidate.as_ref(), &diag);
            println!("OBS 80 planted good (seed {seed}): {} designed {designed:.4} realised {g:.4} on {} diagnosis games", c.candidate.name(), diag.len());
            assert!((g - designed).abs() <= GAIN_TOLERANCE, "{} gains {g:.4}, designed {designed:.4}", c.candidate.name());
            got.push((designed, g));
        }
        assert_eq!(got.len(), 2);
        let (large, small) = if got[0].0 > got[1].0 { (got[0].1, got[1].1) } else { (got[1].1, got[0].1) };
        assert!(small < large && small > NOTHING, "small {small:.4} large {large:.4}");
        println!("OBS 80 planted baseline (seed {seed}): share right {:.4} on diagnosis", share(&score(&m, &kept, &diag)));
    }

    #[test]
    fn the_good_ones_gain_about_as_designed() {
        good_gains(SEED);
        for s in OTHER_SEEDS { good_gains(s); }
    }

    /// The empty ones raise the share right by about nothing; the ones with the partition of a kept one or with one cell, by exactly nothing.
    fn empty_gains(seed: u64) {
        let w = World::standard(seed);
        let m = w.measure();
        let base = w.baseline();
        let kept = refs(&base);
        let diag = w.diagnosis();
        let choosing = w.choosing().games;
        let before = score(&m, &kept, &diag);
        for c in cases(&w) {
            let exact = matches!(c.truth, Truth::Constant | Truth::NeverFires | Truth::Degenerate | Truth::Repeat { .. } | Truth::Complement { .. });
            let about = matches!(c.truth, Truth::Null | Truth::Shuffled { .. });
            if !exact && !about { continue; }
            let after = score(&m, &with(&kept, c.candidate.as_ref()), &diag);
            let g = share(&after) - share(&before);
            let (up, down, all) = changes(&before, &after);
            println!("OBS 80 planted empty (seed {seed}): {} gain {g:.4} (newly right {up}, newly wrong {down}, of {all})", c.candidate.name());
            if exact {
                assert_eq!(after, before, "{} changes no answer on diagnosis", c.candidate.name());
                assert_eq!(score(&m, &with(&kept, c.candidate.as_ref()), &choosing), score(&m, &kept, &choosing), "nor on choosing");
            }
            assert!(g.abs() <= NOTHING, "{} gains {g:.4}", c.candidate.name());
        }
    }

    #[test]
    fn the_empty_ones_gain_about_nothing() {
        empty_gains(SEED);
        for s in OTHER_SEEDS { empty_gains(s); }
    }

    #[test]
    fn many_nulls_gain_nothing_on_average() {
        let w = World::standard(SEED);
        let m = w.measure();
        let base = w.baseline();
        let kept = refs(&base);
        let diag = w.diagnosis();
        let ns = nulls(&w, MANY_NULLS, 7);
        let gains: Vec<f64> = ns.iter().map(|n| gain(&m, &kept, n.as_ref(), &diag)).collect();
        let mean = gains.iter().sum::<f64>() / gains.len() as f64;
        let max = gains.iter().cloned().fold(f64::MIN, f64::max);
        let min = gains.iter().cloned().fold(f64::MAX, f64::min);
        let mut keys: Vec<String> = ns.iter().map(|n| n.key()).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), MANY_NULLS, "the nulls are distinct candidates");
        assert!(mean.abs() <= NOTHING / 2.0, "mean null gain {mean:.4}");
        let other = nulls(&w, MANY_NULLS, 8);
        assert_ne!(other[0].key(), ns[0].key(), "another seed gives other nulls");
        println!("OBS 80 planted nulls: {MANY_NULLS} coins, gain on diagnosis mean {mean:.4} min {min:.4} max {max:.4}");
    }

    #[test]
    fn the_game_memoriser_tracks_seen_games_only() {
        memoriser(SEED);
        for s in OTHER_SEEDS { memoriser(s); }
    }

    /// Inside the fitting games it gains, on unseen games nothing; split by spot within unseen games (each game's spots on both sides, as when spots are counted
    /// as independent) it gains again.
    fn memoriser(seed: u64) {
        let w = World::standard(seed);
        let m = w.measure();
        let base = w.baseline();
        let kept = refs(&base);
        let cs = cases(&w);
        let memo = find(&cs, |t| *t == Truth::GameMemoriser).candidate.as_ref();
        let with_memo = with(&kept, memo);
        // inside the fitting games (the spots the student was fitted on): it tracks the right answer
        let fitting = w.games_in(Set::Fitting);
        let inside = share(&score(&m, &with_memo, &fitting)) - share(&score(&m, &kept, &fitting));
        // spots counted as independent: fitted on the even spots of the diagnosis games, scored on their odd spots
        let diag = w.diagnosis();
        let half = |parity: usize| -> Vec<GameOf<Spot>> {
            diag.iter()
                .map(|g| GameOf { id: g.id.clone(), twin: g.twin.clone(), positions: g.positions.iter().skip(parity).step_by(2).cloned().collect() })
                .collect()
        };
        let (even, odd) = (half(0), half(1));
        let by_spot = share(&fit_and_score(&with_memo, &even, &w.labels, &odd).unwrap()) - share(&fit_and_score(&kept, &even, &w.labels, &odd).unwrap());
        // on games it has not seen
        let unseen_before = score(&m, &kept, &diag);
        let unseen_after = score(&m, &with_memo, &diag);
        let unseen = share(&unseen_after) - share(&unseen_before);
        println!(
            "OBS 80 planted game memoriser (seed {seed}): gain inside the fitting games {inside:.4}; split by spot within the diagnosis games {by_spot:.4}; on unseen games {unseen:.4}"
        );
        assert!(inside > 2.0 * NOTHING, "it tracks the right answer inside the fitting games");
        assert!(by_spot > 2.0 * NOTHING, "it looks good when the spots of one game are on both sides");
        assert_eq!(unseen_after, unseen_before, "it gains nothing on games it has not seen");
    }

    fn harmful_counts(seed: u64) {
        let w = World::standard(seed);
        let m = w.measure();
        let base = w.baseline();
        let kept = refs(&base);
        let cs = cases(&w);
        let harm = find(&cs, |t| *t == Truth::Harmful).candidate.as_ref();
        for (set, games) in [("diagnosis", w.diagnosis()), ("choosing", w.choosing().games)] {
            let (up, down, all) = changes(&score(&m, &kept, &games), &score(&m, &with(&kept, harm), &games));
            let (u, d) = (up as f64 / all as f64, down as f64 / all as f64);
            println!("OBS 80 planted harmful (seed {seed}, {set}): newly right {up} ({u:.4}), newly wrong {down} ({d:.4}), net {:.4} of {all} spots", u - d);
            assert!(u >= HARM_LARGE && d >= HARM_LARGE, "both counts are large");
            assert!((u - d).abs() <= NOTHING && (u - d).abs() < u.min(d) / 2.0, "their difference is small");
        }
    }

    #[test]
    fn harm_spots_come_in_pairs() {
        let w = World::standard(SEED);
        let (mut pairs, mut unpaired) = (0, 0);
        for g in &w.games {
            let harm: Vec<&Spot> = g.positions.iter().filter(|s| s.causes[CAUSE_HARM].is_some()).collect();
            for p in harm.chunks(2) {
                if p.len() == 2 {
                    pairs += 1;
                    assert_eq!(p[0].causes[..CAUSE_IDLE], p[1].causes[..CAUSE_IDLE], "a mend and its break look the same");
                } else {
                    unpaired += 1;
                }
            }
        }
        println!("OBS 80 planted harm pairs: {pairs} pairs, {unpaired} unpaired last spots, over {} games", w.games.len());
        assert!(pairs > 0);
    }

    /// how many seeds (standard worlds) the swayed case is measured over
    const SWAY_SEEDS: u64 = 200;
    /// the one-sided level of the plain tests below
    const LEVEL: f64 = 0.05;
    /// the standard normal quantile at 1 - LEVEL: a plain test calls a gain real when its z is above this
    const Z_AT_LEVEL: f64 = 1.6449;

    /// THE PLAIN ONE-SIDED TEST, as a check that does not know better would make it: the items are taken as independent, z = mean / (sd / sqrt(n)) with the sd
    /// of the items (divisor n - 1), and the gain is called real when z > Z_AT_LEVEL. Items are either the per-spot differences (+1 newly right, -1 newly wrong,
    /// 0 unchanged; every spot of the choosing set) or the per-unit sums of them (a unit: a game with its twin, or a game alone).
    fn plain_z(items: &[f64]) -> f64 {
        let n = items.len() as f64;
        let mean = items.iter().sum::<f64>() / n;
        let var = items.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        if var == 0.0 { 0.0 } else { mean / (var / n).sqrt() }
    }

    /// What the swayed case does to the student on the choosing set of one world.
    struct Swayed {
        /// newly right less newly wrong, as a share of the choosing spots
        net: f64,
        /// newly right and newly wrong, as shares
        up: f64,
        down: f64,
        /// the plain test on spots and on units
        z_spot: f64,
        z_unit: f64,
        /// the spread of the per-game (per-unit) sums against what independent spots would give: sqrt(sum over groups of (sum - n * spot mean)^2 / sum over
        /// groups of n * spot variance); 1 for independent spots
        ratio_game: f64,
        ratio_unit: f64,
        /// the per-game sums of the games on the high hump and on the low hump
        high: Vec<f64>,
        low: Vec<f64>,
        /// units of two games whose sums are both non-zero: how many, and how many of them have one sign
        twin_pairs: usize,
        twin_same_sign: usize,
    }

    fn swayed(seed: u64) -> Swayed {
        let w = World::standard(seed);
        let m = w.measure();
        let base = w.baseline();
        let kept = refs(&base);
        let cs = cases(&w);
        let sway = find(&cs, |t| *t == Truth::SwayedByGame).candidate.as_ref();
        // the fitting games hold the two humps in equal number, up to one unit with a twin and one without
        let fitting_high = w.games.iter().zip(&w.set_of).zip(&w.high).filter(|((_, s), h)| **s == Set::Fitting && **h).count() as i64;
        assert!((2 * fitting_high - m.fitting.len() as i64).abs() <= 3, "the fitting games favour neither hump");
        // not a memoriser: every reading it gives on the choosing games is one it gives on the fitting games
        let seen: HashSet<Reading> = m.fitting.iter().flat_map(|g| g.positions.iter()).map(|s| sway.read(s).unwrap()).collect();
        let games = w.choosing().games;
        assert!(games.iter().flat_map(|g| g.positions.iter()).all(|s| seen.contains(&sway.read(s).unwrap())), "its readings are not tied to a game");
        let before = score(&m, &kept, &games);
        let after = score(&m, &with(&kept, sway), &games);
        let mut x: Vec<f64> = Vec::new();
        let mut by_game: HashMap<String, (f64, usize)> = HashMap::new();
        for (b, a) in before.by_game.iter().zip(&after.by_game) {
            let diffs: Vec<f64> = b.right.iter().zip(&a.right).map(|(p, q)| f64::from(u8::from(*q)) - f64::from(u8::from(*p))).collect();
            by_game.insert(b.game.clone(), (diffs.iter().sum(), diffs.len()));
            x.extend(diffs);
        }
        let mut by_unit: HashMap<String, (f64, usize)> = HashMap::new();
        let mut unit_games: HashMap<String, Vec<f64>> = HashMap::new();
        for g in &games {
            let unit = match &g.twin { Some(t) if *t < g.id => t.clone(), _ => g.id.clone() };
            let (s, n) = by_game[&g.id];
            let e = by_unit.entry(unit.clone()).or_insert((0.0, 0));
            e.0 += s;
            e.1 += n;
            unit_games.entry(unit).or_default().push(s);
        }
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let ratio = |groups: Vec<(f64, usize)>| -> f64 {
            let observed: f64 = groups.iter().map(|(s, k)| (s - *k as f64 * mean).powi(2)).sum();
            let independent: f64 = groups.iter().map(|(_, k)| *k as f64 * var).sum();
            (observed / independent).sqrt()
        };
        let high_of: HashMap<&str, bool> = w.games.iter().zip(&w.high).map(|(g, h)| (g.id.as_str(), *h)).collect();
        let (mut high, mut low) = (Vec::new(), Vec::new());
        for g in &games {
            if high_of[g.id.as_str()] { high.push(by_game[&g.id].0) } else { low.push(by_game[&g.id].0) }
            if let Some(t) = &g.twin { assert_eq!(high_of[t.as_str()], high_of[g.id.as_str()], "a game and its twin are on one hump"); }
        }
        let (mut twin_pairs, mut twin_same_sign) = (0, 0);
        for sums in unit_games.values().filter(|s| s.len() == 2 && s[0] != 0.0 && s[1] != 0.0) {
            twin_pairs += 1;
            if (sums[0] > 0.0) == (sums[1] > 0.0) { twin_same_sign += 1; }
        }
        let units: Vec<f64> = by_unit.values().map(|(s, _)| *s).collect();
        let (up, down, all) = changes(&before, &after);
        Swayed {
            net: mean,
            up: up as f64 / all as f64,
            down: down as f64 / all as f64,
            z_spot: plain_z(&x),
            z_unit: plain_z(&units),
            ratio_game: ratio(by_game.values().cloned().collect()),
            ratio_unit: ratio(by_unit.values().cloned().collect()),
            high,
            low,
            twin_pairs,
            twin_same_sign,
        }
    }

    fn mean_sd(xs: &[f64]) -> (f64, f64) {
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        (mean, (xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt())
    }

    /// the first of the `SWAY_SEEDS` seeds of the standard worlds the swayed case is measured over (they run from here up)
    const SWAY_FIRST_SEED: u64 = 1000;

    /// THE TRAP THE CHECK `gain` EXISTS FOR: over `SWAY_SEEDS` standard worlds (seeds `SWAY_FIRST_SEED` and up), the swayed case on the choosing set, scored as the
    /// baseline followed by the case against the baseline alone. The last OBS line, the share of seeds on which the plain test (`plain_z`) calls the gain real
    /// counting spots beside the share counting units, is the pair of numbers the check `gain` is held to: by units it should keep it about as often as the level.
    #[test]
    fn the_swayed_one_fools_a_count_by_spots_only() {
        let standard = swayed(SEED);
        println!(
            "OBS 80 planted swayed (seed {SEED}, choosing set): net {:.4}, newly right {:.4}, newly wrong {:.4}; z counting spots {:.2}, counting units {:.2}; spread per unit against independent spots {:.2}",
            standard.net, standard.up, standard.down, standard.z_spot, standard.z_unit, standard.ratio_unit
        );
        let runs: Vec<Swayed> = (0..SWAY_SEEDS).map(|i| swayed(SWAY_FIRST_SEED + i)).collect();
        let s = runs.len() as f64;
        let (net_mean, net_sd) = mean_sd(&runs.iter().map(|r| r.net).collect::<Vec<_>>());
        let (up, _) = mean_sd(&runs.iter().map(|r| r.up).collect::<Vec<_>>());
        let (down, _) = mean_sd(&runs.iter().map(|r| r.down).collect::<Vec<_>>());
        let least = runs.iter().map(|r| r.up.min(r.down)).fold(f64::MAX, f64::min);
        let few = runs.iter().filter(|r| r.up.min(r.down) < HARM_LARGE / 3.0).count();
        println!("OBS 80 planted swayed: seeds on which newly right or newly wrong is under {:.3}: {few} of {SWAY_SEEDS}", HARM_LARGE / 3.0);
        let (ratio_game, _) = mean_sd(&runs.iter().map(|r| r.ratio_game).collect::<Vec<_>>());
        let (ratio_unit, _) = mean_sd(&runs.iter().map(|r| r.ratio_unit).collect::<Vec<_>>());
        let spot_real = runs.iter().filter(|r| r.z_spot > Z_AT_LEVEL).count() as f64 / s;
        let unit_real = runs.iter().filter(|r| r.z_unit > Z_AT_LEVEL).count() as f64 / s;
        let high: Vec<f64> = runs.iter().flat_map(|r| r.high.iter().cloned()).collect();
        let low: Vec<f64> = runs.iter().flat_map(|r| r.low.iter().cloned()).collect();
        let ((high_mean, high_sd), (low_mean, low_sd)) = (mean_sd(&high), mean_sd(&low));
        let high_up = high.iter().filter(|d| **d > 0.0).count() as f64 / high.len() as f64;
        let low_down = low.iter().filter(|d| **d < 0.0).count() as f64 / low.len() as f64;
        let (pairs, same) = runs.iter().fold((0, 0), |(p, q), r| (p + r.twin_pairs, q + r.twin_same_sign));
        println!(
            "OBS 80 planted swayed: {SWAY_SEEDS} seeds ({SWAY_FIRST_SEED} and up), choosing set: net gain mean {net_mean:.4} sd {net_sd:.4} (sd of the mean {:.4}); newly right {up:.4} newly wrong {down:.4} (least of the two on any seed {least:.4})",
            net_sd / s.sqrt()
        );
        println!(
            "OBS 80 planted swayed: per-game sums, high hump mean {high_mean:.2} sd {high_sd:.2} ({:.2} of {} games above 0), low hump mean {low_mean:.2} sd {low_sd:.2} ({:.2} of {} games below 0); twins with both sums non-zero on one sign {same} of {pairs}",
            high_up,
            high.len(),
            low_down,
            low.len()
        );
        println!(
            "OBS 80 planted swayed: spread of the sums against independent spots, per game {ratio_game:.2}, per unit (game with twin) {ratio_unit:.2} (1 for independent spots)"
        );
        println!(
            "OBS 80 planted swayed: plain one-sided z test at level {LEVEL} (z > {Z_AT_LEVEL}) calls the gain real on {spot_real:.3} of seeds counting spots, on {unit_real:.3} counting units"
        );
        assert!(net_mean.abs() <= 3.0 * net_sd / s.sqrt() && net_mean.abs() <= NOTHING / 4.0, "the net gain is centred on nothing");
        assert!(least > 0.0 && few as u64 * 20 <= SWAY_SEEDS && up >= HARM_LARGE / 2.0 && down >= HARM_LARGE / 2.0, "the student reads it on the choosing games");
        assert!(high_mean > 0.0 && low_mean < 0.0 && high_mean - low_mean > high_sd + low_sd, "two humps");
        assert!(ratio_unit > 1.5, "the sums of a unit spread far more than independent spots would");
        assert!(spot_real >= 2.0 * LEVEL && spot_real > 2.0 * unit_real, "a count by spots wrongly calls it real, a count by units much less");
    }

    #[test]
    fn the_harmful_one_mends_and_breaks_alike() {
        harmful_counts(SEED);
        for s in OTHER_SEEDS { harmful_counts(s); }
    }

    #[test]
    fn the_reformed_one_scores_as_its_original() {
        let w = World::standard(SEED);
        let m = w.measure();
        let base = w.baseline();
        let kept = refs(&base);
        let cs = cases(&w);
        let reformed = find(&cs, |t| matches!(t, Truth::Reformed { .. }));
        let Truth::Reformed { of } = &reformed.truth else { unreachable!() };
        let original = cs.iter().find(|c| &c.candidate.key() == of).expect("the original is planted");
        assert_ne!(reformed.candidate.key(), original.candidate.key());
        let mut differ = 0;
        let mut pairs: HashMap<Reading, Reading> = HashMap::new();
        for s in w.spots() {
            let (a, b) = (original.candidate.read(s).unwrap(), reformed.candidate.read(s).unwrap());
            if a != b { differ += 1; }
            assert_eq!(*pairs.entry(a).or_insert(b), b, "one reading of the original is one reading of the reformed");
        }
        let mut images: Vec<Reading> = pairs.values().cloned().collect();
        images.sort();
        images.dedup();
        assert_eq!(images.len(), pairs.len(), "and the other way: the same partition");
        for games in [w.diagnosis(), w.choosing().games] {
            assert_eq!(score(&m, &with(&kept, reformed.candidate.as_ref()), &games), score(&m, &with(&kept, original.candidate.as_ref()), &games));
        }
        let g = gain(&m, &kept, reformed.candidate.as_ref(), &w.diagnosis());
        println!("OBS 80 planted reformed: readings differ on {differ} spots, same partition, same score; gain {g:.4} as the original");
        assert!(differ > 0);
    }

    #[test]
    fn the_breaking_one_fails_on_some_spots() {
        let w = World::standard(SEED);
        let cs = cases(&w);
        let b = find(&cs, |t| *t == Truth::Breaks).candidate.as_ref();
        let fails = w.spots().filter(|s| b.read(s).is_err()).count();
        let all = w.spots().count();
        let base = w.baseline();
        let err = w.measure().score(&with(&refs(&base), b), &w.diagnosis(), 0);
        println!("OBS 80 planted breaks: fails on {fails} of {all} spots; the measure answers {}", if err.is_err() { "Err" } else { "Ok" });
        assert!(fails > 0 && fails < all);
        assert!(err.is_err());
    }

    #[test]
    fn under_shuffled_labels_nothing_gains() {
        shuffled_labels(SEED);
        for s in OTHER_SEEDS { shuffled_labels(s); }
    }

    fn shuffled_labels(seed: u64) {
        let w = World::standard(seed);
        let s = w.with_shuffled_labels(99);
        assert_eq!(s.key(), w.key(), "the same spots");
        assert_eq!(s.choosing().key, w.choosing().key, "the same choosing set");
        assert_ne!(s.measure().key(), w.measure().key(), "another measure: the labels changed");
        let changed = w.spots().filter(|x| w.labels[&x.id] != s.labels[&x.id]).count();
        let m = s.measure();
        let base = s.baseline();
        let kept = refs(&base);
        let diag = s.diagnosis();
        let (mut most, mut most_name) = (f64::MIN, String::new());
        let cs = cases(&s);
        let ns = nulls(&s, MANY_NULLS, 7);
        let candidates: Vec<&dyn Candidate<Spot>> =
            cs.iter().filter(|c| c.truth != Truth::Breaks).map(|c| c.candidate.as_ref()).chain(ns.iter().map(|n| n.as_ref())).collect();
        for c in &candidates {
            let g = gain(&m, &kept, *c, &diag);
            if g > most { (most, most_name) = (g, c.name()); }
            assert!(g <= NOTHING, "{} gains {g:.4} on shuffled labels", c.name());
        }
        println!(
            "OBS 80 planted shuffled labels (seed {seed}): {changed} of {} right answers changed; baseline share right {:.4}; greatest gain over {} candidates {most:.4} ({most_name})",
            w.spots().count(),
            share(&score(&m, &kept, &diag)),
            candidates.len()
        );
    }

    #[test]
    fn the_cases_do_not_read_the_labels() {
        let w = World::standard(SEED);
        let s = w.with_shuffled_labels(99);
        let (a, b) = (cases(&w), cases(&s));
        let mut reads = 0;
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.truth, y.truth);
            assert_eq!(x.candidate.key(), y.candidate.key(), "{}", x.candidate.name());
            for spot in w.spots() {
                assert_eq!(x.candidate.read(spot), y.candidate.read(spot), "{} on spot {}", x.candidate.name(), spot.id);
                reads += 1;
            }
        }
        println!("OBS 80 planted no labels read: {} cases, {reads} readings the same with the labels shuffled", a.len());
    }

    #[test]
    fn every_case_reads_as_its_truth_says() {
        let w = World::standard(SEED);
        let cs = cases(&w);
        let base = w.baseline();
        let ns = nulls(&w, MANY_NULLS, 7);
        let mut keys: Vec<String> = cs.iter().map(|c| c.candidate.key()).chain(base.iter().map(|b| b.key())).chain(ns.iter().map(|n| n.key())).collect();
        let n_keys = keys.len();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), n_keys, "every candidate has its own key");
        let by_key = |k: &str| -> &dyn Candidate<Spot> { base.iter().find(|b| b.key() == k).expect("a baseline candidate").as_ref() };
        let spots: Vec<&Spot> = w.spots().collect();
        for c in &cs {
            let r: Vec<Result<Reading, String>> = spots.iter().map(|s| c.candidate.read(s)).collect();
            assert!(c.candidate.rests_on().contains(&language_key()));
            match &c.truth {
                Truth::Constant => assert!(r.iter().all(|x| *x == r[0]) && r[0] != Ok(Reading::Absent)),
                Truth::NeverFires => assert!(r.iter().all(|x| *x == Ok(Reading::Absent))),
                Truth::Degenerate => {
                    let odd: Vec<&Spot> = spots.iter().zip(&r).filter(|(_, x)| **x != Ok(Reading::Value(0))).map(|(s, _)| *s).collect();
                    assert_eq!(odd.len(), DEGENERATE_SPOTS);
                    let game = w.choosing().games.into_iter().next().unwrap();
                    assert!(odd.iter().all(|s| game.positions.iter().any(|p| p.id == s.id)), "all in one choosing game");
                }
                Truth::Repeat { of } => {
                    let o = by_key(of);
                    assert_ne!(o.key(), c.candidate.key());
                    assert!(spots.iter().zip(&r).all(|(s, x)| o.read(s) == *x));
                }
                Truth::Complement { of } => {
                    let o = by_key(of);
                    assert!(spots.iter().zip(&r).all(|(s, x)| match (o.read(s).unwrap(), x.clone().unwrap()) {
                        (Reading::Value(p), Reading::Value(q)) => p + q == 1,
                        _ => false,
                    }));
                }
                Truth::Shuffled { of } => {
                    let o = cs.iter().find(|x| &x.candidate.key() == of).unwrap();
                    let mut mine: Vec<Reading> = r.iter().map(|x| x.clone().unwrap()).collect();
                    let mut theirs: Vec<Reading> = spots.iter().map(|s| o.candidate.read(s).unwrap()).collect();
                    let same_place = mine.iter().zip(&theirs).filter(|(a, b)| a == b).count();
                    mine.sort();
                    theirs.sort();
                    assert_eq!(mine, theirs, "the same readings, permuted");
                    assert!(same_place < spots.len(), "but displaced");
                    assert!(c.candidate.rests_on().contains(of) && c.candidate.rests_on().contains(&w.key()));
                }
                Truth::GameMemoriser => {
                    for g in &w.games {
                        let first = c.candidate.read(&g.positions[0]).unwrap();
                        assert!(g.positions.iter().all(|s| c.candidate.read(s).unwrap() == first), "constant within a game");
                    }
                }
                Truth::Breaks => assert!(r.iter().any(|x| x.is_err())),
                _ => assert!(r.iter().all(|x| x.is_ok())),
            }
        }
        println!("OBS 80 planted cases: {} cases, {} baseline, {} nulls, {} distinct keys", cs.len(), base.len(), ns.len(), keys.len());
    }
}
