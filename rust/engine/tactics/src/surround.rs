//! PLAN 79.67 PART A, LAYER 4: THE LEADER'S SURROUNDINGS, AND WHAT IS READ FROM EVERY CASE OF THEM (SYSTEM_SPEC 11 "The reasoning about the end is local and free of place; the imagined scenario is not coded", items (a) to (f); 7 "the small endings as the
//! test of means and ends"; ledger row 67; piece: tactical reasoner, means and ends from the end backward).
//!
//! THE WORK. The end of the game by the leader (the unit the given knowledge calls royal) is a statement about the leader's place and the places it may step to, and about nothing else on the board. This module reads that small picture from a state through the
//! rules, tallies the pictures of many states, and reads from the tally what a person would conclude: where the end can stand, what stays free where it cannot (the DIFFERENCE of means and ends), which circumstance closes a difference with no further means
//! (places that are absent), which way a leader that must step is driven, and what one kind's failure says of another kind. It names no game, no kind and no place: the leader's kind is an argument, the directions are the board's (layer 1), the steps and
//! what bears on what are the rules' (layer 2, `Game` and `Placed`). It makes no state: the caller gives the states (the driver that lists the placements of a set of units is the game's own, tactics/examples/surround_print.rs).
//!
//! INTERFACE (what it takes, what it returns, who calls it).
//!   `read(g, st, s, leader) -> Option<Picture>`   the picture of the side to move's leader in `s`: its place; per direction of the board whether the place that way is ABSENT (the board ends), FREE (the rules allow the leader to step there, a taking included),
//!                                                or closed, and of the closed ones which its OWN side holds; whether the leader is BORNE on by the other side; whether a unit of its side OTHER than the leader has a step (then the picture alone does not decide
//!                                                the end). None: the side to move has not exactly one unit of that kind, or the leader bears on a place that is not one step along a direction of the board (the picture does not fit this game).
//!                                                The steps are asked of the board as it stands (`Placed::find_step`), never of the game's end: an end the rules declare for another cause (too little material) must not be what answers.
//!   `Picture::ended() / stuck()`                 every place closed or absent, no other step, and borne on (the end by the leader) or not borne on (no move and no end by the leader).
//!   `Tally::new() / add(&Picture, tag) / merge`  the pictures of many states, kept per place of the leader; `tag` is the caller's own number of the state (an example to print).
//!   `Tally::contexts()`                          the ABSENT masks met (the open board, an edge, a corner), each with the number of leader places that have it.
//!   `Tally::cases(absent)`                       the distinct (free, borne) pictures met under that mask with their counts and one tag (states with another unit's step left out and counted apart, `others`).
//!   `Tally::end(absent) / stuck(absent)`         a tag of a state where the end stands under that mask (resp. the leader has no step and is not borne on), or None: read over every case given, so over a full listing None is "it cannot stand there".
//!   `Tally::least_free(absent, borne)`           the BEST FAILURES: the free sets that are least by inclusion among the pictures with that mask and that `borne`. Where the end cannot stand these are the differences; nobody lists them by hand.
//!   `Tally::same_everywhere(absent)`             (leader places with that mask, distinct sets of cases among them): one set means the reasoning does not depend on where the leader stands, which is then a thing read and not assumed.
//!   `Tally::conclusions_same(absent)`            the same for what is CONCLUDED at a place (whether the end stands, whether stuck stands, the best failures borne on and not): the full set of pictures may differ from place to place through the room a
//!                                                long-moving unit has, while the conclusions do not.
//!   `Tally::tags(absent, free, borne)`           one tag for every leader place where that picture was met: examples for a caller that wants to try more than one.
//!   `toward(st, diff) -> Vec<usize>`             the directions e such that every step of `diff`, from every place where it exists, lowers the distance to the board's end in direction e: a leader that must step into `diff` is driven that way.
//!   `closing(contexts, diff) -> Vec<Mask>`       the masks met under which every place of `diff` is absent: the circumstances that close the difference with no further means.
//!   `inside(g, s, owner, a, b) -> bool`          on the board of `s`, from every place, what kind `a` bears on lies inside what kind `b` bears on: what `b` cannot close `a` cannot close (the caller says of which statement; an end is such a one, a
//!                                                stuck leader is not).
//! Called by: tactics/examples/surround_print.rs (the listing and the print), tactics/tests/surround_79_67.rs. No caller above: nothing in the wake reads it.
use crate::sheet::base_graph::Static;
use cs_game::placed::Placed;
use cs_game::{Game, Role};
use cs_rep::names::{Kind, Place};
use std::collections::{BTreeMap, BTreeSet};

/// A set of directions of the board, one bit a direction (the board's own order).
pub type Mask = u32;

/// The leader's surroundings in one state (see the module doc).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Picture { pub at: Place, pub absent: Mask, pub free: Mask, pub own: Mask, pub borne: bool, pub others: bool }

impl Picture {
    /// The end by the leader: borne on, no step of its own, no step of another unit of its side.
    pub fn ended(&self) -> bool { self.borne && self.free == 0 && !self.others }
    /// No step at all and not borne on.
    pub fn stuck(&self) -> bool { !self.borne && self.free == 0 && !self.others }
}

/// THE PICTURE OF THE SIDE TO MOVE'S LEADER (see the module doc).
pub fn read<G: Game + Placed>(g: &G, st: &Static, s: &G::State, leader: Kind) -> Option<Picture> {
    let me: Role = g.turn(s);
    let cells = g.cells(s);
    let mut mine = cells.iter().filter(|c| c.0 == me && c.1 == leader);
    let at = mine.next()?.2;
    if mine.next().is_some() { return None; }
    let nd = st.directions.len();
    if nd > 32 { return None; }
    let bears = g.bearing_from(s, me, leader, at);
    let (mut absent, mut free, mut own, mut seen) = (0 as Mask, 0 as Mask, 0 as Mask, 0usize);
    for d in 0..nd {
        match st.next[d][at as usize] {
            None => absent |= 1 << d,
            Some(q) => {
                if !bears.contains(&q) { continue; }
                seen += 1;
                if g.find_step(s, at, q).is_some() { free |= 1 << d; } else if cells.iter().any(|c| c.0 == me && c.2 == q) { own |= 1 << d; }
            }
        }
    }
    if seen != bears.len() { return None; }
    let borne = g.strikes_place(s, g.other(me), at);
    let others = cells.iter().filter(|c| c.0 == me && c.2 != at).any(|c| g.reach_from(s, me, c.1, c.2).into_iter().any(|q| g.find_step(s, c.2, q).is_some()));
    Some(Picture { at, absent, free, own, borne, others })
}

/// The pictures of many states, per place of the leader (see the module doc).
#[derive(Debug, Clone, Default)]
pub struct Tally {
    /// [place] -> (absent, (free, borne) -> (count, a tag))
    by_place: BTreeMap<Place, (Mask, BTreeMap<(Mask, bool), (u64, u64)>)>,
    /// states given whose side to move had another unit's step
    pub others: u64,
    /// states given
    pub states: u64,
}

impl Tally {
    pub fn new() -> Tally { Tally::default() }
    pub fn add(&mut self, p: &Picture, tag: u64) {
        self.states += 1;
        let e = self.by_place.entry(p.at).or_insert_with(|| (p.absent, BTreeMap::new()));
        if p.others { self.others += 1; return; }
        e.1.entry((p.free, p.borne)).or_insert((0, tag)).0 += 1;
    }
    pub fn merge(&mut self, o: Tally) {
        self.others += o.others;
        self.states += o.states;
        for (at, (absent, cases)) in o.by_place {
            let e = self.by_place.entry(at).or_insert_with(|| (absent, BTreeMap::new()));
            for (k, (n, tag)) in cases { e.1.entry(k).or_insert((0, tag)).0 += n; }
        }
    }
    /// The absent masks met, each with the number of leader places that have it.
    pub fn contexts(&self) -> Vec<(Mask, usize)> {
        let mut m: BTreeMap<Mask, usize> = BTreeMap::new();
        for (absent, _) in self.by_place.values() { *m.entry(*absent).or_insert(0) += 1; }
        m.into_iter().collect()
    }
    /// The distinct (free, borne) pictures under that mask: (free, borne) -> (count, a tag).
    pub fn cases(&self, absent: Mask) -> BTreeMap<(Mask, bool), (u64, u64)> {
        let mut out: BTreeMap<(Mask, bool), (u64, u64)> = BTreeMap::new();
        for (a, cases) in self.by_place.values().filter(|v| v.0 == absent) {
            let _ = a;
            for (k, (n, tag)) in cases { out.entry(*k).or_insert((0, *tag)).0 += n; }
        }
        out
    }
    /// One tag a leader place where the picture (free, borne) was met under that mask.
    pub fn tags(&self, absent: Mask, free: Mask, borne: bool) -> Vec<u64> { self.by_place.values().filter(|v| v.0 == absent).filter_map(|v| v.1.get(&(free, borne)).map(|x| x.1)).collect() }
    /// (leader places with that mask, distinct conclusions among them): a place's conclusion is whether the end stands, whether stuck stands, and its best failures borne on and not.
    pub fn conclusions_same(&self, absent: Mask) -> (usize, usize) {
        let least = |cases: &BTreeMap<(Mask, bool), (u64, u64)>, borne: bool| -> Vec<Mask> {
            let all: Vec<Mask> = cases.keys().filter(|k| k.1 == borne).map(|k| k.0).collect();
            all.iter().filter(|a| !all.iter().any(|b| b != *a && b & **a == *b)).copied().collect()
        };
        let per: Vec<(Vec<Mask>, Vec<Mask>)> = self.by_place.values().filter(|v| v.0 == absent).map(|v| (least(&v.1, true), least(&v.1, false))).collect();
        let distinct: BTreeSet<&(Vec<Mask>, Vec<Mask>)> = per.iter().collect();
        (per.len(), distinct.len())
    }
    pub fn end(&self, absent: Mask) -> Option<u64> { self.cases(absent).get(&(0, true)).map(|v| v.1) }
    pub fn stuck(&self, absent: Mask) -> Option<u64> { self.cases(absent).get(&(0, false)).map(|v| v.1) }
    /// The free sets least by inclusion among the pictures with that mask and that `borne`: (free, count, a tag).
    pub fn least_free(&self, absent: Mask, borne: bool) -> Vec<(Mask, u64, u64)> {
        let all: Vec<(Mask, u64, u64)> = self.cases(absent).into_iter().filter(|(k, _)| k.1 == borne).map(|(k, v)| (k.0, v.0, v.1)).collect();
        all.iter().filter(|a| !all.iter().any(|b| b.0 != a.0 && b.0 & a.0 == b.0)).copied().collect()
    }
    /// (leader places with that mask, distinct sets of cases among them).
    pub fn same_everywhere(&self, absent: Mask) -> (usize, usize) {
        let sets: Vec<BTreeSet<(Mask, bool)>> = self.by_place.values().filter(|v| v.0 == absent).map(|v| v.1.keys().copied().collect()).collect();
        let distinct: BTreeSet<&BTreeSet<(Mask, bool)>> = sets.iter().collect();
        (sets.len(), distinct.len())
    }
}

/// The directions e such that every step of `diff`, from every place where it exists, lowers the distance to the board's end in direction e (see the module doc). Empty for an empty `diff`.
pub fn toward(st: &Static, diff: Mask) -> Vec<usize> {
    let nd = st.directions.len();
    if diff == 0 { return vec![]; }
    (0..nd).filter(|&e| {
        (0..nd).filter(|d| diff >> d & 1 == 1).all(|d| {
            st.next[d].iter().enumerate().all(|(p, q)| match q { Some(q) => st.edge_distance[e][*q as usize] < st.edge_distance[e][p], None => true })
        })
    }).collect()
}

/// The masks among `contexts` under which every place of `diff` is absent.
pub fn closing(contexts: &[(Mask, usize)], diff: Mask) -> Vec<Mask> { contexts.iter().map(|c| c.0).filter(|c| diff & !c == 0).collect() }

/// On the board of `s`, from every place, what kind `a` of `owner` bears on lies inside what kind `b` bears on.
pub fn inside<G: Game + Placed>(g: &G, s: &G::State, owner: Role, a: Kind, b: Kind) -> bool {
    (0..g.place_names().len() as Place).all(|p| {
        let wide = g.bearing_from(s, owner, b, p);
        g.bearing_from(s, owner, a, p).iter().all(|q| wide.contains(q))
    })
}

// ================================================================================================================================================================================================================================
// PLAN 79.68 PART A (SYSTEM_SPEC 11 block "An imagination layer: the leader imagined in its most likely end", item (a); ledger rows 68, 67, 66, 65; piece: tactical reasoner). ADDED, nothing above is changed.
//
// THE PICTURE OF A SIDE THAT IS NOT TO MOVE, AND THE PICTURE BY ROWS AT ANY PLACE NEXT TO THE LEADER. Game-free: no kind, no place and no game is named; the leader's kind and the two sides are arguments.
//
// INTERFACE (written before the body; who calls it: `endpicture` (part B), the harness and the print driver of 79.68).
//   `read_side(g, st, s, side, leader) -> Result<Picture, Unread>`   the picture of `side`'s leader as it would stand were the turn that side's (`Game::pass`, as arrival does). Where the game refuses the pass (`Unread::NoPass`) it says so and the caller counts it.
//   `leader_dirs(st, part, side, leader) -> Option<(Place, Mask)>`   the leader's place and the directions of the board it steps along (every direction where the board ends or the leader bears on the next place); None: not exactly one unit of
//                                                                  that kind, or it bears on a place that is not one step along a direction (the picture does not fit the game).
//   `borne_by(st, part, asker, leader_at, xray) -> Vec<bool>`   per place of the board: whether a unit of the asker bears on it, from the graph's `bear` rows as they stand. With `xray` the one general rule below is added.
//   `read_rows(st, part, side, dirs, leader_at, q, borne) -> Rows`   the picture BY ROWS at the place `q` (the leader's own place or a place next to it): per direction from `q`, absent (the board ends), held by `side`'s other units (`own`), borne on by the
//                                                                  asker (`borne_by`) or free; and whether `q` is borne on. No state is made: only the position's graph (layer 1's rows with the rules' bear rows) is read.
//   `mismatches(st, part, asker, picture, rows) -> Vec<Cause>`   where the picture by rows at the leader's own place differs from the picture read through the rules, each difference with its cause.
// THE ONE GENERAL RULE (`xray`): a unit of the asker that bears on the leader's place along a line, and whose kind continues along that line in that heading (layer 2's learned profile, `Static::continues`), bears on the places beyond the leader along the
// same line up to and with the first unit there, once the leader has left its place or would be taken from it: the graph's `through` row says it for units, this says it for the places. It is the row "what would be borne on were one unit absent", made
// for the leader's place. Without it the picture by rows differs from the rules on the places a slider runs on through the leader (the cause known beforehand); both readings are counted by the callers.
// A named limit: the steps are the ones the picture's directions say; a pin of the leader's own units is not read (the rules' picture does not read it either: `others`).
// ================================================================================================================================================================================================================================
use cs_game::graph::PositionPart;
use cs_game::relations::PartRelations;

/// Why a picture could not be read for a side that is not to move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unread { NoPass, NoLeader, NotFit }

impl Unread { pub fn word(&self) -> &'static str { match self { Unread::NoPass => "no_pass", Unread::NoLeader => "no_leader", Unread::NotFit => "not_fit" } } }

/// THE PICTURE OF `side`'s LEADER AS IT WOULD STAND WERE THE TURN THEIRS (see the part's header).
pub fn read_side<G: Game + Placed>(g: &G, st: &Static, s: &G::State, side: Role, leader: Kind) -> Result<Picture, Unread> {
    let units = g.cells(s).iter().filter(|c| c.0 == side && c.1 == leader).count();
    if units != 1 { return Err(Unread::NoLeader); }
    if g.turn(s) == side { return read(g, st, s, leader).ok_or(Unread::NotFit); }
    let q = g.pass(s).ok_or(Unread::NoPass)?;
    read(g, st, &q, leader).ok_or(Unread::NotFit)
}

/// The leader's place and the directions it steps along (see the header).
pub fn leader_dirs(st: &Static, part: &PositionPart, side: Role, leader: Kind) -> Option<(Place, Mask)> {
    let mut mine = part.units.iter().enumerate().filter(|(_, u)| u.owner == side && u.kind == leader);
    let (ui, u) = mine.next()?;
    if mine.next().is_some() { return None; }
    let nd = st.directions.len();
    if nd > 32 { return None; }
    let bears: Vec<Place> = part.bears().iter().filter(|r| r.unit == ui).map(|r| r.place).collect();
    let (mut dirs, mut seen) = (0 as Mask, 0usize);
    for d in 0..nd {
        match st.next[d][u.at as usize] {
            None => dirs |= 1 << d,
            Some(t) => if bears.contains(&t) { dirs |= 1 << d; seen += 1; },
        }
    }
    if seen != bears.len() { return None; }
    Some((u.at, dirs))
}

/// Per place: whether a unit of the asker bears on it (see the header).
pub fn borne_by(st: &Static, part: &PositionPart, asker: Role, leader_at: Place, xray: bool) -> Vec<bool> {
    let mut out = vec![false; st.names.places.len()];
    for r in part.bears() {
        let u = part.units[r.unit];
        if u.owner != asker { continue; }
        out[r.place as usize] = true;
        if !xray || r.place != leader_at { continue; }
        for &l in &r.along {
            let (i, j) = (st.index_on(l, u.at), st.index_on(l, r.place));
            if i < 0 || j < 0 || i == j || !st.continues(u.kind, l, j > i) { continue; }
            let sign = if j > i { 1 } else { -1 };
            let line = &st.lines[l as usize];
            let mut k = j + sign;
            while k >= 0 && (k as usize) < line.places.len() {
                let q = line.places[k as usize];
                out[q as usize] = true;
                if part.occupant[q as usize] != 0 { break; }
                k += sign;
            }
        }
    }
    out
}

/// The picture of the leader at a place, from the graph's rows (see the header).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rows { pub at: Place, pub absent: Mask, pub own: Mask, pub borne_by: Mask, pub free: Mask, pub borne: bool }

/// THE PICTURE BY ROWS AT `q` (see the header); `dirs` are the directions the leader steps along (`leader_dirs`), `leader_at` its present place (empty once the leader stands on another place), `borne` the asker's `borne_by`.
pub fn read_rows(st: &Static, part: &PositionPart, side: Role, dirs: Mask, leader_at: Place, q: Place, borne: &[bool]) -> Rows {
    let nd = st.directions.len();
    let (mut absent, mut own, mut by, mut free) = (0 as Mask, 0 as Mask, 0 as Mask, 0 as Mask);
    for d in 0..nd {
        if dirs >> d & 1 == 0 { continue; }
        match st.next[d][q as usize] {
            None => absent |= 1 << d,
            Some(t) => {
                let held = part.occupant[t as usize];
                if held != 0 && t != leader_at && part.units[held as usize - 1].owner == side { own |= 1 << d; }
                else if borne[t as usize] { by |= 1 << d; }
                else { free |= 1 << d; }
            }
        }
    }
    Rows { at: q, absent, own, borne_by: by, free, borne: borne[q as usize] }
}

/// Where the picture by rows at the leader's own place differs from the rules' picture, and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Cause {
    /// rows say free, rules say closed, and the place lies beyond the leader on a line of an asker unit that bears on the leader (the cause known beforehand)
    RunsOnThroughLeader,
    /// rows say free, rules say closed, any other reason
    FreeInRowsClosedInRules,
    /// rows say borne on, rules say the leader may step there
    BorneInRowsFreeInRules,
    /// held by the leader's own side in one reading and not in the other
    OwnDiffers,
    /// the board ends in one reading and not in the other
    AbsentDiffers,
    /// the leader's place is borne on in one reading and not in the other
    BorneDiffers,
}

impl Cause {
    pub fn word(&self) -> &'static str {
        match self { Cause::RunsOnThroughLeader => "runs_on_through_leader", Cause::FreeInRowsClosedInRules => "free_in_rows_closed_in_rules", Cause::BorneInRowsFreeInRules => "borne_in_rows_free_in_rules",
                     Cause::OwnDiffers => "own_differs", Cause::AbsentDiffers => "absent_differs", Cause::BorneDiffers => "borne_differs" }
    }
}

/// THE MISMATCHES (see the header), one cause for each direction or flag that differs.
pub fn mismatches(st: &Static, part: &PositionPart, asker: Role, pic: &Picture, rows: &Rows) -> Vec<Cause> {
    let mut out = vec![];
    if pic.borne != rows.borne { out.push(Cause::BorneDiffers); }
    for d in 0..st.directions.len() {
        let bit = 1 << d;
        if (pic.absent ^ rows.absent) & bit != 0 { out.push(Cause::AbsentDiffers); continue; }
        if (pic.own ^ rows.own) & bit != 0 { out.push(Cause::OwnDiffers); continue; }
        let (a, b) = (pic.free & bit != 0, rows.free & bit != 0);
        if a == b { continue; }
        if b {
            // free in the rows, closed in the rules: does a line of an asker unit that bears on the leader run on through the leader to this place?
            let t = st.next[d][pic.at as usize].expect("a free place exists");
            let beyond = part.bears().iter().any(|r| part.units[r.unit].owner == asker && r.place == pic.at && r.along.iter().any(|&l| {
                let (i, j, m) = (st.index_on(l, part.units[r.unit].at), st.index_on(l, pic.at), st.index_on(l, t));
                i >= 0 && j >= 0 && m >= 0 && (i - j) * (m - j) < 0
            }));
            out.push(if beyond { Cause::RunsOnThroughLeader } else { Cause::FreeInRowsClosedInRules });
        } else { out.push(Cause::BorneInRowsFreeInRules); }
    }
    out
}
