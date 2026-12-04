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
