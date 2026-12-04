//! PLAN 79.69 PART C, LAYER 4: THE PUSH FOUND BY STEPPING BACKWARD OVER PICTURES (SYSTEM_SPEC 11 block "Three additions to the imagination layer", item (iii); ledger rows 69, 68, 39; piece: tactical reasoner, means and ends from the end backward). Game-free: it names no game, kind or place;
//! the target (the leader) and the asker are arguments, the directions are the board's (layer 1), the moves are the rules' (layer 2: `Game`, `Placed`).
//!
//! THE WORK. From the pictures that are the END for the asker's set of units, the pictures one step back (undo one move of the asker), then two back (undo one step of the leader), to a depth the caller gives. A picture is the picture of `surround` said FREE OF PLACE: per direction of the board whether the place that
//! way is absent (the board ends), held by the target's own side, borne on by the asker, or free, and whether the target's own place is borne on; the place the target stands on is kept apart (`PicInfo::places`). The caller LISTS the states it needs through the rules (the print driver of tactics/examples lists every
//! placement of a set of units, as 79.67's does); nobody writes a picture and no rule is written for one set of units. A level is found by the rules' own moves over those states, from the end outward: level 0 the states the rules end in the asker's favour; an odd level the asker's states with a move into the states of the levels before;
//! an even level the target's states all of whose moves lead into the asker's levels before. A picture of a level is the picture of any of its states. NOTHING HERE IS A TABLE OF THE ENDING USED AT PLAY: only the pictures, with the places they were met at and one example state each, are kept, and every use of a picture is a NEED asked of the
//! board as it stands (`endgoal`): a picture does not hold the whole state (where a unit stands along its line matters), so the ladder PROPOSES and the sound reading decides. It is a bounded stepping backward, not a solving of the game; it does not decide item 52 of SYSTEM_SPEC 13 (a reading of every position of a set): it holds no reading of positions.
//! THE PUSH. For each pair (a state of a level, the state one of its moves leads to, in the level before) where the target steps, the two pictures are compared: SAME (equal masks: the arrangement stands again one place on, in the direction the target stepped) or TOWARD AN EDGE (equal but for places that are free in one and
//! absent in the other: the same arrangement, the board ends where the other had a free place). A push is read from those pairs (counts by level, direction, kind, with an example pair); and where the ladder starts is read from the absent masks of the pictures of level 0. Each link between pictures also says what the earlier picture LACKS beside its successor.
//!
//! INTERFACE (written before the body).
//!   `Pic { absent, own, borne_by, free, borne }`   a picture free of place (masks over the board's directions in their order).
//!   `LadderAsk { game, board, asker, target, states, depth, xray }`   the game and board, the asker, the target (`endpicture::Target`: its side and kind), the states the caller listed, the number of levels to climb after the end (level 0), whether `surround::borne_by`'s run-on rule is used.
//!   `climb(&LadderAsk) -> Ladder`   `Ladder { levels, links, pushes, unread, states }`: per level the states, the pictures with the places they were met at and an example state (an index into the caller's list); `links`: the pairs of pictures one move apart with their counts, the direction the target stepped and an example pair;
//!                                  `pushes`: the pairs read as a push, by level, direction and kind.
//!   `Link::lacks() -> (Mask, bool)`   the directions the successor has borne on that the earlier picture has not, and whether the successor has the target's own place borne on and the earlier has not.
//!   Called by: tactics/examples/ladder_print.rs (the listing and the print), `endgoal` (the pictures as goals), `endchain` (the middle goal), tests/ladder_79_69.rs.
use crate::endpicture::Target;
use crate::surround::{borne_by, leader_dirs, read_rows, Mask};
use cs_game::graph::Static;
use cs_game::placed::{Place, Placed};
use cs_game::{Game, Role};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// A picture free of place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Pic { pub absent: Mask, pub own: Mask, pub borne_by: Mask, pub free: Mask, pub borne: bool }

#[derive(Debug, Clone, Default)]
pub struct PicInfo { pub states: usize, pub places: BTreeSet<Place>, pub example: usize }

#[derive(Debug, Clone)]
pub struct Level { pub index: usize, pub target_to_move: bool, pub states: usize, pub pictures: BTreeMap<Pic, PicInfo> }

/// A link between the picture of a state of one level and the picture of a state its move leads to (the level before).
#[derive(Debug, Clone, Copy, Default)]
pub struct LinkInfo { pub count: usize, pub example: (usize, usize) }

/// (the later level, the earlier picture, its successor's picture, the direction the target stepped where it did).
pub type LinkKey = (usize, Pic, Pic, Option<usize>);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PushKind { Same, TowardEdge }

/// The pairs read as a push, by level, direction and kind.
#[derive(Debug, Clone, Copy)]
pub struct Push { pub level: usize, pub dir: usize, pub kind: PushKind, pub links: usize, pub states: usize, pub example: (usize, usize) }

#[derive(Debug, Clone)]
pub struct Ladder { pub levels: Vec<Level>, pub links: BTreeMap<LinkKey, LinkInfo>, pub pushes: Vec<Push>, pub unread: usize, pub states: usize }

/// What the earlier picture of a link lacks beside its successor.
pub fn lacks(from: &Pic, to: &Pic) -> (Mask, bool) { (to.borne_by & !from.borne_by, to.borne && !from.borne) }

pub struct LadderAsk<'a, G: Game + Placed> {
    pub game: &'a G,
    pub board: &'a Static,
    pub asker: Role,
    pub target: Target,
    pub states: &'a [G::State],
    pub depth: usize,
    pub xray: bool,
}

/// The picture of a state (the target's), and the place the target stands on.
pub fn pic_of<G: Game + Placed>(g: &G, st: &Static, s: &G::State, asker: Role, t: &Target, xray: bool) -> Option<(Pic, Place)> {
    let part = st.position(g, s);
    let (at, dirs) = leader_dirs(st, &part, t.side, t.kind)?;
    let borne = borne_by(st, &part, asker, at, xray);
    let r = read_rows(st, &part, t.side, dirs, at, at, &borne);
    Some((Pic { absent: r.absent, own: r.own, borne_by: r.borne_by, free: r.free, borne: r.borne }, at))
}

/// Map `f` over the indices on every core.
fn par<T: Send, F: Fn(usize) -> Option<T> + Sync>(idx: &[usize], f: F) -> Vec<T> {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(idx.len().max(1));
    let chunk = idx.len().div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        let hs: Vec<_> = idx.chunks(chunk).map(|c| { let f = &f; sc.spawn(move || c.iter().filter_map(|&i| f(i)).collect::<Vec<T>>()) }).collect();
        hs.into_iter().flat_map(|h| h.join().expect("a worker")).collect()
    })
}

/// The direction the target stepped from `a` to `b`, if one step of the board.
fn step_dir(st: &Static, a: Place, b: Place) -> Option<usize> { (0..st.directions.len()).find(|&d| st.next[d][a as usize] == Some(b)) }

/// THE LADDER (see the header).
pub fn climb<G: Game + Placed + Sync>(a: &LadderAsk<G>) -> Ladder where G::State: Send + Sync {
    let (g, st, t) = (a.game, a.board, &a.target);
    let n = a.states.len();
    let all: Vec<usize> = (0..n).collect();
    let meta: Vec<(u64, Option<Role>, bool)> = par(&all, |i| { let s = &a.states[i]; Some((g.key(s), g.mover(s), g.outcome(s).is_some())) });
    // `par` keeps the order of the chunks, and every index answers, so meta[i] is state i's
    let keys: Vec<u64> = meta.iter().map(|m| m.0).collect();
    let mut ladder = Ladder { levels: vec![], links: BTreeMap::new(), pushes: vec![], unread: 0, states: n };
    // key -> (state index, picture, place): every state of a level found
    let mut info: HashMap<u64, (usize, Pic, Place)> = HashMap::new();
    let mut asker_set: HashSet<u64> = HashSet::new();
    let mut loser_set: HashSet<u64> = HashSet::new();
    // level 0: the states the rules end in the asker's favour, the target to move
    let ended: Vec<usize> = par(&all, |i| { let s = &a.states[i]; if meta[i].2 && g.turn(s) == t.side && g.outcome(s).is_some_and(|v| crate::won(&v, a.asker)) { Some(i) } else { None } });
    let found0: Vec<(usize, Pic, Place)> = par(&ended, |i| pic_of(g, st, &a.states[i], a.asker, t, a.xray).map(|(p, at)| (i, p, at)));
    ladder.unread += ended.len() - found0.len();
    let mut lvl = Level { index: 0, target_to_move: true, states: found0.len(), pictures: BTreeMap::new() };
    for (i, p, at) in &found0 { loser_set.insert(keys[*i]); info.insert(keys[*i], (*i, *p, *at)); let e = lvl.pictures.entry(*p).or_insert(PicInfo { states: 0, places: BTreeSet::new(), example: *i }); e.states += 1; e.places.insert(*at); }
    ladder.levels.push(lvl);
    let mut links: BTreeMap<LinkKey, LinkInfo> = BTreeMap::new();
    for j in 1..=a.depth {
        let asker_level = j % 2 == 1;
        let (mover_side, into): (Role, &HashSet<u64>) = if asker_level { (a.asker, &loser_set) } else { (t.side, &asker_set) };
        let cands: Vec<usize> = (0..n).filter(|&i| meta[i].1 == Some(mover_side) && !meta[i].2 && !(if asker_level { asker_set.contains(&keys[i]) } else { loser_set.contains(&keys[i]) })).collect();
        // (state, its picture and place, the keys of the successors in the sets)
        let got: Vec<(usize, Pic, Place, Vec<u64>)> = par(&cands, |i| {
            let s = &a.states[i];
            let moves = g.moves(s);
            if moves.is_empty() { return None; }
            let mut succ: Vec<u64> = vec![];
            let mut all_in = true;
            for m in &moves {
                let q = g.apply(s, m);
                let k = g.key(&q);
                if into.contains(&k) { succ.push(k); } else { all_in = false; if asker_level { continue; } break; }
            }
            if (asker_level && succ.is_empty()) || (!asker_level && !all_in) { return None; }
            let (p, at) = pic_of(g, st, s, a.asker, t, a.xray)?;
            Some((i, p, at, succ))
        });
        let mut lvl = Level { index: j, target_to_move: !asker_level, states: got.len(), pictures: BTreeMap::new() };
        for (i, p, at, succ) in &got {
            let e = lvl.pictures.entry(*p).or_insert(PicInfo { states: 0, places: BTreeSet::new(), example: *i });
            e.states += 1;
            e.places.insert(*at);
            for k in succ {
                let Some((si, sp, sat)) = info.get(k).copied() else { continue };
                let dir = if *at != sat { step_dir(st, *at, sat) } else { None };
                let l = links.entry((j, *p, sp, dir)).or_default();
                l.count += 1;
                if l.count == 1 { l.example = (*i, si); }
            }
        }
        for (i, p, at, _) in &got { if asker_level { asker_set.insert(keys[*i]); } else { loser_set.insert(keys[*i]); } info.insert(keys[*i], (*i, *p, *at)); }
        ladder.levels.push(lvl);
    }
    // the pushes: the pairs where the target stepped and the two pictures are the same arrangement
    let mut by: BTreeMap<(usize, usize, PushKind), Push> = BTreeMap::new();
    for ((j, p, sp, dir), l) in &links {
        let Some(d) = dir else { continue };
        let kind = if p == sp { PushKind::Same }
                   else if p.own == sp.own && p.borne_by == sp.borne_by && p.borne == sp.borne && (p.free | p.absent) == (sp.free | sp.absent) && p.absent != sp.absent { PushKind::TowardEdge }
                   else { continue };
        let e = by.entry((*j, *d, kind)).or_insert(Push { level: *j, dir: *d, kind, links: 0, states: 0, example: l.example });
        e.links += 1;
        e.states += l.count;
    }
    ladder.pushes = by.into_values().collect();
    ladder.links = links;
    ladder
}
