//! PLAN 79.64 PART D, LAYER 4: THE FORM OF AN EXACT FRAME, FREE OF WHERE IT STANDS ON THE BOARD EXCEPT FOR THE EDGES (SYSTEM_SPEC 11 block "A frame's form is free of where it stands on the board, except for the edges, which enter as relations"; ledger rows 63, 64; piece: the fact engine's frames).
//! Game-free: it names no object of a game. Directions are the words of layer 1's board; a symmetry of the board is found from the board's own steps and checked on what layer 2 says a unit may do; nothing is written by hand.
//!
//! INTERFACE (written before the bodies).
//!   `Symmetry { dirs, places }`            a symmetry of the board (layer 1): a permutation of the directions and one of the places such that stepping commutes with it (`next[dirs[d]][places[p]] = places[next[d][p]]`).
//!   `Symmetries { side, hand }`            from `symmetries(game, board, bare)`: `hand` the symmetries that leave the sides where they are and that the rules respect (the identity first); `side` one that swaps the two sides and that the rules respect (None: the sides cannot be swapped on this board).
//!                                          A symmetry is respected when, for every kind and place, what a unit of that kind placed there would bear on and may move to in the bare position `bare` (a position with only the units that cannot be left out) is carried by it onto what the unit of the image
//!                                          (the other side for `side`) would; a query that meets a unit of `bare` on its way is not asked. `bare` is the caller's: the layer names no position.
//!   `Frame { places, units, empty, ... }`  see `Form`.
//!   `Form::of(game, board, names, root, me, sup, present, first, sym) -> Form`   THE FORM OF AN INSTANCE: its frame places are the places the support's rows name (and the places of the units that met it); the units standing there at the root are the frame's units (a place with none is an EMPTY frame place:
//!                                          "nothing stands there"); the pattern rows are the units, the bear and may-move rows among the frame places, the STEPS between a unit's place and the frame places it bears on or may move to along a line of layer 1 (the direction said from the owner's side, the number of steps), and the EDGE rows:
//!                                          for a unit and a direction along which the frame uses n steps, its distance to the edge in that direction when that distance is n (the used run ends at the board's end). No place is named: places are placeholders `?p0`...; sides are `us`, `them`.
//!                                          `variants` holds the pattern once for each symmetry of `hand`; `key` is the canonical key (the least of the variants' keys; a Weisfeiler-Leman hash of the rows with every placeholder anonymous), so two instances that differ by a shift along the board, by the hand, or by the side have one key.
//!   `Form::absent_ok(&self, rows, binding)`   THE ABSENT PART, read directly from the rows of a position (the matcher says only what is there, not what is not): no unit of the other side outside the frame has a `may_move` row onto a frame place or onto a unit of the owner's side.
//!   `position_rows(game, board, names, state, me, sym, hand_ix) -> Vec<Fact>`   the rows a form is matched over: `unit`, `bear`, `may_move`, and the geometric rows `step(p, q, dir, n)` and `edge(p, dir, k)` with the directions said from the owner's side and carried by the hand symmetry `hand_ix`.
//!   Called by: tests/exact_79_64.rs (the gate and the harness). Nothing in the decision path calls it.
use crate::exact::Sup;
use cs_game::placed::Placed;
use cs_game::{Fact, Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::graph::Board;
use cs_rep::lemma::{Arg, Lit, DIFFER};
use cs_rep::matcher::Binding;
use cs_rep::names::{Kind, Names, Place};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub const STEP: &str = "step";
pub const EDGE: &str = "edge";
pub const TEMPO: &str = "tempo";
const BEAR: &str = cs_game::graph_facts::BEAR;
const MAY_MOVE: &str = cs_game::graph_facts::MAY_MOVE;

/// A symmetry of the board.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symmetry { pub dirs: Vec<usize>, pub places: Vec<Place> }

#[derive(Debug, Clone)]
pub struct Symmetries { pub side: Option<Symmetry>, pub hand: Vec<Symmetry> }

fn identity(board: &Board) -> Symmetry { Symmetry { dirs: (0..board.directions.len()).collect(), places: (0..board.names.places.len() as Place).collect() } }

/// Every symmetry of the board: the direction permutations that respect reversal, with the place permutation they force; found by a search that grows both together from one place.
pub fn automorphisms(board: &Board) -> Vec<Symmetry> {
    let nd = board.directions.len();
    let np = board.names.places.len();
    let mut out = vec![];
    for target in 0..np {
        let mut dirs: Vec<Option<usize>> = vec![None; nd];
        let mut places: Vec<Option<Place>> = vec![None; np];
        places[0] = Some(target as Place);
        grow(board, &mut dirs, &mut places, &mut vec![0 as Place], 0, &mut out);
    }
    out.sort_by(|a, b| (&a.dirs, &a.places).cmp(&(&b.dirs, &b.places)));
    out.dedup();
    out
}

fn consistent(board: &Board, s: &Symmetry) -> bool {
    let np = board.names.places.len();
    let mut seen = vec![false; np];
    for p in 0..np { let q = s.places[p] as usize; if q >= np || seen[q] { return false; } seen[q] = true; }
    for d in 0..board.directions.len() {
        match board.reverse[d] { Some(r) => if board.reverse[s.dirs[d]] != Some(s.dirs[r]) { return false; }, None => {} }
        for p in 0..np {
            let a = board.next[d][p].map(|q| s.places[q as usize]);
            let b = board.next[s.dirs[d]][s.places[p] as usize];
            if a != b { return false; }
        }
    }
    true
}

/// Backtracking on the places in the order met: `queue` holds the places whose image is fixed and whose directions are not yet all given an image.
fn grow(board: &Board, dirs: &mut Vec<Option<usize>>, places: &mut Vec<Option<Place>>, queue: &mut Vec<Place>, at: usize, out: &mut Vec<Symmetry>) {
    if at == queue.len() {
        if dirs.iter().all(|d| d.is_some()) && places.iter().all(|p| p.is_some()) {
            let s = Symmetry { dirs: dirs.iter().map(|d| d.unwrap()).collect(), places: places.iter().map(|p| p.unwrap()).collect() };
            if consistent(board, &s) { out.push(s); }
        }
        return;
    }
    let p = queue[at];
    let img = places[p as usize].expect("a queued place has an image");
    // the directions at p, one at a time: the first whose image is not given
    let todo = (0..board.directions.len()).find(|&d| dirs[d].is_none() && board.next[d][p as usize].is_some());
    match todo {
        None => {
            // every direction leaving p has an image: test its step, queue the new places, go on
            let mut added = vec![];
            for d in 0..board.directions.len() {
                let (Some(q), Some(dd)) = (board.next[d][p as usize], dirs[d]) else { continue };
                let Some(qi) = board.next[dd][img as usize] else { return unwind(places, &added) };
                match places[q as usize] { Some(x) => if x != qi { return unwind(places, &added); }, None => {
                    if places.iter().any(|x| *x == Some(qi)) { return unwind(places, &added); }
                    places[q as usize] = Some(qi); added.push(q); queue.push(q);
                } }
            }
            grow(board, dirs, places, queue, at + 1, out);
            for _ in &added { queue.pop(); }
            unwind(places, &added);
        }
        Some(d) => {
            for dd in 0..board.directions.len() {
                if dirs.iter().any(|x| *x == Some(dd)) || board.next[dd][img as usize].is_none() { continue; }
                let rd = board.reverse[d];
                let rdd = board.reverse[dd];
                if rd.is_some() != rdd.is_some() { continue; }
                let mut set = vec![d];
                dirs[d] = Some(dd);
                if let (Some(r), Some(rr)) = (rd, rdd) {
                    if r != d { if dirs[r].is_some() || dirs.iter().any(|x| *x == Some(rr)) { dirs[d] = None; continue; } dirs[r] = Some(rr); set.push(r); }
                    else if rr != dd { dirs[d] = None; continue; }
                }
                grow(board, dirs, places, queue, at, out);
                for x in set { dirs[x] = None; }
            }
        }
    }
}

fn unwind(places: &mut [Option<Place>], added: &[Place]) { for q in added { places[*q as usize] = None; } }

/// The symmetries the rules respect (see the header). `bare` is a position whose units are few; the queries that meet one of them are not asked.
pub fn symmetries<G: Game + Placed>(game: &G, board: &Board, bare: &G::State) -> Symmetries {
    let all = automorphisms(board);
    let occupied: BTreeSet<Place> = game.cells(bare).into_iter().map(|c| c.2).collect();
    let roles = game.roles().len();
    let kinds = game.kind_names().len();
    let respects = |s: &Symmetry, swap: bool| -> bool {
        let mut asked = 0;
        for r in 0..roles {
            let r2 = if swap { (roles - 1) - r } else { r };
            for k in 0..kinds {
                for p in 0..board.names.places.len() as Place {
                    if occupied.contains(&p) || occupied.contains(&s.places[p as usize]) { continue; }
                    let a: BTreeSet<Place> = game.bearing_from(bare, r, k as Kind, p).into_iter().chain(game.reach_from(bare, r, k as Kind, p)).collect();
                    let b: BTreeSet<Place> = game.bearing_from(bare, r2, k as Kind, s.places[p as usize]).into_iter().chain(game.reach_from(bare, r2, k as Kind, s.places[p as usize])).collect();
                    if a.iter().any(|x| occupied.contains(x)) || b.iter().any(|x| occupied.contains(x)) { continue; }
                    asked += 1;
                    let image: BTreeSet<Place> = a.iter().map(|x| s.places[*x as usize]).collect();
                    if image != b { return false; }
                }
            }
        }
        asked > 0
    };
    let id = identity(board);
    let mut hand = vec![id.clone()];
    let mut side = None;
    for s in all {
        if s == id { continue; }
        if respects(&s, false) { hand.push(s.clone()); }
        if side.is_none() && respects(&s, true) { side = Some(s); }
    }
    Symmetries { side, hand }
}

// ------------------------------------------------------------------------------------------------------------------------------ the form

#[derive(Debug, Clone)]
pub struct Form {
    /// the pattern once for each hand symmetry (the first is the instance's own)
    pub variants: Vec<Vec<Lit>>,
    pub key: String,
    /// the placeholders of the frame's places, of its units' places, of the owner's units' places, of the empty places
    pub places: Vec<String>,
    pub unit_places: Vec<String>,
    pub empty: Vec<String>,
    /// the placeholders of the first move's start and end
    pub first: (String, String),
    pub us: String,
    /// the side names of the units of the other side that stand in the frame
    pub them_units: Vec<String>,
    /// the instance's own binding: each placeholder (without its `?`) to the place text it stood for
    pub binding: Binding,
}

fn lit(neg: bool, relation: &str, args: &[String]) -> Lit { Lit { neg, relation: cs_base::logic::Sym::of(relation), args: args.iter().map(|a| Arg::parse(a)).collect() } }

/// The places a support's rows name: a constant place of a unit row or the two places of a move row.
pub fn frame_places(sup: &Sup, names: &Names) -> BTreeSet<Place> {
    let mut out = BTreeSet::new();
    for r in &sup.rows {
        let args: &[String] = &r[1..];
        let cand: Vec<&String> = if r[0] == UNIT { vec![&args[2]] } else if r[0] == MAY_MOVE { vec![&args[2], &args[3]] } else { vec![] };
        for c in cand { if !c.starts_with('?') { if let Ok(p) = names.place(c) { out.insert(p); } } }
    }
    out
}

/// The steps from `a` to `b` along a line they share: (the direction that goes from a to b, the number of steps). The first line in layer 1's order.
pub fn step_between(board: &Board, a: Place, b: Place) -> Option<(usize, usize)> {
    for l in board.common_lines(a, b) {
        let (ia, ib) = (board.index_on(l, a), board.index_on(l, b));
        if ia < 0 || ib < 0 || ia == ib { continue; }
        let d = board.lines[l as usize].direction;
        return if ib > ia { Some((d, (ib - ia) as usize)) } else { Some((board.reverse[d]?, (ia - ib) as usize)) };
    }
    None
}

/// The direction word as the form says it: said from the owner's side (carried by the side symmetry when the owner is not the first side), then by one hand symmetry.
pub fn said(board: &Board, d: usize, owner_first: bool, sym: &Symmetries, hand: &Symmetry) -> String {
    let dir = if owner_first { d } else { sym.side.as_ref().map_or(d, |s| s.dirs[d]) };
    board.directions[hand.dirs[dir]].clone()
}

impl Form {
    /// The form of an instance (see the header). `present` are the cells of the other side that met the support (their places join the frame).
    #[allow(clippy::too_many_arguments)]
    pub fn of<G: Game + Placed>(game: &G, board: &Board, names: &Names, root: &G::State, me: Role, sup: &Sup, present: &[(Role, Kind, Place)], first: (Place, Place), sym: &Symmetries) -> Form {
        let mut places = frame_places(sup, names);
        places.extend(present.iter().map(|c| c.2));
        places.insert(first.0);
        places.insert(first.1);
        let cells: Vec<(Role, Kind, Place)> = game.cells(root);
        let at: BTreeMap<Place, (Role, Kind)> = cells.iter().filter(|c| places.contains(&c.2)).map(|c| (c.2, (c.0, c.1))).collect();
        // the variables, the owner's units first, by kind and place only to give a stable order (the key does not read it)
        let mut order: Vec<Place> = places.iter().copied().collect();
        order.sort_by_key(|p| (at.get(p).map_or((2, 0), |(r, k)| (if *r == me { 0 } else { 1 }, *k)), *p));
        let var: BTreeMap<Place, String> = order.iter().enumerate().map(|(i, p)| (*p, format!("?p{i}"))).collect();
        let roles = game.roles();
        let side_var = |r: Role| -> String { if r == me { "?us".to_string() } else { let i = if r > me { r - 1 } else { r }; if i == 0 { "?them".to_string() } else { format!("?them{i}") } } };
        let owner_first = me == 0;
        let _ = roles;
        // the rows among the frame places
        let mut base: Vec<Lit> = vec![lit(false, TEMPO, &[side_var(me)])];
        let mut other_sides: BTreeSet<String> = BTreeSet::new();
        let mut unit_places = vec![];
        let mut empty = vec![];
        for p in &order {
            match at.get(p) {
                Some((r, k)) => {
                    unit_places.push(var[p].clone());
                    if *r != me { other_sides.insert(side_var(*r)); }
                    base.push(lit(false, UNIT, &[side_var(*r), names.kind_text(*k).to_string(), var[p].clone()]));
                }
                None => { empty.push(var[p].clone()); base.push(lit(true, UNIT, &["?_a".to_string(), "?_b".to_string(), var[p].clone()])); }
            }
        }
        for s in &other_sides { base.push(lit(false, DIFFER, &[side_var(me), s.clone()])); }
        // steps and the edge rows, as (direction, a, b, n) before the direction is said
        let mut steps: Vec<(usize, Place, Place, usize)> = vec![];
        let mut used: BTreeMap<(Place, usize), usize> = BTreeMap::new();
        for p in &order {
            let Some((r, k)) = at.get(p) else { continue };
            let targets: BTreeSet<Place> = game.bearing_from(root, *r, *k, *p).into_iter().chain(game.reach_from(root, *r, *k, *p)).filter(|q| places.contains(q)).collect();
            for (rel, list) in [(BEAR, game.bearing_from(root, *r, *k, *p)), (MAY_MOVE, game.reach_from(root, *r, *k, *p))] {
                for q in list { if places.contains(&q) { base.push(lit(false, rel, &[side_var(*r), names.kind_text(*k).to_string(), var[p].clone(), var[&q].clone()])); } }
            }
            for q in targets {
                if let Some((d, n)) = step_between(board, *p, q) {
                    steps.push((d, *p, q, n));
                    let e = used.entry((*p, d)).or_insert(0);
                    *e = (*e).max(n);
                }
            }
        }
        let mut edges: Vec<(usize, Place, usize)> = vec![];
        for (&(p, d), &n) in &used { let k = board.edge_distance[d][p as usize] as usize; if k <= n { edges.push((d, p, k)); } }
        let mut variants: Vec<Vec<Lit>> = vec![];
        for h in &sym.hand {
            let mut rows = base.clone();
            for &(d, a, b, n) in &steps { rows.push(lit(false, STEP, &[var[&a].clone(), var[&b].clone(), said(board, d, owner_first, sym, h), n.to_string()])); }
            for &(d, p, k) in &edges { rows.push(lit(false, EDGE, &[var[&p].clone(), said(board, d, owner_first, sym, h), k.to_string()])); }
            if !variants.contains(&rows) { variants.push(rows); }
        }
        let key = variants.iter().map(|v| canonical_key(v)).min().unwrap_or_default();
        let (fa, fb) = (var[&first.0].clone(), var[&first.1].clone());
        let binding: Binding = order.iter().map(|p| (var[p].trim_start_matches('?').to_string(), names.place_text(*p).to_string())).collect();
        Form { variants, key, places: order.iter().map(|p| var[p].clone()).collect(), unit_places, empty, first: (fa, fb), us: side_var(me), them_units: other_sides.into_iter().collect(), binding }
    }

    /// The absent part, read from the rows of a position and a binding of the frame's places (see the header): no unit of the other side outside the frame bears on a frame place (a place its own side holds counts: it guards it) or may move onto one, and none may move onto a place that holds a unit of the owner's side. `me_role` and `roles` give the sides' texts.
    pub fn absent_ok(&self, rows: &[Fact], b: &Binding, me_role: &str) -> bool {
        let frame: BTreeSet<&str> = self.places.iter().filter_map(|v| b.get(v.trim_start_matches('?')).map(|s| s.as_str())).collect();
        let units: BTreeSet<&str> = self.unit_places.iter().filter_map(|v| b.get(v.trim_start_matches('?')).map(|s| s.as_str())).collect();
        let mine: BTreeSet<&str> = rows.iter().filter(|f| f.relation == UNIT && f.args[0] == me_role).map(|f| f.args[2].as_str()).collect();
        !rows.iter().any(|f| (f.relation == MAY_MOVE || f.relation == BEAR) && f.args[0] != me_role && !units.contains(f.args[2].as_str()) && (frame.contains(f.args[3].as_str()) || (f.relation == MAY_MOVE && mine.contains(f.args[3].as_str()))))
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the canonical key

fn h64(s: &str) -> u64 { let mut h = 0xcbf29ce484222325u64; for b in s.bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } h }
fn mix(a: u64, b: u64) -> u64 { h64(&format!("{a:x}/{b:x}")) }

/// A Weisfeiler-Leman hash of a pattern with every placeholder anonymous: a placeholder's colour is refined by the literals it stands in (the relation, whether negated, its position, the colours or constants of the other arguments), four rounds; the key is the hash of the sorted literal signatures.
pub fn canonical_key(lits: &[Lit]) -> String {
    let mut color: HashMap<String, u64> = HashMap::new();
    for l in lits { for a in &l.args { if let Arg::Var(v) = a { color.entry(v.to_string()).or_insert(1); } } }
    let sig = |l: &Lit, color: &HashMap<String, u64>, skip: Option<(usize, &str)>| -> String {
        let args: Vec<String> = l.args.iter().enumerate().map(|(i, a)| match a { Arg::Const(c) => format!("c:{c}"), Arg::Var(v) => if skip.is_some_and(|(j, s)| j == i && s == v.text()) { "self".to_string() } else { format!("v:{:x}", color[v.text()]) } }).collect();
        format!("{}{}({})", if l.neg { "!" } else { "" }, l.relation, args.join(","))
    };
    for _ in 0..4 {
        let mut next = HashMap::new();
        for v in color.keys() {
            let mut sigs: Vec<String> = vec![];
            for l in lits { for (i, a) in l.args.iter().enumerate() { if let Arg::Var(x) = a { if x == v { sigs.push(sig(l, &color, Some((i, v)))); } } } }
            sigs.sort();
            next.insert(v.clone(), mix(color[v], h64(&sigs.join("|"))));
        }
        color = next;
    }
    let mut all: Vec<String> = lits.iter().map(|l| sig(l, &color, None)).collect();
    all.sort();
    format!("{:016x}", h64(&all.join("|")))
}

// ------------------------------------------------------------------------------------------------------------------------------ the rows a form is matched over

/// The geometric rows of the board for one hand symmetry, said from the owner's side: `step(p, q, dir, n)` for every ordered pair of places on a line, and `edge(p, dir, k)` for every place and direction.
pub fn board_rows(board: &Board, names: &Names, owner_first: bool, sym: &Symmetries, hand: &Symmetry) -> Vec<Fact> {
    let np = board.names.places.len() as Place;
    let mut out = vec![];
    for a in 0..np {
        for b in 0..np {
            if a == b { continue; }
            if let Some((d, n)) = step_between(board, a, b) {
                out.push(Fact::of_texts(STEP, vec![names.place_text(a).to_string(), names.place_text(b).to_string(), said(board, d, owner_first, sym, hand), n.to_string()]));
            }
        }
        for d in 0..board.directions.len() {
            out.push(Fact::of_texts(EDGE, vec![names.place_text(a).to_string(), said(board, d, owner_first, sym, hand), board.edge_distance[d][a as usize].to_string()]));
        }
    }
    out
}

/// The rows a position holds that a form reads, and the owner's turn: `unit`, `bear`, `may_move` (layer 2), the tempo, and the geometric rows of the board for the hand symmetry.
pub fn position_rows(position: &[Fact], board_rows: &[Fact]) -> Vec<Fact> { position.iter().chain(board_rows.iter()).cloned().collect() }
