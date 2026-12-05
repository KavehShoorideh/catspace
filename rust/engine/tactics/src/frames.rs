//! PLAN 79.62 PARTS A, B AND E, LAYER 4: FRAMES AS GENERAL FACTS WITH OUTCOMES (SYSTEM_SPEC 11 blocks "A second engine beside the first: the fact engine" and "Frames and facts are one object; exact and believed frames"; ledger rows 62, 61, 34; piece: the fact engine's
//! record, which sits over layers 0 to 3; sleep only, no player). Game-free: it names no object of any game; kinds and places are numbers of layer 1 (`cs_rep::names`) and words only through `Names`.
//!
//! INTERFACE (written before the bodies).
//!   `UnitAt { side, kind, place }`     a unit as layers 1 and 2 give it: the side (`Role`), the kind and the place (`cs_rep::names::{Kind, Place}`) it stood on AT THE TIME it was taken.
//!   `Floor { reading, value }`          the worst branch over the replies read, said by a reading of layer 3 chosen by NAME (`cs_value::readings::Readings`): the reading's first number at the end of the branch's line less its number at the root, for the side that moves first.
//!                                       `value` is None when the reading cannot answer (a gap, never a number). No number of worth is written in this crate.
//!   `Outcome`                           what the line wins and loses: `won` and `lost` (units, side of the asker in `lost`), the first move (`first` index among the legal moves, `first_name`), the `plies`, an optional `end` fact (a `Statement`: for an outcome
//!                                       wanted for what it makes possible; none is made here), and the `floor`.
//!   `Support { narrow, reach, wide }`          three lists of literals (layer 1's `Lit`), each holding the one before, that say what the outcome rests on, as rows of layer 2's graph (`unit`, `bear`, `may_move`).
//!                                       NARROW: the rows of the units that move or are taken on the line (as they stand at the root), and, for each move of the line, what stands on the places it goes through: its end and the places strictly between its start and end on a line the two share
//!                                       (layer 1's board: `common_lines`, `strictly_between`), read as "what stands there" (`unit(?, ?, place)`). REACH: narrow, and what stands on every place a unit that moves bears on or may move to.
//!                                       WIDE: narrow, and every unit that stood in any position the search read, replies included (the unit's row, its `bear` and `may_move` rows with the target free).
//!                                       WHY NOT THE KEEPER'S SUPPORTS: `cs_game::keeper::Supported` is implemented only by the test adapter over a translated module (tests/described), not by any game on the engine's path, and the plan locks layer 2; so the
//!                                       places a unit's answers rest on are taken from what layer 2 gives in production: the places the unit bears on or may move to (a sliding unit's bearing runs to the first unit that blocks it, so the blocker's place is a bear target, and a
//!                                       change of what stands on a place of its path or of its end is a change of a row of that place). What it leaves out (a unit pinned to the leader, the rows of the other side's replies) is what part C measures.
//!   `Frame { id, pattern, menu, support, standing }`   a pattern of literals (the conditions; its places and sides are PLACEHOLDERS, its kinds constants, the way the rows say them), the MENU of outcomes (the first entry is the line the search found; the others
//!                                       are the other first moves of the same unit that also gain, each read by its own forced search), the support (above) and a `cs_rep::statement::Standing` (an instance of one position: `Fact`).
//!   `FrameInstance { frame, binding, first, side, key, replies, reads }`   the frame with its placeholders filled in ONE state: `binding` maps each placeholder to the text it stands for there; `first` names the two placeholders of the first move (from, to);
//!                                       `replies` is part E (below); `reads` counts what the search read (distinct positions, distinct units).
//!   `Replies { read, floor, expected, gaining, values }`    PART E, the reply kept apart: how many replies to the first move were read, the worst value over them (the floor), the mean value under an EVEN model of the reply (every reply equally likely), how many replies leave a
//!                                       gain, and each value. Two numbers, never one multiplied number.
//!   `instance(game, board, state, readings, &Settings) -> Option<FrameInstance>`   THE CALL BESIDE `ask`: asks `meansends::ask` for the goal `Goal::Gain` of the side to move and, for a `Reached` answer, builds the instance. `ask` is not changed; it is called on a
//!                                       recording copy of the game (`Recording`) that answers every question exactly as the game does and notes which positions and units were read, so the answers at a fixed budget are the same (tests/frames_79_62.rs shows it).
//!   `FrameInstance::statements(&self) -> (Statement, Statement, Statement)`   the instance filed as three statements (narrow, reach, wide) whose pattern is the support, for `cs_rep::store::GameMemory`, which makes it fall (`fall_by_change`) when a change meets a literal.
//!   `facts_of(game, board, state)`, `change_between(before, after)`   the rows of a position that a statement of this kind reads (`unit`, `bear`, `may_move`) and the `Change` between two such lists.
//!   Called by: tests/frames_79_62.rs (the gate and the measure harness, driven by discovery/frames_79_62_measure.py). Nothing in the decision path calls it.
use crate::ledger::{Count, Judge};
use crate::meansends::{ask, search, Answer, Ask, Goal, Question};
use cs_game::graph::Static;
use cs_game::graph_facts::{FactReader, BEAR, MAY_MOVE, TEMPO};
use cs_game::keeper::GraphKeeper;
use cs_game::placed::{NoStep, Placed};
use cs_game::{Fact, Game, Role};
use cs_rep::history::Seen;
use cs_rep::fact::UNIT;
use cs_rep::lemma::{Arg, Lit, DIFFER};
use cs_rep::matcher::Binding;
use cs_rep::names::{Kind, Names, Place};
use cs_rep::statement::{Change, Holder, Says, Standing, Statement};
use cs_value::readings::Readings;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

/// A unit as layers 1 and 2 give it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UnitAt { pub side: Role, pub kind: Kind, pub place: Place }

/// The worst branch over the replies read, said by a reading chosen by name.
#[derive(Debug, Clone, PartialEq)]
pub struct Floor { pub reading: String, pub value: Option<f64> }

/// What a line wins and loses.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub first: Option<usize>,
    pub first_name: Option<String>,
    pub plies: i32,
    pub won: Vec<UnitAt>,
    pub lost: Vec<UnitAt>,
    pub end: Option<Statement>,
    pub floor: Floor,
}

impl Outcome {
    /// The outcome as words of kind only, sorted: (kinds won, kinds lost), each as `side-relative` text of the kind. `mover` is the side that moved first.
    pub fn kinds(&self, names: &Names, mover: Role) -> (Vec<String>, Vec<String>) {
        let word = |u: &UnitAt| format!("{}:{}", if u.side == mover { "us" } else { "them" }, names.kind_text(u.kind));
        let (mut w, mut l): (Vec<String>, Vec<String>) = (self.won.iter().map(word).collect(), self.lost.iter().map(word).collect());
        w.sort();
        l.sort();
        (w, l)
    }
    /// What the outcome says without its floor, for the comparison of two answers of one question: the units won and lost, as sets of (side, kind, place).
    pub fn same_units(&self, o: &Outcome) -> bool {
        let key = |x: &Outcome| { let (mut w, mut l) = (x.won.clone(), x.lost.clone()); w.sort(); l.sort(); (w, l) };
        key(self) == key(o)
    }
}

/// What an outcome rests on, at two widths (see the header).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Support { pub narrow: Vec<Lit>, pub reach: Vec<Lit>, pub wide: Vec<Lit> }

#[derive(Debug, Clone, PartialEq)]
pub struct Frame { pub id: String, pub pattern: Vec<Lit>, pub menu: Vec<Outcome>, pub support: Support, pub standing: Standing }

/// PART E: the reply kept apart from the truth of the frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Replies { pub read: usize, pub floor: Option<f64>, pub expected: Option<f64>, pub gaining: usize, pub values: Vec<f64> }

/// What the search read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Reads { pub states: usize, pub units: usize }

#[derive(Debug, Clone, PartialEq)]
pub struct FrameInstance {
    pub frame: Frame,
    pub binding: Binding,
    /// the two placeholders of the first move: where the unit stands, where it goes
    pub first: (String, String),
    pub side: Role,
    pub key: u64,
    pub replies: Replies,
    pub reads: Reads,
}

impl FrameInstance {
    /// The instance as three statements, narrow, reach and wide: the support is the pattern, so the statement falls when a change meets a row of it.
    pub fn statements(&self) -> (Statement, Statement, Statement) {
        let mk = |tag: &str, lits: &[Lit]| Statement { id: format!("{}#{tag}", self.frame.id), pattern: lits.to_vec(), says: Says::Holds, standing: self.frame.standing.clone(), holder: Holder::Ours, also: vec![] };
        (mk("narrow", &self.frame.support.narrow), mk("reach", &self.frame.support.reach), mk("wide", &self.frame.support.wide))
    }
    /// The frame's pattern with the placeholders filled by the binding: the ground rows of this state.
    pub fn ground_pattern(&self) -> Vec<Lit> { fill(&self.frame.pattern, &self.binding) }
}

/// A literal list with its placeholders replaced by the text the binding gives them.
pub fn fill(lits: &[Lit], b: &Binding) -> Vec<Lit> {
    lits.iter().map(|l| Lit { neg: l.neg, relation: l.relation.clone(), args: l.args.iter().map(|a| match a { Arg::Var(v) => b.get(v).map(|t| Arg::Const(t.clone())).unwrap_or_else(|| a.clone()), c => c.clone() }).collect() }).collect()
}

/// The settings of one call: the game's names, the budgets (each a count of nodes, the bound that decides; none is a clock), the deepest depth, the history and the name of the reading the floor is said by.
pub struct Settings<'a> {
    pub names: &'a Names,
    /// the budget of the question (`ask`)
    pub nodes: u64,
    /// the budget of each forced first move of the menu
    pub menu_nodes: u64,
    /// the budget of the search after each reply
    pub reply_nodes: u64,
    pub max_depth: i32,
    pub history: Arc<Seen>,
    /// the name of layer 3's reading the floor is said by
    pub reading: &'a str,
}

// ------------------------------------------------------------------------------------------------------------------------------ the recording copy of a game

/// A game that answers every question as the game it holds does and notes which positions (by key) and which units (side, kind, place) stood in the positions it was asked about or made. Nothing it notes reaches an answer.
pub struct Recording<'a, G: Game + Placed> { inner: &'a G, seen: RefCell<HashSet<u64>>, units: RefCell<BTreeSet<(Role, Kind, Place)>> }

impl<'a, G: Game + Placed> Recording<'a, G> {
    pub fn new(inner: &'a G) -> Self { Recording { inner, seen: RefCell::new(HashSet::new()), units: RefCell::new(BTreeSet::new()) } }
    fn note(&self, s: &G::State) {
        let k = self.inner.key(s);
        if self.seen.borrow_mut().insert(k) { let mut u = self.units.borrow_mut(); for c in self.inner.cells(s) { u.insert(c); } }
    }
    /// (distinct positions read, the units that stood in them)
    pub fn read(&self) -> (usize, Vec<(Role, Kind, Place)>) { (self.seen.borrow().len(), self.units.borrow().iter().copied().collect()) }
}

impl<G: Game + Placed> Game for Recording<'_, G> {
    type State = G::State;
    type Move = G::Move;
    fn name(&self) -> String { self.inner.name() }
    fn roles(&self) -> Vec<String> { self.inner.roles() }
    fn initial(&self) -> G::State { self.inner.initial() }
    fn mover(&self, s: &G::State) -> Option<Role> { self.inner.mover(s) }
    fn turn(&self, s: &G::State) -> Role { self.inner.turn(s) }
    fn moves(&self, s: &G::State) -> Vec<G::Move> { self.note(s); self.inner.moves(s) }
    fn apply(&self, s: &G::State, m: &G::Move) -> G::State { let t = self.inner.apply(s, m); self.note(&t); t }
    fn outcome(&self, s: &G::State) -> Option<Vec<i64>> { self.inner.outcome(s) }
    fn move_name(&self, s: &G::State, m: &G::Move) -> String { self.inner.move_name(s, m) }
    fn key(&self, s: &G::State) -> u64 { self.inner.key(s) }
    fn observe(&self, s: &G::State, role: Role) -> G::State { self.inner.observe(s, role) }
    fn units(&self, s: &G::State) -> Vec<(Role, String)> { self.inner.units(s) }
    fn pass(&self, s: &G::State) -> Option<G::State> { self.inner.pass(s) }
    fn other(&self, r: Role) -> Role { self.inner.other(r) }
    fn captured(&self, s: &G::State, m: &G::Move) -> Vec<(Role, String)> { self.inner.captured(s, m) }
    fn taken_at(&self, s: &G::State, m: &G::Move) -> Vec<(Role, String, String)> { self.inner.taken_at(s, m) }
    fn changed(&self, s: &G::State, m: &G::Move) -> Vec<(String, String)> { self.inner.changed(s, m) }
    fn base_facts(&self, s: &G::State) -> Vec<Fact> { self.inner.base_facts(s) }
    fn find_move(&self, s: &G::State, name: &str) -> Option<G::Move> { self.inner.find_move(s, name) }
}

impl<G: Game + Placed> Placed for Recording<'_, G> {
    fn place_names(&self) -> std::borrow::Cow<'_, [String]> { self.inner.place_names() }
    fn kind_names(&self) -> Vec<String> { self.inner.kind_names() }
    fn cells(&self, s: &G::State) -> Vec<(Role, Kind, Place)> { self.inner.cells(s) }
    fn bearing_from(&self, s: &G::State, owner: Role, kind: Kind, at: Place) -> Vec<Place> { self.inner.bearing_from(s, owner, kind, at) }
    fn reach_from(&self, s: &G::State, owner: Role, kind: Kind, at: Place) -> Vec<Place> { self.inner.reach_from(s, owner, kind, at) }
    fn move_ends(&self, s: &G::State, m: &G::Move) -> (Place, Place) { self.inner.move_ends(s, m) }
    fn kind_at(&self, s: &G::State, at: Place) -> Option<Kind> { self.inner.kind_at(s, at) }
    fn find_step(&self, s: &G::State, from: Place, to: Place) -> Option<G::Move> { self.inner.find_step(s, from, to) }
    fn why_not(&self, s: &G::State, from: Place, to: Place) -> (NoStep, Vec<Place>) { self.inner.why_not(s, from, to) }
    fn move_info(&self, s: &G::State, m: &G::Move) -> (Kind, Option<Kind>) { self.inner.move_info(s, m) }
    fn strikes_place(&self, s: &G::State, owner: Role, at: Place) -> bool { self.inner.strikes_place(s, owner, at) }
    fn without(&self, s: &G::State, at: Place) -> Option<G::State> { self.inner.without(s, at) }
    fn relocate(&self, s: &G::State, from: Place, to: Place) -> Option<G::State> { self.inner.relocate(s, from, to) }
}

// ------------------------------------------------------------------------------------------------------------------------------ replaying a line

struct Replayed { won: Vec<UnitAt>, lost: Vec<UnitAt>, /// root units that moved, in the order they first moved
    movers: Vec<(Role, Kind, Place)>, /// root units that were taken
    taken: Vec<(Role, Kind, Place)>, /// (from, to) of each move of the line, as the places stood at the time
    steps: Vec<(Place, Place)>, plies: usize }

/// The line played out from `root` by the names of its moves: what it takes (by side, kind, place at the time), which units of the root move or are taken (by their places at the root), and where it ends. A name the game does not hold ends the replay there.
fn replay<G: Game + Placed>(g: &G, _names: &Names, root: &G::State, line: &[String], me: Role) -> Replayed {
    let at_root: BTreeMap<Place, (Role, Kind)> = g.cells(root).into_iter().map(|(o, k, p)| (p, (o, k))).collect();
    let mut track: HashMap<Place, Place> = at_root.keys().map(|&p| (p, p)).collect();
    let (mut won, mut lost, mut movers, mut taken, mut steps) = (vec![], vec![], vec![], vec![], vec![]);
    let mut s = root.clone();
    let mut plies = 0;
    for name in line {
        let Some(m) = g.find_move(&s, name) else { break };
        // what the move takes: the units of the other sides that stood in the position and stand in the next no more (read off the cells, which say kind and place as layer 2 numbers them)
        let next = g.apply(&s, &m);
        let mover = g.mover(&s);
        let after: BTreeSet<(Role, Kind, Place)> = g.cells(&next).into_iter().collect();
        for (owner, k, p) in g.cells(&s) {
            if Some(owner) == mover || after.contains(&(owner, k, p)) { continue; }
            let u = UnitAt { side: owner, kind: k, place: p };
            if owner == me { lost.push(u); } else { won.push(u); }
            if let Some(rp) = track.remove(&p) { if let Some(&(o, kk)) = at_root.get(&rp) { if !taken.contains(&(o, kk, rp)) { taken.push((o, kk, rp)); } } }
        }
        let (from, to) = g.move_ends(&s, &m);
        steps.push((from, to));
        if let Some(rp) = track.remove(&from) {
            if let Some(&(o, kk)) = at_root.get(&rp) { if !movers.contains(&(o, kk, rp)) { movers.push((o, kk, rp)); } }
            track.insert(to, rp);
        }
        s = next;
        plies += 1;
    }
    Replayed { won, lost, movers, taken, steps, plies }
}

fn reading_value<G: Game>(readings: &Readings<G>, name: &str, g: &G, s: &G::State, side: Role) -> Option<f64> {
    readings.ask(name, &cs_value::Question { game: g, state: s, side }).answer.ok().and_then(|a| a.rank.first().copied())
}

// ------------------------------------------------------------------------------------------------------------------------------ the call

/// The line of the moves after a first move, searched by the ledger's search for the side that moved: (the first move's name followed by the line, the ledger's value for the side after the first move).
fn line_after<G: Game + Placed>(rec: &Recording<G>, st: &G::State, first: &G::Move, me: Role, nodes: u64, depth: i32, history: &Arc<Seen>) -> (Vec<String>, i64) {
    let mut line = vec![rec.move_name(st, first)];
    let after = rec.apply(st, first);
    let gain: i64 = rec.taken_at(st, first).iter().map(|(o, k, _)| Count.delta(me, *o, k)).sum();
    if rec.outcome(&after).is_some() { return (line, gain); }
    let f = search(&Ask { game: rec, state: &after, judge: &Count, side: me, nodes, seconds: None, max_depth: depth.max(1), history: history.clone() });
    line.extend(f.line.iter().cloned());
    (line, gain + f.value)
}

/// PART E for one outcome: every reply to its first move, each answered by the search for the side that moved (its line played out), valued by the reading as the reading at the line's end less the reading at the root.
fn replies_of<G: Game + Placed>(rec: &Recording<G>, game: &G, readings: &Readings<G>, set: &Settings, root: &G::State, first: &G::Move, me: Role) -> Replies {
    let base = reading_value(readings, set.reading, game, root, me);
    let after = rec.apply(root, first);
    let mut values = vec![];
    let replies = if rec.outcome(&after).is_some() { vec![] } else { rec.moves(&after) };
    for r in &replies {
        let s2 = rec.apply(&after, r);
        let end = if rec.outcome(&s2).is_some() { s2 } else {
            let f = search(&Ask { game: rec, state: &s2, judge: &Count, side: me, nodes: set.reply_nodes, seconds: None, max_depth: (set.max_depth - 2).max(1), history: set.history.clone() });
            let mut s = s2;
            for name in &f.line { match rec.find_move(&s, name) { Some(m) => s = rec.apply(&s, &m), None => break } }
            s
        };
        if let (Some(b), Some(e)) = (base, reading_value(readings, set.reading, game, &end, me)) { values.push(e - b); }
    }
    let n = values.len();
    Replies { read: replies.len(), floor: values.iter().copied().fold(None, |a: Option<f64>, v| Some(a.map_or(v, |x| x.min(v)))), expected: if n == 0 { None } else { Some(values.iter().sum::<f64>() / n as f64) }, gaining: values.iter().filter(|v| **v > 0.0).count(), values }
}

/// ONE FORCED FIRST MOVE, asked fresh (plan 79.62 part D, the confirm split): the legal move `m` of the side to move is played and the search for that side reads on; returns the outcome of the line (no floor: the replies are not read) and the ledger's value for the side
/// with the first move's own taking counted (a gain is above nought).
pub fn forced<G: Game + Placed>(game: &G, state: &G::State, m: &G::Move, set: &Settings) -> Option<(Outcome, i64)> {
    let me = game.mover(state)?;
    let rec = Recording::new(game);
    let (line, value) = line_after(&rec, state, m, me, set.menu_nodes, set.max_depth - 1, &set.history);
    let rp = replay(game, set.names, state, &line, me);
    Some((Outcome { first: None, first_name: line.first().cloned(), plies: rp.plies as i32, won: rp.won, lost: rp.lost, end: None, floor: Floor { reading: set.reading.to_string(), value: None } }, value))
}

fn outcome_of<G: Game + Placed>(game: &G, set: &Settings, root: &G::State, line: &[String], me: Role, first: Option<usize>, replies: &Replies) -> (Outcome, Replayed) {
    let rp = replay(game, set.names, root, line, me);
    let o = Outcome { first, first_name: line.first().cloned(), plies: rp.plies as i32, won: rp.won.clone(), lost: rp.lost.clone(), end: None, floor: Floor { reading: set.reading.to_string(), value: replies.floor } };
    (o, rp)
}

/// THE CALL BESIDE `ask` (see the header). None when the side has no gain by force within the budget, or the game is over.
pub fn instance<G: Game + Placed>(game: &G, board: &Static, state: &G::State, readings: &Readings<G>, set: &Settings) -> Option<FrameInstance> {
    let me = game.mover(state)?;
    let rec = Recording::new(game);
    let goals = [Goal::Gain];
    let reply = ask(&Question { game: &rec, board, state, judge: &Count, side: me, goals: &goals, nodes: set.nodes, seconds: None, max_depth: set.max_depth, history: set.history.clone() });
    let Answer::Reached(found) = reply.answers.into_iter().next()? else { return None };
    let moves = rec.moves(state);
    let first_ix = found.first?;
    let first = moves.get(first_ix)?.clone();
    let (from, _to) = rec.move_ends(state, &first);

    // the menu: the found line first, then every other first move of the same unit that also gains, each by its own forced search
    let mut entries: Vec<(Vec<String>, Option<usize>, G::Move)> = vec![(found.line.clone(), Some(first_ix), first.clone())];
    let mut others: Vec<(String, usize, G::Move)> = vec![];
    for (i, m) in moves.iter().enumerate() {
        if i == first_ix || rec.move_ends(state, m).0 != from { continue; }
        others.push((rec.move_name(state, m), i, m.clone()));
    }
    others.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, i, m) in others {
        let (line, value) = line_after(&rec, state, &m, me, set.menu_nodes, set.max_depth - 1, &set.history);
        if value > 0 { entries.push((line, Some(i), m)); }
    }
    let mut menu = vec![];
    let mut roots: BTreeSet<(Role, Kind, Place)> = BTreeSet::new();
    let mut moving: BTreeSet<(Role, Kind, Place)> = BTreeSet::new();
    let mut path: BTreeSet<Place> = BTreeSet::new();
    let mut found_replies = None;
    for (k, (line, ix, m)) in entries.iter().enumerate() {
        let rep = replies_of(&rec, game, readings, set, state, m, me);
        let (o, rp) = outcome_of(game, set, state, line, me, *ix, &rep);
        for x in rp.movers.iter().chain(rp.taken.iter()) { roots.insert(*x); }
        for x in &rp.movers { moving.insert(*x); }
        for &(from, to) in &rp.steps { path.insert(to); for l in board.board().common_lines(from, to) { path.extend(board.board().strictly_between(l, from, to)); } }
        if k == 0 { found_replies = Some(rep); }
        menu.push(o);
    }
    let replies = found_replies?;
    let (states, seen_units) = rec.read();

    // the form: the conditions of the frame with places and sides as placeholders, and the binding that fills them here
    let names = set.names;
    let roles = game.roles();
    let mut binding: Binding = Binding::new();
    // a side is a placeholder: the side that moves first is `us`, the others `them`, `them1`, ...
    let side_var = |r: Role, binding: &mut Binding| -> String {
        let v = if r == me { "us".to_string() } else { let i = if r > me { r - 1 } else { r }; if i == 0 { "them".to_string() } else { format!("them{i}") } };
        binding.insert(cs_base::logic::Sym::of(&v), cs_base::logic::Sym::of(&roles[r]));
        v
    };
    let mut roots_sorted: Vec<(Role, Kind, Place)> = roots.iter().copied().collect();
    roots_sorted.sort_by_key(|&(o, k, p)| (o != me, k, p));
    let dest = rec.move_ends(state, &first).1;
    let mut place_var: BTreeMap<Place, String> = BTreeMap::new();
    for &(_, _, p) in &roots_sorted { let n = place_var.len(); place_var.entry(p).or_insert_with(|| format!("p{n}")); }
    { let n = place_var.len(); place_var.entry(dest).or_insert_with(|| format!("p{n}")); }
    for (p, v) in &place_var { binding.insert(cs_base::logic::Sym::of(v), cs_base::logic::Sym::of(names.place_text(*p))); }
    let us = side_var(me, &mut binding);
    let mut pattern: Vec<Lit> = vec![lit(TEMPO, &[format!("?{us}")])];
    let mut other_vars: BTreeSet<String> = BTreeSet::new();
    for &(o, k, p) in &roots_sorted {
        let v = side_var(o, &mut binding);
        if o != me { other_vars.insert(v.clone()); }
        pattern.push(lit(UNIT, &[format!("?{v}"), names.kind_text(k).to_string(), format!("?{}", place_var[&p])]));
    }
    for v in &other_vars { pattern.push(lit(DIFFER, &[format!("?{us}"), format!("?{v}")])); }
    for &(o, k, p) in &roots_sorted {
        let v = side_var(o, &mut binding);
        for (rel, list) in [(BEAR, game.bearing_from(state, o, k, p)), (MAY_MOVE, game.reach_from(state, o, k, p))] {
            for q in list { if let Some(qv) = place_var.get(&q) { pattern.push(lit(rel, &[format!("?{v}"), names.kind_text(k).to_string(), format!("?{}", place_var[&p]), format!("?{qv}")])); } }
        }
    }

    // the support, narrow and wide
    let unit_row = |o: Role, k: Kind, p: Place| lit(UNIT, &[roles[o].clone(), names.kind_text(k).to_string(), names.place_text(p).to_string()]);
    let occupancy = |p: Place, i: usize| lit(UNIT, &[format!("?po{i}"), format!("?ko{i}"), names.place_text(p).to_string()]);
    // NARROW: the units that move or are taken, as they stand at the root, and what stands on the places the moves of the line go through: each move's end and the places strictly between its start and end on a line they share
    // REACH: narrow, and what stands on every place a unit that moves bears on or may move to (the width this crate could give before this plan's narrow was the path)
    let mut narrow: Vec<Lit> = roots_sorted.iter().map(|&(o, k, p)| unit_row(o, k, p)).collect();
    for (i, q) in path.iter().enumerate() { narrow.push(occupancy(*q, i)); }
    let mut reach = narrow.clone();
    let mut watched: BTreeSet<Place> = BTreeSet::new();
    for &(o, k, p) in &moving { for q in game.bearing_from(state, o, k, p).into_iter().chain(game.reach_from(state, o, k, p)) { if !path.contains(&q) { watched.insert(q); } } }
    for (i, q) in watched.iter().enumerate() { reach.push(occupancy(*q, path.len() + i)); }
    let mut wide = reach.clone();
    let mut j = path.len() + watched.len();
    for &(o, k, p) in &seen_units {
        let l = unit_row(o, k, p);
        if !wide.contains(&l) { wide.push(l); }
        let (r, kk, pp) = (roles[o].clone(), names.kind_text(k).to_string(), names.place_text(p).to_string());
        wide.push(lit(BEAR, &[r.clone(), kk.clone(), pp.clone(), format!("?bt{j}")]));
        wide.push(lit(MAY_MOVE, &[r, kk, pp, format!("?mt{j}")]));
        j += 1;
    }
    let key = game.key(state);
    let first_name = menu[0].first_name.clone().unwrap_or_default();
    let frame = Frame { id: format!("frame:{key:016x}:{first_name}"), pattern, menu, support: Support { narrow, reach, wide }, standing: Standing::Fact };
    let first_vars = (place_var[&from].clone(), place_var[&dest].clone());
    Some(FrameInstance { frame, binding, first: first_vars, side: me, key, replies, reads: Reads { states, units: seen_units.len() } })
}

/// A literal from a relation and its arguments as text (a text that starts with `?` is a placeholder).
fn lit(relation: &str, args: &[String]) -> Lit { Lit { neg: false, relation: cs_base::logic::Sym::of(relation), args: args.iter().map(|a| Arg::parse(a)).collect() } }

// ------------------------------------------------------------------------------------------------------------------------------ the rows a position holds, and the change between two

/// The rows of a position that the statements of this module read: `unit`, `bear`, `may_move` (not the turn, which changes at every move and is in no support), sorted and distinct.
pub fn facts_of<G: Game + Placed>(game: &G, board: &Static, state: &G::State) -> Vec<Fact> {
    let keeper = GraphKeeper::new(board, game, state);
    let pat = [Lit::pos(UNIT, &["?a", "?b", "?c"]), Lit::pos(BEAR, &["?a", "?b", "?c", "?d"]), Lit::pos(MAY_MOVE, &["?a", "?b", "?c", "?d"])];
    FactReader::new(board.board(), Some(&pat)).facts(keeper.live()).into_iter().filter(|f| f.relation == UNIT || f.relation == BEAR || f.relation == MAY_MOVE).collect()
}

/// What a move changed in those rows.
pub fn change_between(before: &[Fact], after: &[Fact]) -> Change { Change::between(before, after) }
