//! PLAN 79.65 PART B, LAYER 4: ARRIVAL FOR ONE UNMET ROW (SYSTEM_SPEC 11 block "A need is the rows a frame still lacks", (iii); ledger rows 65, 50, 14; piece: the means-ends reading over frames; October's priced reach, plan 72.1, said for any row of the graph and not for one relation).
//! Game-free: it names no object of a game; a row is a literal of layer 1's language over the graph's relations, a place, a kind and a side are what the game named.
//!
//! PLAN 79.66 PART A (SYSTEM_SPEC 11 block "A first plain imagining, as a stand-in", (i); ledger rows 66, 65): A PLACE LEFT OPEN. A row of the pattern may hold a placeholder where a place stood; the rows are joined as one pattern (as `arrive_rows` always did) and a way ends wherever the whole pattern
//! binds. Each `Way` now says `binding`: the placeholders of the pattern (the anonymous ones, whose names start with `_`, left out) and the text each stood for where the way ended. Ways are one per unit, landing and binding. Nothing else changes: a pattern with no placeholder gives the ways it gave, with an empty binding.
//! INTERFACE (written before the body).
//!   `arrive(game, board, state, side, row, k, judge, roll) -> Arrival`
//!       takes the game (layer 2: `Game`, `Placed` and, for the free moves of the other side, `Game::pass`), the board of layer 1, a state, the side that wants the row, the row (a literal: positive, or negated for a row that must stop holding), `k` (how many of the side's own moves, the other side
//!       passing between them; the caller's: no other limit is chosen here), the judge (layer 3's count through the ledger's `Judge`, for what an exchange wins) and `roll` (`Roll::any()`: every legal move of the side, as Lean's `Ideas.Reach.reachPrice` folds over every legal move; `Roll::one(place)`: only the unit that
//!       starts on that place moves, followed from place to place, and the row's unit place (its third argument, a placeholder) is the place that unit is on; `.quiet()`: moves that take nothing only -- the old word `regress.reach_price` rolls ONE unit by its QUIET moves, and the test reads it with both).
//!       returns `Arrival { said, k, nodes, read }`. `said` is one of: `Ways(list)` (each `Way`: the unit that makes the first move -- its kind and the place it starts on --, the places and moves in order, how many moves, the PRICE where it lands, whether one unit makes them all, what it read), `NoWay`
//!       (no sequence of at most k own moves, with every landing before the last safe by the exchange, makes the row hold: a statement of that many moves only, with what was read), `NotSaid(why)` (the game has no pass, or is over at the position: nothing is said).
//!   THE PRICE (the definition of Lean `Ideas.Reach.reachPrice`, by the judge given): a landing is SAFE when the other side wins nothing by the exchange on the place the unit lands on; the price of a way is what the other side wins by the exchange there, at the LAST landing; every landing before the last must be safe
//!       (an unsafe landing before the end is a unit taken and the roll ends there). The exchange is read from the game's own moves: the other side's captures on the landing place and the replies, each side free to stop, the worth of a unit taken from the judge (`Judge::worth`); a game that has no capture
//!       prices every way at nought. A way reached with the row holding at the root has no moves and price nought.
//!   WHAT IT IS NOT: a proof. The other side's quiet moves are passed and its paying captures assumed (the exchange), so a way is a counterfactual over the position, a candidate with no reply read; `NoWay` kills the question for that many moves, with what was read. Part C reads the replies.
//!   Called by: `needask` (part C), the wake's door (cs_decision::wake, part F), the tests and the measure of 79.65.
use crate::ledger::Judge;
use cs_game::graph::Static;
use cs_game::graph_facts::FactReader;
use cs_game::keeper::GraphKeeper;
use cs_game::placed::{Placed, Place};
use cs_game::{Game, Role};
use cs_rep::lemma::{Arg, Lit};
use cs_rep::matcher::{bindings_fused, Binding, FactIndex};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Which of the side's moves the sequences may use (see the header). The default is every legal move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Roll { pub only: Option<Place>, pub quiet_only: bool }

impl Roll {
    pub fn any() -> Roll { Roll::default() }
    pub fn one(place: Place) -> Roll { Roll { only: Some(place), quiet_only: false } }
    pub fn quiet(self) -> Roll { Roll { quiet_only: true, ..self } }
}

/// One way of arrival.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Way {
    /// the kind of the unit that makes the first move and the place it starts on
    pub kind: String,
    pub from: String,
    /// the place the last move ends on
    pub lands: String,
    /// the moves in order (the game's names; the other side's passes are between them)
    pub moves: Vec<String>,
    /// what the other side wins by the exchange at the last landing, by the judge (nought: safe)
    pub price: i64,
    /// whether each move is made by the unit the one before ended on (one unit rolls)
    pub one_unit: bool,
    /// the places the moves start from and end on, and the row's own words
    pub read: Vec<String>,
    /// PLAN 79.66 A: the binding of the pattern's placeholders where the way ends (name without its `?`, text), in the order of the names
    pub binding: Vec<(String, String)>,
}

/// What arrival says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Said { Ways(Vec<Way>), NoWay, NotSaid(String) }

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arrival {
    pub said: Said,
    pub k: u32,
    /// positions made while reading (the sequences' nodes)
    pub nodes: u64,
    /// every place a move of a sequence read started from or ended on, and the row's own words
    pub read: Vec<String>,
}

impl Arrival {
    /// The ways, empty when none or not said.
    pub fn ways(&self) -> &[Way] { if let Said::Ways(w) = &self.said { w } else { &[] } }
    /// The names of the first moves of the ways, in the order of the ways (the order part C offers the reading).
    pub fn first_moves(&self) -> Vec<String> {
        let mut out: Vec<String> = vec![];
        for w in self.ways() { if let Some(m) = w.moves.first() { if !out.contains(m) { out.push(m.clone()); } } }
        out
    }
}

/// What the other side wins on `dest` by the exchange at `s` (the other side to move): the best of its captures on `dest`, each followed by the exchange the first side may continue, either free to stop (never below nought).
pub fn exchange<G: Game + Placed, J: Judge>(g: &G, s: &G::State, dest: Place, judge: &J, kinds: &[String]) -> i64 {
    let _m = cs_base::meter::span(&crate::meter_points::EXCHANGE);
    let mut best = 0;
    for m in g.moves(s) {
        let (_, to) = g.move_ends(s, &m);
        if to != dest { continue; }
        let (_, took) = g.move_info(s, &m);
        let Some(t) = took else { continue };
        let w = judge.worth(&kinds[t as usize]);
        let q = g.apply(s, &m);
        best = best.max(w - exchange(g, &q, dest, judge, kinds));
    }
    best
}

/// PLAN 79.93: THE EXCHANGE AT `dest` PLAYED OUT: the position at the end of the line `exchange` values (the side to move at `s` takes on `dest` while the best of its captures there is worth more than nought to it, then the other side, either free to stop). The choice of each capture is `exchange`'s own (the greatest of the capture's worth less what `exchange` says the other side then wins); nothing else is decided here. Called by `replies::state_left`.
pub fn exchange_played<G: Game + Placed, J: Judge>(g: &G, s: &G::State, dest: Place, judge: &J, kinds: &[String]) -> G::State {
    let mut now = s.clone();
    loop {
        let mut pick: Option<(i64, G::State)> = None;
        for m in g.moves(&now) {
            let (_, to) = g.move_ends(&now, &m);
            if to != dest { continue; }
            let (_, took) = g.move_info(&now, &m);
            let Some(t) = took else { continue };
            let q = g.apply(&now, &m);
            let v = judge.worth(&kinds[t as usize]) - exchange(g, &q, dest, judge, kinds);
            if v > 0 && pick.as_ref().is_none_or(|b| v > b.0) { pick = Some((v, q)); }
        }
        match pick { Some((_, q)) => now = q, None => return now }
    }
}

/// One move of a way played: the position before it (the mover to move), the move, the position after it (the other side to move).
pub struct Played<G: Game> { pub before: G::State, pub mv: G::Move, pub after: G::State }

/// PLAN 79.119: A WAY OF ARRIVAL PLAYED. Takes the game, a position, the side whose way it is, and the moves of the way by the game's names (`arrival::Way::moves`). Gives, for each move, the position before it, the move and the position after it, the other side passing between the moves (`Game::pass`, as arrival's walk does); the position the side is to move at is `start_of`; None where a name is no move of the position it was made on, or the game has no pass. Lives beside `Way` (the names are arrival's own). Called by `race::free_way_of_goal` and by the setter kind `end_first_hand_made`.
pub fn play_way<G: Game + Placed>(g: &G, state: &G::State, side: Role, names: &[String]) -> Option<Vec<Played<G>>> {
    let mut s = if g.mover(state) == Some(side) { state.clone() } else { g.pass(state)? };
    let mut out = vec![];
    for (i, name) in names.iter().enumerate() {
        let m = g.moves(&s).into_iter().find(|m| g.move_name(&s, m) == *name)?;
        let after = g.apply(&s, &m);
        let next = if i + 1 < names.len() { Some(g.pass(&after)?) } else { None };
        out.push(Played { before: s, mv: m, after: after.clone() });
        match next { Some(n) => s = n, None => break }
    }
    Some(out)
}

struct Raw { first: (String, String), moves: Vec<(String, Place, Place)>, price: i64, binding: Vec<(String, String)> }

fn named(b: &Binding) -> Vec<(String, String)> { b.iter().filter(|(k, _)| !k.text().starts_with('_')).map(|(k, v)| (k.to_string(), v.to_string())).collect() }

struct Walker<'a, G: Game + Placed, J: Judge> {
    g: &'a G,
    st: &'a Static,
    side: Role,
    rows: &'a [Lit],
    judge: &'a J,
    keeper: GraphKeeper,
    reader: FactReader,
    seen: HashSet<(u64, u32)>,
    raws: Vec<Raw>,
    nodes: u64,
    places: std::borrow::Cow<'a, [String]>,
    kinds: Vec<String>,
    touched: BTreeSet<Place>,
    quiet: bool,
}

impl<'a, G: Game + Placed, J: Judge> Walker<'a, G, J> {
    /// Whether the row holds on the graph as it now stands. With a unit tracked (`Roll::one`), the row's unit place -- the third argument of the relations that carry a unit (`unit`, `bear`, `may_move`: owner, kind, place, ...) -- is the place the tracked unit is on.
    fn holds_now(&self, track: Option<Place>) -> bool { self.bound_now(track).is_some() }

    /// The binding the pattern has on the graph as it now stands (the first one), None when it does not bind.
    fn bound_now(&self, track: Option<Place>) -> Option<Binding> {
        let rows = self.reader.rows(self.keeper.live());
        let idx = FactIndex::from_facts(rows);
        let mut steps = 0u64;
        let mut body: Vec<Lit> = self.rows.to_vec();
        if let Some(t) = track { for row in body.iter_mut() { if row.args.len() >= 3 && matches!(row.args[2], Arg::Var(_)) { row.args[2] = Arg::Const(cs_base::logic::Sym::of(&self.places[t as usize])); } } }
        bindings_fused(&body, &Binding::new(), &idx, 1, &mut steps, u64::MAX).0.into_iter().next()
    }

    /// `s`: the side to move is the side that wants the row. `track`: the place of the one unit that may move (None: any).
    fn go(&mut self, s: &G::State, left: u32, track: Option<Place>, path: &mut Vec<(String, Place, Place)>, first: &mut Option<(String, String)>) {
        for m in self.g.moves(s) {
            let (from, to) = self.g.move_ends(s, &m);
            if let Some(t) = track { if from != t { continue; } }
            if self.quiet && self.g.move_info(s, &m).1.is_some() { continue; }
            let q = self.g.apply(s, &m);
            self.nodes += 1;
            self.touched.insert(from);
            self.touched.insert(to);
            let (kind, _) = self.g.move_info(s, &m);
            let name = self.g.move_name(s, &m);
            let is_first = path.is_empty();
            if is_first { *first = Some((self.kinds[kind as usize].clone(), self.places[from as usize].clone())); }
            path.push((name, from, to));
            self.keeper.make(self.st, self.g, &q);
            let bound = self.bound_now(track.map(|_| to));
            if let Some(b) = bound {
                let price = exchange(self.g, &q, to, self.judge, &self.kinds);
                self.raws.push(Raw { first: first.clone().expect("a first move is set"), moves: path.clone(), price, binding: named(&b) });
            } else if left > 1 && self.g.outcome(&q).is_none() {
                // an earlier landing must be safe by the exchange; then the other side passes
                if exchange(self.g, &q, to, self.judge, &self.kinds) == 0 {
                    if let Some(q2) = self.g.pass(&q) {
                        if self.seen.insert((self.g.key(&q2), left - 1)) {
                            self.go(&q2, left - 1, track.map(|_| to), path, first);
                        }
                    }
                }
            }
            self.keeper.undo();
            path.pop();
            if is_first { *first = None; }
        }
    }
}

/// ARRIVAL for one row (see the header).
#[allow(clippy::too_many_arguments)]
pub fn arrive<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, row: &Lit, k: u32, judge: &J, roll: Roll) -> Arrival { arrive_rows(g, board, state, side, std::slice::from_ref(row), k, judge, roll) }

/// ARRIVAL for several rows AT ONCE: the ways that make every row hold together at the end (the rows joined as one pattern, as a statement's rows are); with one row it is `arrive`. A need's rows are asked this way, since a need arrives only when all that it lacks does.
#[allow(clippy::too_many_arguments)]
pub fn arrive_rows<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, rows: &[Lit], k: u32, judge: &J, roll: Roll) -> Arrival {
    let places = g.place_names();
    let kinds = g.kind_names();
    let words = rows.iter().map(|row| format!("{}{}({})", if row.neg { "not " } else { "" }, row.relation, row.args.iter().map(|a| a.text()).collect::<Vec<_>>().join(" "))).collect::<Vec<_>>().join(" & ");
    let mut read: Vec<String> = vec![words.clone()];
    let keeper = GraphKeeper::new(board, g, state);
    let mut w = Walker { g, st: board, side, rows, judge, keeper, reader: FactReader::new(board.board(), Some(rows)), seen: HashSet::new(), raws: vec![], nodes: 0, places: places.clone(), kinds, touched: BTreeSet::new(), quiet: roll.quiet_only };
    // the row holds already: nought moves, price nought
    if let Some(b) = w.bound_now(roll.only) {
        return Arrival { said: Said::Ways(vec![Way { kind: String::new(), from: String::new(), lands: String::new(), moves: vec![], price: 0, one_unit: true, read: vec![words], binding: named(&b) }]), k, nodes: 0, read };
    }
    if g.outcome(state).is_some() { return Arrival { said: Said::NotSaid("the game is over at the position".into()), k, nodes: 0, read }; }
    // the side to move is the side that wants the row: the other side's turn is passed
    let start = if g.mover(state) == Some(side) { Some(state.clone()) } else { g.pass(state) };
    let Some(start) = start else { return Arrival { said: Said::NotSaid("the game has no pass: the other side cannot be passed".into()), k, nodes: 0, read } };
    if k > 0 {
        let mut path = vec![];
        let mut first = None;
        w.go(&start, k, roll.only, &mut path, &mut first);
    }
    for p in &w.touched { read.push(places[*p as usize].clone()); }
    for row in rows { for a in &row.args { if let Arg::Const(c) = a { if !read.iter().any(|r| c == r) { read.push(c.to_string()); } } } }
    if w.raws.is_empty() { return Arrival { said: Said::NoWay, k, nodes: w.nodes, read }; }
    // by (unit, landing): the cheapest, then the shortest, then the first found; then the ways in order of price and length
    let mut best: HashMap<(String, String, String, Vec<(String, String)>), usize> = HashMap::new();
    for (i, r) in w.raws.iter().enumerate() {
        let key = (r.first.0.clone(), r.first.1.clone(), places[r.moves.last().expect("a way has a move").2 as usize].clone(), r.binding.clone());
        let better = match best.get(&key) { None => true, Some(&j) => (r.price, r.moves.len()) < (w.raws[j].price, w.raws[j].moves.len()) };
        if better { best.insert(key, i); }
    }
    let mut idx: Vec<usize> = best.into_values().collect();
    idx.sort_by_key(|&i| (w.raws[i].price, w.raws[i].moves.len(), i));
    let ways = idx.into_iter().map(|i| {
        let r = &w.raws[i];
        let mut rd: Vec<String> = vec![];
        for (_, f, t) in &r.moves { for p in [*f, *t] { let n = places[p as usize].clone(); if !rd.contains(&n) { rd.push(n); } } }
        rd.push(words.clone());
        Way { kind: r.first.0.clone(), from: r.first.1.clone(), lands: places[r.moves.last().expect("a way has a move").2 as usize].clone(), moves: r.moves.iter().map(|m| m.0.clone()).collect(), price: r.price,
              one_unit: r.moves.windows(2).all(|p| p[0].2 == p[1].1), read: rd, binding: r.binding.clone() }
    }).collect();
    Arrival { said: Said::Ways(ways), k, nodes: w.nodes, read }
}
