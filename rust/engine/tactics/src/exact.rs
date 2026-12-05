//! PLAN 79.64 PART C, LAYER 4: THE SUPPORT OF AN OUTCOME READ OFF ITS PROOF TREE (SYSTEM_SPEC 11 block "An exact frame is read off a proof: the replies that touch nothing are covered together, the others one by one"; ledger rows 64, 63; piece: the fact engine's exact frames; sleep only).
//! Game-free: it names no object of a game; rows are those of layers 1 and 2 (`unit`, `may_move`), places and kinds are said through `Names`.
//!
//! INTERFACE (written before the bodies).
//!   `Sup { rows, counts }`          what a proof rests on: `rows` are ground rows of the graph (a relation and its arguments as text; an argument that starts with `?` stands for any value: the occupancy of a place is `unit(?, ?, place)`), `counts` says the proof's leaves
//!                                   read the reading of layer 3 at the position, which reads the units there by side and kind (the count of units of each side and kind). A change MEETS a `Sup` when it adds or removes a row some row of `rows` unifies with, or, when `counts`, when it
//!                                   changes the number of units of some side and kind (a unit taken, or one that changes kind; a unit that only moves does not).
//!   `Exact::read(&Ctx, &Node) -> Exact`   THE SUPPORT FROM THE TREE, bottom up, once per node (the rule is the plan's part C, stated in `reply_position`):
//!       a position of the asker that is HELD rests on the counts (and, where the game is over there, on the side to move having no move: every `may_move` row of that side); a position where the asker moves rests on the rows of its move (the unit's row, the `may_move` row of the move, what stands on the move's end and strictly between its start and end on a line they share) and on what its
//!       successor rests on; a position where the other side replies: take the answer most replies share, one of those replies whose own change meets nothing in the support S of the proof below it (the representative), and S; each reply whose change meets nothing in S is GENERIC (covered
//!       by that proof without being read), each that meets S is SPECIAL (kept with its unit, the rows of its own move and the support of its own proof). The support of the position is S, the specials, and the statement that the units of the other side with no special reply are ABSENT.
//!   `ReplyPos`                      per reply position: how many replies, generic and special, the shared answer, the units of the other side with a special reply (PRESENT) and without (ABSENT), the rows of S.
//!   `Case`                          a generic reply: the position it makes (the asker to move) and the plies of the shared proof there, for the judge of part F to ask fresh.
//!   Called by: tests/exact_79_64.rs (the gate and the harness). Nothing in the decision path calls it.
use crate::proof::{Body, Node};
use cs_game::graph::Static;
use cs_game::graph_facts::MAY_MOVE;
use cs_game::placed::Placed;
use cs_game::{Fact, Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::names::{Kind, Names, Place};
use cs_rep::statement::Change;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

/// What a proof rests on (see the header).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Sup {
    pub rows: BTreeSet<Vec<String>>,
    pub counts: bool,
    /// (the sides whose moves could change a count, the side whose units they would take): set where `counts` is read; see `Sup::meets`
    pub guard: Option<(BTreeSet<String>, String)>,
}

/// The moves (from, to) the `by` sides may make onto a place that holds a unit of the side `of`, as the rows of the position say (a `may_move` row whose end holds a unit of `of`): the moves that change a count.
fn takings(facts: &[Fact], by: &BTreeSet<String>, of: &str) -> BTreeSet<(String, String)> {
    let held: BTreeSet<&str> = facts.iter().filter(|f| f.relation == UNIT && f.args[0] == of).map(|f| f.args[2].as_str()).collect();
    facts.iter().filter(|f| f.relation == MAY_MOVE && by.contains(f.args[0].text()) && held.contains(f.args[3].as_str())).map(|f| (f.args[2].to_string(), f.args[3].to_string())).collect()
}

fn row_meets(row: &[String], f: &Fact) -> bool {
    row[0] == f.relation && row.len() == f.args.len() + 1 && row[1..].iter().zip(&f.args).all(|(r, a)| r.starts_with('?') || r == a)
}

impl Sup {
    pub fn union(&mut self, o: &Sup) { self.rows.extend(o.rows.iter().cloned()); self.counts |= o.counts; if self.guard.is_none() { self.guard = o.guard.clone(); } }
    /// Whether the step from the rows `before` to the rows `after` MEETS the support: it adds or removes a row some row of `rows` unifies with; or, where the proof reads counts, it changes the number of units of some side and kind (a unit taken, or one that changes kind;
    /// a unit that only moves does not), or it GIVES THE OTHER SIDE A TAKING IT DID NOT HAVE (a `may_move` row of theirs onto a place that holds a unit of the asker's side, which the step made by moving a unit of theirs or by putting a unit of the asker's there): the
    /// proof read, at its leaves, that no reply of the other side changes the count, and a taking is exactly a move that does.
    pub fn meets(&self, before: &[Fact], after: &[Fact]) -> bool {
        let c = Change::between(before, after);
        if c.added.iter().chain(c.removed.iter()).any(|f| self.rows.iter().any(|r| row_meets(r, f))) { return true; }
        if self.counts {
            let mut net: BTreeMap<(&str, &str), i32> = BTreeMap::new();
            for f in &c.added { if f.relation == UNIT { *net.entry((f.args[0].as_str(), f.args[1].as_str())).or_default() += 1; } }
            for f in &c.removed { if f.relation == UNIT { *net.entry((f.args[0].as_str(), f.args[1].as_str())).or_default() -= 1; } }
            if net.values().any(|n| *n != 0) { return true; }
        }
        if let Some((by, of)) = &self.guard {
            let b = takings(before, by, of);
            if takings(after, by, of).iter().any(|t| !b.contains(t)) { return true; }
        }
        false
    }
}

/// A unit as the rows give it: (side, kind, place).
pub type Cell = (Role, Kind, Place);

/// One position where the other side replies, as the support read it.
#[derive(Debug, Clone, Default)]
pub struct ReplyPos {
    pub depth: usize,
    pub replies: usize,
    pub generic: usize,
    pub special: usize,
    /// the answer the most replies share (its name; empty: the goal already held after the reply) and how many share it
    pub shared: Option<(String, usize)>,
    /// no representative (every reply read by itself)
    pub unshared: bool,
    pub present: Vec<Cell>,
    pub absent: Vec<Cell>,
    pub s_rows: usize,
    /// the names of the special replies
    pub special_names: Vec<String>,
}

/// A generic reply, for the judge of part F.
#[derive(Debug, Clone)]
pub struct Case<S> { pub before: S, pub reply: String, pub after: S, pub plies: i32, pub depth: usize }

/// What the support reading gives for one tree.
#[derive(Debug, Clone)]
pub struct Exact<S> { pub support: Sup, pub positions: Vec<ReplyPos>, pub cases: Vec<Case<S>> }

/// The game and what the support reading asks of it: the board of layer 1, the names, a cache of the rows of positions by key.
pub struct Ctx<'a, G: Game + Placed> {
    pub game: &'a G,
    pub board: &'a Static,
    pub names: &'a Names,
    facts: RefCell<HashMap<u64, Rc<Vec<Fact>>>>,
    guard: RefCell<Option<(BTreeSet<String>, String)>>,
}

impl<'a, G: Game + Placed> Ctx<'a, G> {
    pub fn new(game: &'a G, board: &'a Static, names: &'a Names) -> Self { Ctx { game, board, names, facts: RefCell::new(HashMap::new()), guard: RefCell::new(None) } }

    /// The rows of a position (`unit`, `bear`, `may_move`), kept by the position's key.
    pub fn facts(&self, s: &G::State) -> Rc<Vec<Fact>> {
        let k = self.game.key(s);
        if let Some(f) = self.facts.borrow().get(&k) { return f.clone(); }
        let f = Rc::new(crate::frames::facts_of(self.game, self.board, s));
        self.facts.borrow_mut().insert(k, f.clone());
        f
    }

    /// The rows a move rests on (see the header): the unit's row, the `may_move` row of the move, what stands on its end and strictly between its start and end on a line they share.
    pub fn move_rows(&self, s: &G::State, from: Place, to: Place) -> Sup {
        let g = self.game;
        let mut sup = Sup::default();
        let (Some(o), Some(k)) = (g.mover(s), g.kind_at(s, from)) else { return sup };
        let (role, kind) = (g.roles()[o].clone(), self.names.kind_text(k).to_string());
        let (f, t) = (self.names.place_text(from).to_string(), self.names.place_text(to).to_string());
        sup.rows.insert(vec![UNIT.into(), role.clone(), kind.clone(), f.clone()]);
        sup.rows.insert(vec![MAY_MOVE.into(), role, kind, f, t]);
        let mut places: BTreeSet<Place> = BTreeSet::new();
        places.insert(to);
        for l in self.board.board().common_lines(from, to) { places.extend(self.board.board().strictly_between(l, from, to)); }
        for q in places { sup.rows.insert(vec![UNIT.into(), "?".into(), "?".into(), self.names.place_text(q).to_string()]); }
        sup
    }

    /// THE SUPPORT OF A NODE, bottom up (see the header); positions where the other side replies are recorded in `out`.
    pub fn read(&self, n: &Node<G::State>) -> Exact<G::State> {
        if let Some(me) = self.game.mover(&n.state) {
            let roles = self.game.roles();
            *self.guard.borrow_mut() = Some((roles.iter().enumerate().filter(|(i, _)| *i != me).map(|(_, r)| r.clone()).collect(), roles[me].clone()));
        }
        let mut out = Exact { support: Sup::default(), positions: vec![], cases: vec![] };
        out.support = self.node(n, 0, &mut out);
        out
    }

    fn node(&self, n: &Node<G::State>, depth: usize, out: &mut Exact<G::State>) -> Sup {
        match &n.body {
            Body::Held => {
                let mut s = Sup { rows: BTreeSet::new(), counts: true, guard: self.guard.borrow().clone() };
                // a leaf where the game is over also rests on the side to move there having no move: every `may_move` row of that side (found by the judge of part F(1), whose first wrong cases were leaves of that kind)
                if self.game.outcome(&n.state).is_some() { s.rows.insert(vec![MAY_MOVE.into(), self.game.roles()[self.game.turn(&n.state)].clone(), "?".into(), "?".into(), "?".into()]); }
                s
            }
            Body::Own { from, to, below, .. } => { let mut s = self.move_rows(&n.state, *from, *to); let b = self.node(below, depth, out); s.union(&b); s }
            Body::Replies(rs) => self.reply_position(n, rs, depth, out),
        }
    }

    /// THE RULE OF PART C at one position where the other side replies.
    fn reply_position(&self, n: &Node<G::State>, rs: &[crate::proof::Reply<G::State>], depth: usize, out: &mut Exact<G::State>) -> Sup {
        let g = self.game;
        let childs: Vec<Sup> = rs.iter().map(|r| self.node(&r.below, depth + 1, out)).collect();
        let fp = self.facts(&n.state);
        let afters: Vec<Rc<Vec<Fact>>> = rs.iter().map(|r| self.facts(&r.below.state)).collect();
        let answer = |r: &crate::proof::Reply<G::State>| -> String { match &r.below.body { Body::Own { name, .. } => name.clone(), _ => String::new() } };
        // the answers, the most shared first (the first reply in the game's order breaks a tie)
        let mut by_answer: Vec<(String, Vec<usize>)> = vec![];
        for (i, r) in rs.iter().enumerate() {
            let a = answer(r);
            match by_answer.iter_mut().find(|(x, _)| *x == a) { Some((_, v)) => v.push(i), None => by_answer.push((a, vec![i])) }
        }
        by_answer.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
        // the representative: a reply of the most shared answer whose own change meets nothing in the support of the proof below it (else the next answer)
        let mut rep: Option<(usize, usize)> = None;
        'find: for (ai, (_, v)) in by_answer.iter().enumerate() { for &i in v { if !childs[i].meets(&fp, &afters[i]) { rep = Some((ai, i)); break 'find; } } }
        let mut pos = ReplyPos { depth, replies: rs.len(), ..Default::default() };
        let mut total = Sup::default();
        let mut special: Vec<bool> = vec![true; rs.len()];
        let plies;
        if let Some((ai, i0)) = rep {
            let s = &childs[i0];
            total.union(s);
            pos.s_rows = s.rows.len();
            pos.shared = Some((by_answer[ai].0.clone(), by_answer[ai].1.len()));
            plies = rs[i0].below.plies;
            for i in 0..rs.len() { if !s.meets(&fp, &afters[i]) { special[i] = false; } }
        } else { pos.unshared = true; plies = 0; }
        for i in 0..rs.len() {
            if special[i] {
                pos.special += 1;
                pos.special_names.push(rs[i].name.clone());
                total.union(&self.move_rows_of_reply(&n.state, rs[i].from, rs[i].to));
                total.union(&childs[i]);
            } else {
                pos.generic += 1;
                out.cases.push(Case { before: n.state.clone(), reply: rs[i].name.clone(), after: rs[i].below.state.clone(), plies, depth });
            }
        }
        // the units of the other side: present when some special reply is theirs, absent otherwise
        if let Some(o) = g.mover(&n.state) {
            let movers: BTreeSet<Place> = (0..rs.len()).filter(|&i| special[i]).map(|i| rs[i].from).collect();
            for c in g.cells(&n.state).into_iter().filter(|c| c.0 == o) {
                if movers.contains(&c.2) { pos.present.push(c); } else { pos.absent.push(c); }
            }
        }
        out.positions.push(pos);
        total
    }

    /// The rows of a reply of the other side as a move (the same rows as for the asker's).
    fn move_rows_of_reply(&self, s: &G::State, from: Place, to: Place) -> Sup { self.move_rows(s, from, to) }
}

/// A support's rows as text, for a print: `relation(arg, arg)`.
pub fn row_text(r: &[String]) -> String { format!("{}({})", r[0], r[1..].join(",")) }
