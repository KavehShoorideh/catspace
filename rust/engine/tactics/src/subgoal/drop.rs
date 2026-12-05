//! PLAN 79.76, THE DROP: OCTOBER'S TECHNIQUE RULE ON THE ONE TREE (SYSTEM_SPEC 11 block "A technique is a stretch of moves that ends nearer the goal though it may stand still between", with "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 83, 35, 74, 75, 77, 81; piece: tactical reasoner, layer 4).
//! Game-free: it names no object of a game; a number is a name a maker gave it, a measure is a composition of such names. It lives INSIDE the one module and calls the module's own `analyse_with` for the tree's means; it keeps no heap, no history and no cache beside the memory's: a node of a strategy is a node of the memory's tree of changes (`step`, `back`), the loop is asked of the
//! memory's `round_of`, the target is the memory's (`target_of`, `set_target`), a keeping move is asked of the memory's `would_mark`.
//!
//! WHAT A DROP IS (October, plans 73.5 and 73.5b; `Ideas.Forced.forced_by_measure` of the Lean tree, proved: a frame S with a measure mu such that from every position of S we force, within k moves, the goal or a position of S with lower mu, forces the goal from every position of S within k * (mu p + 1) moves). A goal that cannot be had whole within the own moves allowed is not no: it asks for a DROP, a strategy of ours of at most d
//! own moves, against EVERY legal reply, after which the measure is strictly lower than the TARGET (or the rules declare our win). THE OBLIGATION of a technique on a class is an instance of the premise `hprog` of `forced_by_measure` (its `Reach` over ours, theirs, the goal, the frame and the measure); it is checked on a sample by the miner and NOT proved; to prove it one would have to show
//! that for every position of the class a drop exists, and that the measure is a well-founded order (here: natural numbers, tuples compared lexicographically).
//!
//! INTERFACE (written before the body; changes are said in the BUILT note).
//!   `Numbers { unmet, parts, own_needed, maker }`   what a goal's formula and its maker hold as numbers, read and not chosen: the parts unmet and the parts in all (`cs_rep::working::parts_count`, by the form), the own moves needed where the tree has them (the verdict's cost at the position, else the limit + 1), what the maker says it read (`maker`, named numbers).
//!   `Value { Floor, At(Vec<i64>), Unknown }`        a measure's value at a position, compared as an order (Floor below every number, Unknown above).
//!   `Measure { op, atoms }`                         a composition of Numbers by October's three combinators (sum, product, lexicographic tuple), written as a TERM (a text `(lex unmet own_needed)`; layer 0 has no arithmetic term, only logic: said), parsed, compared as an order. `Measure::plain()` is (lex unmet own_needed).
//!   `Technique { goal_kind, units, measure, depth, standing }`   a statement read from a file under artifacts (`Technique::read`); never from the real store; keyed by the goal's kind and the kinds of the units on the board (the stand-in key).
//!   `DropWith { depth, technique, key, goal_kind, target, nodes, reader, show }`   the caller's ask: how deep (d), the techniques it holds, the name of the ROOT the goal serves (the target is kept under it), the kind of the goal, the kind of the unit the goal is about, the budget of positions read, the maker's reading of a position (`Read`).
//!   `drop_search(game, board, state, side, goal, setup, judge, limits, memory) -> Drop`   `Drop::Found(Found { first, name, own_moves, target, carried, now, worst, strat, .. })` | `Drop::Silent { why }`.
//!       OUR moves: the steps of the tree's means toward any unmet part (the first steps of `Analysis::steps`) and the moves that KEEP (the change marks no means or defect the goal depends on, asked of the memory); THE REPLIES: every legal reply, each classed by the mirror (`replies`) in the printed strategy.
//!       REFUSED on any node: the other side has no move and it is not the end; a unit of ours is lost by the exchange; the rules end it without our win; slack is spent; the memory says a loop (the same facts met on the line or on the strategy's own path). FEWEST own moves first, then the lowest worst value, then the order of the moves.
//!   `analyse_with(..., drops: Option<&DropWith>)` (mod.rs) asks it for a root whose verdict would be no only because it cannot be had whole within the limit (`no_joint_plan`) or is cut by the limit; found: `Verdict::Drop { first, own_moves }` and the plan is that step; silent: `Verdict::Silent { why }`, not a no.
//!   THE TARGET is the best value kept in the memory for the ROOT (`target_of(key)`) and is carried until got below: where the value now is not below it, it stays; where it is, it is the value now.
//!   NOT BUILT (said where reached): the drop's own moves in the heap's key through `Priority::key` (a drop is asked of the roots after the heap's reading and nowhere else); a drop under a goal that is not a root; a matcher on the read sets.
use super::{index_of, replies::{replies, Class}, Goal, Limits, FewestOwnMoves};
use crate::arrival::exchange;
use crate::ledger::Judge;
use crate::progress::whole_key;
use cs_game::graph::Static;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::serde_json::{json, Value as Json};
use cs_rep::statement::Change;
use cs_rep::working::{parts_count, Visit, WorkingMemory};
use std::collections::{BTreeMap, BTreeSet, HashMap};

// ------------------------------------------------------------------------------------------------------------------------------ numbers, values, measures

/// What a goal's formula and its maker hold as numbers at a position.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Numbers { pub unmet: u32, pub parts: u32, pub own_needed: Option<u32>, pub maker: Vec<(String, i64)> }

impl Numbers {
    pub fn get(&self, name: &str) -> Option<i64> {
        match name {
            "unmet" => Some(self.unmet as i64),
            "parts" => Some(self.parts as i64),
            "own_needed" => self.own_needed.map(|x| x as i64),
            other => self.maker.iter().find(|m| m.0 == other).map(|m| m.1),
        }
    }
    /// The names this position offers as atoms.
    pub fn names(&self) -> Vec<String> { let mut v = vec!["unmet".to_string(), "parts".to_string()]; if self.own_needed.is_some() { v.push("own_needed".into()); } v.extend(self.maker.iter().map(|m| m.0.clone())); v }
}

/// A measure's value at a position: Floor is below every number, Unknown above (a position the maker could not read is never lower).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Value { Floor, At(Vec<i64>), Unknown }

impl Value {
    pub fn words(&self) -> String { match self { Value::Floor => "floor".into(), Value::At(v) => format!("({})", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")), Value::Unknown => "unknown".into() } }
    pub fn tuple(&self) -> Option<Vec<i64>> { if let Value::At(v) = self { Some(v.clone()) } else { None } }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op { Atom, Sum, Product, Lex }

/// A composition of numbers by sum, product or a lexicographic tuple (October's three combinators).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Measure { pub op: Op, pub atoms: Vec<String> }

impl Measure {
    /// The plain measure: the parts unmet, then the own moves needed.
    pub fn plain() -> Measure { Measure { op: Op::Lex, atoms: vec!["unmet".into(), "own_needed".into()] } }
    /// PLAN 79.77: the plain measure where the maker names the distance to a picture: the total, then ours.
    pub fn distance() -> Measure { Measure { op: Op::Lex, atoms: vec!["total".into(), "ours".into()] } }
    pub fn term(&self) -> String {
        match self.op { Op::Atom => self.atoms[0].clone(), Op::Sum => format!("(sum {})", self.atoms.join(" ")), Op::Product => format!("(product {})", self.atoms.join(" ")), Op::Lex => format!("(lex {})", self.atoms.join(" ")) }
    }
    pub fn parse(text: &str) -> Result<Measure, String> {
        let t = text.trim();
        let Some(inner) = t.strip_prefix('(').and_then(|x| x.strip_suffix(')')) else { return Ok(Measure { op: Op::Atom, atoms: vec![t.to_string()] }) };
        let mut w = inner.split_whitespace();
        let op = match w.next() { Some("sum") => Op::Sum, Some("product") => Op::Product, Some("lex") => Op::Lex, o => return Err(format!("a measure term starts with sum, product or lex, not {o:?}")) };
        let atoms: Vec<String> = w.map(|x| x.to_string()).collect();
        if atoms.is_empty() || (matches!(op, Op::Sum | Op::Product) && atoms.len() != 2) { return Err(format!("a malformed measure term {text}")); }
        Ok(Measure { op, atoms })
    }
    pub fn uses(&self, atom: &str) -> bool { self.atoms.iter().any(|a| a == atom) }
    pub fn value(&self, n: &Numbers) -> Value {
        let Some(xs) = self.atoms.iter().map(|a| n.get(a)).collect::<Option<Vec<i64>>>() else { return Value::Unknown };
        match self.op { Op::Atom => Value::At(vec![xs[0]]), Op::Sum => Value::At(vec![xs[0] + xs[1]]), Op::Product => Value::At(vec![xs[0] * xs[1]]), Op::Lex => Value::At(xs) }
    }
    /// The candidates of a rank over the atoms (October's search order): rank 1 the atoms, the sum and the product of every two; rank k > 1 the lexicographic tuples of k distinct atoms.
    pub fn candidates(ranks: usize, atoms: &[String]) -> Vec<Measure> {
        let mut out = vec![];
        if ranks == 1 {
            for a in atoms { out.push(Measure { op: Op::Atom, atoms: vec![a.clone()] }); }
            for op in [Op::Sum, Op::Product] { for i in 0..atoms.len() { for j in i + 1..atoms.len() { out.push(Measure { op, atoms: vec![atoms[i].clone(), atoms[j].clone()] }); } } }
            return out;
        }
        fn perms(atoms: &[String], k: usize, cur: &mut Vec<String>, out: &mut Vec<Measure>) {
            if cur.len() == k { out.push(Measure { op: Op::Lex, atoms: cur.clone() }); return; }
            for a in atoms { if cur.contains(a) { continue; } cur.push(a.clone()); perms(atoms, k, cur, out); cur.pop(); }
        }
        perms(atoms, ranks, &mut vec![], &mut out);
        out
    }
}

/// A technique: a statement of layer 1 with its standing, read from a file under artifacts (never the real store). `units` is the stand-in key: the kinds on the board, sorted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Technique { pub goal_kind: String, pub units: Vec<String>, pub measure: Measure, pub depth: u32, pub standing: String }

impl Technique {
    pub fn read(path: &std::path::Path) -> Result<Technique, String> {
        let v: Json = cs_rep::serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| e.to_string())?;
        let s = |k: &str| v.get(k).and_then(|x| x.as_str()).map(|x| x.to_string()).ok_or_else(|| format!("a technique has {k}"));
        let mut units: Vec<String> = v.get("units").and_then(|x| x.as_array()).ok_or("a technique has units")?.iter().filter_map(|x| x.as_str().map(|y| y.to_string())).collect();
        units.sort();
        Ok(Technique { goal_kind: s("goal_kind")?, units, measure: Measure::parse(&s("measure")?)?, depth: v.get("depth").and_then(|x| x.as_u64()).ok_or("a technique has a depth")? as u32, standing: s("standing")? })
    }
    pub fn to_json(&self) -> Json { json!({"goal_kind": self.goal_kind, "units": self.units, "measure": self.measure.term(), "depth": self.depth, "standing": self.standing}) }
}

// ------------------------------------------------------------------------------------------------------------------------------ the caller's ask

/// What a maker reads at a position for the drop: the goal there and the numbers it names, or nothing it could read.
pub enum Read { Goal { goal: Goal, maker: Vec<(String, i64)>, /** PLAN 79.77: the end the leader stands in, where the maker finds one within the limit: the position is the FLOOR when the tree has it whole within the limit (asked by the drop, once) */ end: Option<Goal>, /** PLAN 79.77: the first steps of the units toward the stops of the picture's assignment (legal now): our moves that bring the distance down, beside the tree's means and the keeping moves */ steps: Vec<(Place, Place)> }, /** the position is where the goal can be had (the rules' end): the lowest value */ Floor, Unknown }

/// The maker's reading of a position, made at the root of a drop (it may carry what the maker read there: the set of places an end can be had at).
pub type NodeReader<'a, S> = Box<dyn Fn(&S) -> Read + 'a>;

pub struct DropWith<'a, S> {
    pub depth: u32,
    pub technique: Option<Technique>,
    /// the name of the ROOT the goal serves: the target is kept in the memory under it
    pub key: String,
    pub goal_kind: String,
    /// the kind of the unit the goal is about (the other side's step of it is labelled kind 3 when the replies are classed)
    pub target: Option<Kind>,
    /// the positions of the strategy that may be read (the caller's budget)
    pub nodes: u64,
    /// the maker's reading, made at the root of a drop; None: the goal asked is read at every position (its parts unmet and in all)
    pub reader: Option<&'a dyn Fn(&S) -> NodeReader<'a, S>>,
    pub show: Option<&'a dyn Fn(&S) -> String>,
}

// ------------------------------------------------------------------------------------------------------------------------------ the answer

/// One reply of the other side in a strategy.
#[derive(Debug, Clone)]
pub struct StratReply { pub name: String, pub value: Value, pub class: Option<Class>, pub labels: Vec<String>, pub ended: Option<String>, pub position: String, pub child: Option<usize>, pub next: Option<Box<Strat>> }

/// A strategy of ours: our step, and against each legal reply the value after it, or our next step.
#[derive(Debug, Clone)]
pub struct Strat { pub step: (Place, Place), pub name: String, pub keep: bool, pub win: bool, pub after: String, pub replies: Vec<StratReply>, pub node: usize, pub mv: usize }

#[derive(Debug, Clone, Default)]
pub struct DropStats { pub expanded: u64, pub nodes: u64, pub moves_seen: u64, pub refused: BTreeMap<String, u64>, pub own_candidates: u64, pub keeps: u64 }

#[derive(Debug, Clone)]
pub struct Found {
    pub first: (Place, Place),
    pub name: String,
    /// the own moves of the strategy (fewest first)
    pub own_moves: u32,
    /// the value to get below, and whether it was carried from an earlier position of the line
    pub target: Value,
    pub carried: bool,
    pub now: Value,
    pub worst: Value,
    pub strat: Strat,
    pub measure: Measure,
    pub technique: bool,
    pub stats: DropStats,
    /// THE READ SET (step 6): the rows the means and defects the goal depended on read, free of place; and the same at the last position of the strategy's worst line, with whether it is the same read set (the drop ends with the same picture and can be made again, one place on)
    pub read: Vec<String>,
    pub last_read: Option<Vec<String>>,
    pub last_position: String,
}

#[derive(Debug, Clone)]
pub enum Drop { Found(Box<Found>), Silent { why: String, stats: DropStats } }

impl Drop {
    pub fn why(&self) -> Option<&str> { if let Drop::Silent { why, .. } = self { Some(why) } else { None } }
}

// ------------------------------------------------------------------------------------------------------------------------------ the graph of a strategy

struct Sol { worst: Value, mv: usize, replies: Vec<Option<Box<Sol>>>, vals: Vec<Value>, node: usize }

struct ReplyN<S> { name: String, ended: Option<bool>, node: Option<usize>, looped: bool, _s: std::marker::PhantomData<S> }
struct MoveN<S> { from: Place, to: Place, name: String, keep: bool, refused: Option<&'static str>, win: bool, s1: Option<S>, replies: Vec<ReplyN<S>>, left_after: Option<u32> }
struct GNode<S> { state: S, own: u32, trail: Vec<(Change, S)>, key: u64, goal: Option<Goal>, numbers: Option<Numbers>, floor: bool, analysed: bool, expanded: bool, moves: Vec<MoveN<S>>, steps: Vec<(Place, Place)>, watched: BTreeSet<u64>, shapes: Vec<String>, /** the first steps toward the picture's stops (the maker's) */ toward: Vec<(Place, Place)> }

struct Graph<'x, G: Game + Placed, J: Judge> {
    g: &'x G, board: &'x Static, judge: &'x J, side: Role, limits: Limits, mem: &'x mut WorkingMemory,
    key: String, reader: Option<NodeReader<'x, G::State>>, plain_goal: Goal, root_key: u64, target_kind: Option<Kind>, show: Option<&'x dyn Fn(&G::State) -> String>,
    nodes: Vec<GNode<G::State>>, by_key: HashMap<(u64, u32), usize>, stats: DropStats, budget: u64, spent: bool,
    memo: HashMap<(usize, u32), Option<std::rc::Rc<Sol>>>,
}

impl<'x, G: Game + Placed, J: Judge> Graph<'x, G, J> {
    fn read_at(&self, s: &G::State) -> Read {
        match &self.reader { Some(r) => r(s), None => Read::Goal { goal: self.plain_goal.clone(), maker: vec![], end: None, steps: vec![] } }
    }

    fn visit_of(&self, s: &G::State) -> Visit {
        let k = whole_key(self.g, s);
        Visit { goal: self.key.clone(), facts: k, proj: k, mover: self.g.mover(s).map_or(u64::MAX, |r| r as u64), count: self.g.moves_before_draw(s), own_moves: (self.mem.depth() / 2) as u32 }
    }

    /// The memory is put at the node: each change of the path a `step`, the position of each a visit (so the loop is asked of the memory).
    fn enter(&mut self, n: usize) {
        let trail: Vec<(Change, G::State)> = self.nodes[n].trail.clone();
        for (c, s) in trail { self.mem.step(c); let v = self.visit_of(&s); self.mem.visit(v); }
    }
    fn leave(&mut self, n: usize) { for _ in 0..self.nodes[n].trail.len() { self.mem.back(); } }

    fn make_node(&mut self, state: G::State, own: u32, trail: Vec<(Change, G::State)>) -> usize {
        let key = whole_key(self.g, &state);
        if let Some(&i) = self.by_key.get(&(key, own)) { return i; }
        let i = self.nodes.len();
        self.nodes.push(GNode { state, own, trail, key, goal: None, numbers: None, floor: false, analysed: false, expanded: false, moves: vec![], steps: vec![], watched: BTreeSet::new(), shapes: vec![], toward: vec![] });
        self.by_key.insert((key, own), i);
        self.stats.nodes += 1;
        i
    }

    /// The goal at the node and its numbers (the parts unmet and in all, the maker's named numbers); the own moves needed are added by `analyse_node`.
    fn read_numbers(&mut self, n: usize) {
        if self.nodes[n].numbers.is_some() || self.nodes[n].goal.is_some() || self.nodes[n].floor { return; }
        match self.read_at(&self.nodes[n].state) {
            Read::Goal { goal, maker, end, steps } => {
                self.nodes[n].toward = steps;
                // THE FLOOR: the end had whole within the limit by the tree (October's floor), asked once
                if let Some(e) = end {
                    self.enter(n);
                    let state = self.nodes[n].state.clone();
                    let an = super::analyse_with(self.g, self.board, &state, self.side, &[e], &FewestOwnMoves, self.judge, self.limits, self.mem, None);
                    self.leave(n);
                    if an.shown.first().is_some_and(|s| s.verdict.said()) { self.nodes[n].floor = true; return; }
                }
                let idx = index_of(self.g, self.board, &self.nodes[n].state, &goal.says);
                let (unmet, parts) = parts_count(&goal.says, &idx);
                self.nodes[n].numbers = Some(Numbers { unmet, parts, own_needed: None, maker });
                self.nodes[n].goal = Some(goal);
            }
            Read::Floor => self.nodes[n].floor = true,
            Read::Unknown => {}
        }
    }

    /// The tree's reading at the node (its means: the steps toward any unmet part; the own moves needed; the entries the goal depends on that a move could mark). The memory is at the node.
    fn analyse_node(&mut self, n: usize) {
        if self.nodes[n].analysed { return; }
        self.nodes[n].analysed = true;
        self.read_numbers(n);
        let Some(goal) = self.nodes[n].goal.clone() else { return };
        self.enter(n);
        let state = self.nodes[n].state.clone();
        let an = super::analyse_with(self.g, self.board, &state, self.side, &[goal], &FewestOwnMoves, self.judge, self.limits, self.mem, None);
        let own = an.shown.first().and_then(|s| s.verdict.cost()).unwrap_or(self.limits.k + 1);
        if let Some(nm) = self.nodes[n].numbers.as_mut() { nm.own_needed = Some(own); }
        self.nodes[n].steps = an.steps.clone();
        if let Some(&root) = an.root_ids.first() {
            let deps: Vec<u64> = self.mem.depends_closure(root).into_iter().filter(|d| self.mem.get(*d).is_some_and(|e| e.kind == "means" || e.kind == "defect")).collect();
            self.nodes[n].shapes = self.shapes_of(&deps);
            self.nodes[n].watched = deps.into_iter().collect();
        }
        self.leave(n);
    }

    /// THE READ SET of a goal's means and defects, said FREE OF PLACE: the rows their entries read (relation, owner and kind where named), every place a placeholder `_`; sorted, without repeats. The material for saying where a technique applies without naming the units (no matcher is built on it in this plan).
    fn shapes_of(&self, ids: &[u64]) -> Vec<String> {
        let places: BTreeSet<String> = self.g.place_names().into_iter().collect();
        let mut out: BTreeSet<String> = BTreeSet::new();
        for id in ids {
            let Some(e) = self.mem.get(*id) else { continue };
            for l in &e.statement.pattern {
                if l.relation == "with" || l.is_differ() { continue; }
                let args: Vec<String> = l.args.iter().map(|a| match a { cs_base::logic::Arg::Const(c) if places.contains(c) => "_".to_string(), cs_base::logic::Arg::Const(c) => c.clone(), cs_base::logic::Arg::Var(_) => "?".to_string() }).collect();
                out.insert(format!("{}|{}{}({})", e.kind, if l.neg { "not " } else { "" }, l.relation, args.join(",")));
            }
        }
        out.into_iter().collect()
    }

    fn value_of(&mut self, n: usize, m: &Measure) -> Value {
        self.read_numbers(n);
        if self.nodes[n].floor { return Value::Floor; }
        if m.uses("own_needed") { self.analyse_node(n); }
        match &self.nodes[n].numbers { Some(nm) => m.value(nm), None => Value::Unknown }
    }

    /// Whether the value at node `n` is below the target, read only as far as the comparison needs: a lexicographic measure is read atom by atom and the tree's own moves needed (a whole analysis) only where the atoms before it tie. The value returned is as far as it was read.
    fn below(&mut self, n: usize, m: &Measure, target: &Value) -> (Value, bool) {
        self.read_numbers(n);
        if self.nodes[n].floor { return (Value::Floor, true); }
        let Some(nm) = self.nodes[n].numbers.clone() else { return (Value::Unknown, false) };
        if let (Op::Lex, Value::At(t)) = (m.op, target) {
            let mut prefix: Vec<i64> = vec![];
            for (i, a) in m.atoms.iter().enumerate() {
                let x = if a == "own_needed" { self.analyse_node(n); self.nodes[n].numbers.as_ref().and_then(|x| x.own_needed).map(|o| o as i64) } else { nm.get(a) };
                let Some(x) = x else { return (Value::Unknown, false) };
                prefix.push(x);
                match t.get(i) { Some(&ti) if x < ti => return (Value::At(prefix), true), Some(&ti) if x > ti => return (Value::At(prefix), false), _ => {} }
            }
            let v = Value::At(prefix);
            let lower = &v < target;
            return (v, lower);
        }
        let v = self.value_of(n, m);
        let lower = &v < target;
        (v, lower)
    }

    fn lost_unit(&self, s1: &G::State) -> bool {
        let kinds = self.g.kind_names();
        self.g.cells(s1).into_iter().any(|c| c.0 == self.side && exchange(self.g, s1, c.2, self.judge, &kinds) > 0)
    }

    fn won_by_us(&self, o: &[i64]) -> bool { o[self.side] > o[self.g.other(self.side)] }

    fn refuse(&mut self, why: &'static str) { *self.stats.refused.entry(why.to_string()).or_insert(0) += 1; }

    /// Expand a node: our candidate moves (the tree's steps and the moves that keep), each read for the refusals, each with every legal reply and the node after it.
    fn expand(&mut self, n: usize) {
        if self.nodes[n].expanded { return; }
        self.nodes[n].expanded = true;
        self.stats.expanded += 1;
        self.analyse_node(n);
        let state = self.nodes[n].state.clone();
        let own = self.nodes[n].own;
        let trail = self.nodes[n].trail.clone();
        let steps = self.nodes[n].steps.clone();
        let watched = self.nodes[n].watched.clone();
        let side = self.side;
        self.enter(n);
        // our candidates: the steps of the means, then the legal moves that keep
        let mut cands: Vec<(Place, Place, bool)> = vec![];
        for &(f, t) in steps.iter().chain(self.nodes[n].toward.clone().iter()) { if self.g.find_step(&state, f, t).is_some() && !cands.iter().any(|c| c.0 == f && c.1 == t) { cands.push((f, t, false)); } }
        let tree_steps = cands.len();
        if self.nodes[n].goal.is_some() {
            for m in self.g.moves(&state) {
                let (f, t) = self.g.move_ends(&state, &m);
                if cands.iter().any(|c| c.0 == f && c.1 == t) { continue; }
                let s1 = self.g.apply(&state, &m);
                let c = super::change_of(self.g, self.board, &state, &s1);
                let marked = self.mem.would_mark(&c);
                if marked.iter().all(|id| !watched.contains(id)) { cands.push((f, t, true)); }
            }
        }
        self.stats.own_candidates += tree_steps as u64;
        self.stats.keeps += (cands.len() - tree_steps) as u64;
        let mut moves: Vec<MoveN<G::State>> = vec![];
        for (f, t, keep) in cands {
            self.stats.moves_seen += 1;
            let Some(m) = self.g.find_step(&state, f, t) else { continue };
            let name = self.g.move_name(&state, &m);
            let s1 = self.g.apply(&state, &m);
            let mut mv = MoveN { from: f, to: t, name, keep, refused: None, win: false, s1: None, replies: vec![], left_after: self.g.moves_before_draw(&s1) };
            if let Some(o) = self.g.outcome(&s1) {
                if self.won_by_us(&o) { mv.win = true; mv.s1 = Some(s1); moves.push(mv); continue; }
                mv.refused = Some("the rules end it without our win"); self.refuse("the rules end it without our win"); mv.s1 = Some(s1); moves.push(mv); continue;
            }
            let replies = self.g.moves(&s1);
            if replies.is_empty() { mv.refused = Some("the other side has no move and it is not the end"); self.refuse("the other side has no move and it is not the end"); mv.s1 = Some(s1); moves.push(mv); continue; }
            if self.lost_unit(&s1) { mv.refused = Some("a unit of ours is lost by the exchange"); self.refuse("a unit of ours is lost by the exchange"); mv.s1 = Some(s1); moves.push(mv); continue; }
            // PLAN 79.77: the position after our step met before on the line (a position of the line with the other side to move): the line comes round, the step is refused and the next best is asked
            let k1 = whole_key(self.g, &s1);
            if self.mem.round_of(&Visit { goal: self.key.clone(), facts: k1, proj: k1, mover: self.g.mover(&s1).map_or(u64::MAX, |r| r as u64), count: self.g.moves_before_draw(&s1), own_moves: (self.mem.depth() / 2) as u32 + 1 }).looped.is_some() { mv.refused = Some("the memory says a loop: the position after our step was met before on the line"); self.refuse("the memory says a loop: the position after our step was met before on the line"); mv.s1 = Some(s1); moves.push(mv); continue; }
            let edge_ours = super::change_of(self.g, self.board, &state, &s1);
            let mut why: Option<&'static str> = None;
            let mut reps: Vec<ReplyN<G::State>> = vec![];
            for r in replies {
                let rname = self.g.move_name(&s1, &r);
                let s2 = self.g.apply(&s1, &r);
                if let Some(o) = self.g.outcome(&s2) {
                    let ours = self.won_by_us(&o);
                    if !ours { why = Some("the rules end it without our win"); }
                    reps.push(ReplyN { name: rname, ended: Some(ours), node: None, looped: false, _s: std::marker::PhantomData });
                    continue;
                }
                let Some(sm2) = (if self.g.mover(&s2) == Some(side) { Some(s2.clone()) } else { self.g.pass(&s2) }) else { why = Some("the rules end it without our win"); reps.push(ReplyN { name: rname, ended: Some(false), node: None, looped: false, _s: std::marker::PhantomData }); continue };
                let key2 = whole_key(self.g, &sm2);
                let looped = key2 == self.root_key || self.mem.round_of(&Visit { goal: self.key.clone(), facts: key2, proj: key2, mover: self.g.mover(&sm2).map_or(u64::MAX, |x| x as u64), count: self.g.moves_before_draw(&sm2), own_moves: (self.mem.depth() / 2) as u32 + 1 }).looped.is_some();
                if looped { why = Some("the memory says a loop: the same facts met again on the line"); }
                let edge_theirs = super::change_of(self.g, self.board, &s1, &s2);
                let mut tr = trail.clone();
                tr.push((edge_ours.clone(), s1.clone()));
                tr.push((edge_theirs, s2.clone()));
                let child = self.make_node(sm2, own + 1, tr);
                reps.push(ReplyN { name: rname, ended: None, node: Some(child), looped, _s: std::marker::PhantomData });
            }
            if let Some(w) = why { mv.refused = Some(w); self.refuse(w); }
            mv.s1 = Some(s1);
            mv.replies = reps;
            moves.push(mv);
        }
        self.leave(n);
        self.nodes[n].moves = moves;
    }

    /// Whether the strategy from node `n` forces, within `j` own moves, a value below the target (or our win) against every reply; the best (lowest worst value) of the moves that do.
    fn solve(&mut self, n: usize, j: u32, target: &Value, m: &Measure) -> Option<std::rc::Rc<Sol>> {
        if let Some(r) = self.memo.get(&(n, j)) { return r.clone(); }
        if self.stats.expanded >= self.budget { self.spent = true; return None; }
        self.expand(n);
        let mut best: Option<std::rc::Rc<Sol>> = None;
        for mi in 0..self.nodes[n].moves.len() {
            if self.nodes[n].moves[mi].refused.is_some() { continue; }
            if self.nodes[n].moves[mi].win {
                let sol = std::rc::Rc::new(Sol { worst: Value::Floor, mv: mi, replies: vec![], vals: vec![], node: n });
                if best.as_ref().is_none_or(|b| sol.worst < b.worst) { best = Some(sol); }
                continue;
            }
            // slack: the own moves the game still allows after this one must cover the ones the strategy still plans
            if let Some(left) = self.nodes[n].moves[mi].left_after { if ((left as i64) + 1) / 2 < (j as i64 - 1) { self.refuse("slack is spent"); continue; } }
            let rn = self.nodes[n].moves[mi].replies.len();
            let mut worst = Value::Floor;
            let mut subs: Vec<Option<Box<Sol>>> = vec![];
            let mut vals: Vec<Value> = vec![];
            let mut ok = true;
            for ri in 0..rn {
                let (ended, child, looped) = { let r = &self.nodes[n].moves[mi].replies[ri]; (r.ended, r.node, r.looped) };
                if looped { ok = false; break; }
                if let Some(ours) = ended { if !ours { ok = false; break; } vals.push(Value::Floor); subs.push(None); continue; }
                let c = child.expect("a reply that does not end has a node");
                let (v, lower) = self.below(c, m, target);
                if lower {
                    if v > worst { worst = v.clone(); }
                    vals.push(v);
                    subs.push(None);
                    continue;
                }
                if j > 1 {
                    if let Some(sub) = self.solve(c, j - 1, target, m) {
                        if sub.worst > worst { worst = sub.worst.clone(); }
                        vals.push(v);
                        subs.push(Some(Box::new(Sol { worst: sub.worst.clone(), mv: sub.mv, replies: vec![], vals: vec![], node: sub.node })));
                        continue;
                    }
                }
                ok = false;
                break;
            }
            if !ok { continue; }
            let sol = std::rc::Rc::new(Sol { worst, mv: mi, replies: subs, vals, node: n });
            if best.as_ref().is_none_or(|b| sol.worst < b.worst) { best = Some(sol); }
        }
        self.memo.insert((n, j), best.clone());
        best
    }

    /// The strategy as a tree of names and values (read back from the solved nodes), each reply classed by the mirror.
    fn strat_of(&mut self, n: usize, j: u32, target: &Value, m: &Measure, sol: &Sol, classify: bool) -> Strat {
        let mv = &self.nodes[n].moves[sol.mv];
        let (step, name, keep, win) = ((mv.from, mv.to), mv.name.clone(), mv.keep, mv.win);
        let s1 = mv.s1.clone();
        let after = match (&s1, self.show) { (Some(s), Some(f)) => f(s), _ => String::new() };
        let mut reps: Vec<StratReply> = vec![];
        let nreps = self.nodes[n].moves[sol.mv].replies.len();
        let classes: HashMap<String, (Class, Vec<String>)> = match (&s1, classify, &self.nodes[n].goal) {
            (Some(s1), true, Some(goal)) if !win => {
                let (rs, _) = replies(self.g, self.board, s1, goal, &[], self.target_kind, self.judge);
                rs.into_iter().map(|r| (r.name.clone(), (r.class, r.labels.iter().map(|(l, w)| format!("kind {}: {} [{}]", l.kind(), l.word(), w)).collect()))).collect()
            }
            _ => HashMap::new(),
        };
        for ri in 0..nreps {
            let (rname, ended, child) = { let r = &self.nodes[n].moves[sol.mv].replies[ri]; (r.name.clone(), r.ended, r.node) };
            let (class, labels) = classes.get(&rname).map(|(c, l)| (Some(*c), l.clone())).unwrap_or((None, vec![]));
            let value = sol.vals.get(ri).cloned().unwrap_or(Value::Floor);
            let ended_txt = ended.map(|w| if w { "the rules declare our win".to_string() } else { "the rules end it without our win".to_string() });
            let mut next = None;
            if let (Some(c), Some(Some(sub))) = (child, sol.replies.get(ri)) {
                if let Some(full) = self.memo.get(&(c, j - 1)).and_then(|x| x.clone()) { let _ = sub; next = Some(Box::new(self.strat_of(c, j - 1, target, m, &full, classify))); }
            }
            let position = match (child, self.show) { (Some(c), Some(f)) => f(&self.nodes[c].state), _ => String::new() };
            reps.push(StratReply { name: rname, value, class, labels, ended: ended_txt, position, child, next });
        }
        Strat { step, name, keep, win, after, replies: reps, node: n, mv: sol.mv }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the drop

/// THE DROP of a goal at a position of ours (see the head). `state`: our move; `goal`: the goal that cannot be had whole; the memory is at the node of the position.
#[allow(clippy::too_many_arguments)]
pub fn drop_search<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, goal: &Goal, setup: &DropWith<G::State>, judge: &J, limits: Limits, mem: &mut WorkingMemory) -> Drop {
    let units: Vec<String> = { let kinds = g.kind_names(); let mut v: Vec<String> = g.cells(state).into_iter().map(|c| kinds[c.1 as usize].clone()).collect(); v.sort(); v };
    let tech = setup.technique.as_ref().filter(|t| t.goal_kind == setup.goal_kind && t.units == units);
    let depth = tech.map(|t| t.depth.min(setup.depth).max(1)).unwrap_or(setup.depth);
    let reader: Option<NodeReader<G::State>> = setup.reader.map(|r| r(state));
    // the memory's own state at the start (the drop leaves it as it found it)
    let depth_before = mem.depth();
    let mut gr = Graph { g, board, judge, side, limits, mem, key: setup.key.clone(), reader, plain_goal: goal.clone(), root_key: whole_key(g, state), target_kind: setup.target, show: setup.show, nodes: vec![], by_key: HashMap::new(), stats: DropStats::default(), budget: setup.nodes, spent: false, memo: HashMap::new() };
    let root = gr.make_node(state.clone(), 0, vec![]);
    gr.read_numbers(root);
    // the plain measure: the distance to the held picture where the maker names it (PLAN 79.77), else the parts unmet and the own moves needed (79.76)
    let measure = tech.map(|t| t.measure.clone()).unwrap_or_else(|| if gr.nodes[root].numbers.as_ref().is_some_and(|n| n.get("total").is_some()) { Measure::distance() } else { Measure::plain() });
    let now = gr.value_of(root, &measure);
    let silent = |gr: &Graph<G, J>, why: String| Drop::Silent { why, stats: gr.stats.clone() };
    let Value::At(now_t) = now.clone() else { let why = format!("the measure {} cannot be read at the position ({})", measure.term(), now.words()); return silent(&gr, why) };
    // THE TARGET: carried while the value is not below it
    let (target, carried) = match gr.mem.target_of(&setup.key).map(Value::At) { Some(t) if now >= t => (t, true), _ => (now.clone(), false) };
    let mut found: Option<(u32, std::rc::Rc<Sol>)> = None;
    for j in 1..=depth {
        gr.memo.clear();
        if let Some(sol) = gr.solve(root, j, &target, &measure) { found = Some((j, sol)); break; }
        if gr.spent { break; }
    }
    let Some((j, sol)) = found else {
        let why = if gr.spent { format!("the budget of {} positions was spent within {depth} own moves (measure {})", setup.budget_words(), measure.term()) } else { format!("no strategy of at most {depth} own moves brings {} below the target {} against every reply", measure.term(), target.words()) };
        return silent(&gr, why);
    };
    let strat = gr.strat_of(root, j, &target, &measure, &sol, true);
    let read = gr.nodes[root].shapes.clone();
    // the last position of the worst line: follow the reply of the greatest value to the end of the strategy
    let leaf = { let mut cur: &Strat = &strat; let mut leaf = None; loop { let worst = cur.replies.iter().filter(|r| r.child.is_some()).max_by(|a, b| a.value.cmp(&b.value)); match worst { Some(r) => { leaf = r.child; match &r.next { Some(nx) => cur = nx, None => break } } None => break } } leaf };
    let (last_read, last_position) = match leaf { Some(c) => { gr.analyse_node(c); (Some(gr.nodes[c].shapes.clone()), setup.show.map(|f| f(&gr.nodes[c].state)).unwrap_or_default()) } None => (None, String::new()) };
    let worst = sol.worst.clone();
    let first = strat.step;
    let name = strat.name.clone();
    gr.mem.set_target(&setup.key, target.tuple().unwrap_or(now_t));
    debug_assert_eq!(gr.mem.depth(), depth_before);
    Drop::Found(Box::new(Found { first, name, own_moves: j, target, carried, now, worst, strat, measure, technique: tech.is_some(), stats: gr.stats.clone(), read, last_read, last_position }))
}

impl<'a, S> DropWith<'a, S> { fn budget_words(&self) -> u64 { self.nodes } }

// ------------------------------------------------------------------------------------------------------------------------------ the miner's use of the same graph

/// ONE SAMPLE POSITION AS A GRAPH, READ ONCE AND ASKED OF MANY MEASURES (the miner of the sleep, `examples/drop_mine.rs`): the same nodes, moves and replies `drop_search` reads; for each measure, whether a drop exists within d at the position when the target is the measure's own value there.
pub struct Probe<'x, G: Game + Placed, J: Judge> { gr: Graph<'x, G, J>, root: usize }

/// What a probe says for one measure at one depth.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer { Drop(u32), None, Unreadable }

impl<'x, G: Game + Placed, J: Judge> Probe<'x, G, J> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(g: &'x G, board: &'x Static, judge: &'x J, side: Role, state: &G::State, goal: &Goal, reader: Option<NodeReader<'x, G::State>>, limits: Limits, mem: &'x mut WorkingMemory, nodes: u64) -> Probe<'x, G, J> {
        let mut gr = Graph { g, board, judge, side, limits, mem, key: "probe".into(), reader, plain_goal: goal.clone(), root_key: whole_key(g, state), target_kind: None, show: None, nodes: vec![], by_key: HashMap::new(), stats: DropStats::default(), budget: nodes, spent: false, memo: HashMap::new() };
        let root = gr.make_node(state.clone(), 0, vec![]);
        Probe { gr, root }
    }
    /// The atoms the root offers by name.
    pub fn atoms(&mut self) -> Vec<String> { self.gr.analyse_node(self.root); self.gr.nodes[self.root].numbers.as_ref().map(|n| n.names()).unwrap_or_default() }
    pub fn root_numbers(&self) -> Option<Numbers> { self.gr.nodes[self.root].numbers.clone() }
    /// The fewest own moves, up to `d`, of a drop of the measure with the target its value at the root; Answer::None where there is none (or the budget was spent: `spent()`).
    pub fn ask(&mut self, m: &Measure, d: u32) -> Answer {
        let now = self.gr.value_of(self.root, m);
        if now == Value::Unknown { return Answer::Unreadable; }
        for j in 1..=d {
            self.gr.memo.clear();
            if self.gr.solve(self.root, j, &now, m).is_some() { return Answer::Drop(j); }
            if self.gr.spent { break; }
        }
        Answer::None
    }
    pub fn spent(&self) -> bool { self.gr.spent }
    pub fn stats(&self) -> DropStats { self.gr.stats.clone() }
}

// ------------------------------------------------------------------------------------------------------------------------------ printing

fn pl(places: &[String], p: Place) -> &str { places[p as usize].as_str() }

/// A found drop as text: the strategy tree, each reply with its class and the value after it.
pub fn render_found(f: &Found, places: &[String]) -> String {
    let mut out = String::new();
    out.push_str(&format!("DROP FOUND: measure {}{}; value now {}; target {}{}; first step {} ({} -> {}); {} own move(s) at most; worst value after it {}\n", f.measure.term(), if f.technique { " (technique)" } else { " (plain)" }, f.now.words(), f.target.words(), if f.carried { " (CARRIED from an earlier position)" } else { " (fresh)" }, f.name, pl(places, f.first.0), pl(places, f.first.1), f.own_moves, f.worst.words()));
    out.push_str(&format!("  read: {} positions expanded of {} made, {} own candidates from the tree's means, {} keeping moves, refused {:?}\n", f.stats.expanded, f.stats.nodes, f.stats.own_candidates, f.stats.keeps, f.stats.refused));
    out.push_str(&format!("  READ SET (free of place): {} rows; at the last position of the worst line{}: {}\n", f.read.len(), if f.last_position.is_empty() { String::new() } else { format!(" ({})", f.last_position) }, match &f.last_read { Some(l) if *l == f.read => "the SAME read set (the drop ends with the same picture one place on: it can be made again)".to_string(), Some(l) => format!("a different read set ({} rows)", l.len()), None => "no last position (the line ends by the rules)".to_string() }));
    render_strat(&f.strat, places, 1, &mut out);
    out
}

fn render_strat(s: &Strat, places: &[String], ind: usize, out: &mut String) {
    let pad = "  ".repeat(ind);
    out.push_str(&format!("{pad}OUR STEP {} ({} -> {}){}{}{}\n", s.name, pl(places, s.step.0), pl(places, s.step.1), if s.keep { "  [a keeping move]" } else { "  [a step of the tree's means]" }, if s.win { "  -> the rules declare our win" } else { "" }, if s.after.is_empty() { String::new() } else { format!("  position after: {}", s.after) }));
    for r in &s.replies {
        let cl = r.class.map(|c| c.word()).unwrap_or("not classed");
        out.push_str(&format!("{pad}  REPLY {} -- {}{}; value after {}{}{}\n", r.name, cl, if r.labels.is_empty() { String::new() } else { format!(" [{}]", r.labels.join("; ")) }, r.value.words(), r.ended.as_ref().map(|e| format!("; {e}")).unwrap_or_default(), if r.position.is_empty() { String::new() } else { format!("; position {}", r.position) }));
        if let Some(n) = &r.next { render_strat(n, places, ind + 2, out); }
    }
}
