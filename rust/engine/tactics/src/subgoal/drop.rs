//! PLAN 79.76, THE TYPES OF A STRETCH THAT ENDS NEARER (the technique rule of October on the one tree). PLAN 79.78: this file holds the TYPES (numbers, values, measures, techniques, the strategy and the verdict) and the print of a strategy; THE SEARCH is `stretch.rs`, in the arena's one heap (SYSTEM_SPEC 11 blocks "A technique is a stretch of moves that ends nearer the goal though it may stand still between" and "The search for a stretch that ends nearer is in the one heap and can be left for a better line", with "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 83, 85, 86, 35; piece: tactical reasoner, layer 4).
//! Game-free: it names no object of a game; a number is a name a maker gave it, a measure is a composition of such names. It keeps no heap, no table and no history: the search is the arena's, a node of a strategy is a node of the memory's tree of changes (`step`, `back`), the loop is asked of the memory's `round_of`, the target is the memory's (`target_of`, `set_target`), a keeping move is asked of the memory's `would_mark`.
//!
//! WHAT A DROP IS (October, plans 73.5 and 73.5b; `Ideas.Forced.forced_by_measure` of the Lean tree, proved: a frame S with a measure mu such that from every position of S we force, within k moves, the goal or a position of S with lower mu, forces the goal from every position of S within k * (mu p + 1) moves). A goal that cannot be had whole within the own moves allowed is not no: it asks for a DROP, a strategy of ours of at most d
//! own moves, against EVERY legal reply, after which the measure is strictly lower than the TARGET (or the rules declare our win). THE OBLIGATION of a technique on a class is an instance of the premise `hprog` of `forced_by_measure` (its `Reach` over ours, theirs, the goal, the frame and the measure); it is checked on a sample by the miner and NOT proved; to prove it one would have to show
//! that for every position of the class a drop exists, and that the measure is a well-founded order (here: natural numbers, tuples compared lexicographically).
//!
//! INTERFACE.
//!   `Numbers { unmet, parts, own_needed, maker }`   what a goal's formula and its maker hold as numbers, read and not chosen: the parts unmet and the parts in all (`cs_rep::working::parts_count`, by the form), the own moves needed (None at a position of a stretch: that is a whole analysis of its own and the heap makes none there), what the maker says it read (`maker`, named numbers).
//!   `Value { Floor, At(Vec<i64>), Unknown }`        a measure's value at a position, compared as an order (Floor below every number, Unknown above).
//!   `Measure { op, atoms }`                         a composition of Numbers by October's three combinators (sum, product, lexicographic tuple), written as a TERM (a text `(lex unmet parts)`; layer 0 has no arithmetic term, only logic: said), parsed, compared as an order. `Measure::plain()` is (lex unmet); `Measure::distance()` is (lex total ours).
//!   `Technique { goal_kind, units, measure, depth, standing }`   a statement read from a file under artifacts (`Technique::read`); never from the real store; keyed by the goal's kind and the kinds of the units on the board (the stand-in key).
//!   `Read { Goal { goal, maker, steps } | Floor | Unknown }`, `NodeReader`   what a maker reads at a position (its goal there, the numbers it names, the first steps toward the picture).
//!   `Found { first, name, own_moves, target, carried, now, worst, strat, picture, .. }` | `Drop::Silent { why, stats }`   what `analyse` gives back for a root asked for a stretch (stretch.rs: the search, its interface and its refusals).
//!   THE TARGET is the best value kept in the memory for the ROOT (`target_of(key)`) and is carried until got below: where the value now is not below it, it stays; where it is, it is the value now.
use super::replies::Class;
use super::Goal;
use cs_game::placed::Place;
use cs_rep::serde_json::{json, Value as Json};
use std::collections::BTreeMap;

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
    /// The plain measure: the parts unmet. (79.78: the own moves needed are a whole analysis of a position, which a position of a stretch does not have.)
    pub fn plain() -> Measure { Measure { op: Op::Lex, atoms: vec!["unmet".into()] } }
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

// ------------------------------------------------------------------------------------------------------------------------------ what a maker reads at a position

/// What a maker reads at a position for the stretch: the goal there (the means) and the numbers it names, or nothing it could read.
pub enum Read { Goal { goal: Goal, maker: Vec<(String, i64)>, /** PLAN 79.77: the first steps of the units toward the stops of the picture's assignment (legal now): our moves that bring the distance down, beside the tree's means and the keeping moves */ steps: Vec<(Place, Place)> }, /** the position is where the goal can be had (the rules' end): the lowest value */ Floor, Unknown }

/// The maker's reading of a position, made once for a picture (it may carry what the maker read at the root).
pub type NodeReader<'a, S> = Box<dyn Fn(&mut cs_rep::working::WorkingMemory, &S) -> Read + 'a>;

// ------------------------------------------------------------------------------------------------------------------------------ the answer

/// One reply of the other side in a strategy.
#[derive(Debug, Clone)]
pub struct StratReply { pub name: String, pub value: Value, pub class: Option<Class>, pub labels: Vec<String>, pub ended: Option<String>, pub position: String, pub child: Option<usize>, pub next: Option<Box<Strat>>, /** PLAN 79.96: the reply was not opened: this line standing after our step answers it (the name of its step) */ pub answered: Option<String>, /** PLAN 79.99 (the print): the weight of the line this reply stands on, and the counts of legal replies it was divided by along the line from the root ("weight 1/1 x 1/3"); made by `stretch::weight_below`, read by no decision */ pub weight: f64, pub divided: Vec<usize> }

/// A strategy of ours: our step, and against each legal reply the value after it, or our next step.
#[derive(Debug, Clone)]
pub struct Strat { pub step: (Place, Place), pub name: String, pub keep: bool, pub win: bool, pub after: String, pub replies: Vec<StratReply>, pub node: usize, pub mv: usize }

#[derive(Debug, Clone, Default)]
pub struct DropStats { pub expanded: u64, pub nodes: u64, pub moves_seen: u64, pub refused: BTreeMap<String, u64>, pub own_candidates: u64, pub keeps: u64, /** the budget of positions was spent before the search ended */ pub spent: bool, /** PLAN 79.94: no stretch was settled and a line was left unread by a limit of own moves or of positions: the verdict is unread, not refuted */ pub limit: bool, /** PLAN 79.94: the own moves the stretch was asked to read to */ pub read_to: u32, /** PLAN 79.96 (C), gathered and not used: for the steps read with one own move left after them, the replies, those answered by a line standing, the defences opened and those that broke the step */ pub replies: u64, pub replies_answered: u64, pub defences_opened: u64, pub defences_broke: u64, /** PLAN 79.98 (SYSTEM_SPEC 11 "Progress is a rank on the goal ...", (b); ledger row 103), THE ROWS OF PROGRESS, gathered and read by no decision: over the positions of the stretch that were read (each after a step of ours and the reply), those whose count of lacks fell against the parent's position and those whose count did not fall, and of each how many lie in the strategy of a settled stretch (under a proven goal) */ pub progress_fell: u64, pub progress_fell_proven: u64, pub progress_not_fell: u64, pub progress_not_fell_proven: u64, /** PLAN 79.99 (SYSTEM_SPEC 11 "The weight of a line ..."; ledger row 104), THE ROWS OF CALIBRATION OF THE WEIGHT, gathered and read by no decision: the positions the maker read, by halvings of the weight of their line (row 0: weight 1; row n: from 2^-n up to under 2^-(n-1); the last row every lighter one), and of them those under the settled strategy of a proven goal */ pub weight_read: [u64; crate::limits::WEIGHT_ROWS], pub weight_proven: [u64; crate::limits::WEIGHT_ROWS], /** PLAN 79.102 (SYSTEM_SPEC 11 "Every functional piece of a decision gives a standard output ..."; ledger row 106), THE FIRST STEPS THE STRETCH MET at the root of each picture, each with what became of it and, where it settled, its strategy (the searcher asks the worth of the end of its worst line); made only where `Limits::record` is on, read by no decision */ pub tried: Vec<(super::record::Tried, Option<Strat>)> , /** PLAN 79.103 (gathered with the record switch): the key of every position of the stretch that was expanded (the count of positions one reading opened, and which of them more than one reading of a decision opened; read by no decision) */ pub opened_keys: Vec<u64> }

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
    /// PLAN 79.78: the picture the settled stretch is toward (the name of its place) and how many of the root's pictures were opened before it settled
    pub picture: String,
    pub pictures_opened: usize,
    /// PLAN 79.86: for a stretch for a root of gain, the LEAST gain over the replies (what our steps took less what the replies took from us, in the given worths); None for every other stretch
    pub gain: Option<i64>,
    /// PLAN 79.100 (1), (f): every stretch settled at the root that the choice compared (`order_key`), best first, the chosen one marked; empty where the stretch is forced (the first settled is the proof)
    pub compared: Vec<Compared>,
    /// PLAN 79.103: for a stretch for a gain read with its settled first steps kept (`Limits::settled_kept`): EVERY first step that settled, best first (the greater net, then the fewer own moves, then the rules' order), each with the net its worst line keeps and its strategy; the first is `first`. Empty otherwise.
    pub settled: Vec<SettledFirst>,
}

/// PLAN 79.103: one first step the stretch settled, as the searcher by bounds reads it: the step, the net its worst line keeps against every reply in the given worths (None: the rules end the game with our win), the own moves of its strategy, the strategy (the line to the worst state) and the picture it is toward.
#[derive(Debug, Clone)]
pub struct SettledFirst { pub first: (Place, Place), pub name: String, pub net: Option<i64>, pub own_moves: u32, pub strat: Strat, pub picture: String }

/// PLAN 79.100 (f): one settled stretch of the comparison: its first step and the picture it is toward, its own moves, its worst value, the place of its first step in the rules' order, and whether it is the one chosen.
#[derive(Debug, Clone)]
pub struct Compared { pub first: (Place, Place), pub name: String, pub picture: String, pub own_moves: u32, pub worst: Value, pub rules: usize, pub chosen: bool }

#[derive(Debug, Clone)]
pub enum Drop { Found(Box<Found>), Silent { why: String, stats: DropStats } }

impl Drop {
    pub fn why(&self) -> Option<&str> { if let Drop::Silent { why, .. } = self { Some(why) } else { None } }
}

// ------------------------------------------------------------------------------------------------------------------------------ printing

fn pl(places: &[String], p: Place) -> &str { places[p as usize].as_str() }

/// A found drop as text: the strategy tree, each reply with its class and the value after it.
pub fn render_found(f: &Found, places: &[String]) -> String {
    let mut out = String::new();
    out.push_str(&format!("DROP FOUND: measure {}{}; value now {}; target {}{}; first step {} ({} -> {}); {} own move(s) at most; worst value after it {}\n", f.measure.term(), if f.technique { " (technique)" } else { " (plain)" }, f.now.words(), f.target.words(), if f.carried { " (CARRIED from an earlier position)" } else { " (fresh)" }, f.name, pl(places, f.first.0), pl(places, f.first.1), f.own_moves, f.worst.words()));
    out.push_str(&format!("  read: {} positions expanded of {} made, {} own candidates from the tree's means, {} keeping moves, refused {:?}\n", f.stats.expanded, f.stats.nodes, f.stats.own_candidates, f.stats.keeps, f.stats.refused));
    out.push_str(&format!("  READ SET (free of place): {} rows; at the last position of the worst line{}: {}\n", f.read.len(), if f.last_position.is_empty() { String::new() } else { format!(" ({})", f.last_position) }, match &f.last_read { Some(l) if *l == f.read => "the SAME read set (the drop ends with the same picture one place on: it can be made again)".to_string(), Some(l) => format!("a different read set ({} rows)", l.len()), None => "no last position (the line ends by the rules)".to_string() }));
    if !f.compared.is_empty() {
        out.push_str(&format!("  STRETCHES COMPARED ({} settled; the order is the lower worst value, then the fewer own moves, then the earlier step in the rules' moves; * marks the one chosen):\n", f.compared.len()));
        for c in &f.compared { out.push_str(&format!("    {} {} ({} -> {}) toward {}: worst value {}, {} own move(s), place {} in the rules' moves\n", if c.chosen { "*" } else { " " }, c.name, pl(places, c.first.0), pl(places, c.first.1), c.picture, c.worst.words(), c.own_moves, c.rules)); }
    }
    render_strat(&f.strat, places, 1, &mut out);
    out
}

/// PLAN 79.99 (the print): the weight of a line and what it was divided by, "weight 1/1 x 1/3 = 0.333" (one factor for each reply of the other side along the line from the root; a forced reply is 1/1). Words only; no decision reads it.
pub fn weight_words(weight: f64, divided: &[usize]) -> String {
    let parts: Vec<String> = divided.iter().map(|n| format!("1/{n}")).collect();
    format!("weight {} = {:.4}", if parts.is_empty() { "1".to_string() } else { parts.join(" x ") }, weight)
}

fn render_strat(s: &Strat, places: &[String], ind: usize, out: &mut String) {
    let pad = "  ".repeat(ind);
    out.push_str(&format!("{pad}OUR STEP {} ({} -> {}){}{}{}\n", s.name, pl(places, s.step.0), pl(places, s.step.1), if s.keep { "  [a keeping move]" } else { "  [a step of the tree's means]" }, if s.win { "  -> the rules declare our win" } else { "" }, if s.after.is_empty() { String::new() } else { format!("  position after: {}", s.after) }));
    for r in &s.replies {
        let cl = r.class.map(|c| c.word()).unwrap_or("not classed");
        out.push_str(&format!("{pad}  REPLY {} -- {}{}; value after {}{}{}{}; {}\n", r.name, cl, if r.labels.is_empty() { String::new() } else { format!(" [{}]", r.labels.join("; ")) }, r.value.words(), r.ended.as_ref().map(|e| format!("; {e}")).unwrap_or_default(), if r.position.is_empty() { String::new() } else { format!("; position {}", r.position) }, r.answered.as_ref().map(|a| format!("; answered by the line standing: {a}")).unwrap_or_default(), weight_words(r.weight, &r.divided)));
        if let Some(n) = &r.next { render_strat(n, places, ind + 2, out); }
    }
}
