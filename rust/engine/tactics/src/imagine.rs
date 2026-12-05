//! PLAN 79.66 PART C, LAYER 4: THE PLAIN IMAGINING (SYSTEM_SPEC 11 block "A first plain imagining, as a stand-in", (iii) and (iv); ledger rows 66, 65; piece: the means-ends reading over frames, making the needs that arrival and the wake's door read).
//!
//! THIS IS A STAND-IN. Kaveh 2026-12-01: "go with the former; fix the imagining design later." It is the simplest thing that makes needs, so that the loop from a frame to a move can be closed and measured. It supposes no unit that is not on the board, no exchange that clears a row and no frame built from two
//! others; one unit moves; nothing chooses among the frames but the order they are given in and a budget; the design of the imagining proper comes later and nothing here binds it. Game-free: it names no object of a game, no relation of one: a row is a literal of layer 1's language, the rows that stand for a unit
//! are those of layer 1's `unit` relation (`cs_rep::fact::UNIT`: the graph's own mark of a unit's standing, so the caller's file need not say which), and the geometric rows of a form are layer 4's `form::STEP` and `form::EDGE`.
//!
//! INTERFACE (written before the body).
//!   `FrameGiven { id, pattern, standing, rises, first }`   one frame as the caller's file states it: a form's pattern (a list of literals over placeholders, `?us`, `?them` for the sides and `?p0`... for places), its standing (layer 1's `Standing`), its outcome as an amount and the plies it needs
//!                                                          (`need::Rises`), and the two placeholders of its first move. `FrameFile::from_json` reads a list of them, or an object `{"bare": <a position text>, "frames": [...]}` (the `bare` position is what `form::symmetries` needs and is the caller's;
//!                                                          the engine holds no frame and names no position).
//!   `Kit::new(board, names, symmetries)`                    what is made once for a game and a set of frames: the geometric rows of the board for each hand symmetry and each owner. Built by the caller, held across decisions.
//!   `imagine(&Imagining) -> Imagined`                       takes the game, the board, the position, the side to move, the frames given (in their order), the kit, a BUDGET (matcher steps, across all the frames) and a DEADLINE (the caller's clock, or none): a cut by either is a gap and is said, with the frames not reached. For each frame and each hand symmetry, the frame's UNIT
//!                                                          ROWS (with the tempo and the `differ` rows) are bound against the position (at most `BINDINGS` bindings a matcher call: the number the harness of 79.64 used, a fuse and not a verdict). A frame whose unit rows do not bind is not supposed. The geometric rows are then read with every unit where it stands;
//!                                                          where they do not fit, one unit of the asker is left open in turn: the geometric rows that name it are the need's to meet (left out of the need and kept in `dropped`), the others must fit as they stand (else that unit is not the one that moves).
//!                                                          For each binding the other rows are read: a relation row or an absent row (a negated row) that holds is MET; one that does not is UNMET. A frame with every row met is not a need: it HOLDS NOW (`Holds`, with the first move its two placeholders name, where
//!                                                          that is a legal move, and whether the form's absent part is true at the position). Otherwise a need is made for each unit of the asker whose place a row that does not hold names: that unit's place is the OPEN place (a placeholder), every row that names it goes to the unmet rows
//!                                                          (it must hold where the unit ends), the geometric rows that name it are dropped and kept in `dropped` (the graph has no such relation; arrival's binding is read against them afterwards), the unit row of the moving unit is an unmet row too. A need with no unit of the asker among the rows that fail has its
//!                                                          unmet rows as they stand. A need whose unmet rows already bind together with another assignment is not a need (said in `Imagined::elsewhere`). Needs come back in the order of the frames, the bindings in the order the matcher found them; a need made twice is kept once.
//!                                                          The need carries the frame's id, standing and outcome (`Need::frame`, `served.standing`, `rises`); the rows that say something is absent are read as they stand at the position (`Made::absent_now`) and again where a way ends (`Made::absent_after`).
//!   `Imagined { made, holds, steps, cut, unread, elsewhere, absent_false, unbound }`    the answer and its counts.
//!   Called by: the wake's door (cs_decision::need_door), the print script of 79.66 and its tests. Nothing reads a need to decide a value: an order of moves (rule 7).
use crate::arrival::Way;
use crate::form::{self, Form, Symmetries, EDGE, STEP, TEMPO};
use crate::need::{Need, Rises};
use cs_game::graph::Static;
use cs_game::placed::Placed;
use cs_game::{Fact, Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::lemma::{Arg, Lit, LitJson};
use cs_rep::matcher::{bindings_fused, Binding, FactIndex};
use cs_rep::names::Names;
use cs_rep::serde_json::Value;
use cs_rep::statement::{Holder, Says, Standing, Statement};
use std::collections::{BTreeSet, HashMap, HashSet};

/// The most bindings a matcher call returns: the number the harness of 79.64 used (a fuse, not a verdict).
pub const BINDINGS: usize = 64;

/// One frame as the caller's file states it (see the header).
#[derive(Debug, Clone)]
pub struct FrameGiven { pub id: String, pub pattern: Vec<Lit>, pub standing: Standing, pub rises: Option<Rises>, pub first: Option<(String, String)> }

/// The caller's file: the frames, and the position `form::symmetries` is asked about (a text of the game's own, the caller's).
#[derive(Debug, Clone)]
pub struct FrameFile { pub bare: Option<String>, pub frames: Vec<FrameGiven> }

impl FrameGiven {
    pub fn from_json(v: &Value) -> Result<FrameGiven, String> {
        let id = v.get("id").and_then(|x| x.as_str()).ok_or("a frame has an id")?.to_string();
        let pattern = v.get("pattern").and_then(|x| x.as_array()).ok_or("a frame has a pattern")?.iter().map(Lit::from_json).collect::<Result<Vec<_>, _>>()?;
        let standing = match v.get("standing") { Some(s) if !s.is_null() => Standing::from_json(s)?, _ => Standing::Fact };
        let (rises, first) = match v.get("outcome") {
            Some(o) if !o.is_null() => (
                Some(Rises { amount: o.get("amount").and_then(|x| x.as_f64()).ok_or("an outcome has an amount")?, plies: o.get("plies").and_then(|x| x.as_i64()).ok_or("an outcome has plies")? as i32 }),
                o.get("first").and_then(|f| f.as_array()).and_then(|f| Some((f.first()?.as_str()?.to_string(), f.get(1)?.as_str()?.to_string()))),
            ),
            _ => (None, None),
        };
        Ok(FrameGiven { id, pattern, standing, rises, first })
    }
}

impl FrameFile {
    pub fn from_json(v: &Value) -> Result<FrameFile, String> {
        let (bare, list) = match v {
            Value::Array(a) => (None, a),
            Value::Object(_) => (v.get("bare").and_then(|x| x.as_str()).map(|s| s.to_string()), v.get("frames").and_then(|x| x.as_array()).ok_or("a frame file has frames")?),
            _ => return Err("a frame file is a list or an object".into()),
        };
        Ok(FrameFile { bare, frames: list.iter().map(FrameGiven::from_json).collect::<Result<Vec<_>, _>>()? })
    }
    pub fn from_text(t: &str) -> Result<FrameFile, String> { FrameFile::from_json(&cs_rep::serde_json::from_str::<Value>(t).map_err(|e| e.to_string())?) }
}

/// What is made once for a game and its frames: the geometric rows of the board for each owner (first side or not) and each hand symmetry.
#[derive(Debug, Clone)]
pub struct Kit { pub sym: Symmetries, rows: HashMap<(bool, usize), Vec<Fact>> }

impl Kit {
    pub fn new(board: &cs_rep::graph::Board, names: &Names, sym: Symmetries) -> Kit {
        let mut rows = HashMap::new();
        for first in [true, false] { for h in 0..sym.hand.len() { rows.insert((first, h), form::board_rows(board, names, first, &sym, &sym.hand[h])); } }
        Kit { sym, rows }
    }
}

/// What `imagine` is asked (see the header).
pub struct Imagining<'a, G: Game + Placed> {
    pub game: &'a G,
    pub board: &'a Static,
    pub names: &'a Names,
    pub state: &'a G::State,
    pub side: Role,
    pub frames: &'a [FrameGiven],
    pub kit: &'a Kit,
    /// matcher steps in all, across the frames
    pub budget: u64,
    /// the clock the caller keeps: past it the imagining stops where it is (a cut, said in `Imagined::cut` with the frames not reached); None: no clock, only the steps
    pub deadline: Option<std::time::Instant>,
}

/// A need the imagining made, with what it was made from.
#[derive(Debug, Clone)]
pub struct Made {
    pub need: Need,
    pub frame: String,
    /// the binding of the frame's unit rows (and the rows that bound with them)
    pub binding: Binding,
    /// the placeholder left open for the moving unit, and the unit's kind (None: the unmet rows are as they stand)
    pub moving: Option<(String, String)>,
    /// the geometric rows that name the open place, left out of the need (the graph has no such relation)
    pub dropped: Vec<Lit>,
    /// whether the form's absent part is true at the position
    pub absent_now: bool,
    form: Form,
}

/// A frame that binds whole at the position.
#[derive(Debug, Clone)]
pub struct Holds { pub frame: String, pub binding: Binding, pub first: Option<String>, pub absent_ok: bool }

#[derive(Debug, Clone, Default)]
pub struct Imagined {
    pub made: Vec<Made>,
    pub holds: Vec<Holds>,
    /// matcher steps spent
    pub steps: u64,
    /// the budget cut the reading
    pub cut: bool,
    /// the ids of the frames the budget did not reach
    pub unread: Vec<String>,
    /// bindings whose unmet rows already bind together with another assignment (the frame holds there: not a need)
    pub elsewhere: usize,
    /// bindings where every row holds but the form's absent part does not (the frame does not stand)
    pub absent_false: usize,
    /// frames whose unit rows did not bind at all (not supposed)
    pub unbound: usize,
}

fn anon(v: &str) -> bool { v.starts_with('_') }

fn inst(l: &Lit, b: &Binding) -> Lit {
    Lit { neg: l.neg, relation: l.relation.clone(), args: l.args.iter().map(|a| match a { Arg::Var(v) => b.get(v).map(|t| Arg::Const(t.clone())).unwrap_or_else(|| a.clone()), c => c.clone() }).collect() }
}

/// The placeholders of a literal that are not anonymous.
fn vars_of(l: &Lit) -> Vec<String> { let mut out = vec![]; for a in &l.args { if let Arg::Var(v) = a { if !anon(v.text()) && !out.iter().any(|o| v == o) { out.push(v.to_string()); } } } out }

fn mentions(l: &Lit, var: &str) -> bool { l.args.iter().any(|a| matches!(a, Arg::Var(v) if v == var)) }

fn is_static(l: &Lit) -> bool { l.relation == STEP || l.relation == EDGE }

fn is_context(l: &Lit) -> bool { l.relation == TEMPO || l.is_differ() }

fn words(l: &Lit) -> String { format!("{}{}({})", if l.neg { "not " } else { "" }, l.relation, l.args.iter().map(|a| a.text()).collect::<Vec<_>>().join(" ")) }

struct Bag<'a> { idx: &'a FactIndex, steps: u64, budget: u64 }

impl Bag<'_> {
    fn left(&self) -> u64 { self.budget.saturating_sub(self.steps) }
    fn out(&self) -> bool { self.steps >= self.budget }
    fn bind(&mut self, body: &[Lit], limit: usize) -> (Vec<Binding>, bool) { self.bind_from(body, &Binding::new(), limit) }
    fn bind_from(&mut self, body: &[Lit], init: &Binding, limit: usize) -> (Vec<Binding>, bool) {
        let mut s = 0u64;
        let r = bindings_fused(body, init, self.idx, limit, &mut s, self.left().max(1));
        self.steps = self.steps.saturating_add(s);
        r
    }
    /// Whether one literal holds as it stands (a negated one: no row unifies).
    fn holds(&mut self, l: &Lit) -> bool { !self.bind(std::slice::from_ref(l), 1).0.is_empty() }
}

impl Made {
    /// Whether the form's absent part is true where the way ends: the position after the way's moves (the other side passing between them), the open place bound as the way says. None: the way does not replay.
    pub fn absent_after<G: Game + Placed>(&self, game: &G, board: &Static, state: &G::State, side: Role, way: &Way) -> Option<bool> {
        let mut s = state.clone();
        for n in &way.moves {
            if game.mover(&s) != Some(side) { s = game.pass(&s)?; }
            let m = game.find_move(&s, n)?;
            s = game.apply(&s, &m);
        }
        let mut rows: Vec<Fact> = crate::frames::facts_of(game, board, &s);
        rows.push(Fact::of_texts(TEMPO, vec![game.roles()[side].clone()]));
        let mut b = self.binding.clone();
        for (k, v) in &way.binding { b.insert(cs_base::logic::Sym::of(k), cs_base::logic::Sym::of(v)); }
        Some(self.form.absent_ok(&rows, &b, &game.roles()[side]))
    }

    /// The geometric rows the need left out, as they stand for a way's binding: whether each still holds between the places the way ends on (read against the board's own steps, which the kit's rows give).
    pub fn dropped_hold(&self, kit: &Kit, owner_first: bool, way: &Way) -> bool {
        let mut b = self.binding.clone();
        for (k, v) in &way.binding { b.insert(cs_base::logic::Sym::of(k), cs_base::logic::Sym::of(v)); }
        (0..kit.sym.hand.len()).any(|h| {
            let idx = FactIndex::new(&kit.rows[&(owner_first, h)]);
            self.dropped.iter().all(|l| { let g = inst(l, &b); let mut s = 0u64; !bindings_fused(&[g], &Binding::new(), &idx, 1, &mut s, u64::MAX).0.is_empty() })
        })
    }
}

/// Why a way does not stand where it ends (PLAN 79.66 addendum, the coordinator's rule): the way does not replay, a geometric row the need left out does not hold at the place reached, the form's absent part is false there, or the landing has a price.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WayFail { Replay, LeftOut, Absent, Price }

impl WayFail {
    pub fn word(&self) -> &'static str { match self { WayFail::Replay => "replay", WayFail::LeftOut => "left_out", WayFail::Absent => "absent", WayFail::Price => "price" } }
}

impl Made {
    /// WHERE THE WAY ENDS, the frame still stands: the rows the need left out hold at the binding the way reached, the form's absent part is true there, and the price of the landing is nought. Ok, or the first of these that fails (in that order).
    #[allow(clippy::too_many_arguments)]
    pub fn way_check<G: Game + Placed>(&self, game: &G, board: &Static, state: &G::State, side: Role, kit: &Kit, way: &Way) -> Result<(), WayFail> {
        if !self.dropped_hold(kit, side == 0, way) { return Err(WayFail::LeftOut); }
        match self.absent_after(game, board, state, side, way) { None => return Err(WayFail::Replay), Some(false) => return Err(WayFail::Absent), Some(true) => {} }
        if way.price != 0 { return Err(WayFail::Price); }
        Ok(())
    }
}

/// The units of the asker in a frame: the placeholder of the place of each positive unit row whose owner is the asker, and the unit's kind as the binding says it.
fn asker_units(f: &FrameGiven, b: &Binding, me: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = vec![];
    for l in f.pattern.iter().filter(|l| !l.neg && l.relation == UNIT) {
        let (owner, kind, place) = (l.args.first(), l.args.get(1), l.args.get(2));
        let owner_text = match owner { Some(Arg::Var(v)) => b.get(*v).map(|s| s.to_string()), Some(Arg::Const(c)) => Some(c.to_string()), None => None };
        if owner_text.as_deref() != Some(me) { continue; }
        let (Some(Arg::Var(x)), Some(Arg::Const(k)) | Some(Arg::Var(k))) = (place, kind) else { continue };
        let kind_text = if matches!(kind, Some(Arg::Var(_))) { b.get(*k).map(|s| s.to_string()).unwrap_or_default() } else { k.to_string() };
        if !out.iter().any(|(v, _)| x == v) { out.push((x.to_string(), kind_text)); }
    }
    out
}

/// THE PLAIN IMAGINING, one frame at a time: what `imagine` is made of, for a caller that reads each frame's needs before it supposes the next (the door: the clock is spent in the order of the frames, so a frame given early is served first). The position's rows and their indexes are made once.
pub struct Session<'a, G: Game + Placed> {
    a: &'a Imagining<'a, G>,
    me: String,
    legal: Vec<G::Move>,
    idxs: Vec<FactIndex>,
    seen: HashSet<String>,
    steps: u64,
    /// what has been made so far (`Imagined::steps` is kept up to date)
    pub out: Imagined,
}

impl<'a, G: Game + Placed> Session<'a, G> {
    /// None when the side given is not the side to move (nothing is supposed).
    pub fn new(a: &'a Imagining<'a, G>) -> Option<Session<'a, G>> {
        let g = a.game;
        if g.mover(a.state) != Some(a.side) { return None; }
        let me = g.roles()[a.side].clone();
        let mut base: Vec<Fact> = crate::frames::facts_of(g, a.board, a.state);
        base.push(Fact::of_texts(TEMPO, vec![me.clone()]));
        let legal = g.moves(a.state);
        // one index for each hand symmetry (the geometric rows differ), built once for the position
        let idxs: Vec<FactIndex> = (0..a.kit.sym.hand.len()).map(|h| { let mut rows = base.clone(); rows.extend(a.kit.rows[&(a.side == 0, h)].iter().cloned()); FactIndex::new(&rows) }).collect();
        Some(Session { a, me, legal, idxs, seen: HashSet::new(), steps: 0, out: Imagined::default() })
    }

    /// Whether the step budget or the clock is spent.
    pub fn spent(&self) -> bool { self.steps >= self.a.budget || self.a.deadline.is_some_and(|d| std::time::Instant::now() >= d) }

    /// Suppose one frame at the position (see the header of the file): its needs and the frames that hold now are added to `out`.
    pub fn frame(&mut self, f: &FrameGiven) {
        let a = self.a;
        let pass1: Vec<Lit> = f.pattern.iter().filter(|l| !l.neg && (l.relation == UNIT || is_context(l))).cloned().collect();
        let statics: Vec<Lit> = f.pattern.iter().filter(|l| is_static(l)).cloned().collect();
        if !f.pattern.iter().any(|l| !l.neg && l.relation == UNIT) { self.out.unbound += 1; return; }
        let mut any_bound = false;
        for h in 0..self.idxs.len() {
            let idx = &self.idxs[h];
            let mut bag = Bag { idx, steps: self.steps, budget: a.budget };
            let (bs, cut) = bag.bind(&pass1, BINDINGS);
            self.steps = bag.steps;
            if cut || bag.out() { self.out.cut = true; }
            if !bs.is_empty() { any_bound = true; }
            for ub in bs {
                if a.deadline.is_some_and(|d| std::time::Instant::now() >= d) { self.out.cut = true; break; }
                let mut bag = Bag { idx, steps: self.steps, budget: a.budget };
                // the geometric rows (the frame's own steps and edges) are read with every unit where it stands
                let (fits, _) = bag.bind_from(&statics, &ub, BINDINGS);
                if !fits.is_empty() {
                    for b in fits { made_for(a, f, &b, &self.me, &self.legal, &mut bag, &mut self.seen, &mut self.out, None); }
                } else if !statics.is_empty() {
                    // the geometry does not fit as the units stand: leave the place of one unit of the asker open; the geometric rows that name it are the need's to meet, the others must hold as they stand
                    for (x, kind) in asker_units(f, &ub, &self.me) {
                        let others: Vec<Lit> = statics.iter().filter(|l| !mentions(l, &x)).cloned().collect();
                        let (fits, _) = bag.bind_from(&others, &ub, BINDINGS);
                        for b in fits { made_for(a, f, &b, &self.me, &self.legal, &mut bag, &mut self.seen, &mut self.out, Some((x.clone(), kind.clone()))); }
                    }
                }
                self.steps = bag.steps;
            }
        }
        if !any_bound { self.out.unbound += 1; }
        self.out.steps = self.steps;
    }
}

/// THE PLAIN IMAGINING (see the header): every frame given, in order, until the budget or the clock is spent.
pub fn imagine<G: Game + Placed>(a: &Imagining<G>) -> Imagined {
    let Some(mut s) = Session::new(a) else { return Imagined::default() };
    for (fi, f) in a.frames.iter().enumerate() {
        if s.spent() { s.out.cut = true; s.out.unread = a.frames[fi..].iter().map(|x| x.id.clone()).collect(); break; }
        s.frame(f);
    }
    s.out.steps = s.steps;
    s.out
}

#[allow(clippy::too_many_arguments)]
fn made_for<G: Game + Placed>(a: &Imagining<G>, f: &FrameGiven, b: &Binding, me: &str, legal: &[G::Move], bag: &mut Bag, seen: &mut HashSet<String>, out: &mut Imagined, forced: Option<(String, String)>) {
    let g = a.game;
    // the rows other than context, geometric and unit rows of the moving kind are read one by one
    let mut rest: Vec<(usize, Lit)> = vec![];
    for (i, l) in f.pattern.iter().enumerate() { if !is_context(l) && !is_static(l) { rest.push((i, inst(l, b))); } }
    let ground = |l: &Lit| vars_of(l).is_empty();
    let mut holds: Vec<bool> = vec![];
    for (_, l) in &rest { holds.push(ground(l) && bag.holds(l)); }
    // the form, for the absent part
    let place_vars: Vec<String> = b.iter().filter(|(_, v)| a.names.place(v.text()).is_ok()).map(|(k, _)| format!("?{k}")).collect();
    let unit_places: Vec<String> = f.pattern.iter().filter(|l| !l.neg && l.relation == UNIT).filter_map(|l| match l.args.get(2) { Some(Arg::Var(v)) => Some(format!("?{v}")), _ => None }).collect();
    let first = f.first.clone().unwrap_or_default();
    let form = Form { variants: vec![f.pattern.clone()], key: f.id.clone(), places: place_vars, unit_places, empty: vec![], first, us: "?us".into(), them_units: vec![], binding: b.clone() };
    let mut with_tempo: Vec<Fact> = crate::frames::facts_of(g, a.board, a.state);
    with_tempo.push(Fact::of_texts(TEMPO, vec![me.to_string()]));
    let absent_now = form.absent_ok(&with_tempo, b, me);
    if forced.is_none() && holds.iter().all(|h| *h) {
        if !absent_now { out.absent_false += 1; return; }
        let first_move = f.first.as_ref().and_then(|(x, y)| Some((a.names.place(b.get(x.trim_start_matches('?'))?.text()).ok()?, a.names.place(b.get(y.trim_start_matches('?'))?.text()).ok()?)))
            .and_then(|ends| legal.iter().find(|m| g.move_ends(a.state, m) == ends)).map(|m| g.move_name(a.state, m));
        if out.holds.iter().any(|h| h.frame == f.id && h.binding == *b) { return; }
        out.holds.push(Holds { frame: f.id.clone(), binding: b.clone(), first: first_move, absent_ok: absent_now });
        return;
    }
    // the units of the asker whose place a row that does not hold names
    let failing: Vec<&Lit> = rest.iter().zip(&holds).filter(|(_, h)| !**h).map(|((i, _), _)| &f.pattern[*i]).collect();
    let movers: Vec<(String, String)> = match &forced {
        Some(x) => vec![x.clone()],
        None => asker_units(f, b, me).into_iter().filter(|(x, _)| failing.iter().any(|fl| mentions(fl, x))).collect(),
    };
    let choices: Vec<Option<(String, String)>> = if movers.is_empty() { vec![None] } else { movers.into_iter().map(Some).collect() };
    for mv in choices {
        let open_var = mv.as_ref().map(|(x, _)| x.as_str());
        let mut met: Vec<Lit> = vec![];
        let mut unmet: Vec<Lit> = vec![];
        let mut served: Vec<Lit> = vec![];
        for ((i, l), h) in rest.iter().zip(&holds) {
            let orig = &f.pattern[*i];
            let names_open = open_var.is_some_and(|x| mentions(orig, x));
            // the open place is left as a placeholder in every row that names it
            let row = if names_open { let mut bb = b.clone(); bb.remove(open_var.unwrap()); inst(orig, &bb) } else { l.clone() };
            served.push(row.clone());
            if names_open || !*h { unmet.push(row); } else { met.push(row); }
        }
        let dropped: Vec<Lit> = open_var.map(|x| f.pattern.iter().filter(|l| is_static(l) && mentions(l, x)).map(|l| { let mut bb = b.clone(); bb.remove(x); inst(l, &bb) }).collect()).unwrap_or_default();
        let mut open: Vec<String> = vec![];
        for l in &unmet { for v in vars_of(l) { if !open.contains(&v) { open.push(v); } } }
        let key = format!("{}|{}|{}", f.id, unmet.iter().map(words).collect::<Vec<_>>().join(";"), met.iter().map(words).collect::<Vec<_>>().join(";"));
        if !seen.insert(key) { continue; }
        // a need whose unmet rows bind together already is the frame holding with another assignment
        if bag.bind(&unmet, 1).0.len() == 1 { out.elsewhere += 1; continue; }
        let places: Vec<String> = { let mut v: Vec<String> = b.iter().filter(|(_, t)| a.names.place(t.text()).is_ok()).map(|(k, t)| format!("{k}={t}")).collect(); v.sort(); v };
        let relations: BTreeSet<String> = served.iter().map(|l| l.relation.to_string()).collect();
        let served_stmt = Statement { id: f.id.clone(), pattern: served, says: Says::Holds, standing: f.standing.clone(), holder: Holder::Ours, also: vec![] };
        let need = Need {
            id: format!("{}#{}{}", f.id, places.join(","), open_var.map(|x| format!("^{x}")).unwrap_or_default()), side: me.to_string(), served: Some(served_stmt),
            outcome: f.rises.as_ref().map(|r| format!("the reading risen by {} within {} plies", r.amount, r.plies)), met, unmet, read: relations.into_iter().collect(), open, rises: f.rises.clone(), frame: Some(f.id.clone()),
        };
        out.made.push(Made { need, frame: f.id.clone(), binding: b.clone(), moving: mv.clone(), dropped, absent_now, form: form.clone() });
    }
}
