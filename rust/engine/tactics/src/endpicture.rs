//! PLAN 79.68 PARTS B, C AND THE KEY OF D, LAYER 4: THE IMAGINATION LAYER, THE OTHER SIDE'S LEADER IMAGINED IN ITS MOST LIKELY END, NEAREST FIRST (SYSTEM_SPEC 11 block "An imagination layer: the leader imagined in its most likely end", (a) to (d) and the three
//! decisions (1) to (3); ledger rows 68, 67, 66, 65; piece: tactical reasoner, the imagining that rows 65 and 66 left open). Game-free: no game, kind, place or side is named; the target's kind and sides are arguments, the directions are the board's, the rows are layer 1's
//! and layer 2's (`unit`, `bear`, `on_edge`).
//!
//! THE WORK. For an asker at a position, the other side's leader is imagined in the end it would have to stand in: its picture (`surround::Rows`: per direction absent, held by its own side, borne on by the asker, or free; and whether its place is borne on) at its own place
//! and at each place it may step to, and what that picture LACKS to be the end (every free place borne on, and its own place borne on). The lacks are rows of the graph with the unit left open, so an imagined end IS a need (`need::Need`): arrival (`arrival::arrive_rows`), the
//! need asked of the sound reading (`needask::ask_need`) and the need with its frame (`carried::ask_need_carried`) take it unchanged. The imagining PROPOSES; the reading decides (decision (c)): an imagined end enters a decision as an order of moves, never as value (rule 7).
//!
//! INTERFACE (written before the body).
//!   `Target { side, kind, ask }`   a unit and what is asked of its surroundings. Built: `Ask::Ended` (every place around it closed and its own place borne on) for the leader, the kind GIVEN by the caller (the royal kind of rules/given/<game>/royal.json). Another target is another `Ask`
//!                                  (or another `Target::kind`) with the same functions: nothing below reads which kind it is.
//!   `Limits { k, nodes }`          `k`: the asker's own moves arrival may use for one end (the arrival's own plies); `nodes`: the budget of arrival's positions across all the ends of one call (the caller's: no other limit is chosen here). What is cut is counted.
//!   `EndAsk { game, board, state, asker, target, limits, judge, prior, xray }`   what `imagine_end` takes: the game and its board (layer 2), the position, the asker, the target, the limits, the judge arrival's price reads, the prior (or none) and whether the one general rule of
//!                                  `surround::borne_by` (a line that runs on through the leader) is used.
//!   `imagine_end(&EndAsk) -> EndList`   the imagined ends in the order of their price (`ImaginedEnd`: the place, the leader's step when it must move there and the direction of the board it goes, the picture by rows there, the need, the price, the cheapest ways, the nodes, the prior count) and
//!                                  the counts of what was left out: made, out of reach (no arrangement of the asker's units closes every lack within `k` moves; not listed), cut by the budget (not read; not listed), picture not read (`Unread`).
//!   THE PRICE of an end (part C) is the least number of the asker's own moves after which every lack holds, by arrival with the other side passing between them: a unit that closes several lacks from one place is counted once because arrival asks the lacks as ONE pattern, the way a
//!                                  need arrives. It is found by deepening k = 0, 1, ... `limits.k`. The leader's own step to another place is not priced (it is the other side's move, a row the asker must FORCE: it is in the need's served statement and in `ImaginedEnd::step`, and the reading asks it).
//!   THE CLOSED PLACES STAY CLOSED (added when the first reading against the board showed a move that closes the one lack by a unit that was holding another place closed): the need's unmet rows are the lacks FIRST (the rows that do not hold now), then one row for every
//!                                  place already borne on, with the unit open, so that arrival and the reading find the arrangements in which the whole picture holds at the end. `ImaginedEnd::lack_count` says how many of the unmet rows are lacks. A way whose landing the other side wins by the
//!                                  exchange is a way (`ImaginedEnd::first_moves`) and is told apart from a safe one (`first_moves_safe`).
//!   THE ORDER: by price; ties by the prior's count of the end's picture free of place (higher first) when a prior is given, else by the order of making (the leader's own place first, then the directions of the board in their order).
//!   `Symmetries::of(board)`        the direction permutations that the board's own symmetries induce (a place permutation that carries every direction's steps to another's): found from the board, none written.
//!   `Prior::new(board) / add / count / canon / to_json / from_json`   the count, in sleep, of the pictures people's games ended in, said FREE OF PLACE: the absent places and the places held by the leader's own side (the masks), canonical under the board's symmetries. A sleep thing: the
//!                                  wake reads it as a file; counted from results only.
//!   Called by: the harness and the print drivers of 79.68 (tactics/tests/endpicture_harness_79_68.rs, examples/endpicture_print.rs), the tests. Nothing in the wake calls it yet (the wake's door is the next plan).
use crate::arrival::{arrive_rows, Roll, Way};
use crate::ledger::Judge;
use crate::need::Need;
use crate::surround::{borne_by, leader_dirs, read_rows, Mask, Rows, Unread};
use cs_game::graph::{PositionPart, Static};
use cs_game::graph_facts::BEAR;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::relations::PartRelations;
use cs_game::{Game, Role};
use cs_rep::fact::{ON_EDGE, ON_LINE, UNIT};
use cs_rep::lemma::Lit;
use cs_rep::serde_json::{json, Value};
use cs_rep::statement::{Holder, Says, Standing, Statement};
use std::collections::{BTreeMap, BTreeSet};

/// What is asked of a target's surroundings. Built: the end by the target (every place around it closed, its own place borne on).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ask { Ended, /** PLAN 79.70 G: a unit of the target side is to be borne on by the asker with the exchange at its place won; read by `roots`, not by `imagine_end` */ Won }

/// A unit and what is asked of its surroundings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target { pub side: Role, pub kind: Kind, pub ask: Ask }

/// The caller's limits: arrival's own plies for one end, and a budget of arrival's positions across the ends of one call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits { pub k: u32, pub nodes: u64 }

// ------------------------------------------------------------------------------------------------------------------------------ the board's symmetries and the prior

/// The direction permutations the board's own symmetries induce (the identity among them).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symmetries { pub perms: Vec<Vec<usize>> }

fn permute(m: Mask, p: &[usize]) -> Mask { (0..p.len()).filter(|d| m >> d & 1 == 1).fold(0, |a, d| a | 1 << p[d]) }

impl Symmetries {
    /// Found from the board: a permutation of the directions that commutes with the reverse of a direction and is induced by a bijection of the places that carries every step to the step of the image direction.
    pub fn of(st: &Static) -> Symmetries {
        let nd = st.directions.len();
        let rev: Vec<Option<usize>> = st.reverse.clone();
        let mut perms: Vec<Vec<usize>> = vec![];
        let mut cur: Vec<usize> = vec![];
        fn go(nd: usize, rev: &[Option<usize>], cur: &mut Vec<usize>, used: &mut Vec<bool>, out: &mut Vec<Vec<usize>>, st: &Static) {
            let d = cur.len();
            if d == nd { if induced(st, cur) { out.push(cur.clone()); } return; }
            for e in 0..nd {
                if used[e] { continue; }
                // the image of a direction's reverse is the reverse of its image
                if let Some(r) = rev[d] { if r < d && rev[e] != Some(cur[r]) { continue; } }
                cur.push(e); used[e] = true;
                go(nd, rev, cur, used, out, st);
                cur.pop(); used[e] = false;
            }
        }
        go(nd, &rev, &mut cur, &mut vec![false; nd], &mut perms, st);
        if perms.is_empty() { perms.push((0..nd).collect()); }
        Symmetries { perms }
    }

    /// The canonical form of a picture free of place: the least (absent, own) over the symmetries.
    pub fn canon(&self, absent: Mask, own: Mask) -> (Mask, Mask) { self.perms.iter().map(|p| (permute(absent, p), permute(own, p))).min().unwrap_or((absent, own)) }
}

/// Whether a bijection of the places carries every step of direction d to a step of direction perm[d].
fn induced(st: &Static, perm: &[usize]) -> bool {
    let np = st.names.places.len();
    let nd = perm.len();
    'image: for first in 0..np {
        let mut sigma: Vec<Option<usize>> = vec![None; np];
        let mut taken = vec![false; np];
        sigma[0] = Some(first); taken[first] = true;
        let mut stack = vec![0usize];
        while let Some(p) = stack.pop() {
            let sp = sigma[p].expect("set");
            for d in 0..nd {
                let (a, b) = (st.next[d][p], st.next[perm[d]][sp]);
                match (a, b) {
                    (None, None) => {}
                    (Some(a), Some(b)) => {
                        let (a, b) = (a as usize, b as usize);
                        match sigma[a] { None => { if taken[b] { continue 'image; } sigma[a] = Some(b); taken[b] = true; stack.push(a); } Some(x) => if x != b { continue 'image; } }
                    }
                    _ => continue 'image,
                }
            }
            // the inverse steps (a place that has p as its next) are read from the other side by the same rule when that place is reached
        }
        if sigma.iter().all(|s| s.is_some()) { return true; }
    }
    false
}

/// THE PRIOR: pictures people's games ended in, free of place (see the header).
#[derive(Debug, Clone)]
pub struct Prior { pub sym: Symmetries, counts: BTreeMap<(Mask, Mask), u64>, pub total: u64 }

impl Prior {
    pub fn new(st: &Static) -> Prior { Prior { sym: Symmetries::of(st), counts: BTreeMap::new(), total: 0 } }
    pub fn canon(&self, absent: Mask, own: Mask) -> (Mask, Mask) { self.sym.canon(absent, own) }
    pub fn add(&mut self, absent: Mask, own: Mask, n: u64) { *self.counts.entry(self.canon(absent, own)).or_insert(0) += n; self.total += n; }
    pub fn count(&self, absent: Mask, own: Mask) -> u64 { self.counts.get(&self.canon(absent, own)).copied().unwrap_or(0) }
    pub fn distinct(&self) -> usize { self.counts.len() }
    pub fn to_json(&self) -> Value { json!({"counts": self.counts.iter().map(|((a, o), n)| json!([a, o, n])).collect::<Vec<_>>(), "total": self.total}) }
    pub fn from_json(st: &Static, v: &Value) -> Result<Prior, String> {
        let mut p = Prior::new(st);
        for row in v.get("counts").and_then(|c| c.as_array()).ok_or("a prior has counts")? {
            let r = row.as_array().ok_or("a count is a row")?;
            let g = |i: usize| r.get(i).and_then(|x| x.as_u64()).ok_or("a count has three numbers");
            p.add(g(0)? as Mask, g(1)? as Mask, g(2)?);
        }
        Ok(p)
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the imagined ends

pub struct EndAsk<'a, G: Game + Placed, J: Judge> {
    pub game: &'a G,
    pub board: &'a Static,
    pub state: &'a G::State,
    pub asker: Role,
    pub target: Target,
    pub limits: Limits,
    pub judge: &'a J,
    pub prior: Option<&'a Prior>,
    pub xray: bool,
}

/// The leader's step to another place: where from, where to and the direction of the board it goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step { pub from: String, pub to: String, pub dir: usize }

/// One imagined end.
#[derive(Debug, Clone)]
pub struct ImaginedEnd {
    pub at: Place,
    pub at_name: String,
    pub step: Option<Step>,
    pub rows: Rows,
    /// the need: its first `lack_count` unmet rows are the LACKS (they do not hold now), the rest are the closed places kept closed (with the unit open: another unit may close them)
    pub need: Need,
    pub lack_count: usize,
    /// the asker's own moves after which every lack holds and every closed place is still closed (0: they hold now)
    pub price: u32,
    /// PLAN 79.69 B: whether some way of that many moves does not lose the moving unit by the exchange; an end with no such way is listed after every end with one
    pub safe: bool,
    /// PLAN 79.69 A: the places the end's picture and ways were read from (the read set, before it is widened by the bear rows)
    pub read: Vec<Place>,
    /// PLAN 79.69 B: the places of the picture alone (the target's place, the place it would stand on, the places next to them)
    pub picture: Vec<Place>,
    /// the ways of that many moves (arrival's, the other side passing)
    pub ways: Vec<Way>,
    pub nodes: u64,
    /// the prior's count of the picture free of place (0 with no prior)
    pub prior: u64,
    /// the order of making
    pub order: usize,
}

impl ImaginedEnd {
    /// The first moves of the cheapest ways, in order, each once.
    pub fn first_moves(&self) -> Vec<String> {
        let mut out: Vec<String> = vec![];
        for w in &self.ways { if let Some(m) = w.moves.first() { if !out.contains(m) { out.push(m.clone()); } } }
        out
    }
    /// The first moves of the ways whose landing is safe by the exchange (arrival's price nought): a way that closes the lacks with a unit the other side then wins is a way, and not a safe one.
    pub fn first_moves_safe(&self) -> Vec<String> {
        let mut out: Vec<String> = vec![];
        for w in self.ways.iter().filter(|w| w.price == 0) { if let Some(m) = w.moves.first() { if !out.contains(m) { out.push(m.clone()); } } }
        out
    }
    /// The places the need reads (plan 79.69 part B): the picture's places and the places the cheapest ways' moves started from and ended on, given the board's place names.
    pub fn need_places(&self, places: &[String]) -> Vec<Place> {
        let mut out = self.picture.clone();
        for w in &self.ways { for n in &w.read { if let Some(i) = places.iter().position(|x| x == n) { out.push(i as Place); } } }
        out.sort_unstable();
        out.dedup();
        out
    }
    /// The lacks as the printed rows (the rows that do not hold now).
    pub fn lacks(&self) -> Vec<String> { self.need.unmet.iter().take(self.lack_count).map(crate::need::row_words).collect() }
    /// The closed places that must stay closed, as the printed rows.
    pub fn kept(&self) -> Vec<String> { self.need.unmet.iter().skip(self.lack_count).map(crate::need::row_words).collect() }
}

/// An end made and not listed, with the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Left { pub at: Place, pub at_name: String, pub why: Why }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Why { OutOfReach, CutByBudget }

#[derive(Debug, Clone, Default)]
pub struct EndList {
    pub ends: Vec<ImaginedEnd>,
    pub left: Vec<Left>,
    /// ends made (listed, out of reach or cut)
    pub made: usize,
    /// arrival's positions spent
    pub nodes: u64,
    /// the picture could not be read (the target is not one unit, or does not fit the board)
    pub unread: Option<Unread>,
    /// the place the target stands on and the places it may step to (rows, as the position stands)
    pub at: Option<Place>,
    pub steps_to: Vec<(Place, usize)>,
}

fn ground(rel: &str, args: &[&str]) -> Lit { Lit::pos(rel, args) }

/// THE LINE A VARIANT RUNS ON THROUGH THE TARGET. A free place next to the target on a line may be closed in two ways: a unit of the asker bears on it, or a unit of the asker bears on the TARGET's place along that line from one side and its kind continues along the line
/// (the run-on of `surround::borne_by`), which the graph's rows do not say for a place that is not yet borne on. The second way is made a variant of the need: its unmet rows are `bear(asker, ?xk, ?xp, place) & on_line(?xp, line)` for the target's place, and the neighbour on the FAR side of the line (the side the bearer is not on: the places beyond the target are read as the board would stand were the target gone from its place) is not a lack.
/// PLAN 79.82: the variant has a side (`low`: the bearer stands on the lower-index side of the target's place along the line) and the NEAR neighbour stays a row like any other: a bearer that is not next to the place bears on it itself, a bearer next to the place stands on it and the row is held by ANOTHER unit of the asker (the target may not take a unit that is borne on), so a unit beside the target is read the same way as one far off.
/// A way counts only where the kind that arrived stands on that side of the place, on the line, and continues along it in that heading.
/// PLAN 79.82: the variant may also TAKE a neighbour: a place next to the target that its own side holds, and that a unit of the asker bears on, is closed whether the unit stays or is taken and the place then borne on; in the variant (`take`: the direction of the board) the place is a lack like any other (borne on, by another unit once the taker stands on it) and not a row that its own side's unit stays; a move may take one unit, so one place a variant, combined with a line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Variant { pub line: Option<u32>, pub line_id: String, pub low: bool, pub take: Option<usize> }

impl Variant {
    /// The words of the variant for the need's id.
    fn tag(&self) -> String { format!("{}{}", if self.line.is_some() { format!("~{}{}", self.line_id, if self.low { "<" } else { ">" }) } else { String::new() }, self.take.map(|d| format!("~take{d}")).unwrap_or_default()) }
}

/// THE VARIANTS OF THE PICTURE AT `q` (the one place they are made, read by `make_candidate` and `picture_at`): the direct reading first; one for each line through `q` and each side of it; one for each neighbour the leader's side holds that a unit of the asker bears on, alone and with each line.
fn variants_at(st: &Static, part: &PositionPart, asker: Role, q: Place, rows: &Rows, dirs: Mask) -> Vec<Option<Variant>> {
    let mut lines: Vec<(u32, String, bool)> = vec![];
    // a side of a line is a variant only where a unit of the asker has a kind that runs on along the line in that heading (the bearer comes from that side: it moves toward `q`, which is forward when it stands on the lower side)
    for &(l, _) in &st.place_lines[q as usize] { for low in [true, false] { if part.units.iter().any(|u| u.owner == asker && st.continues(u.kind, l, low)) { lines.push((l, st.nodes[st.line_node[l as usize] as usize].id.clone(), low)); } } }
    let mut out: Vec<Option<Variant>> = vec![None];
    for (l, id, low) in &lines { out.push(Some(Variant { line: Some(*l), line_id: id.clone(), low: *low, take: None })); }
    for d in 0..st.directions.len() {
        if dirs >> d & 1 == 0 || rows.own >> d & 1 == 0 { continue; }
        let Some(tp) = st.next[d][q as usize] else { continue };
        if !part.bears().iter().any(|r| r.place == tp && part.units[r.unit].owner == asker) { continue; }
        out.push(Some(Variant { line: None, line_id: String::new(), low: false, take: Some(d) }));
        for (l, id, low) in &lines { out.push(Some(Variant { line: Some(*l), line_id: id.clone(), low: *low, take: Some(d) })); }
    }
    out
}

/// The need of one imagined end (see the header): the served statement says the target stands at `q` with its surroundings closed; `met` the rows that hold, `unmet` the lacks. None for a variant that does not apply (the place is borne on already, or no free neighbour lies on its line).
#[allow(clippy::too_many_arguments)]
fn need_of<G: Game + Placed>(g: &G, st: &Static, part: &PositionPart, asker: Role, a_name: &str, t: &Target, from: Place, q: Place, rows: &Rows, dirs: Mask, variant: Option<&Variant>) -> Option<(Need, usize)> {
    let places = g.place_names();
    let kinds = g.kind_names();
    let roles = g.roles();
    let (side, kind, qn) = (roles[t.side].as_str(), kinds[t.kind as usize].as_str(), places[q as usize].as_str());
    let mut met: Vec<Lit> = vec![];
    let mut unmet: Vec<Lit> = vec![];
    let mut open: Vec<String> = vec![];
    let mut through: Vec<String> = vec![];
    let mut served: Vec<Lit> = vec![ground(UNIT, &[side, kind, qn])];
    if q == from { met.push(ground(UNIT, &[side, kind, qn])); }
    let lack = |place: Place, unmet: &mut Vec<Lit>, open: &mut Vec<String>, served: &mut Vec<Lit>| {
        let i = unmet.len();
        let (k, p) = (format!("?k{i}"), format!("?p{i}"));
        let row = Lit::pos(BEAR, &[a_name, &k, &p, places[place as usize].as_str()]);
        open.push(format!("k{i}")); open.push(format!("p{i}"));
        served.push(row.clone());
        unmet.push(row);
    };
    let mut skipped = 0usize;
    let mut kept: Vec<Place> = vec![];
    // the rows that hold: a place the board ends (the edge row), a place the leader's side holds (the unit row), a place the asker bears on (a bear row, as it stands)
    for (d, dn) in st.directions.iter().enumerate() {
        if dirs >> d & 1 == 0 { continue; }
        let bit = 1 << d;
        if rows.absent & bit != 0 { let r = ground(ON_EDGE, &[qn, dn.as_str()]); served.push(r.clone()); met.push(r); continue; }
        let tp = st.next[d][q as usize].expect("a place after");
        // the place beyond the target on the line of the variant, from the side the bearer is on: closed by the run-on, whether it is free or borne on now
        let far = variant.is_some_and(|v| v.line.is_some_and(|l| st.common_lines(q, tp).contains(&l) && (st.index_on(l, tp) > st.index_on(l, q)) == v.low));
        if rows.own & bit != 0 {
            if variant.is_some_and(|v| v.take == Some(d)) { if !part.bears().iter().any(|r| r.place == tp && part.units[r.unit].owner == asker) { return None; } lack(tp, &mut unmet, &mut open, &mut served); continue; }
            let held = part.occupant[tp as usize];
            let ku = part.units[held as usize - 1].kind;
            let r = ground(UNIT, &[side, kinds[ku as usize].as_str(), places[tp as usize].as_str()]);
            served.push(r.clone()); met.push(r);
        } else if far { skipped += 1; }
        else if rows.borne_by & bit != 0 {
            if part.bears().iter().any(|r| r.place == tp && part.units[r.unit].owner == asker) { kept.push(tp); } else { through.push(places[tp as usize].clone()); }
        } else { lack(tp, &mut unmet, &mut open, &mut served); }
    }
    if let Some(v) = variant.filter(|v| v.line.is_some()) {
        if rows.borne || skipped == 0 { return None; }
        let row = Lit::pos(BEAR, &[a_name, "?xk", "?xp", qn]);
        let on = Lit::pos(ON_LINE, &["?xp", v.line_id.as_str()]);
        open.push("xk".into()); open.push("xp".into());
        served.push(row.clone()); served.push(on.clone());
        unmet.push(row); unmet.push(on);
    } else if rows.borne {
        if part.bears().iter().any(|r| r.place == q && part.units[r.unit].owner == asker) { kept.push(q); } else { through.push(qn.to_string()); }
    } else { lack(q, &mut unmet, &mut open, &mut served); }
    let lacks_n = unmet.len();
    // the places already closed must STAY closed where the way ends (a move that closes a lack may open one): a row with the unit left open (another unit may close it), kept after the lacks
    for p in kept { lack(p, &mut unmet, &mut open, &mut served); }
    let mut read = vec!["unit".to_string(), "bear".to_string(), "on_edge".to_string()];
    if q != from { read.push(format!("the {kind} steps from {} to {qn}: a row the asker must force", places[from as usize])); }
    if let Some(v) = variant.filter(|v| v.line.is_some()) { read.push(format!("the place on the far side on {} is closed by a unit that bears on {qn} along it from the {} side and continues along it", v.line_id, if v.low { "lower" } else { "higher" })); }
    if let Some(v) = variant.filter(|v| v.take.is_some()) { read.push(format!("the place held by the leader's own side to the {} is taken by a unit of ours or left, and borne on", st.directions[v.take.unwrap_or(0)])); }
    for p in through { read.push(format!("borne on through the {kind}'s own place: {p}")); }
    let id = format!("end:{kind}@{qn}{}", variant.map(|v| v.tag()).unwrap_or_default());
    let statement = Statement { id: id.clone(), pattern: served, says: Says::Holds, standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
    Some((Need { id, side: a_name.to_string(), served: Some(statement), outcome: Some(format!("the {kind} of {side} at {qn}: every place around it closed, its own place borne on")), met, unmet, read, open, rises: None, frame: None }, lacks_n))
}

/// Whether a way of a variant stands: the kind that arrived continues along the line in that heading and is not next to the place.
fn variant_stands<G: Game + Placed>(g: &G, st: &Static, q: Place, v: &Variant, w: &Way) -> bool {
    let (kinds, places) = (g.kind_names(), g.place_names());
    let Some(line) = v.line else { return true };
    let get = |n: &str| w.binding.iter().find(|(k, _)| k == n).map(|(_, v)| v.clone());
    let (Some(xk), Some(xp)) = (get("xk"), get("xp")) else { return false };
    let (Some(k), Some(p)) = (kinds.iter().position(|x| *x == xk), places.iter().position(|x| *x == xp)) else { return false };
    runs_on(g, st, q, line, v.low, k as Kind, p as Place)
}

/// What making ONE candidate end gave (the place the target stands on or may step to): the end listed or why it was left, the places its reading looked at (the READ SET, part A of 79.69), the arrival's positions spent.
#[derive(Debug, Clone)]
pub struct Made { pub listed: Option<ImaginedEnd>, pub left: Option<Why>, pub read: Vec<Place>, pub narrow: Vec<Place>, pub nodes: u64 }

/// The ONE copy of the making of a candidate end (plan 79.69 part A took it out of `imagine_end`; the making is as it was, with the one addition of part B: a way that loses the moving unit by the exchange is listed after every way that does not,
/// and an end with no safe way is priced after every end with one). `budget` is what arrival may still spend.
#[allow(clippy::too_many_arguments)]
fn make_candidate<G: Game + Placed, J: Judge>(a: &EndAsk<G, J>, part: &PositionPart, at: Place, dirs: Mask, borne: &[bool], here: &Rows, q: Place, via: Option<usize>, order: usize, budget: u64, cap: u32) -> Made {
    let (g, st) = (a.game, a.board);
    let places = g.place_names();
    let a_name = g.roles()[a.asker].clone();
    let rows = if q == at { *here } else { read_rows(st, part, a.target.side, dirs, at, q, borne) };
    let name = places[q as usize].clone();
    // the read set starts with the places of the picture: the target's place, the place it would stand on and the places next to it that the picture says something of
    let mut read: Vec<Place> = vec![at, q];
    for d in 0..st.directions.len() { if dirs >> d & 1 == 1 { for p in [at, q] { if let Some(t) = st.next[d][p as usize] { read.push(t); } } } }
    let picture: Vec<Place> = { let mut p = read.clone(); p.sort_unstable(); p.dedup(); p };
    let by_name = |n: &str| places.iter().position(|x| x == n).map(|i| i as Place);
    let mut spent = 0u64;
    // the variants: the direct reading first, then one for each line through the place that has a free neighbour to close by a run-on
    let variants = variants_at(st, part, a.asker, q, &rows, dirs);
    // (safe, price, ways, need, lacks): a way is safe when the other side wins nothing by the exchange where it lands
    let mut best: Option<(bool, u32, Vec<Way>, Need, usize)> = None;
    let mut cut = false;
    for v in variants {
        let Some((need, lacks_n)) = need_of(g, st, part, a.asker, &a_name, &a.target, at, q, &rows, dirs, v.as_ref()) else { continue };
        // a later variant only matters where it is nearer than a safe way found, or where no safe way was found
        let top = match &best { Some((true, 0, _, _, _)) => break, Some((true, p, _, _, _)) => (*p - 1).min(a.limits.k).min(cap), _ => a.limits.k.min(cap) };
        let mut unsafe_found: Option<(u32, Vec<Way>)> = None;
        let mut safe_found: Option<(u32, Vec<Way>)> = None;
        for k in 0..=top {
            if spent >= budget { cut = true; break; }
            let ar = arrive_rows(g, st, a.state, a.asker, &need.unmet, k, a.judge, Roll::any());
            spent += ar.nodes;
            for n in &ar.read { if let Some(p) = by_name(n) { read.push(p); } }
            let ways: Vec<Way> = ar.ways().iter().filter(|w| v.as_ref().is_none_or(|v| variant_stands(g, st, q, v, w))).cloned().collect();
            let shortest = |ws: Vec<Way>| -> Option<(u32, Vec<Way>)> { let min = ws.iter().map(|w| w.moves.len()).min()?; Some((min as u32, ws.into_iter().filter(|w| w.moves.len() == min).collect())) };
            if let Some(s) = shortest(ways.iter().filter(|w| w.price == 0).cloned().collect()) { safe_found = Some(s); break; }
            if unsafe_found.is_none() { unsafe_found = shortest(ways); }
        }
        let cand = match (safe_found, unsafe_found) {
            (Some((p, mut ws)), u) => { if let Some((_, uw)) = u { ws.extend(uw); } Some((true, p, ws, need, lacks_n)) }
            (None, Some((p, ws))) => Some((false, p, ws, need, lacks_n)),
            (None, None) => None,
        };
        if let Some(c) = cand {
            let better = match &best { None => true, Some(b) => (!c.0, c.1) < (!b.0, b.1) };
            if better { best = Some(c); }
        }
    }
    read.sort_unstable();
    read.dedup();
    match best {
        None => Made { listed: None, left: Some(if cut { Why::CutByBudget } else { Why::OutOfReach }), narrow: read.clone(), read, nodes: spent },
        Some((safe, price, mut ways, need, lack_count)) => {
            // the ways that do not lose the moving unit first (the sort keeps the order of arrival within each kind)
            ways.sort_by_key(|w| w.price != 0);
            let step = via.map(|d| Step { from: places[at as usize].clone(), to: name.clone(), dir: d });
            let prior = a.prior.map(|p| p.count(rows.absent, rows.own)).unwrap_or(0);
            let e = ImaginedEnd { at: q, at_name: name, step, rows, need, lack_count, price, safe, read: read.clone(), picture, ways, nodes: 0, prior, order };
            let narrow = e.need_places(&places);
            Made { listed: Some(e), left: None, read, narrow, nodes: spent }
        }
    }
}

/// The candidates of a position: where the target stands and the places it may step to (the free places of its own picture), with the picture at its own place.
pub(crate) struct Candidates { pub at: Place, pub dirs: Mask, pub borne: Vec<bool>, pub here: Rows, pub cands: Vec<(Place, Option<usize>)>, pub steps_to: Vec<(Place, usize)> }

fn candidates<G: Game + Placed, J: Judge>(a: &EndAsk<G, J>, part: &PositionPart) -> Result<Candidates, Unread> { candidates_of(a.board, part, a.asker, &a.target, a.xray) }

/// The candidates of a position for a target (plan 79.69 part D reads them for the goals of a ladder as well).
pub(crate) fn candidates_of(st: &Static, part: &PositionPart, asker: Role, target: &Target, xray: bool) -> Result<Candidates, Unread> {
    let Some((at, dirs)) = leader_dirs(st, part, target.side, target.kind) else { return Err(Unread::NotFit) };
    let borne = borne_by(st, part, asker, at, xray);
    let here = read_rows(st, part, target.side, dirs, at, at, &borne);
    let mut cands: Vec<(Place, Option<usize>)> = vec![(at, None)];
    let mut steps_to = vec![];
    for d in 0..st.directions.len() { if here.free >> d & 1 == 1 { let t = st.next[d][at as usize].expect("free place exists"); steps_to.push((t, d)); cands.push((t, Some(d))); } }
    Ok(Candidates { at, dirs, borne, here, cands, steps_to })
}

fn sort_ends(ends: &mut [ImaginedEnd]) { ends.sort_by_key(|e| (!e.safe, e.price, std::cmp::Reverse(e.prior), e.order)); }

/// THE IMAGINED ENDS (see the header).
pub fn imagine_end<G: Game + Placed, J: Judge>(a: &EndAsk<G, J>) -> EndList { imagine_gen(a, false) }

/// PLAN 79.82: THE NEAREST IMAGINED END (what a root asks: `roots` reads the first end of the list and no other). The candidates are made in the same order by the same making (`make_candidate`), but a candidate is searched only as far as it could come before the best safe end found so far (ties go to the earlier candidate, as the order of the list has it): a place the leader would have to be forced to is not priced at the depth of a nearer end. The first end of the list is the first end of `imagine_end` (tested); the other ends are those found within that bound, and a candidate beyond it is `Left` as out of reach of it. The prior is not read (a root gives none).
pub fn imagine_nearest<G: Game + Placed, J: Judge>(a: &EndAsk<G, J>) -> EndList { imagine_gen(a, true) }

fn imagine_gen<G: Game + Placed, J: Judge>(a: &EndAsk<G, J>, nearest: bool) -> EndList {
    let _m = cs_base::meter::span(&crate::meter_points::END_IMAGINED);
    let _t = cs_base::meter::told(&crate::meter_points::END_IMAGINED, || "an end of the game imagined".into());
    let part = a.board.position(a.game, a.state);
    let mut out = EndList::default();
    let c = match candidates(a, &part) { Ok(c) => c, Err(u) => { out.unread = Some(u); return out; } };
    out.at = Some(c.at);
    out.steps_to = c.steps_to.clone();
    let places = a.game.place_names();
    let mut spent = 0u64;
    for (order, (q, via)) in c.cands.iter().enumerate() {
        out.made += 1;
        if spent >= a.limits.nodes { out.left.push(Left { at: *q, at_name: places[*q as usize].clone(), why: Why::CutByBudget }); continue; }
        // the bound of the nearest end: a safe end of price p found before cannot be beaten by a place that is not cheaper than p (price 0: no later place is made)
        let cap = if !nearest { u32::MAX } else { match out.ends.iter().filter(|e| e.safe).map(|e| e.price).min() { Some(0) => { out.left.push(Left { at: *q, at_name: places[*q as usize].clone(), why: Why::OutOfReach }); continue; } Some(p) => p - 1, None => u32::MAX } };
        let m = make_candidate(a, &part, c.at, c.dirs, &c.borne, &c.here, *q, *via, order, a.limits.nodes - spent, cap);
        spent += m.nodes;
        out.nodes += m.nodes;
        match (m.listed, m.left) { (Some(e), _) => out.ends.push(e), (None, Some(why)) => out.left.push(Left { at: *q, at_name: places[*q as usize].clone(), why }), _ => {} }
    }
    sort_ends(&mut out.ends);
    out
}

/// PLAN 79.72 PART E. THE END IMAGINED WITH THE TARGET SUPPOSED ON ANY PLACE `q` (not only where it stands and one step from it): the picture by rows at `q` read from the position as it stands (it needs no state made: `read_rows` and the rows of the graph), the lacks and their price by arrival from the position as it stands.
/// None where the picture is not read, the place is held by a unit, or no arrangement of the asker's units within `limits.k` closes every lack (out of reach, or cut by the budget). The target itself still stands where it does on the board arrival walks: a limit, said where it is printed.
pub fn imagine_at<G: Game + Placed, J: Judge>(a: &EndAsk<G, J>, q: Place, budget: u64) -> (Option<ImaginedEnd>, u64) {
    let _m = cs_base::meter::span(&crate::meter_points::END_IMAGINED_AT);
    let part = a.board.position(a.game, a.state);
    let Ok(c) = candidates(a, &part) else { return (None, 0) };
    if part.occupant[q as usize] != 0 && q != c.at { return (None, 0); }
    let m = make_candidate(a, &part, c.at, c.dirs, &c.borne, &c.here, q, None, 0, budget, u32::MAX);
    (m.listed, m.nodes)
}

/// PLAN 79.77: ONE READING OF THE PICTURE OF AN END AT A PLACE, WITHOUT ITS PRICE: the need (the lacks first, `lack_count` of them, then the closed places kept closed) and the line it runs on through the target, if it is a variant (`line`, a line of the board by number).
#[derive(Debug, Clone)]
pub struct PictureNeed { pub need: Need, pub lack_count: usize, pub line: Option<u32>, /** PLAN 79.82: the side of the variant's bearer (see `Variant`) */ pub low: Option<bool> }

/// PLAN 79.77: THE PICTURE OF AN END AT ANY PLACE `q` WITHOUT ITS PRICE: the rows of the end with the target supposed on `q`, read from the position as it stands (the direct reading first, then one for each line through `q` that has a free neighbour to be closed by a run-on, as `make_candidate` makes them) and NOT asked of arrival: the distance of a picture is read by `drive::picture_far` in moves of the units, not by arrival's roll cut at the limit `k`. Empty where the picture is not read or the place is held by a unit (the target's own place excepted).
pub fn picture_at<G: Game + Placed, J: Judge>(a: &EndAsk<G, J>, q: Place) -> Vec<PictureNeed> {
    let _m = cs_base::meter::span(&crate::meter_points::PICTURE_READ);
    let _t = cs_base::meter::told(&crate::meter_points::PICTURE_READ, || "a picture of the end read".into());
    let part = a.board.position(a.game, a.state);
    let Ok(c) = candidates(a, &part) else { return vec![] };
    if part.occupant[q as usize] != 0 && q != c.at { return vec![]; }
    let a_name = a.game.roles()[a.asker].clone();
    let rows = if q == c.at { c.here } else { read_rows(a.board, &part, a.target.side, c.dirs, c.at, q, &c.borne) };
    let st = a.board;
    variants_at(st, &part, a.asker, q, &rows, c.dirs).into_iter().filter_map(|v| need_of(a.game, st, &part, a.asker, &a_name, &a.target, c.at, q, &rows, c.dirs, v.as_ref()).map(|(need, lack_count)| PictureNeed { need, lack_count, line: v.as_ref().and_then(|x| x.line), low: v.as_ref().map(|x| x.low) })).collect()
}

/// PLAN 79.77, 79.82: whether a unit of `kind` standing on `stop` closes the place beyond `q` on `line` by running on through the target (the rule of a variant, the one copy `variant_stands` reads): it is on the line on the side `low` of `q` (next to `q` or farther), and its kind continues along the line in that heading.
pub fn runs_on<G: Game + Placed>(g: &G, st: &Static, q: Place, line: u32, low: bool, kind: Kind, stop: Place) -> bool {
    let _ = g;
    let (i, j) = (st.index_on(line, stop), st.index_on(line, q));
    i >= 0 && j >= 0 && i != j && (i < j) == low && st.continues(kind, line, j > i)
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.69 PART A: THE IMAGINED END CARRIED, NOT REMADE
//
// (SYSTEM_SPEC 11 block "Three additions to the imagination layer", item (i); ledger rows 69, 68, 39; piece: tactical reasoner.) An imagined end is kept with its READ SET: the places its picture and its ways were read from (the places of the picture, every place a move of arrival's walk started
// from or ended on) and, one step further, the places of the units that bear on those places and the places those units bear on (from the graph's `bear` rows). After a move, the rows that CHANGED are found from the two positions' graphs: the places whose unit differs and the ends of every `bear` row
// that is in one position and not in the other. An end whose read set no changed place touches is kept as it is; one that is touched is remade; a candidate that is new (the target's own picture changed so that it may step to another place) is made. The carried list is TESTED EQUAL to the list made afresh.
//
// INTERFACE (written before the body; who calls it: the harness of 79.69, the chain `endchain::run_chain`, the print drivers).
//   `Carry::new() -> Carry`                                the memory of one asker's imagining: the last position's rows and the ends made there (candidate by candidate, with their read sets). Empty at first.
//   `imagine_end_carried(&EndAsk, &mut Carry) -> (EndList, CarryStats)`   the list as `imagine_end` makes it, from the carried ends where the changed rows do not touch them. `CarryStats { kept, remade, new, changed_places, nodes }`.
//                                                          Nothing else is changed: the same limits, judge, prior and rule of run-on must be given at every call (they are part of what is carried; a call that changes one starts again).
//   `lists_equal(&EndList, &EndList) -> Vec<String>`        the differences between two lists (the candidate, the price, the safe flag, the first moves, the lacks, the left ones): empty when equal.
// A limit, named: the read set is the places ARRIVAL's walk and the picture looked at and the units bearing on them; a change in the graph that is not a place's unit or a `bear` row (a row the game's rules write that is neither) is not seen. The test counts the differences.

/// What the carry remembers of one candidate.
#[derive(Debug, Clone)]
struct Kept { q: Place, made: Made, rows: Rows }

type Snapshot = (Vec<Option<(Role, Kind)>>, BTreeSet<(Place, Place)>);

/// The memory of one position's ends.
#[derive(Debug, Clone, Default)]
pub struct Carry {
    key: Option<(Role, Role, Kind, u32, u64, bool, Option<Role>)>,
    /// per place: the unit that stands there (owner, kind), and the `bear` rows (the unit's place, the place borne on) of the position the ends were made at
    seen: Option<Snapshot>,
    at: Option<Place>,
    entries: Vec<Kept>,
    /// the narrow read set (the picture and the places of the cheapest ways, with the units that bear on them) instead of the whole walk of arrival: it keeps more and is not sound (a way shorter than the cheapest may stand in what was not read); the test counts the differences
    narrow: bool,
}

impl Carry { pub fn new() -> Carry { Carry::default() } pub fn narrow() -> Carry { Carry { narrow: true, ..Carry::default() } } pub fn forget(&mut self) { *self = Carry { narrow: self.narrow, ..Carry::default() }; } pub fn is_empty(&self) -> bool { self.key.is_none() } }

/// What carrying did at one call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CarryStats { pub kept: usize, pub remade: usize, pub new: usize, pub changed_places: usize, pub nodes: u64 }

fn snapshot(part: &PositionPart) -> Snapshot {
    let who: Vec<Option<(Role, Kind)>> = part.occupant.iter().map(|&o| if o == 0 { None } else { let u = part.units[o as usize - 1]; Some((u.owner, u.kind)) }).collect();
    let bears = part.bears().iter().map(|r| (part.units[r.unit].at, r.place)).collect();
    (who, bears)
}

/// The read set of an end made at a position, one step wider: the places of the units that bear on its places and the places those units bear on.
fn widen(part: &PositionPart, read: &[Place]) -> Vec<Place> {
    let mut out: Vec<Place> = read.to_vec();
    for r in part.bears() {
        let at = part.units[r.unit].at;
        if read.contains(&r.place) { out.push(at); }
        if read.contains(&at) { out.push(r.place); }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// THE IMAGINED ENDS, CARRIED (see the part's header).
pub fn imagine_end_carried<G: Game + Placed, J: Judge>(a: &EndAsk<G, J>, carry: &mut Carry) -> (EndList, CarryStats) {
    let part = a.board.position(a.game, a.state);
    let mut out = EndList::default();
    let mut stats = CarryStats::default();
    let c = match candidates(a, &part) { Ok(c) => c, Err(u) => { out.unread = Some(u); carry.forget(); return (out, stats); } };
    out.at = Some(c.at);
    out.steps_to = c.steps_to.clone();
    let key = (a.asker, a.target.side, a.target.kind, a.limits.k, a.limits.nodes, a.xray, a.game.mover(a.state));
    let now = snapshot(&part);
    let changed: BTreeSet<Place> = match (&carry.key, &carry.seen) {
        (Some(k), Some((who, bears))) if *k == key => {
            let mut ch = BTreeSet::new();
            for (p, (x, y)) in who.iter().zip(now.0.iter()).enumerate() { if x != y { ch.insert(p as Place); } }
            for (x, y) in bears.symmetric_difference(&now.1).map(|p| (p.0, p.1)) { ch.insert(x); ch.insert(y); }
            ch
        }
        _ => { carry.entries.clear(); carry.at = None; BTreeSet::new() }
    };
    stats.changed_places = changed.len();
    let usable = carry.at == Some(c.at);
    let places = a.game.place_names();
    let mut next: Vec<Kept> = vec![];
    let mut spent = 0u64;
    for (order, (q, via)) in c.cands.iter().enumerate() {
        out.made += 1;
        let rows = if *q == c.at { c.here } else { read_rows(a.board, &part, a.target.side, c.dirs, c.at, *q, &c.borne) };
        let old = if usable { carry.entries.iter().find(|k| k.q == *q) } else { None };
        let (m, was_kept) = match old {
            // not touched by a changed place, the picture there is what it was, and it was not cut by the budget: kept as it is
            Some(k) if k.made.left != Some(Why::CutByBudget) && k.rows == rows && (if carry.narrow { &k.made.narrow } else { &k.made.read }).iter().all(|p| !changed.contains(p)) => {
                stats.kept += 1;
                let mut m = k.made.clone();
                if let Some(e) = m.listed.as_mut() { e.order = order; e.step = via.map(|d| Step { from: places[c.at as usize].clone(), to: places[*q as usize].clone(), dir: d }); }
                m.nodes = 0;
                (m, true)
            }
            other => {
                if other.is_some() { stats.remade += 1; } else { stats.new += 1; }
                if spent >= a.limits.nodes { (Made { listed: None, left: Some(Why::CutByBudget), read: vec![], narrow: vec![], nodes: 0 }, false) }
                else { let m = make_candidate(a, &part, c.at, c.dirs, &c.borne, &c.here, *q, *via, order, a.limits.nodes - spent, u32::MAX); spent += m.nodes; (m, false) }
            }
        };
        out.nodes += m.nodes;
        // what is kept is the read set widened over THIS position's bear rows (a kept end keeps the one it had: nothing it reads has changed)
        let mut kept_made = m.clone();
        if !was_kept { kept_made.read = widen(&part, &m.read); kept_made.narrow = widen(&part, &m.narrow); }
        match (m.listed, m.left) { (Some(e), _) => out.ends.push(e), (None, Some(why)) => out.left.push(Left { at: *q, at_name: places[*q as usize].clone(), why }), _ => {} }
        next.push(Kept { q: *q, made: kept_made, rows });
    }
    sort_ends(&mut out.ends);
    stats.nodes = out.nodes;
    carry.key = Some(key);
    carry.seen = Some(now);
    carry.at = Some(c.at);
    carry.entries = next;
    (out, stats)
}

/// The differences between two lists of ends (empty: equal): what a caller compares to say a carried list is the list made afresh.
pub fn lists_equal(x: &EndList, y: &EndList) -> Vec<String> {
    let mut d = vec![];
    let sig = |e: &ImaginedEnd| (e.at_name.clone(), e.price, e.safe, e.first_moves(), e.first_moves_safe(), e.lacks(), e.kept(), e.step.as_ref().map(|s| (s.from.clone(), s.to.clone(), s.dir)), e.rows, e.order);
    if x.ends.len() != y.ends.len() { d.push(format!("{} ends against {}", x.ends.len(), y.ends.len())); }
    for (i, (a, b)) in x.ends.iter().zip(y.ends.iter()).enumerate() { if sig(a) != sig(b) { d.push(format!("end {i}: {} (price {}) against {} (price {})", a.at_name, a.price, b.at_name, b.price)); } }
    let lf = |l: &Left| (l.at_name.clone(), format!("{:?}", l.why));
    let (mut lx, mut ly): (Vec<_>, Vec<_>) = (x.left.iter().map(lf).collect(), y.left.iter().map(lf).collect());
    lx.sort();
    ly.sort();
    if lx != ly { d.push(format!("left out {lx:?} against {ly:?}")); }
    d
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.75 STEP 4: THE END AS A GOAL

/// THE END OF A LEADER AS ONE GOAL of the asker (plan 79.75 step 4; SYSTEM_SPEC 11 table row "The makers of goals"): the picture's rows (the lacks that do not hold, the closed places kept closed) and the row that the leader stands where the end puts it, as an 'and' of layer 0.
/// A maker returns a formula and what it read; the tree plans it (the price by the roll of moves stays only as the order the ends are listed in and as the check of a measure).
pub fn end_goal<G: Game + Placed>(g: &G, asker: Role, leader: Kind, e: &ImaginedEnd) -> crate::subgoal::Goal { end_goal_rows(g, asker, leader, &e.need, e.at) }

/// The end as one goal from a need and the place the target stands on (the one body of `end_goal`; PLAN 79.77: a picture without a price has no `ImaginedEnd`).
pub fn end_goal_rows<G: Game + Placed>(g: &G, asker: Role, leader: Kind, need: &Need, at: Place) -> crate::subgoal::Goal {
    use cs_base::logic::Formula;
    let (roles, kinds, places) = (g.roles(), g.kind_names(), g.place_names());
    let mut rows: Vec<Formula> = need.unmet.iter().cloned().map(Formula::Lit).collect();
    rows.push(Formula::Lit(Lit::pos(UNIT, &[roles[g.other(asker)].as_str(), kinds[leader as usize].as_str(), places[at as usize].as_str()])));
    crate::subgoal::Goal::says(asker, Formula::And(rows))
}
