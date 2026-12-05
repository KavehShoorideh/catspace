//! PLAN 79.79, WHAT AN ENTRY ASKS IS WHAT IT READS (SYSTEM_SPEC 11 block "A fact is held as numbers, not as text ... an entry's read set is what it asked, recorded by the memory, not what it declares"; ledger rows 77, 78, 86, 89; piece: tactical reasoner, layer 4 on layer 1's reader).
//! Game-free: it names no object of a game; a place, a kind and a role are what the game named, held as numbers (`Sym`) from the one table of names.
//!
//! INTERFACE (written before the body; called by `reading.rs` and `entries.rs` only).
//!   `Terms::of(game) -> Terms`          the names of the relations this layer asks about and of the game's places, kinds and roles, as `Sym`, made once per analysis.
//!   `Asked { rd, t, board }`            the pointed questions of an entry, each RECORDED by the memory's reader (`cs_rep::working::Reader`); nothing here keeps a read set of its own and no caller writes one:
//!     `unit_at(place)`                  what stands on a place: the rows `unit(?, ?, place)`.
//!     `line(a, b)`                      the places strictly between a and b over every line they share (what can shut the way): their unit rows.
//!     `block(target)`                   the target's place and every place a line to it runs over (what can shut a bearer's line to it).
//!     `bears_on(place)`                 the rows `bear(?, ?, ?, place)`: who bears on the place (what the exchange there reads).
//!     `step(side, kind, from, stop)`    what one step of a unit reads: the unit's own place, the rule's row `may_move`, the stop and the places between.
//!     `ranged(from)`                    what layer 2 answered about ANOTHER PLACE (the places a unit would reach from `from`): layer 2 does not name the rows its answer depended on, so the places the question ranged over (every place that shares a line with `from`) are recorded; said in the BUILT note.
//!     `row(&Lit)`                       a literal row the goal needs to go on holding: the row with its fixed arguments.
//!     `side_units(side)`                a question over a WHOLE SIDE: `wide`, counted, named with its cause (the list of means of a goal asks it; no means and no defect does).
//! The reader's record becomes the entry's read set (`entries.rs`); a test fails when an entry of kind means or defect has made a wide call.
use cs_game::graph::Static;
use cs_game::graph_facts::{BEAR, MAY_MOVE};
use cs_game::placed::{Kind, Place, Placed};
use cs_game::Role;
use cs_base::logic::Sym;
use cs_rep::fact::UNIT;
use cs_rep::lemma::{Arg, Lit};
use cs_rep::working::Reader;

/// The cause named by the one wide call that remains (the list of means of a goal): said once, here.
pub const CAUSE_OWN_UNITS: &str = "the units of the side the goal is for (the list of means)";

/// The names of the relations asked about and of the game's places, kinds and roles, as numbers.
pub struct Terms { pub unit: Sym, pub bear: Sym, pub may_move: Sym, pub places: Vec<Sym>, pub kinds: Vec<Sym>, pub roles: Vec<Sym> }

impl Terms {
    pub fn of<G: Placed + cs_game::Game>(g: &G) -> Terms {
        Terms { unit: Sym::of(UNIT), bear: Sym::of(BEAR), may_move: Sym::of(MAY_MOVE), places: g.place_names().iter().map(|p| Sym::of(p)).collect(), kinds: g.kind_names().iter().map(|k| Sym::of(k)).collect(), roles: g.roles().iter().map(|r| Sym::of(r)).collect() }
    }
}

/// The pointed questions of one reading, each recorded by the reader.
pub struct Asked<'a> { pub rd: &'a Reader<'a>, pub t: &'a Terms, pub board: &'a Static }

impl<'a> Asked<'a> {
    pub fn new(rd: &'a Reader<'a>, t: &'a Terms, board: &'a Static) -> Asked<'a> { Asked { rd, t, board } }

    /// What stands on a place.
    pub fn unit_at(&self, p: Place) { self.rd.note(self.t.unit, &[None, None, Some(self.t.places[p as usize])]); }

    /// The places strictly between two places over every line they share.
    pub fn line(&self, a: Place, b: Place) {
        for l in self.board.board().common_lines(a, b) { for q in self.board.board().strictly_between(l, a, b) { self.unit_at(q); } }
    }

    /// The target's place and every place a line to it runs over.
    pub fn block(&self, target: Place) {
        self.unit_at(target);
        for a in 0..self.t.places.len() as Place { if a != target { self.line(a, target); } }
    }

    /// Who bears on a place.
    pub fn bears_on(&self, p: Place) { self.rd.note(self.t.bear, &[None, None, None, Some(self.t.places[p as usize])]); }

    /// What one step of a unit reads.
    pub fn step(&self, side: Role, kind: Kind, from: Place, stop: Place) {
        self.unit_at(from);
        self.rd.note(self.t.may_move, &[Some(self.t.roles[side]), Some(self.t.kinds[kind as usize]), Some(self.t.places[from as usize]), Some(self.t.places[stop as usize])]);
        self.unit_at(stop);
        self.line(from, stop);
    }

    /// What layer 2 answered about ANOTHER PLACE (the places a unit would reach from `from`): layer 2 does not name the rows its answer depended on, so the places the question RANGED OVER are recorded: the place asked from, every place that shares a line with it, and every place a unit of that kind there would bear on (a jump is no line).
    pub fn ranged<G: Placed + cs_game::Game>(&self, g: &G, s: &G::State, owner: Role, kind: Kind, from: Place) {
        self.unit_at(from);
        for q in 0..self.t.places.len() as Place { if q != from && !self.board.board().common_lines(from, q).is_empty() { self.unit_at(q); } }
        for q in g.bearing_from(s, owner, kind, from) { self.unit_at(q); }
    }

    /// A literal row that must go on holding, with its fixed arguments.
    pub fn row(&self, l: &Lit) {
        let fixed: Vec<Option<Sym>> = l.args.iter().map(|a| match a { Arg::Const(c) => Some(*c), Arg::Var(_) => None }).collect();
        self.rd.note(l.relation, &fixed);
    }

    /// The places a literal row names (its constants that are places), asked after a unit leaves: what can shut a line to them.
    pub fn row_places(&self, l: &Lit) {
        for a in &l.args { if let Arg::Const(c) = a { if let Some(p) = self.t.places.iter().position(|x| x == c) { self.block(p as Place); } } }
    }

    /// A question over a whole side: counted and named.
    pub fn side_units(&self, side: Role) { self.rd.wide_note(CAUSE_OWN_UNITS, self.t.unit, &[Some(self.t.roles[side]), None, None]); }
}
