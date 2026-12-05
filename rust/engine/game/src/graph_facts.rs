//! PLAN 79.27 PART B (SYSTEM_SPEC 11 "the layers", "Layer 4 takes a goal as an input"; ledger rows 36, 14; piece: rules; plan 79.34: moved up from layer 1, since the fact form of the relations that follow from how things move is layer 2's). THE FACTS OF THE GRAPH AS A PATTERN READS THEM, taken from the live graph as it stands (no graph is made anew): the rows a statement's
//! pattern (layer 1's `Statement`, bound by layer 0's matcher) is matched over when the position is the graph that `LiveGraph` keeps step by step.
//!
//! INTERFACE.
//!   `FactReader::new(board, Some(pattern))`   a reader that makes only the rows some literal of the pattern unifies with (the others cannot take part in any join, so the bindings are the same as over every row); `None`: every row.
//!   `FactReader::facts(&self, &LiveGraph)`    the rows of the graph as it now is, sorted and distinct.
//!   Called by: layer 4's search to a statement (cs_tactics::reach) and this file's test.
//! THE RELATIONS (the words of the relations the rules make are `relations.rs`'s; those of what is seen are layer 1's `cs_rep::fact`; nothing names a game):
//!   `unit(owner kind place)`            a unit stands there
//!   `bear(owner kind place target)`     the unit bears on the target place (a place held by its own side counts: it guards it)
//!   `may_move(owner kind place to)`     the unit may move to the place in one move
//!   `tempo(owner)`                      the side to move
//!   `on_line(place line)`               the place lies on the line (the line's text is its graph node's id); static
//!   `on_edge(place direction)`          the place is on the edge under the direction; static
use crate::relations::{UnitRelations, BEAR as BEAR_REL, MAY_MOVE as MAY_MOVE_REL};
use cs_rep::Sym;
use cs_rep::fact::{Fact, ON_EDGE, ON_LINE, UNIT};
use cs_rep::graph::Board;
use cs_rep::lemma::{Arg, Lit};
use cs_rep::live::LiveGraph;
use std::collections::BTreeSet;

pub const BEAR: &str = BEAR_REL.word;
pub const MAY_MOVE: &str = MAY_MOVE_REL.word;
pub const TEMPO: &str = "tempo";

/// Whether a row (relation, args) unifies with some literal as the pattern's rows are chosen: the same relation and arity and equal constants (a variable used twice is left to the join). PLAN 79.85: names compared as numbers.
fn fits(lits: &[Lit], relation: Sym, args: &[Sym]) -> bool {
    lits.iter().any(|l| l.relation == relation && l.args.len() == args.len() && l.args.iter().zip(args).all(|(a, v)| match a { Arg::Const(c) => c == v, Arg::Var(_) => true }))
}

/// The relation words of the rows this reader makes, as numbers (PLAN 79.85: interned once, not at every row).
#[derive(Clone, Copy)]
struct Words { unit: Sym, bear: Sym, may_move: Sym, tempo: Sym, on_line: Sym, on_edge: Sym }

/// PLAN 79.90 THE METER, layer 2: the facts of a position read off the graph by the reader.
static FACTS_READ: cs_rep::meter::Point = cs_rep::meter::Point::new("graph.facts_read", 2);

pub struct FactReader { keep: Option<Vec<Lit>>, words: Words, roles: Vec<Sym>, kinds: Vec<Sym>, places: Vec<Sym>, statics: Vec<Fact> }

impl FactReader {
    pub fn new(board: &Board, pattern: Option<&[Lit]>) -> FactReader {
        let keep = pattern.map(|p| p.to_vec());
        let words = Words { unit: Sym::of(UNIT), bear: Sym::of(BEAR), may_move: Sym::of(MAY_MOVE), tempo: Sym::of(TEMPO), on_line: Sym::of(ON_LINE), on_edge: Sym::of(ON_EDGE) };
        let mentions = |rel: Sym| keep.as_ref().is_none_or(|k| k.iter().any(|l| l.relation == rel));
        let ok = |rel: Sym, args: &[Sym]| keep.as_ref().is_none_or(|k| fits(k, rel, args));
        let mut statics = vec![];
        // a static relation no literal of the pattern names has no row to make (the same rows as asking each one)
        if mentions(words.on_line) {
            for (li, l) in board.lines.iter().enumerate() {
                let line = Sym::of(board.nodes[board.line_node[li] as usize].id.as_str());
                for p in &l.places { let pn = board.names.place_syms()[*p as usize]; if ok(words.on_line, &[pn, line]) { statics.push(Fact { relation: words.on_line, args: vec![pn, line] }); } }
            }
        }
        if mentions(words.on_edge) {
            for (d, dn) in board.directions.iter().enumerate() {
                let dn = Sym::of(dn.as_str());
                for (p, pn) in board.names.place_syms().iter().enumerate() { if board.edge_distance[d][p] == 0 && ok(words.on_edge, &[*pn, dn]) { statics.push(Fact { relation: words.on_edge, args: vec![*pn, dn] }); } }
            }
        }
        FactReader { keep, words, roles: board.names.role_syms().to_vec(), kinds: board.names.kind_syms().to_vec(), places: board.names.place_syms().to_vec(), statics }
    }

    fn wants(&self, relation: Sym, args: &[Sym]) -> bool { self.keep.as_ref().is_none_or(|k| fits(k, relation, args)) }

    /// The rows as they come (not sorted; a row may stand twice): what a join reads.
    pub fn rows(&self, live: &LiveGraph) -> Vec<Fact> {
        let _m = cs_rep::meter::span(&FACTS_READ);
        let w = self.words;
        let mut out: Vec<Fact> = self.statics.clone();
        if let Some(t) = live.tempo() { let r = self.roles[t]; if self.wants(w.tempo, &[r]) { out.push(Fact { relation: w.tempo, args: vec![r] }); } }
        for u in live.units() {
            let (o, k, p) = (self.roles[u.owner], self.kinds[u.kind as usize], self.places[u.at as usize]);
            if self.wants(w.unit, &[o, k, p]) { out.push(Fact { relation: w.unit, args: vec![o, k, p] }); }
            for (rel, list) in [(w.bear, u.bears()), (w.may_move, u.reach())] {
                for &q in list {
                    let qn = self.places[q as usize];
                    if self.wants(rel, &[o, k, p, qn]) { out.push(Fact { relation: rel, args: vec![o, k, p, qn] }); }
                }
            }
        }
        out
    }

    /// The rows sorted and distinct (the canonical form the memories compare by).
    pub fn facts(&self, live: &LiveGraph) -> Vec<Fact> {
        let set: BTreeSet<Fact> = self.rows(live).into_iter().collect();
        set.into_iter().collect()
    }
}
