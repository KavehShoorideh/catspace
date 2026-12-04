//! PLAN 79.69 PART B, LAYER 4: THE READING UNDER A NEED CUT TO THREATS AND THEIR ANSWERS (SYSTEM_SPEC 11 block "Three additions to the imagination layer", item (ii); ledger rows 69, 68, 39; piece: tactical reasoner). Game-free: it names no game, kind or place.
//!
//! THE WORK. The arrival price of a need with the other side passing is the order of a threat: the number of the asker's own moves after which the rows hold. Under a need, the reading below reads of the ASKER's moves only those after which that price is not higher than before (a move after which
//! arrival finds no way within the price the position had is cut), and of the OTHER side's replies only those that touch a place of the need's read set (and the replies the rules force: where none touches the set and the game has a pass, the other side passes; where it has none, every legal
//! reply is read). What is cut is counted. An answer got with a cut is MARKED CUT: it is an order of moves for the wake, never a proof, until `needask::ask_need` (the sound reading without the cut) says the same. The reading's semantics are those of `needask`'s "by force": the unmet rows
//! hold at a position where the asker is to move or the game is over, after every reply read, within `depth` plies.
//!
//! INTERFACE (written before the body).
//!   `CutAsk { game, board, state, need, side, k, depth, nodes, judge, places }`   what it takes: the game and board, the state, the need (`need::Need`, its `unmet` rows are the goal), the asker, `k` (the own moves arrival may use for the price: the caller's), the depth in plies, the budget of positions
//!                                   (a bound: past it the answer is a gap), the judge arrival's price reads, and `places`: the need's read set as places (`ImaginedEnd::need_places`).
//!   `ask_cut(&CutAsk) -> CutAnswer { verdict, mark, counts, nodes }`   `verdict`: `ByForce { line, plies }` (the first line the cut reading holds), `NotReached { depth }` (every line of the cut reading failed: a statement about the cut reading only), `Gap` (the budget cut it);
//!                                   `mark` is always "CUT"; `counts`: asker moves read and cut, replies read and cut, replies passed over by a pass, positions.
//!   Called by: the harness of 79.69 (tests/endpicture_harness_79_69.rs), the chain `endchain::run_chain` (the reading of a goal), the print drivers. Nothing in the wake calls it unless part F's door is built.
use crate::arrival::{arrive_rows, Roll, Said};
use crate::ledger::Judge;
use crate::need::Need;
use cs_game::graph::Static;
use cs_game::placed::{Place, Placed};
use cs_game::{Game, Role};

/// The word a line holds where the other side passed (no reply touched the read set).
pub const PASS: &str = "~pass";

pub struct CutAsk<'a, G: Game + Placed, J: Judge> {
    pub game: &'a G,
    pub board: &'a Static,
    pub state: &'a G::State,
    pub need: &'a Need,
    pub side: Role,
    pub k: u32,
    pub depth: i32,
    pub nodes: u64,
    pub judge: &'a J,
    pub places: &'a [Place],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CutVerdict { ByForce { line: Vec<String>, plies: i32 }, NotReached { depth: i32 }, Gap }

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CutCounts { pub own_read: u64, pub own_cut: u64, pub replies_read: u64, pub replies_cut: u64, pub passed: u64, pub positions: u64 }

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CutAnswer { pub verdict: CutVerdict, pub mark: &'static str, pub counts: CutCounts, pub nodes: u64 }

struct Reader<'a, 'b, G: Game + Placed, J: Judge> { a: &'b CutAsk<'a, G, J>, counts: CutCounts, nodes: u64, gap: bool }

impl<G: Game + Placed, J: Judge> Reader<'_, '_, G, J> {
    /// The ways of arrival at `s` within `k` own moves: (the least number of moves, nodes).
    fn price(&mut self, s: &G::State, k: u32) -> Option<u32> {
        let ar = arrive_rows(self.a.game, self.a.board, s, self.a.side, &self.a.need.unmet, k, self.a.judge, Roll::any());
        self.nodes += ar.nodes + 1;
        match &ar.said { Said::Ways(w) => w.iter().map(|x| x.moves.len() as u32).min(), _ => None }
    }

    fn holds(&mut self, s: &G::State) -> bool { self.price(s, 0) == Some(0) }

    /// The replies read after the asker's move to `s1`: those that touch the read set, or the rules' forced ones (see the header). `None` in the second place: the other side passes.
    fn replies(&mut self, s1: &G::State) -> (Vec<G::Move>, bool) {
        let all = self.a.game.moves(s1);
        let total = all.len() as u64;
        let touching: Vec<G::Move> = all.iter().filter(|m| { let (f, t) = self.a.game.move_ends(s1, m); self.a.places.contains(&f) || self.a.places.contains(&t) }).cloned().collect();
        if !touching.is_empty() { self.counts.replies_cut += total - touching.len() as u64; self.counts.replies_read += touching.len() as u64; return (touching, false); }
        if self.a.game.pass(s1).is_some() { self.counts.replies_cut += total; self.counts.passed += 1; return (vec![], true); }
        self.counts.replies_read += total;
        (all, false)
    }

    /// Whether the asker, to move at `s`, holds the unmet rows after every reply read within `plies` plies; the line to where they hold.
    fn reach(&mut self, s: &G::State, plies: i32) -> Option<Vec<String>> {
        if self.nodes >= self.a.nodes { self.gap = true; return None; }
        self.counts.positions += 1;
        let g = self.a.game;
        if self.holds(s) { return Some(vec![]); }
        if plies < 2 || g.outcome(s).is_some() { return None; }
        let Some(p0) = self.price(s, self.a.k) else { return None };
        for m in g.moves(s) {
            let s1 = g.apply(s, &m);
            self.nodes += 1;
            let name = g.move_name(s, &m);
            if g.outcome(&s1).is_some() { if self.holds(&s1) { self.counts.own_read += 1; return Some(vec![name]); } continue; }
            // the asker's move is read where arrival still finds a way within the price the position had
            if self.price(&s1, p0).is_none() { self.counts.own_cut += 1; continue; }
            self.counts.own_read += 1;
            let (replies, passed) = self.replies(&s1);
            let mut longest: Vec<String> = vec![name.clone()];
            let mut all = true;
            if passed {
                let s2 = g.pass(&s1).expect("a pass was offered");
                match self.reach(&s2, plies - 2) { Some(l) => { longest.push(PASS.to_string()); longest.extend(l); } None => all = false }
            } else {
                if replies.is_empty() { continue; }
                for r in replies {
                    let s2 = g.apply(&s1, &r);
                    self.nodes += 1;
                    let rn = g.move_name(&s1, &r);
                    let ok = if g.outcome(&s2).is_some() { if self.holds(&s2) { Some(vec![]) } else { None } } else { self.reach(&s2, plies - 2) };
                    match ok {
                        Some(l) => { let mut x = vec![name.clone(), rn]; x.extend(l); if x.len() > longest.len() { longest = x; } }
                        None => { all = false; break; }
                    }
                }
            }
            if all { return Some(longest); }
            if self.gap { return None; }
        }
        None
    }
}

/// THE READING CUT TO THREATS AND THEIR ANSWERS (see the header).
pub fn ask_cut<G: Game + Placed, J: Judge>(a: &CutAsk<G, J>) -> CutAnswer {
    let mut r = Reader { a, counts: CutCounts::default(), nodes: 0, gap: false };
    let got = r.reach(a.state, a.depth);
    let verdict = match got { Some(line) => CutVerdict::ByForce { plies: line.len() as i32, line }, None if r.gap => CutVerdict::Gap, None => CutVerdict::NotReached { depth: a.depth } };
    CutAnswer { verdict, mark: "CUT", counts: r.counts, nodes: r.nodes }
}
