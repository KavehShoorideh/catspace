//! THE THREAT READER, the Rust kind (branch `explain`, 2026-12-18): `catspace/incubator/analyst/experiments/threats/threat_reader.py` ported step by
//! step, the Python staying the oracle. The method, the goal and where a forced line stops are as written there (lambda search, Thomsen 2000,
//! definitions 1 and 2; the goal mate or material by the exchange on the place). Nothing is redesigned: each function below names the Python one it
//! mirrors, and does what that one does, in the same order, so that the positions made (the fuse) agree as well as the answers.
//!
//! INTERFACE (who calls: `lib.rs`, the Python-facing functions; `requirements.rs`, the mate question of the draw by what is missing).
//!   exchange_gain(pos, m) -> pawns        stake_of(pos, m) -> pawns        king_squares(pos, side) -> squares
//!   draws(h, m, fuse) -> Option<Obtained> lowest_order(h, attacker, floor, goal, highest, since_root, fuse) -> LowestOrder
//!   most_at_stake(h, attacker, since_root, fuse) -> AtStake

use std::rc::Rc;

use rustc_hash::FxHashMap;
use shakmaty::{attacks, Chess, Color, Move, Position, Role, Square};

use crate::limits as L;
use crate::rules::{self, game_over, key, legal, pass, pieces, play, py_to, stepper_attacks, Hist};

#[inline]
pub fn worth(r: Role) -> i32 {
    match r {
        Role::Pawn => L::WORTH.p,
        Role::Knight => L::WORTH.n,
        Role::Bishop => L::WORTH.b,
        Role::Rook => L::WORTH.r,
        Role::Queen => L::WORTH.q,
        Role::King => 0,
    }
}

/// the positions one question may make are spent (`threat_reader.Fuse`)
#[derive(Debug, Clone, Copy)]
pub struct Fuse;

// ------------------------------------------------------------------------------------------------------------------------ the goal

/// `_least_attacker`: the least unit of `side` that bears on `sq` with only `occupied` on the board (lines open as units leave). The units are those of
/// the board before the move, in python-chess's order: kind by kind from the pawn, each kind by square from a1; a unit whose square has left
/// `occupied` is gone. (The Python's `best` is never set, so its `break` never happens: the loop is the plain one, and so is this.)
pub(crate) fn least_attacker(pos: &Chess, side: Color, sq: Square, occupied: shakmaty::Bitboard) -> Option<(Square, Role)> {
    for kind in [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King] {
        for f in pieces(pos, kind, side) {
            if !occupied.contains(f) {
                continue;
            }
            if matches!(kind, Role::Bishop | Role::Rook | Role::Queen) {
                if (attacks::between(f, sq) & occupied).any() {
                    continue;
                }
                if attacks::ray(f, sq).is_empty() {
                    continue; // not on one line (and never the square itself: python-chess's BB_RAYS[sq][sq] is empty, as shakmaty's)
                }
                let straight = f.file() == sq.file() || f.rank() == sq.rank();
                if (kind == Role::Bishop && straight) || (kind == Role::Rook && !straight) {
                    continue;
                }
            } else if !stepper_attacks(kind, side, f).contains(sq) {
                continue;
            }
            return Some((f, kind));
        }
    }
    None
}

/// `exchange_gain`: what the mover is ahead by, in pawns, after `m` and the exchange on its place (the swap algorithm; each side may stop).
pub fn exchange_gain(pos: &Chess, m: &Move) -> i32 {
    let side = pos.turn();
    let to = py_to(m);
    let from = m.from().expect("a move on the board");
    let board = pos.board();
    let ep = m.is_en_passant();
    let mut gain0 = match board.role_at(to) {
        Some(t) => worth(t),
        None => {
            if ep {
                1
            } else {
                0
            }
        }
    };
    let mut moved = board.role_at(from).expect("a unit on the square moved from");
    if let Some(p) = m.promotion() {
        gain0 += worth(p) - 1;
        moved = p;
    }
    let mut gains: Vec<i32> = Vec::with_capacity(32);
    gains.push(gain0);
    let mut occupied = board.occupied().without(from);
    if ep {
        occupied = occupied.without(Square::from_coords(to.file(), from.rank()));
    }
    let (mut on_place, mut turn) = (moved, !side);
    let last_rank = to.rank() == shakmaty::Rank::First || to.rank() == shakmaty::Rank::Eighth;
    while let Some((f, kind)) = least_attacker(pos, turn, to, occupied) {
        if kind == Role::King && least_attacker(pos, !turn, to, occupied.without(f)).is_some() {
            break; // A KING DOES NOT TAKE onto a square the other side still bears on
        }
        // a pawn that takes on the last rank becomes a queen: that is won with the taking, and a queen then stands on the place
        let becomes = if kind == Role::Pawn && last_rank { Role::Queen } else { kind };
        let last = *gains.last().unwrap();
        gains.push(worth(on_place) + (worth(becomes) - worth(kind)) - last);
        occupied = occupied.without(f);
        on_place = becomes;
        turn = !turn;
    }
    for i in (1..gains.len()).rev() {
        gains[i - 1] = gains[i - 1].min(-gains[i]);
    }
    gains[0]
}

/// `stake_of`: WHAT `m` OBTAINS DIRECTLY, its stake in pawns: `MATE` for mate, what the exchange on its place leaves the mover ahead by for a taking or
/// a promotion (less what the other side obtains AT ONCE by mate or by a taking on another place: the race), else 0. A pure function of the position.
pub fn stake_of(pos: &Chess, m: &Move) -> i32 {
    let after = play(pos, m);
    if after.is_checkmate() {
        return L::MATE;
    }
    if !(rules::is_capture(m) || m.is_promotion()) {
        return 0;
    }
    let gain = exchange_gain(pos, m).max(0);
    if gain == 0 {
        return 0;
    }
    let to = py_to(m);
    let mut back = 0;
    for r in after.legal_moves() {
        if play(&after, &r).is_checkmate() {
            return 0;
        }
        if py_to(&r) != to && (rules::is_capture(&r) || r.is_promotion()) {
            back = back.max(exchange_gain(&after, &r));
        }
    }
    (gain - back).max(0)
}

/// `king_squares`: the squares the king of `side` can go to: next to it, not held by its own unit, not attacked once the king has left its square.
/// 0: BOXED.
pub fn king_squares(pos: &Chess, side: Color) -> usize {
    let b = pos.board();
    let k = b.king_of(side).expect("a king of the side");
    let mut x = b.clone();
    x.discard_piece_at(k);
    let occ = x.occupied();
    let own = b.by_color(side);
    attacks::king_attacks(k).into_iter().filter(|&q| !own.contains(q) && x.attacks_to(q, !side, occ).is_empty()).count()
}

/// What a move obtains, as `said` words it (`said`, and the two words of `draws`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Obtained {
    Mate,
    Material(i32),
    DrawRules,
    DrawEvery,
}

impl Obtained {
    pub fn text(&self) -> String {
        match *self {
            Obtained::Mate => "mate".to_string(),
            Obtained::Material(x) => format!("material, {x} pawns"),
            Obtained::DrawRules => "a draw: the game ends by the rules".to_string(),
            Obtained::DrawEvery => "a draw: after every reply there is no legal move, or the reply is mated".to_string(),
        }
    }
}

/// `said`
#[inline]
pub fn said(stake: i32) -> Obtained {
    if stake >= L::MATE {
        Obtained::Mate
    } else {
        Obtained::Material(stake)
    }
}

/// `obtains`: whether `m` obtains directly a goal of at least `floor` pawns at stake, and which.
pub fn obtains(pos: &Chess, m: &Move, floor: i32) -> Option<Obtained> {
    let g = stake_of(pos, m);
    if g >= floor && g > 0 {
        Some(said(g))
    } else {
        None
    }
}

/// `draws`: THE GOAL `draw by having no move`. `m` obtains it directly when the game ends drawn by the rules after it, or when after EVERY reply the
/// mover has no legal move and is not in check, or mates (by the trees for the goal `win` up to `DRAW_MATE_ORDER`, at `fuse`).
pub fn draws(h: &Hist, m: &Move, fuse: u64) -> Option<Obtained> {
    let after = play(h.pos, m);
    let ha = h.child(&after, Some(m));
    if after.is_checkmate() {
        return None;
    }
    if game_over(&ha) {
        return Some(Obtained::DrawRules);
    }
    let mover = !after.turn();
    for r in legal(&after) {
        let c = play(&after, &r);
        let hc = ha.child(&c, Some(&r));
        if c.is_stalemate() {
            continue;
        }
        if game_over(&hc) || lowest_order(&hc, mover, L::MATE, Goal::Win, Some(L::draw_mate_order() as i64), true, fuse).order.is_none() {
            return None;
        }
    }
    Some(Obtained::DrawEvery)
}

// ------------------------------------------------------------------------------------------------------------------------ the trees

/// The goal of the trees: `win` (mate or material of at least the floor), `draw` (the draw by having no move). Any other word the Python takes as
/// "not win" where it asks `!= "win"` and as "not draw" where it asks `== "draw"`; so does this.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Goal {
    Win,
    Draw,
    Other,
}

impl Goal {
    pub fn of(word: &str) -> Goal {
        match word {
            "win" => Goal::Win,
            "draw" => Goal::Draw,
            _ => Goal::Other,
        }
    }
}

/// Why a line stops, word for word the Python's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Goal(Obtained),
    NoDirect,
    NoThreat,
    DefenderEnds,
    NothingAnswers,
    DepthAttacker,
    DepthDefender,
}

impl Why {
    pub fn text(&self) -> String {
        match *self {
            Why::Goal(o) => format!("the goal is obtained: {}", o.text()),
            Why::NoDirect => "no move obtains the goal directly".to_string(),
            Why::NoThreat => "the attacker has no move that threatens at this order: the line is no longer forced".to_string(),
            Why::DefenderEnds => "the defender ends the game".to_string(),
            Why::NothingAnswers => "the defender has no move that answers: the lower threat is carried out".to_string(),
            Why::DepthAttacker => "the depth is met with the attacker to move: not decided".to_string(),
            Why::DepthDefender => "the depth is met with the defender to move: not decided".to_string(),
        }
    }

    /// `"depth" in why`
    #[inline]
    fn of_depth(&self) -> bool {
        matches!(self, Why::DepthAttacker | Why::DepthDefender)
    }
}

/// A line of moves, shared between the trees that hold it (the Python's `[m] + line`).
#[derive(Clone, Default)]
pub struct Line(Option<Rc<Link>>);

struct Link {
    mv: Move,
    next: Line,
    len: usize,
}

impl Line {
    pub fn empty() -> Line {
        Line(None)
    }
    pub fn cons(mv: Move, next: Line) -> Line {
        let len = next.len() + 1;
        Line(Some(Rc::new(Link { mv, next, len })))
    }
    pub fn one(mv: Move) -> Line {
        Line::cons(mv, Line::empty())
    }
    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |l| l.len)
    }
    pub fn moves(&self) -> Vec<Move> {
        let mut out = Vec::with_capacity(self.len());
        let mut at = &self.0;
        while let Some(l) = at {
            out.push(l.mv.clone());
            at = &l.next.0;
        }
        out
    }
    pub fn ucis(&self) -> Vec<String> {
        self.moves().iter().map(rules::uci).collect()
    }
}

/// `(1 or 0, line, why the line stops)`
#[derive(Clone)]
pub struct Val {
    pub v: bool,
    pub line: Line,
    pub why: Why,
}

#[inline]
fn val(v: bool, line: Line, why: Why) -> Val {
    Val { v, line, why }
}

/// `Trees`: the trees of one attacker at one root. `value(h, n, d)` -> (1 or 0, line, why the line stops).
pub struct Trees {
    attacker: Color,
    floor: i32,
    goal: Goal,
    /// HOW MATERIAL IS JUDGED, the door with two kinds (see the Python): since the root of the trees (asked), or by the move alone (the kind kept)
    since_root: bool,
    base: Option<i32>,
    memo: FxHashMap<(u128, u8, i8), Val>,
    pub made: u64,
    fuse: u64,
    /// THE TAKINGS SET ASIDE (`most_at_stake`, the race at the end of a line): a move of the attacker, at the position it stood in, that these trees
    /// may not use. Empty unless set.
    pub barred: Vec<(u128, Move)>,
}

impl Trees {
    pub fn new(attacker: Color, floor: i32, goal: Goal, since_root: bool, fuse: u64) -> Trees {
        Trees { attacker, floor, goal, since_root, base: None, memo: FxHashMap::default(), made: 0, fuse, barred: Vec::new() }
    }

    /// `_balance`
    fn balance(&self, pos: &Chess) -> i32 {
        let mut s = 0;
        for r in [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King] {
            s += worth(r) * (pieces(pos, r, self.attacker).count() as i32 - pieces(pos, r, !self.attacker).count() as i32);
        }
        s
    }

    /// `_obtains`
    fn obtains(&self, h: &Hist, m: &Move) -> Option<Obtained> {
        if self.goal != Goal::Win {
            return draws(h, m, self.fuse);
        }
        if !self.since_root {
            return obtains(h.pos, m, self.floor);
        }
        let g = stake_of(h.pos, m);
        if g >= L::MATE {
            return Some(said(g));
        }
        let net = self.balance(h.pos) - self.base.expect("the root is set at the first value") + g;
        if g > 0 && net >= self.floor {
            Some(said(net))
        } else {
            None
        }
    }

    /// `value`
    pub fn value(&mut self, h: &Hist, n: usize, d: i32) -> Result<Val, Fuse> {
        if self.base.is_none() {
            self.base = Some(self.balance(h.pos)); // the first position asked is the root of these trees
        }
        let k = (key(h.pos), n as u8, d as i8);
        if let Some(r) = self.memo.get(&k) {
            return Ok(r.clone());
        }
        self.made += 1;
        if self.made > self.fuse {
            return Err(Fuse);
        }
        let r = if h.pos.turn() == self.attacker { self.attacker_to_move(h, n, d)? } else { self.defender_to_move(h, n, d)? };
        self.memo.insert(k, r.clone());
        Ok(r)
    }

    /// `lower`: whether a tree of an order below n has value 1 at `h` (attacker to move). The Python returns the tree; every caller asks only
    /// whether there is one.
    fn lower(&mut self, h: &Hist, n: usize, d: i32) -> Result<bool, Fuse> {
        for i in 0..n {
            let di = if i == 0 { d.min(L::depth_of_order(0)) } else { d };
            if self.value(h, i, di)?.v {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// `threatens`: `h` is after an attacker move: whether that move is of order n (the defender passing, a lower tree has value 1). In check there is
    /// no pass: the defender must answer and the threat stands (ours). NO PASS AGAINST A BOXED KING: every real move of a boxed side is read.
    /// The Python returns the lower tree, ("check", ...) or None; every caller asks only whether it is None.
    pub(crate) fn threatens(&mut self, h: &Hist, n: usize, d: i32) -> Result<bool, Fuse> {
        let pos = h.pos;
        if pos.is_check() {
            return Ok(true);
        }
        let passed = pass(pos);
        let hp = h.child(&passed, None);
        let low = self.lower(&hp, n, d)?;
        if low || self.goal != Goal::Win || king_squares(pos, pos.turn()) > 0 {
            return Ok(low);
        }
        let moves = legal(pos);
        if moves.is_empty() {
            return Ok(false);
        }
        for r in &moves {
            let c = play(pos, r);
            let hc = h.child(&c, Some(r));
            let low = if game_over(&hc) { false } else { self.lower(&hc, n, d - 1)? };
            if !low {
                return Ok(false);
            }
        }
        Ok(true) // "zugzwang: a pass would hold, and every real move of the boxed side lets the lower threat through"
    }

    /// `_attacker`
    fn attacker_to_move(&mut self, h: &Hist, n: usize, d: i32) -> Result<Val, Fuse> {
        if d <= 0 {
            return Ok(val(false, Line::empty(), Why::DepthAttacker));
        }
        let pos = h.pos;
        let mut moves = legal(pos);
        if !self.barred.is_empty() {
            let k = key(pos);
            moves.retain(|m| !self.barred.iter().any(|(bk, bm)| *bk == k && bm == m));
        }
        for m in &moves {
            if let Some(g) = self.obtains(h, m) {
                return Ok(val(true, Line::one(m.clone()), Why::Goal(g)));
            }
        }
        if n == 0 {
            return Ok(val(false, Line::empty(), Why::NoDirect));
        }
        let mut last = Why::NoThreat;
        for m in &moves {
            let c = play(pos, m);
            let hc = h.child(&c, Some(m));
            if game_over(&hc) {
                continue; // not mate (seen above): a draw by the rules gives the attacker nothing
            }
            if !self.threatens(&hc, n, d - 2)? {
                continue;
            }
            let r = self.value(&hc, n, d - 1)?;
            if r.v {
                return Ok(val(true, Line::cons(m.clone(), r.line), r.why));
            }
            if r.why.of_depth() {
                last = r.why;
            }
        }
        Ok(val(false, Line::empty(), last))
    }

    /// `_defender`
    fn defender_to_move(&mut self, h: &Hist, n: usize, d: i32) -> Result<Val, Fuse> {
        if d <= 0 {
            return Ok(val(false, Line::empty(), Why::DepthDefender));
        }
        let pos = h.pos;
        let mut longest: Option<(Line, Why)> = None;
        for m in &legal(pos) {
            let c = play(pos, m);
            let hc = h.child(&c, Some(m));
            if game_over(&hc) {
                if self.goal == Goal::Draw && !c.is_checkmate() {
                    continue; // the defender's move itself ends the game drawn: the attacker has its draw
                }
                return Ok(val(false, Line::one(m.clone()), Why::DefenderEnds));
            }
            if self.lower(&hc, n, d - 1)? {
                continue; // it does not answer: a lower tree still has value 1
            }
            let r = self.value(&hc, n, d - 1)?;
            if !r.v {
                return Ok(val(false, Line::cons(m.clone(), r.line), r.why));
            }
            if longest.as_ref().is_none_or(|(l, _)| r.line.len() + 1 > l.len()) {
                longest = Some((Line::cons(m.clone(), r.line), r.why));
            }
        }
        Ok(match longest {
            None => val(true, Line::empty(), Why::NothingAnswers), // nothing answers: the lower threat is carried out
            Some((l, w)) => val(true, l, w),
        })
    }
}

/// Why `lowest_order` says what it says.
#[derive(Clone, Copy, Debug)]
pub enum OrderWhy {
    Found(Why),
    Fuse { fuse: u64, n: usize },
    Nothing(Option<Why>, i64),
}

impl OrderWhy {
    pub fn text(&self) -> String {
        match *self {
            OrderWhy::Found(w) => w.text(),
            OrderWhy::Fuse { fuse, n } => format!("the fuse of {fuse} positions was met at order {n}: not decided"),
            OrderWhy::Nothing(w, top) => {
                format!("no tree of value 1 up to order {}; at the last order: {}", top, w.map(|w| w.text()).unwrap_or_default())
            }
        }
    }
    pub fn fused(&self) -> bool {
        matches!(self, OrderWhy::Fuse { .. })
    }
}

pub struct LowestOrder {
    pub order: Option<usize>,
    pub line: Line,
    pub why: OrderWhy,
    pub made: u64,
}

/// `highest` beyond the orders `DEPTH_OF_ORDER` has: the Python raises KeyError there (when it gets that far)
#[derive(Debug)]
pub struct NoDepthOfOrder(pub usize);

/// `lowest_order`: the lowest order at which `attacker`, to move at `h`, has a tree of value 1 for a goal of at least `floor` pawns at stake.
pub fn lowest_order_checked(
    h: &Hist,
    attacker: Color,
    floor: i32,
    goal: Goal,
    highest: Option<i64>,
    since_root: bool,
    fuse: u64,
) -> Result<LowestOrder, NoDepthOfOrder> {
    lowest_order_barred(h, attacker, floor, goal, highest, since_root, fuse, &[])
}

/// `lowest_order_checked` with takings set aside (`Trees::barred`).
#[allow(clippy::too_many_arguments)]
pub fn lowest_order_barred(
    h: &Hist,
    attacker: Color,
    floor: i32,
    goal: Goal,
    highest: Option<i64>,
    since_root: bool,
    fuse: u64,
    barred: &[(u128, Move)],
) -> Result<LowestOrder, NoDepthOfOrder> {
    let mut trees = Trees::new(attacker, floor, goal, since_root, fuse);
    trees.barred = barred.to_vec();
    let top = highest.unwrap_or(L::max_order() as i64);
    let mut why: Option<Why> = None;
    let mut n: i64 = 0;
    while n <= top {
        let nu = n as usize;
        if nu > L::max_order() {
            return Err(NoDepthOfOrder(nu));
        }
        match trees.value(h, nu, L::depth_of_order(nu)) {
            Err(Fuse) => {
                return Ok(LowestOrder { order: None, line: Line::empty(), why: OrderWhy::Fuse { fuse, n: nu }, made: trees.made });
            }
            Ok(r) => {
                if r.v {
                    return Ok(LowestOrder { order: Some(nu), line: r.line, why: OrderWhy::Found(r.why), made: trees.made });
                }
                why = Some(r.why);
            }
        }
        n += 1;
    }
    Ok(LowestOrder { order: None, line: Line::empty(), why: OrderWhy::Nothing(why, top), made: trees.made })
}

/// `lowest_order` as the reader calls it inside (never beyond `MAX_ORDER`)
pub fn lowest_order(h: &Hist, attacker: Color, floor: i32, goal: Goal, highest: Option<i64>, since_root: bool, fuse: u64) -> LowestOrder {
    lowest_order_checked(h, attacker, floor, goal, highest, since_root, fuse).expect("the reader asks no order beyond MAX_ORDER")
}

pub struct AtStake {
    pub stake: i32,
    pub order: Option<usize>,
    pub line: Line,
    pub why: String,
}

/// `most_at_stake`: THE MOST `attacker`, to move at `h`, can obtain by a tree of value 1 up to the highest order: the floors are asked highest first.
/// A STAKE NOT DECIDED IS SAID: a fuse met at a higher stake is named in the why, and where nothing was found the answer is `NOT_DECIDED`.
pub const NOT_DECIDED: &str = "not decided: the fuse was met and nothing was found";
pub const HIGHER_NOT_DECIDED: &str = "; a higher stake was not decided: the fuse was met";

/// THE MATE QUESTION IS A DOOR WITH TWO KINDS (`mate_proof`, the fuse of the kind by proof number; 0: the kind by order alone, the kind kept, which
/// is what the Python oracle is). WHY NOT BY ORDER ALONE (2026-12-19, traced on the rook given up on b1): a mate ten moves off by quiet moves, the
/// defender with one or two replies at each, is no tree of a low order within its depth; by proof number it is 2276 positions.
/// With `mate_proof > 0`, two rules:
///   (1) MATE BY PROOF NUMBER is asked first (`mate::forced_mate`); proven: the stake is mate, the order None, the line the proof's.
///   (2) THE RACE AT THE END OF A LINE: a line that obtains material by a taking, where the other side then has a proven mate, obtains nothing. That
///       taking is SET ASIDE at the position it stood in and the same stake is asked again; the why names what was set aside. The positions made
///       by the askings together stay under the one fuse.
///
/// MATERIAL IS A DOOR WITH TWO KINDS TOO (`ask.material_proof`, the fuse of the kind by proof number, 0: not asked; `ask.by_order`: whether the trees
/// by order are asked). BY PROOF NUMBER (`mate::forced_material`): the same search, proven where the attacker's balance since the root, less the
/// most the defender can take at once, is at least the floor at a settled position. The floors are asked from the least up while proven. Where
/// both kinds are asked the higher stake is given, the proof's where they are equal.
#[derive(Clone, Copy, Debug)]
pub struct Ask {
    /// the most moves of its own the attacker may make in a line of a proof (`limits.PROOF_OWN_MOVES`)
    pub proof_moves: u32,
    /// the first numbers of an unread node in the mate question (`mate::First`; `limits.MATE_FIRST_NUMBERS`)
    pub mate_first: crate::mate::First,
    pub mate_proof: u64,
    pub material_proof: u64,
    pub by_order: bool,
}

impl Ask {
    /// the kind kept: the trees by order alone (what the Python oracle is)
    pub const BY_ORDER: Ask = Ask { proof_moves: 0, mate_first: crate::mate::First::Default, mate_proof: 0, material_proof: 0, by_order: true };
}

pub fn most_at_stake(h: &Hist, attacker: Color, since_root: bool, fuse: u64, ask: Ask) -> AtStake {
    let mate_proof = ask.mate_proof;
    if mate_proof > 0 {
        let m = crate::mate::forced(h.pos, attacker, crate::mate::Ask::Mate, mate_proof, ask.mate_first, ask.proof_moves);
        if m.verdict == crate::mate::Verdict::Proven {
            let mut line = Line::empty();
            for mv in m.line.iter().rev() { line = Line::cons(mv.clone(), line); }
            return AtStake { stake: L::MATE, order: None, line, why: format!("the goal is obtained: mate, proven by proof number ({} positions)", m.opened) };
        }
    }
    // MATERIAL BY PROOF NUMBER: the floors from the least up, while proven
    let mut proven: Option<AtStake> = None;
    if ask.material_proof > 0 {
        for floor in L::floors().into_iter().rev().filter(|f| *f < L::MATE) {
            let m = crate::mate::forced_material(h.pos, attacker, floor, ask.material_proof, ask.proof_moves);
            if m.verdict != crate::mate::Verdict::Proven { break; }
            let mut line = Line::empty();
            for mv in m.line.iter().rev() { line = Line::cons(mv.clone(), line); }
            proven = Some(AtStake { stake: floor, order: None, line, why: format!("the goal is obtained: {}, proven by proof number at a settled position ({} positions)", said(floor).text(), m.opened) });
        }
    }
    if !ask.by_order {
        return proven.unwrap_or(AtStake { stake: 0, order: None, line: Line::empty(), why: "nothing proven within the fuse".to_string() });
    }
    let floor_proven = proven.as_ref().map(|p| p.stake).unwrap_or(0);
    let mut undecided = false;
    let mut barred: Vec<(u128, Move)> = Vec::new();
    let mut aside = String::new();
    let mut made = 0u64;
    for floor in L::floors() {
        if floor <= floor_proven { break; } // the proof already gives this much
        loop {
            let r = lowest_order_barred(h, attacker, floor, Goal::Win, None, since_root, fuse, &barred).expect("the reader asks no order beyond MAX_ORDER");
            made += r.made;
            if r.order.is_none() {
                undecided = undecided || r.why.fused();
                break;
            }
            if mate_proof > 0 && floor < L::MATE && matches!(r.why, OrderWhy::Found(Why::Goal(_))) {
                let moves = r.line.moves();
                let mut before = h.pos.clone();
                for m in &moves[..moves.len() - 1] { before = play(&before, m); }
                let last = moves[moves.len() - 1].clone();
                let end = play(&before, &last);
                if crate::mate::forced(&end, !attacker, crate::mate::Ask::Mate, mate_proof, ask.mate_first, ask.proof_moves).verdict == crate::mate::Verdict::Proven {
                    aside.push_str(&format!("; set aside {}: the other side then mates, by proof number", rules::uci(&last)));
                    barred.push((key(&before), last));
                    if made > fuse { undecided = true; break; }
                    continue;
                }
            }
            let why = r.why.text() + if undecided { HIGHER_NOT_DECIDED } else { "" } + &aside;
            return AtStake { stake: floor, order: r.order, line: r.line, why };
        }
    }
    if let Some(p) = proven { return p; }
    AtStake { stake: 0, order: None, line: Line::empty(), why: (if undecided { NOT_DECIDED } else { "nothing up to the highest order" }).to_string() + &aside }
}

/// One row of `safe_moves`: (the move, its own stake, the other side's stake, their order, their line, safe). The line is None where the game ends
/// after the move (the Python writes "the game ends" there, and ": a draw" unless the move mates).
pub struct SafeRow {
    pub mv: Move,
    pub own: i32,
    pub theirs: i32,
    pub order: Option<usize>,
    pub line: Option<Vec<Move>>,
    pub safe: bool,
}

/// `safe_moves`: THE SAFE MOVES of the side to move. A move is SAFE when what the other side can then obtain, by a tree of value 1 up to the highest
/// order, is not more than what the move itself obtained. Every move is read on its own, so they may be read side by side (`parallel`): each has its
/// own trees, as in the Python, so the answers are the same.
pub fn safe_moves(pos: &Chess, fuse: u64, parallel: bool, ask: Ask) -> Vec<SafeRow> {
    let me = pos.turn();
    let moves: Vec<Move> = legal(pos).into_iter().collect();
    let row = |m: &Move| -> SafeRow {
        let root = Hist::root(pos);
        let own = stake_of(pos, m);
        let c = play(pos, m);
        let hc = root.child(&c, Some(m));
        if game_over(&hc) {
            return SafeRow { mv: m.clone(), own, theirs: 0, order: None, line: None, safe: true };
        }
        let r = most_at_stake(&hc, !me, true, fuse, ask);
        SafeRow { mv: m.clone(), own, theirs: r.stake, order: r.order, line: Some(r.line.moves()), safe: r.stake <= own }
    };
    if parallel {
        use rayon::prelude::*;
        moves.par_iter().map(row).collect()
    } else {
        moves.iter().map(row).collect()
    }
}
