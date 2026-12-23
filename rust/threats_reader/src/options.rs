//! THE WAY `options`: WHAT A SIDE CAN DO, AND WHY NOT THE REST, AS QUESTIONS OF THE TABLE (stage G; SYSTEM_SPEC 9, the bullet "DERIVED FACTS", (16);
//! docs/ANALYST_PLAN.md, the note of 2026-12-23; Kaveh, on the rook puzzle: "how do you propose to fix these? In a most generic way"). A child of
//! `ask.rs` (it uses that file's board view over the asker, `View`, `Raw`, `Sup`, `lay`, `bears`, and copies none of it).
//!
//! INTERFACE (written before the body; who calls: the doors `ask` and `ask_game` of `ask.rs` under the way's name `options`; `walk.rs`; the tests
//! below and `tests/test_options.py`). `Options` holds NO position: every place is read through the asker, so what an answer read is whole.
//!   `borne[p]@s`      1 where a unit of s bears on p as the rows and the supposition stand (geometry: a unit tied to its king still bears), else 0.
//!                     Suppositions as `joint` reads them (`gone:<p>`, `at:<f>:<t>`).
//!   `check[]@s`       1 where the king of s is borne on by the other side.
//!   `option[f,t]@s`   1 where the unit of s on f may go to t; 0 with THE REASON as its why-not (the constants below). It reads f, t and the line
//!                     between, and for the king's safety asks `borne[k]@other | at:f:t` (k the king's place after the move): always for a king's
//!                     step; for another unit only where the side is in check or f lies on a line with its king.
//!   `moves[f]@s`      how many options the unit of s on f has: the sum of `option[f,t]` over the places its kind reaches as the board stands (a
//!                     line as far as the first unit, that unit's place counted, so that a line closed by its own unit is an option refused with
//!                     its reason; a pawn's push, its double push from its first rank, a taking only where a unit of the other side stands).
//!   `options[]@s`     the sum of `moves[f]` over the places of s's units.
//! The four last take no supposition (a move is a change of rows there, not a name). An input not yet answered makes an answer wait (NotAsked,
//! "an input not yet answered"); every answer given is Forced. So: `options` 0 with `check` 1 is mate, `options` 0 with `check` 0 the game drawn
//! with no move, `options` 1 a forced reply.
//! NOT IN IT, said: castling and taking in passing (the rows hold neither right); a promotion is one option (its place), not four.
//! THE NAMES CARRY THE PLACE (SYSTEM_SPEC 9, (15)): a king that steps away and back asks `moves[b1]` again under the same name, so the table's
//! cutoff by what was read answers it without a reading.
use super::*;

pub const OPTIONS_WAY: &str = "options";
pub const BORNE: &str = "borne";
pub const CHECK: &str = "check";
pub const OPTION: &str = "option";
pub const MOVES: &str = "moves";
pub const OPTIONS: &str = "options";

pub const NO_UNIT: &str = "no unit of the side stands there";
pub const NOT_ITS_MOVE: &str = "not a move of that unit";
pub const OWN_UNIT: &str = "its own unit stands there";
pub const LINE_NOT_FREE: &str = "the line is not free";
pub const NOT_FREE: &str = "the place is not free";
pub const NOTHING_TO_TAKE: &str = "nothing of the other side stands there to take";
pub const A_KING: &str = "a king is never taken";
pub const BORNE_ON: &str = "the place is borne on";
pub const KING_LEFT: &str = "it would leave its king borne on";
pub const NO_KING: &str = "the side has no king";

/// How many arguments a kind of this way takes (None: not a kind of this way).
pub fn arity(kind: &str) -> Option<usize> {
    match kind { BORNE | MOVES => Some(1), OPTION => Some(2), CHECK | OPTIONS => Some(0), _ => None }
}

/// The places, the side and the supposition of a question this way can read (None: not one of its; only `borne` takes a supposition).
fn read(q: &Name) -> Option<(Vec<Square>, Color, Sup)> {
    if arity(&q.kind)? != q.args.len() || q.side > 1 { return None; }
    if q.kind != BORNE && !q.supposing.is_empty() { return None; }
    let places = q.args.iter().map(|a| place(a)).collect::<Option<Vec<_>>>()?;
    Some((places, color_of(q.side), Sup::parse(&q.supposing)?))
}

fn yes_no(v: bool, why: Option<&str>, spent: u64) -> Answer {
    Answer { least: v as i64, most: v as i64, how: How::Forced, by: OPTIONS_WAY.to_string(), spent, why_not: why.map(|w| vec![w.to_string()]).unwrap_or_default() }
}
fn count(n: i64, spent: u64) -> Answer { Answer { least: n, most: n, how: How::Forced, by: OPTIONS_WAY.to_string(), spent, why_not: vec![] } }
fn wait(q: &Name) -> Answer { let w = Options.widest(q); Answer { least: w.0, most: w.1, how: How::NotAsked, by: OPTIONS_WAY.to_string(), spent: 0, why_not: vec![PENDING.to_string()] } }

/// The direction of the line from `f` to `t`, where they lie on one (a rank, a file or a diagonal).
fn toward(f: Square, t: Square) -> Option<(i32, i32)> {
    let (df, dr) = (u32::from(t.file()) as i32 - u32::from(f.file()) as i32, u32::from(t.rank()) as i32 - u32::from(f.rank()) as i32);
    if (df, dr) == (0, 0) || !(df == 0 || dr == 0 || df.abs() == dr.abs()) { return None; }
    Some((df.signum(), dr.signum()))
}

/// The place of the king of `s` as the rows stand (one read of the rows of that king, whatever its place).
fn king_of(a: &Asker, s: Color) -> Option<Square> {
    let y = syms();
    a.rows(y.cell, &[None, Some(if s.is_white() { y.white } else { y.black }), Some(y.kinds[5])]).first().and_then(|r| place(r[0].text()))
}

/// The places of the units of `s` as the rows stand (one read of the side's rows).
fn places_of(a: &Asker, s: Color) -> Vec<Square> {
    let y = syms();
    let mut v: Vec<Square> = a.rows(y.cell, &[None, Some(if s.is_white() { y.white } else { y.black }), None]).iter().filter_map(|r| place(r[0].text())).collect();
    v.sort();
    v
}

/// What the geometry says of the unit of `s` on `f` going to `t`: the unit, or the reason it may not.
fn by_geometry(v: &mut View, f: Square, t: Square, s: Color) -> Result<Unit, &'static str> {
    let u = match v.at(f) { Some(u) if u.side == s => u, _ => return Err(NO_UNIT) };
    let on_t = v.at(t);
    let own = |x: Option<Unit>| x.is_some_and(|w| w.side == s);
    match u.role {
        Role::Knight => { if !attacks::knight_attacks(f).contains(t) { return Err(NOT_ITS_MOVE); } }
        Role::King => { if !attacks::king_attacks(f).contains(t) { return Err(NOT_ITS_MOVE); } }
        Role::Pawn => {
            let (d, start) = if s.is_white() { (1, Rank::Second) } else { (-1, Rank::Seventh) };
            if attacks::pawn_attacks(s, f).contains(t) {
                return match on_t { None => Err(NOTHING_TO_TAKE), Some(w) if w.side == s => Err(OWN_UNIT), Some(w) if w.role == Role::King => Err(A_KING), Some(_) => Ok(u) };
            }
            let one = next(f, (0, d));
            if one == Some(t) { return if on_t.is_none() { Ok(u) } else { Err(NOT_FREE) }; }
            if f.rank() == start && one.and_then(|x| next(x, (0, d))) == Some(t) {
                if v.at(one.expect("a place ahead")).is_some() { return Err(LINE_NOT_FREE); }
                return if on_t.is_none() { Ok(u) } else { Err(NOT_FREE) };
            }
            return Err(NOT_ITS_MOVE);
        }
        r => {
            let d = toward(f, t).filter(|d| slides(r, straight(*d))).ok_or(NOT_ITS_MOVE)?;
            let mut x = f;
            while let Some(y) = next(x, d) { if y == t { break; } if v.at(y).is_some() { return Err(LINE_NOT_FREE); } x = y; }
        }
    }
    if own(on_t) { return Err(OWN_UNIT); }
    if on_t.is_some_and(|w| w.role == Role::King) { return Err(A_KING); }
    Ok(u)
}

/// The places the kind of the unit on `f` reaches as the board stands (see the head, `moves`).
fn reach(v: &mut View, f: Square, u: Unit) -> Vec<Square> {
    let mut out = vec![];
    match u.role {
        Role::Knight => out.extend(attacks::knight_attacks(f)),
        Role::King => out.extend(attacks::king_attacks(f)),
        Role::Pawn => {
            let (d, start) = if u.side.is_white() { (1, Rank::Second) } else { (-1, Rank::Seventh) };
            if let Some(y) = next(f, (0, d)) {
                out.push(y);
                if f.rank() == start && v.at(y).is_none() { if let Some(z) = next(y, (0, d)) { out.push(z); } }
            }
            for y in attacks::pawn_attacks(u.side, f) { if v.at(y).is_some_and(|w| w.side != u.side) { out.push(y); } }
        }
        r => {
            for d in DIRS {
                if !slides(r, straight(d)) { continue; }
                let mut x = f;
                while let Some(y) = next(x, d) { out.push(y); if v.at(y).is_some() { break; } x = y; }
            }
        }
    }
    out.sort();
    out
}

/// What a side can do, and why not the rest (see the head). It holds nothing.
pub struct Options;

impl Options {
    fn borne(&self, q: &Name, a: &mut Asker) -> Answer {
        let (places, s, sup) = read(q).expect("a question of this way");
        let mut raw = Raw::new();
        let v = { let mut v = View::new(&mut raw, &sup, a); bears(&mut v, places[0], s) };
        yes_no(v, None, raw.reads)
    }

    fn check(&self, q: &Name, a: &mut Asker) -> Answer {
        let (_, s, _) = read(q).expect("a question of this way");
        let Some(k) = king_of(a, s) else { return yes_no(false, Some(NO_KING), 0) };
        let b = a.ask(&name_with(BORNE, &[k.to_string()], 1 - q.side, &[]));
        if b.how == How::NotAsked { return wait(q); }
        yes_no(b.least > 0, None, 0)
    }

    fn option(&self, q: &Name, a: &mut Asker) -> Answer {
        let (places, s, sup) = read(q).expect("a question of this way");
        let (f, t) = (places[0], places[1]);
        let mut raw = Raw::new();
        let u = match { let mut v = View::new(&mut raw, &sup, a); by_geometry(&mut v, f, t, s) } { Ok(u) => u, Err(why) => return yes_no(false, Some(why), raw.reads) };
        let after = [at_text(f, t)];
        if u.role == Role::King {
            let b = a.ask(&name_with(BORNE, &[t.to_string()], 1 - q.side, &after));
            if b.how == How::NotAsked { return wait(q); }
            return if b.least > 0 { yes_no(false, Some(BORNE_ON), raw.reads) } else { yes_no(true, None, raw.reads) };
        }
        let Some(k) = king_of(a, s) else { return yes_no(true, None, raw.reads) };
        let c = a.ask(&name_with(CHECK, &[], q.side, &[]));
        if c.how == How::NotAsked { return wait(q); }
        if c.least == 0 && toward(k, f).is_none() { return yes_no(true, None, raw.reads); }
        let b = a.ask(&name_with(BORNE, &[k.to_string()], 1 - q.side, &after));
        if b.how == How::NotAsked { return wait(q); }
        if b.least > 0 { yes_no(false, Some(KING_LEFT), raw.reads) } else { yes_no(true, None, raw.reads) }
    }

    fn moves(&self, q: &Name, a: &mut Asker) -> Answer {
        let (places, s, sup) = read(q).expect("a question of this way");
        let f = places[0];
        let mut raw = Raw::new();
        let ts = { let mut v = View::new(&mut raw, &sup, a); match v.at(f) { Some(u) if u.side == s => reach(&mut v, f, u), _ => return yes_no(false, Some(NO_UNIT), raw.reads) } };
        let (mut n, mut waits) = (0, false);
        for t in ts {
            let o = a.ask(&name_with(OPTION, &[f.to_string(), t.to_string()], q.side, &[]));
            if o.how == How::NotAsked { waits = true; } else { n += o.least; }
        }
        if waits { wait(q) } else { count(n, raw.reads) }
    }

    fn options(&self, q: &Name, a: &mut Asker) -> Answer {
        let (_, s, _) = read(q).expect("a question of this way");
        let (mut n, mut waits) = (0, false);
        for f in places_of(a, s) {
            let m = a.ask(&name_with(MOVES, &[f.to_string()], q.side, &[]));
            if m.how == How::NotAsked { waits = true; } else { n += m.least; }
        }
        if waits { wait(q) } else { count(n, 0) }
    }
}

impl Way for Options {
    fn name(&self) -> &'static str { OPTIONS_WAY }
    fn asks(&self, q: &Name) -> bool { read(q).is_some() }
    fn widest(&self, q: &Name) -> (i64, i64) {
        match q.kind.as_str() { MOVES => (0, L::MOST_OPTIONS_UNIT), OPTIONS => (0, L::MOST_OPTIONS_SIDE), _ => (0, 1) }
    }
    fn cost(&self, q: &Name) -> u64 {
        match q.kind.as_str() { BORNE => L::COST_OPTIONS_BORNE, OPTION => L::COST_OPTIONS_OPTION, _ => L::COST_OPTIONS_SUM }
    }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        if !self.asks(q) { return Answer::not_asked(0, 1, "not a question of this way"); }
        match q.kind.as_str() { BORNE => self.borne(q, a), CHECK => self.check(q, a), OPTION => self.option(q, a), MOVES => self.moves(q, a), _ => self.options(q, a) }
    }
    /// No loop can form among these questions (each asks only kinds below it: options, moves, option, check, borne); asked a group all the same,
    /// each is answered alone.
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
}

/// THE MOVES A SIDE HAS, READ OFF THE TABLE once `options[]@side` stands: every `option[f,t]` under its `moves[f]` that answered 1.
pub fn options_held(t: &Table, side: usize) -> Vec<(Square, Square)> {
    let mut out = vec![];
    for m in t.inputs(&name_of(OPTIONS, &[], side, &[])) {
        if m.kind != MOVES { continue; }
        for o in t.inputs(&m) {
            if o.kind != OPTION || t.answer(&o).is_none_or(|a| a.least < 1) { continue; }
            if let (Some(f), Some(to)) = (place(&o.args[0]), place(&o.args[1])) { out.push((f, to)); }
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::pass;

    fn asked(pos: &Chess, q: &Name) -> (Answer, Table) {
        let idx = FactIndex::new(&rows_of(pos));
        let mut t = Table::new();
        t.want(q.clone(), L::ASK_STAKE);
        let ways: [&dyn Way; 1] = [&Options];
        let ran = t.run(&ways, &idx, L::ASK_BUDGET);
        assert!(ran.left.is_empty(), "every answer stands: {:?}", ran.left.iter().map(|n| n.text()).collect::<Vec<_>>());
        (t.answer(q).expect("held"), t)
    }

    /// The rules' moves of the side to move as (from, to), castling and taking in passing left out, a promotion once.
    fn by_rules(pos: &Chess) -> Vec<(Square, Square)> {
        let mut v: Vec<(Square, Square)> = pos.legal_moves().iter().filter(|m| !m.is_castle() && !m.is_en_passant()).filter_map(|m| m.from().map(|f| (f, m.to()))).collect();
        v.sort();
        v.dedup();
        v
    }

    fn random_game_positions(seed: u64, games: usize, plies: usize) -> Vec<Chess> {
        let mut x = seed;
        let mut next = move || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        let mut out = vec![];
        for _ in 0..games {
            let mut pos = Chess::default();
            for _ in 0..plies {
                let ms = pos.legal_moves();
                if ms.is_empty() { break; }
                pos = play(&pos, &ms[(next() % ms.len() as u64) as usize]);
                out.push(pos.clone());
            }
        }
        out
    }

    #[test]
    fn options_the_moves_read_off_the_table_are_the_moves_of_the_rules_for_both_sides_on_random_positions_and_check_is_the_rules_check() {
        let (mut positions, mut moves, mut entries) = (0u64, 0u64, 0u64);
        for pos in random_game_positions(20261223, 30, 80) {
            for turn_passed in [false, true] {
                let p = if turn_passed { if pos.is_check() { continue; } pass(&pos) } else { pos.clone() };
                let side = side_of(p.turn());
                let (a, t) = asked(&p, &name_of(OPTIONS, &[], side, &[]));
                let want = by_rules(&p);
                assert_eq!(options_held(&t, side), want, "{}", fen_of(&p));
                assert_eq!((a.least, a.most, a.how), (want.len() as i64, want.len() as i64, How::Forced), "{}", fen_of(&p));
                let (c, _) = asked(&p, &name_of(CHECK, &[], side, &[]));
                assert_eq!(c.least == 1, p.is_check(), "{}", fen_of(&p));
                positions += 1;
                moves += want.len() as u64;
                entries += t.counts().entries as u64;
            }
        }
        println!("OBS options: {positions} positions (each side to move), {moves} moves equal to the rules' (castling and taking in passing left out), a mean of {:.1} entries a position", entries as f64 / positions as f64);
    }

    #[test]
    fn options_on_the_rook_puzzle_the_reasons_are_said_and_no_move_without_check_is_seen() {
        // after Bb3 a2 with White having passed the move: Black has no move and is not in check
        let pos = parse_fen("8/8/7B/8/7K/1B6/pp6/bk6 b - - 0 5").expect("a position");
        let (a, t) = asked(&pos, &name_of(OPTIONS, &[], 1, &[]));
        assert_eq!((a.least, a.how), (0, How::Forced));
        assert_eq!(asked(&pos, &name_of(CHECK, &[], 1, &[])).0.least, 0);
        let why = |f: &str, to: &str| t.answer(&name_of(OPTION, &[f, to], 1, &[])).map(|x| x.why_not).unwrap_or_default();
        assert_eq!(why("b1", "c1"), vec![BORNE_ON.to_string()], "the bishop on h6 bears on c1");
        assert_eq!(why("b1", "c2"), vec![BORNE_ON.to_string()], "the bishop on b3 bears on c2");
        assert_eq!(why("b1", "a1"), vec![OWN_UNIT.to_string()]);
        assert_eq!(why("a1", "b2"), vec![OWN_UNIT.to_string()], "the bishop in the corner is shut in by its own pawn");
        assert_eq!(why("b2", "b1"), vec![NOT_FREE.to_string()], "the pawn is stopped by its own king");
        // the king steps into its bishop's line: c1 is the one option
        let pos = parse_fen("8/8/7B/6K1/8/1B6/pp6/bk6 b - - 1 5").expect("a position");
        let (a, t) = asked(&pos, &name_of(OPTIONS, &[], 1, &[]));
        assert_eq!(a.least, 1);
        assert_eq!(options_held(&t, 1), vec![(Square::B1, Square::C1)]);
    }
}
