//! THE THREE ENDS READ OFF EACH KING'S FRAME: THEIR MATE, OUR MATE, THE DRAW BY NO MOVE (stage X; SYSTEM_SPEC 9, the bullet "DERIVED FACTS", (33);
//! docs/ANALYST_PLAN.md, the note of 2026-12-24 "THE THREE ENDS"). Kaveh, on the queen sacrifice: "we want to see all the threats against us ...
//! what is the scope of the mate ... any check from this direction on the king is mate ... the rook can deliver that check from anywhere on the
//! first rank. This should be simple ... analyzing the frame of the king will tell you that a check from this side is mate", then "we have to
//! check threats to their king, the chance of us winning, threats to our king, the chance of us losing, and also threats to draw ... the only
//! piece that can move is the rook. So if the rook is captured, it's stalemate. That's another fact that must remain." A child of `ask.rs`.
//!
//! WHAT IT IS. No search: a reading of the board, each question put to THE RULES on a position made for it. For each side S (its king the one
//! framed), the other side A:
//!   (1) THE FRAME (ITS MEANING IS RULE TEXT, stage AD, 2026-12-24: `rules/derived/chess_frame.gdl`, the relations `room`, `shut_own`,
//!       `shut_by`; what is read here is a fast copy held equal to them by `tests/test_vocabulary.py`): each place beside S's king, FREE, or refused with the reason (`options.rs`: its own unit stands there; the place is borne
//!       on, and by which units of A, the king itself taken off the board so that a line through it counts).
//!   (2) THE LANDINGS: a unit of A standing on a place X from which S's king is in check AND has no step of its own but to take on X: every
//!       free place of the frame is covered by that one check. Asked of the rules with the unit put on X (a pawn: its own legal moves only,
//!       a promotion to each kind). Each landing says HOW FAR (the unit's moves by its kind on the board as it stands, `limits::CONTRAST_REACH`
//!       at most, the door `Reach::Free` of `contrast.rs`; 1 with the move where it is legal now), THE LINE it lies on from the king (a rank,
//!       a file, a diagonal, a knight's place, or a check opened by the unit's leaving), and THE ANSWERS S has by the rules: a taking on X or a
//!       unit put between, each read ONE REPLY ON: `holds`; `mate follows` (A mates at once all the same: a block that is taken); `no move
//!       follows` (A is left no move and is not in check: the draw). No answer at all: the landing IS mate.
//!   (3) NO MOVE: the units of S that have a move, and the king's; where the king has none and ONE unit alone has moves, that unit is S's
//!       only mover: taken or shut in, S has no move.
//!   (4) THE TIES: for a landing A can play NOW that is not mate, each move of S (S to move) by what becomes of it: `keeps` (the landing is
//!       still answered), `lets it in` (after the move the landing is mate), `leaves with check` (the move checks A, so A cannot land).
//!
//!   (5) IS THE LINE WORTH FOLLOWING, A DOOR, AND WHAT CAME OF IT, LOGGED (stage Y, 2026-12-24; SYSTEM_SPEC 9, 'DERIVED FACTS', (34); Kaveh:
//!       "a mate that needs a unit then has to be asked the probability of whether that unit can be satisfied ... we feed that value back ...
//!       for now, let's have a function that says, if we are 2 moves deep, stop ... but leave room for some sort of probabilistic thing where
//!       we can log it and close the loop ... is this line of reasoning worth following? ... we want to find the most limiting logical
//!       situation"). A landing may now leave places of the frame OPEN: each is a NEED, a unit of A that must come to bear on it, with the
//!       units that could and how far each is (`Need`). A landing's DEPTH is what it still lacks: the moves its unit is short of standing
//!       there (how far, less one) and the needs. THE DOOR `Follow` gives the chance a line of that depth is worth following; the one kind,
//!       `Follow::Within(n)`, is 1 to depth n and 0 past it (`limits::ENDS_FOLLOW`, INVENTED: no chance is learned yet). A line not followed
//!       is kept and said as set aside: its answers are not read. EVERY landing is a row of the log: its depth, the chance given, whether it
//!       was followed, and WHAT CAME OF IT (`came_to`: `mate`, `answered`, `needs can be met`, `needs cannot be met`, `set aside`), which is
//!       what a learned chance would be fitted to.
//!   (6) HOW LIMITING THE READING IS: `Side::open`, the moves of S not shown to lose or to draw by the ties, of all its moves. A tie now reads
//!       TWO replies on: S's move, the landing, S's answers, A's reply: `lets it in` also where every answer is met by mate; `draws` where
//!       every answer is met by mate or leaves A no move. The ties are read against the landings that are mate now as well.
//!   (7) THE SIGNAL IS THE LINE'S OWN GOAL REACHED (stage Z, 2026-12-24; SYSTEM_SPEC 9, 'DERIVED FACTS', (35); Kaveh: "The question is not,
//!       does the check lead anywhere? The question is, did we reach our goal, which was a check? Did we reach our goal, which was preventing
//!       the rook from giving a check on the first rank? We might not find the mate, but at least we can do that much. So that should be
//!       positive signal"). Every line has a goal of its own and `reached` says of THAT goal only, by the rules: a landing's goal is the check
//!       given from its place with every free place covered: `Some(true)` where it can be played now; `None` (not settled) where its unit is
//!       moves short, a need is open, or it was set aside. A tie's goal is the landing kept from being mate: `Some(true)` where a move of
//!       the side keeps it answered or leaves with check; `Some(false)` where every move lets it in or comes to no move (read to the end by
//!       the rules, so it is a no and not a limit). What the line leads to (mate, a win) is NOT the signal.
//!
//!   (8) WHAT A LANDING RESTS ON IN THE FRAME (stage AF, 2026-12-24; SYSTEM_SPEC 9, 'DERIVED FACTS', (42)): `Landing::covers`, each place of the
//!       frame that is free now and is borne on once the unit stands there, with the units that then bear on it: the word `shut_by` of
//!       `rules/derived/chess_frame.gdl` at the position after the move. With the frame it is the whole of why the check leaves the king no step.
//!
//! INTERFACE (written before the body; who calls: `cs_threats.ends`, `experiments/explain/ends.py`, the tests below).
//!   `ends(fen, follow) -> Result<Ends, String>`; `Ends { fen, sides: [Side; 2] }` (white's king framed, then black's);
//!   `Side { framed, king, read, frame: Vec<Beside>, free, landings: Vec<Landing>, movers: Vec<(place, moves)>, king_moves, only_mover, ties: Vec<Tie>, open: (still open, all) }`
//!   `Landing { covers: Vec<(place, units)>, unit, role, at, line, far, now: Option<uci>, needs: Vec<Need>, depth, chance, followed, came_to, answers: Vec<Reply>, mate }`,
//!   `Need { place, by: Vec<(unit, how far)> }`, `Reply { uci, how, then }`,
//!   `Tie { landing: uci, keeps, draws, lets_in, leaves_with_check: Vec<uci> }`. `read` false: the framed side's movers and ties could not be read (the side to
//!   move is in check and the framed side is the other: no pass is made there); its frame and the landings on it are read all the same.
//! NOT IN IT, said: a check that covers the free places only with a SECOND unit's help arriving later (two moves of A); a landing by a unit
//! that must first be promoted; the draw by a position come back or by the count of fifty moves; what a landing is worth where it is not mate.
use super::options::{BORNE_ON, OWN_UNIT};
use super::*;
use crate::rules::{pass, uci};

#[derive(Clone, Debug)]
pub struct Beside { pub place: String, pub free: bool, pub why: String, pub by: Vec<String> }
#[derive(Clone, Debug)]
pub struct Reply { pub uci: String, /** `takes` or `stands between` */ pub how: String, /** `holds`, `mate follows`, `no move follows` */ pub then: String }
#[derive(Clone, Debug)]
pub struct Need { pub place: String, pub by: Vec<(String, u32)> }
#[derive(Clone, Debug)]
pub struct Landing { /** each place free in the frame now that is borne on once the unit stands there, with the units that then bear on it (stage AF) */ pub covers: Vec<(String, Vec<String>)>, pub unit: String, pub role: String, pub at: String, pub line: String, pub far: Option<u32>, pub now: Option<String>, pub needs: Vec<Need>, pub depth: u32, pub chance: f64, pub followed: bool, pub came_to: String, /** the line's own goal reached, by the rules (the head, (7)) */ pub reached: Option<bool>, pub answers: Vec<Reply>, pub mate: bool }

/// IS A LINE WORTH FOLLOWING (the head, (5)): the chance, by what the line still lacks.
#[derive(Clone, Copy, Debug)]
pub enum Follow { Within(u32) }
impl Default for Follow { fn default() -> Follow { Follow::Within(L::ENDS_FOLLOW) } }
impl Follow {
    pub fn chance(&self, depth: u32) -> f64 { match self { Follow::Within(n) => if depth <= *n { 1.0 } else { 0.0 } } }
}
#[derive(Clone, Debug)]
pub struct Tie { pub landing: String, pub keeps: Vec<String>, pub draws: Vec<String>, pub lets_in: Vec<String>, pub leaves_with_check: Vec<String>, /** the tie's own goal reached: the landing kept from being mate (the head, (7)) */ pub reached: bool }
#[derive(Clone, Debug, Default)]
pub struct Side { pub framed: String, pub king: String, pub read: bool, pub frame: Vec<Beside>, pub free: usize, pub landings: Vec<Landing>, pub movers: Vec<(String, usize)>, pub king_moves: usize, pub only_mover: Option<String>, pub ties: Vec<Tie>, pub open: (usize, usize), /** every legal move of the side framed, where it could be given the move (`read`) */ pub moves: Vec<String>, /** the units of the side framed that the other side can take now, by the rules */ pub takable: Vec<String> }
#[derive(Clone, Debug)]
pub struct Ends { pub fen: String, pub sides: Vec<Side> }

fn role_name(r: Role) -> &'static str { match r { Role::Pawn => "pawn", Role::Knight => "knight", Role::Bishop => "bishop", Role::Rook => "rook", Role::Queen => "queen", Role::King => "king" } }

/// The position with `side` to move, the board as it stands (None: the side to move is in check and is not `side`).
pub(super) fn to_move(pos: &Chess, side: Color) -> Option<Chess> {
    if pos.turn() == side { return Some(pos.clone()); }
    (!pos.is_check()).then(|| pass(pos))
}

/// The line X lies on as seen from the king.
fn line_of(k: Square, x: Square, checker: Square) -> String {
    if checker != x { return format!("a check opened from {checker}"); }
    let (df, dr) = (x.file() as i32 - k.file() as i32, x.rank() as i32 - k.rank() as i32);
    if dr == 0 { format!("rank {}", k.rank().char()) } else if df == 0 { format!("file {}", k.file().char()) } else if df.abs() == dr.abs() { "a diagonal".into() } else { "a knight's place".into() }
}

/// How many moves of its own kind the unit on `from` needs to stand on `to`, the board standing (`Reach::Free`).
pub(super) fn far(b: &Board, from: Square, role: Role, us: Color, to: Square) -> Option<u32> {
    let mut seen = Bitboard::from_square(from);
    let mut edge = vec![from];
    for d in 1..=L::CONTRAST_REACH {
        let mut next = vec![];
        for at in edge {
            for t in attacks::attacks(at, shakmaty::Piece { color: us, role }, b.occupied() ^ Bitboard::from_square(from)) & !b.by_color(us) {
                if t == to { return Some(d); }
                if seen.contains(t) || b.piece_at(t).is_some() { continue; }
                seen |= Bitboard::from_square(t);
                next.push(t);
            }
        }
        edge = next;
    }
    None
}

/// What follows an answer `m` of S at `q`: A mates at once, A is left no move, or it holds.
fn then_of(q: &Chess, m: &Move) -> &'static str {
    let after = play(q, m);
    let theirs = after.legal_moves();
    if theirs.is_empty() && !after.is_check() { "no move follows" }
    else if theirs.iter().any(|r| { let z = play(&after, r); z.is_check() && z.legal_moves().is_empty() }) { "mate follows" }
    else { "holds" }
}

/// At a check from `x`: the places the king may still step to (the open places), and S's other legal answers; None: no check.
fn answers(q: &Chess, k: Square, x: Square) -> Option<(Vec<Square>, Vec<Move>)> {
    if !q.is_check() { return None; }
    let (steps, rest): (Vec<Move>, Vec<Move>) = q.legal_moves().into_iter().partition(|m| m.from() == Some(k) && m.to() != x);
    Some((steps.iter().map(|m| m.to()).collect(), rest))
}

/// The units of `a` but the one on `but` that could come to bear on `place`, each with how far it is by its kind's moves on the board as it stands, `limits::CONTRAST_REACH` at most (pawns are left out; the king's way is not read for safety).
fn suppliers(b: &Board, a: Color, but: Square, place: Square) -> Vec<(String, u32)> {
    let mut out = vec![];
    for f in b.by_color(a) {
        let Some(role) = b.role_at(f) else { continue };
        if f == but || role == Role::Pawn { continue; }
        let occ = b.occupied() ^ Bitboard::from_square(f);
        let best = Bitboard::FULL.into_iter().filter(|y| *y != place && attacks::attacks(*y, shakmaty::Piece { color: a, role }, occ | Bitboard::from_square(*y)).contains(place)).filter_map(|y| far(b, f, role, a, y)).min();
        if let Some(d) = best { out.push((f.to_string(), d)); }
    }
    out
}

fn side(pos: &Chess, s: Color, follow: Follow) -> Side {
    let a = !s;
    let b = pos.board();
    let Some(k) = b.king_of(s) else { return Side::default() };
    let mut out = Side { framed: if s == Color::White { "white" } else { "black" }.into(), king: k.to_string(), ..Default::default() };
    // (1) the frame
    let off = b.occupied() ^ Bitboard::from_square(k);
    for t in attacks::king_attacks(k) {
        let by: Vec<String> = (b.attacks_to(t, a, off) & b.by_color(a)).into_iter().map(|x| x.to_string()).collect();
        let own = b.by_color(s).contains(t);
        out.frame.push(Beside { place: t.to_string(), free: !own && by.is_empty(), why: if own { OWN_UNIT.into() } else if by.is_empty() { String::new() } else { BORNE_ON.into() }, by });
    }
    out.free = out.frame.iter().filter(|x| x.free).count();
    // the side framed cannot be given the move where the other is in check: its movers and ties are then not read (`read` false), the
    // landings are (traced 2026-12-24 on the harness: every mate the reading did not call mate was a mate given from a check)
    let (s_moves, a_moves) = (to_move(pos, s), to_move(pos, a));
    out.read = s_moves.is_some();
    // (3) no move
    let ms: Vec<Move> = s_moves.as_ref().map(|p| p.legal_moves().into_iter().collect()).unwrap_or_default();
    for f in b.by_color(s).into_iter().filter(|_| out.read) {
        let n = ms.iter().filter(|m| m.from() == Some(f)).count();
        if f == k { out.king_moves = n; } else if n > 0 { out.movers.push((f.to_string(), n)); }
    }
    if out.read && out.king_moves == 0 && out.movers.len() == 1 { out.only_mover = Some(out.movers[0].0.clone()); }
    out.moves = ms.iter().map(uci).collect();
    // (2) the landings, each asked of the door (5)
    let legal_now: Vec<Move> = a_moves.as_ref().map(|p| p.legal_moves().into_iter().collect()).unwrap_or_default();
    for m in legal_now.iter().filter(|m| m.is_capture() && !m.is_en_passant()) { let t = m.to().to_string(); if !out.takable.contains(&t) { out.takable.push(t); } }
    let push = |q: Chess, f: Square, role: Role, x: Square, d: u32, now: Option<String>, out: &mut Side| {
        let Some((open, rest)) = answers(&q, k, x) else { return };
        let depth = d - 1 + open.len() as u32;
        let chance = follow.chance(depth);
        let followed = chance > 0.0;
        let checker = q.checkers().into_iter().next().unwrap_or(x);
        let mut l = Landing { covers: vec![], unit: f.to_string(), role: role_name(role).into(), at: x.to_string(), line: line_of(k, x, checker), far: Some(d), now, needs: vec![], depth, chance, followed, came_to: "set aside".into(), reached: None, answers: vec![], mate: false };
        if followed {
            // (8) what the check rests on: each place free now, and the units of A that bear on it with the unit landed (the king off the board)
            let off = q.board().occupied() ^ Bitboard::from_square(k);
            for t in attacks::king_attacks(k) {
                if t == x || !out.frame.iter().any(|x| x.free && x.place == t.to_string()) || open.contains(&t) { continue; }
                l.covers.push((t.to_string(), (q.board().attacks_to(t, a, off) & q.board().by_color(a)).into_iter().map(|u| u.to_string()).collect()));
            }
        }
        if followed && !open.is_empty() {
            l.needs = open.iter().map(|p| Need { place: p.to_string(), by: suppliers(q.board(), a, x, *p) }).collect();
            l.came_to = if l.needs.iter().all(|n| !n.by.is_empty()) { "needs can be met" } else { "needs cannot be met" }.into();
        } else if followed {
            l.answers = rest.iter().map(|m| Reply { uci: uci(m), how: if m.to() == x { "takes" } else { "stands between" }.into(), then: then_of(&q, m).into() }).collect();
            l.mate = l.answers.is_empty();
            l.came_to = if l.mate { "mate" } else { "answered" }.into();
            if l.now.is_some() { l.reached = Some(true); }
        }
        out.landings.push(l);
    };
    for f in b.by_color(a) {
        let Some(role) = b.role_at(f) else { continue };
        if role == Role::King { continue; }
        if role == Role::Pawn {
            let Some(p) = &a_moves else { continue };
            for m in legal_now.iter().filter(|m| m.from() == Some(f)) { push(play(p, m), f, m.promotion().unwrap_or(Role::Pawn), m.to(), 1, Some(uci(m)), &mut out); }
            continue;
        }
        for x in !b.by_color(a) {
            if x == k { continue; }
            let Some(d) = far(b, f, role, a, x) else { continue };
            let now = legal_now.iter().find(|m| m.from() == Some(f) && m.to() == x);
            let q = match (now, &a_moves) {
                (Some(m), Some(p)) => play(p, m),
                _ => {
                    let mut st = pos.clone().into_setup(EnPassantMode::Always);
                    if let Some(piece) = st.board.remove_piece_at(f) { st.board.set_piece_at(x, piece); }
                    st.turn = s;
                    st.ep_square = None;
                    let Ok(q) = position_of(st) else { continue };
                    q
                }
            };
            push(q, f, role, x, d, now.map(uci), &mut out);
        }
    }
    // (4) the ties, two replies on (6)
    let mut bad: Vec<String> = vec![];
    for l in out.landings.iter().filter(|l| l.now.is_some() && l.followed && l.needs.is_empty()) {
        let land = l.now.clone().expect("filtered");
        let mut t = Tie { landing: land.clone(), keeps: vec![], draws: vec![], lets_in: vec![], leaves_with_check: vec![], reached: false };
        for m in &ms {
            let Some(sp) = &s_moves else { break };
            let after = play(sp, m);
            let Some(lm) = after.legal_moves().into_iter().find(|x| uci(x) == land) else {
                if after.is_check() { t.leaves_with_check.push(uci(m)); } else { t.keeps.push(uci(m)); }
                continue;
            };
            let z = play(&after, &lm);
            let thens: Vec<&str> = if z.is_check() { z.legal_moves().iter().map(|r| then_of(&z, r)).collect() } else { vec!["holds"] };
            if thens.iter().all(|x| *x == "mate follows") { t.lets_in.push(uci(m)); }
            else if thens.iter().all(|x| *x != "holds") { t.draws.push(uci(m)); }
            else { t.keeps.push(uci(m)); }
        }
        t.reached = !t.keeps.is_empty() || !t.leaves_with_check.is_empty();
        bad.extend(t.lets_in.iter().chain(&t.draws).cloned());
        out.ties.push(t);
    }
    out.open = (ms.iter().filter(|m| !bad.contains(&uci(m))).count(), ms.len());
    out
}

/// THE THREE ENDS (see the head).
pub fn ends(fen: &str, follow: Follow) -> Result<Ends, String> {
    let pos = parse_fen(fen)?;
    Ok(ends_of(&pos, fen, follow))
}

/// The same of a position held (who calls: `facts.rs`).
pub(super) fn ends_of(pos: &Chess, fen: &str, follow: Follow) -> Ends {
    Ends { fen: fen.to_string(), sides: vec![side(pos, Color::White, follow), side(pos, Color::Black, follow)] }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUEEN: &str = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1";

    #[test]
    fn the_queen_sacrifice_read_off_the_two_frames() {
        let e = ends(QUEEN, Follow::default()).unwrap();
        let (w, b) = (&e.sides[0], &e.sides[1]);
        // our king: one free place, b1; every landing is the rook on rank 1; the one it can play now, on h1, is mate
        assert_eq!((w.king.as_str(), w.free), ("a1", 1));
        assert!(w.frame.iter().any(|x| x.place == "b1" && x.free) && w.frame.iter().any(|x| x.place == "a2" && x.by == vec!["b3".to_string()]));
        let whole: Vec<&Landing> = w.landings.iter().filter(|l| l.followed && l.needs.is_empty()).collect();
        assert!(!whole.is_empty() && whole.iter().all(|l| l.role == "rook" && l.line == "rank 1"), "{:?}", w.landings);
        // every landing is a row of the log: its depth, the chance, what came of it
        assert!(w.landings.iter().all(|l| (l.chance > 0.0) == l.followed && (l.followed || l.came_to == "set aside") && (l.depth <= L::ENDS_FOLLOW) == l.followed));
        // how limiting: of our 16 moves, 9 let the mate in and the knight's two come to no move
        let t1 = w.ties.iter().find(|t| t.landing == "h8h1").unwrap();
        assert_eq!((t1.lets_in.len(), t1.draws.clone(), w.open), (9, vec!["h1f2".to_string(), "h1g3".to_string()], (5, 16)), "{t1:?}");
        assert!(t1.lets_in.contains(&"a3b4".to_string()) && t1.leaves_with_check.contains(&"a3f8".to_string()));
        // the signal is the line's own goal: their check on h1 can be given (reached), and our goal of keeping it from being mate is reached too
        assert!(t1.reached && w.landings.iter().find(|l| l.at == "h1").unwrap().reached == Some(true) && w.landings.iter().find(|l| l.at == "g1").unwrap().reached.is_none());
        assert!(w.landings.iter().any(|l| l.at == "h1" && l.now.as_deref() == Some("h8h1") && l.mate));
        // their king: no free place; the pawn's promotion and the queen's check land, each answered by the rook's taking alone
        assert_eq!((b.king.as_str(), b.free, b.king_moves), ("b8", 0, 0));
        assert_eq!(b.only_mover.as_deref(), Some("h8"));
        for now in ["d7d8q", "a3f8"] {
            let l = b.landings.iter().find(|l| l.now.as_deref() == Some(now)).unwrap_or_else(|| panic!("{now}: {:?}", b.landings));
            assert!(!l.mate && l.came_to == "answered" && l.answers.len() == 1 && l.answers[0].how == "takes" && l.answers[0].uci.starts_with("h8"), "{l:?}");
        }
        // the tie of the rook to the promotion: along rank 8 it keeps, off it it lets the mate in, and it leaves with check by h1 alone
        let t = b.ties.iter().find(|t| t.landing == "d7d8q").unwrap();
        assert_eq!(t.leaves_with_check, vec!["h8h1".to_string()]);
        assert!(t.keeps.contains(&"h8g8".to_string()) && t.lets_in.contains(&"h8h5".to_string()), "{t:?}");
        println!("OBS ends, the queen sacrifice: white free {}, {} landings; black free {}, {} landings, only mover {:?}, tie {:?}", w.free, w.landings.len(), b.free, b.landings.len(), b.only_mover, t);
    }

    #[test]
    fn a_taking_that_leaves_no_move_is_said() {
        // the knight on g3, the rook has checked on h1: the taking is the draw, the block is taken with mate
        let e = ends("1k6/pPpP2p1/P1P3P1/8/8/Qp4N1/1P6/K6r w - - 0 1", Follow::default()).unwrap();
        // white is in check here, so the frame of white is read with white to move: the landing is the position itself; read the answers
        let q = parse_fen("1k6/pPpP2p1/P1P3P1/8/8/Qp4N1/1P6/K6r w - - 0 1").unwrap();
        let (open, rest) = answers(&q, Square::A1, Square::H1).unwrap();
        let ans: Vec<(String, &str)> = rest.iter().map(|m| (uci(m), then_of(&q, m))).collect();
        assert!(open.is_empty() && ans.contains(&("g3h1".to_string(), "no move follows")) && ans.contains(&("g3f1".to_string(), "mate follows")), "{ans:?}");
        assert!(e.sides[0].read);
    }
}

#[cfg(test)]
mod follow_tests {
    use super::*;

    #[test]
    fn a_mate_that_needs_a_unit_is_asked_and_what_came_of_it_is_said() {
        // the rook puzzle after the king takes: their king has two free places; a bishop's check leaves one open, a need
        let e = ends("8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 1", Follow::default()).unwrap();
        let b = &e.sides[1];
        let l = b.landings.iter().find(|l| l.now.as_deref() == Some("a6d3")).unwrap_or_else(|| panic!("{:?}", b.landings));
        assert!(l.followed && l.depth == 1 && l.needs.len() == 1 && l.needs[0].place == "a2" && l.came_to.starts_with("needs"), "{l:?}");
        // the door shut: nothing past depth 0 is followed, and it is still a row of the log
        let shut = ends("8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 1", Follow::Within(0)).unwrap();
        assert!(shut.sides[1].landings.iter().all(|l| !l.followed && l.came_to == "set aside" && l.chance == 0.0) && !shut.sides[1].landings.is_empty());
    }
}
