//! THE THREE ENDS READ OFF EACH KING'S FRAME: THEIR MATE, OUR MATE, THE DRAW BY NO MOVE (stage X; SYSTEM_SPEC 9, the bullet "DERIVED FACTS", (33);
//! docs/ANALYST_PLAN.md, the note of 2026-12-24 "THE THREE ENDS"). Kaveh, on the queen sacrifice: "we want to see all the threats against us ...
//! what is the scope of the mate ... any check from this direction on the king is mate ... the rook can deliver that check from anywhere on the
//! first rank. This should be simple ... analyzing the frame of the king will tell you that a check from this side is mate", then "we have to
//! check threats to their king, the chance of us winning, threats to our king, the chance of us losing, and also threats to draw ... the only
//! piece that can move is the rook. So if the rook is captured, it's stalemate. That's another fact that must remain." A child of `ask.rs`.
//!
//! WHAT IT IS. No search: a reading of the board, each question put to THE RULES on a position made for it. For each side S (its king the one
//! framed), the other side A:
//!   (1) THE FRAME: each place beside S's king, FREE, or refused with the reason (`options.rs`: its own unit stands there; the place is borne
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
//! INTERFACE (written before the body; who calls: `cs_threats.ends`, `experiments/explain/ends.py`, the tests below).
//!   `ends(fen) -> Result<Ends, String>`; `Ends { fen, sides: [Side; 2] }` (white's king framed, then black's);
//!   `Side { framed, king, read, frame: Vec<Beside>, free, landings: Vec<Landing>, movers: Vec<(place, moves)>, king_moves, only_mover, ties: Vec<Tie> }`
//!   `Landing { unit, role, at, line, far, now: Option<uci>, answers: Vec<Reply>, mate }`, `Reply { uci, how, then }`,
//!   `Tie { landing: uci, keeps, lets_in, leaves_with_check: Vec<uci> }`. `read` false: the frame could not be read (the side to move is in
//!   check and the framed side is the other: no pass is made there).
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
pub struct Landing { pub unit: String, pub role: String, pub at: String, pub line: String, pub far: Option<u32>, pub now: Option<String>, pub answers: Vec<Reply>, pub mate: bool }
#[derive(Clone, Debug)]
pub struct Tie { pub landing: String, pub keeps: Vec<String>, pub lets_in: Vec<String>, pub leaves_with_check: Vec<String> }
#[derive(Clone, Debug, Default)]
pub struct Side { pub framed: String, pub king: String, pub read: bool, pub frame: Vec<Beside>, pub free: usize, pub landings: Vec<Landing>, pub movers: Vec<(String, usize)>, pub king_moves: usize, pub only_mover: Option<String>, pub ties: Vec<Tie> }
#[derive(Clone, Debug)]
pub struct Ends { pub fen: String, pub sides: Vec<Side> }

fn role_name(r: Role) -> &'static str { match r { Role::Pawn => "pawn", Role::Knight => "knight", Role::Bishop => "bishop", Role::Rook => "rook", Role::Queen => "queen", Role::King => "king" } }

/// The position with `side` to move, the board as it stands (None: the side to move is in check and is not `side`).
fn to_move(pos: &Chess, side: Color) -> Option<Chess> {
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
fn far(b: &Board, from: Square, role: Role, us: Color, to: Square) -> Option<u32> {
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

/// S's answers to a landing on `x`, each read one reply on (the head, (2)); None: the position is not a landing.
fn answers(q: &Chess, k: Square, x: Square) -> Option<Vec<Reply>> {
    if !q.is_check() { return None; }
    let ms = q.legal_moves();
    if ms.iter().any(|m| m.from() == Some(k) && m.to() != x) { return None; }
    Some(ms.iter().map(|m| {
        let after = play(q, m);
        let theirs = after.legal_moves();
        let then = if theirs.is_empty() && !after.is_check() { "no move follows" }
            else if theirs.iter().any(|r| { let z = play(&after, r); z.is_check() && z.legal_moves().is_empty() }) { "mate follows" }
            else { "holds" };
        Reply { uci: uci(m), how: if m.to() == x { "takes" } else { "stands between" }.into(), then: then.into() }
    }).collect())
}

fn side(pos: &Chess, s: Color) -> Side {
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
    let (Some(s_moves), a_moves) = (to_move(pos, s), to_move(pos, a)) else { return out };
    out.read = true;
    // (3) no move
    let ms = s_moves.legal_moves();
    for f in b.by_color(s) {
        let n = ms.iter().filter(|m| m.from() == Some(f)).count();
        if f == k { out.king_moves = n; } else if n > 0 { out.movers.push((f.to_string(), n)); }
    }
    if out.king_moves == 0 && out.movers.len() == 1 { out.only_mover = Some(out.movers[0].0.clone()); }
    // (2) the landings
    let legal_now: Vec<Move> = a_moves.as_ref().map(|p| p.legal_moves().into_iter().collect()).unwrap_or_default();
    let push = |q: Chess, f: Square, role: Role, x: Square, far: Option<u32>, now: Option<String>, out: &mut Side| {
        let Some(ans) = answers(&q, k, x) else { return };
        let checker = q.checkers().into_iter().next().unwrap_or(x);
        out.landings.push(Landing { unit: f.to_string(), role: role_name(role).into(), at: x.to_string(), line: line_of(k, x, checker), far, now, mate: ans.is_empty(), answers: ans });
    };
    for f in b.by_color(a) {
        let Some(role) = b.role_at(f) else { continue };
        if role == Role::King { continue; }
        if role == Role::Pawn {
            let Some(p) = &a_moves else { continue };
            for m in legal_now.iter().filter(|m| m.from() == Some(f)) { push(play(p, m), f, m.promotion().unwrap_or(Role::Pawn), m.to(), Some(1), Some(uci(m)), &mut out); }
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
            push(q, f, role, x, Some(d), now.map(uci), &mut out);
        }
    }
    // (4) the ties
    {
        for l in out.landings.iter().filter(|l| l.now.is_some() && !l.mate) {
            let land = l.now.clone().expect("filtered");
            let mut t = Tie { landing: land.clone(), keeps: vec![], lets_in: vec![], leaves_with_check: vec![] };
            for m in &ms {
                let after = play(&s_moves, m);
                let Some(lm) = after.legal_moves().into_iter().find(|x| uci(x) == land) else {
                    if after.is_check() { t.leaves_with_check.push(uci(m)); } else { t.keeps.push(uci(m)); }
                    continue;
                };
                let z = play(&after, &lm);
                if z.is_check() && z.legal_moves().is_empty() { t.lets_in.push(uci(m)); } else { t.keeps.push(uci(m)); }
            }
            out.ties.push(t);
        }
    }
    out
}

/// THE THREE ENDS (see the head).
pub fn ends(fen: &str) -> Result<Ends, String> {
    let pos = parse_fen(fen)?;
    Ok(Ends { fen: fen.to_string(), sides: vec![side(&pos, Color::White), side(&pos, Color::Black)] })
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUEEN: &str = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1";

    #[test]
    fn the_queen_sacrifice_read_off_the_two_frames() {
        let e = ends(QUEEN).unwrap();
        let (w, b) = (&e.sides[0], &e.sides[1]);
        // our king: one free place, b1; every landing is the rook on rank 1; the one it can play now, on h1, is mate
        assert_eq!((w.king.as_str(), w.free), ("a1", 1));
        assert!(w.frame.iter().any(|x| x.place == "b1" && x.free) && w.frame.iter().any(|x| x.place == "a2" && x.by == vec!["b3".to_string()]));
        assert!(!w.landings.is_empty() && w.landings.iter().all(|l| l.role == "rook" && l.line == "rank 1"), "{:?}", w.landings);
        assert!(w.landings.iter().any(|l| l.at == "h1" && l.now.as_deref() == Some("h8h1") && l.mate));
        // their king: no free place; the pawn's promotion and the queen's check land, each answered by the rook's taking alone
        assert_eq!((b.king.as_str(), b.free, b.king_moves), ("b8", 0, 0));
        assert_eq!(b.only_mover.as_deref(), Some("h8"));
        for now in ["d7d8q", "a3f8"] {
            let l = b.landings.iter().find(|l| l.now.as_deref() == Some(now)).unwrap_or_else(|| panic!("{now}: {:?}", b.landings));
            assert!(!l.mate && l.answers.len() == 1 && l.answers[0].how == "takes" && l.answers[0].uci.starts_with("h8"), "{l:?}");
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
        let e = ends("1k6/pPpP2p1/P1P3P1/8/8/Qp4N1/1P6/K6r w - - 0 1").unwrap();
        // white is in check here, so the frame of white is read with white to move: the landing is the position itself; read the answers
        let q = parse_fen("1k6/pPpP2p1/P1P3P1/8/8/Qp4N1/1P6/K6r w - - 0 1").unwrap();
        let ans = answers(&q, Square::A1, Square::H1).unwrap();
        assert!(ans.iter().any(|r| r.uci == "g3h1" && r.how == "takes" && r.then == "no move follows"), "{ans:?}");
        assert!(ans.iter().any(|r| r.uci == "g3f1" && r.how == "stands between" && r.then == "mate follows"), "{ans:?}");
        assert!(e.sides[0].read);
    }
}
