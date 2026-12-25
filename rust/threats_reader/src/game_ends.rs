//! THE ENDS READ THROUGH THE GAME'S OWN INTERFACE: NO CHESS IN IT (stage AC; SYSTEM_SPEC 9, the bullet "DERIVED FACTS", (39); docs/ANALYST_PLAN.md,
//! the note of 2026-12-24 "THE READING WITH NO GAME IN IT"). Kaveh: "how do we make all of this not about chess? how do we use non-game specific
//! signals?", then "if chess must be used, try to put it behind some nice generic game interface, maybe gdl, somehow", then "ok do it". A child
//! of `ask.rs`.
//!
//! WHAT IT IS. The reading of `ends.rs` said again with FOUR THINGS ANY GAME GIVES, through the one interface of the layer stack
//! (`cs_game::Game`: the allowed moves, the state after a move, the end and each role's score at it, the pass) and nothing else: no unit, no
//! place, no line, no king, no check. THIS FILE NAMES NO GAME: it is written for every `G: Game` of two roles, and the game is handed in (the
//! fast binding `cs_game::kernel::KernelGame` for chess and its variants; any description by `GdlGame`, slowly).
//!   A WIN AT ONCE of role A: a move after which the game is ended and A's score is the greatest.
//!   A THREAT of A: a move that is no win at once and after which EITHER the rules give the other role no pass (it must answer: what chess
//!     calls a check), OR, were the other role to pass, A has a win at once.
//!   AN ANSWER to a threat: a reply of the other role; read ONE MOVE ON: it `holds` (A has no win at once after it, or the reply itself ended
//!     the game for the replier); `mate follows` (A has a win at once after it); `no move follows` (the reply ended the game level, or left it
//!     level with A unable to move: the game's own end, whatever the game calls it).
//!   A TIE: against a threat A can make now, each move of the other role: `keeps` (the threat is gone or still answered), `lets it in` (the
//!     threat is then a win at once, or every answer to it is met by a win), `draws` (every answer is met by a win or ends level), `leaves with
//!     check` (the move gives A no pass: A must answer first).
//! It fills THE SAME STRUCTURE as `ends.rs` (`ends::Ends`), so the table and the operations of `facts.rs` are used as they are: a `Landing` is
//! here A THREAT (or a win at once, `mate`), its id the move's own name in the game's notation. What only geometry says is left empty and SAID:
//! the frame (`frame`, `free`), the needs and how far, the line, the movers and the only mover, the units that can be taken.
//!
//! INTERFACE (written before the body; who calls: `facts.rs` under the door `Base::Game`, the tests below).
//!   `ends_by_game<G: Game>(g: &G, s: &G::State, label: &str) -> Ends`
//! WHY NOT THIS KIND ALWAYS: it tries moves where `ends.rs` reads geometry (the price is measured in the plan note), and it does not say what
//! geometry says (a place a second unit must cover; how far a unit is). WHY NOT `ends.rs` ALWAYS: that one is chess and says only a check that
//! covers every free place; this one says every threat the tree of the game shows, in any game.
//! NOT IN IT, said: games of more than two roles; a threat two moves deep (a threat of a threat); material (the interface gives the units and
//! what a move takes: the next kind of idea, not written yet).
use super::ends::{Ends, Landing, Reply, Side, Tie};
use cs_game::Game;

/// Role `r`'s score is the greatest at an ended state `o`, and no other's equals it.
fn wins(o: &[i64], r: usize) -> bool { o.iter().enumerate().all(|(i, v)| i == r || *v < o[r]) }
fn level(o: &[i64]) -> bool { o.iter().all(|v| *v == o[0]) }

/// Role `a` has a win at once at `z` (a to move).
fn wins_at_once<G: Game>(g: &G, z: &G::State, a: usize) -> bool {
    g.moves(z).iter().any(|w| g.outcome(&g.apply(z, w)).is_some_and(|o| wins(&o, a)))
}

/// What follows a reply `r` of the other role at `q`, read one move on (the head).
fn then_of<G: Game>(g: &G, q: &G::State, r: &G::Move, a: usize) -> &'static str {
    let z = g.apply(q, r);
    match g.outcome(&z) {
        Some(o) if wins(&o, a) => "mate follows",
        Some(o) if level(&o) => "no move follows",
        Some(_) => "holds",
        None => if wins_at_once(g, &z, a) { "mate follows" } else { "holds" },
    }
}

/// The state with `role` to move: the state itself, or the pass (None where the rules give none).
fn to_move<G: Game>(g: &G, s: &G::State, role: usize) -> Option<G::State> { if g.turn(s) == role { Some(s.clone()) } else { g.pass(s) } }

fn side<G: Game>(g: &G, s: &G::State, framed: usize) -> Side {
    let a = g.other(framed);
    let mut out = Side { framed: g.roles()[framed].clone(), ..Default::default() };
    let (s_moves, a_moves) = (to_move(g, s, framed), to_move(g, s, a));
    out.read = s_moves.is_some();
    let ms: Vec<G::Move> = s_moves.as_ref().map(|p| g.moves(p)).unwrap_or_default();
    if let Some(p) = &s_moves { out.moves = ms.iter().map(|m| g.move_name(p, m)).collect(); }
    // the wins at once and the threats of the other role
    if let Some(p) = &a_moves {
        for m in g.moves(p) {
            let q = g.apply(p, &m);
            let name = g.move_name(p, &m);
            let blank = |mate: bool, came: &str, answers: Vec<Reply>| Landing { covers: vec![], unit: String::new(), role: String::new(), at: String::new(), line: String::new(), far: Some(1), now: Some(name.clone()), needs: vec![], depth: 0, chance: 1.0, followed: true, came_to: came.into(), reached: Some(true), answers, mate };
            match g.outcome(&q) {
                Some(o) if wins(&o, a) => out.landings.push(blank(true, "mate", vec![])),
                Some(_) => {}
                None => {
                    let threat = match g.pass(&q) { None => true, Some(z) => wins_at_once(g, &z, a) };
                    if !threat { continue; }
                    let answers: Vec<Reply> = g.moves(&q).iter().map(|r| Reply { uci: g.move_name(&q, r), how: "answers".into(), then: then_of(g, &q, r, a).into() }).collect();
                    out.landings.push(blank(false, "answered", answers));
                }
            }
        }
    }
    // the ties
    let mut bad: Vec<String> = vec![];
    if let Some(sp) = &s_moves {
        for l in &out.landings {
            let land = l.now.clone().expect("every threat here is a move playable now");
            let mut t = Tie { landing: land.clone(), keeps: vec![], draws: vec![], lets_in: vec![], leaves_with_check: vec![], reached: false };
            for m in &ms {
                let y = g.move_name(sp, m);
                let after = g.apply(sp, m);
                if let Some(o) = g.outcome(&after) {
                    if wins(&o, a) { t.lets_in.push(y) } else if level(&o) { t.draws.push(y) } else { t.keeps.push(y) }
                    continue;
                }
                let Some(lm) = g.find_move(&after, &land) else {
                    if g.pass(&after).is_none() { t.leaves_with_check.push(y) } else { t.keeps.push(y) }
                    continue;
                };
                let z = g.apply(&after, &lm);
                let thens: Vec<&str> = match g.outcome(&z) {
                    Some(o) if wins(&o, a) => vec![],
                    Some(o) if level(&o) => vec!["no move follows"],
                    Some(_) => vec!["holds"],
                    None => if g.pass(&z).is_none() { g.moves(&z).iter().map(|r| then_of(g, &z, r, a)).collect() } else if wins_at_once(g, &g.pass(&z).expect("just read"), a) { g.moves(&z).iter().map(|r| then_of(g, &z, r, a)).collect() } else { vec!["holds"] },
                };
                if thens.iter().all(|x| *x == "mate follows") { t.lets_in.push(y) } else if thens.iter().all(|x| *x != "holds") { t.draws.push(y) } else { t.keeps.push(y) }
            }
            t.reached = !t.keeps.is_empty() || !t.leaves_with_check.is_empty();
            bad.extend(t.lets_in.iter().chain(&t.draws).cloned());
            out.ties.push(t);
        }
    }
    out.open = (out.moves.iter().filter(|y| !bad.contains(y)).count(), out.moves.len());
    out
}

/// THE ENDS OF A STATE OF ANY GAME OF TWO ROLES (see the head).
pub fn ends_by_game<G: Game>(g: &G, s: &G::State, label: &str) -> Ends {
    Ends { fen: label.to_string(), sides: vec![side(g, s, 0), side(g, s, 1)] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cs_game::kernel::KernelGame;

    fn read(variant: &str, fen: &str) -> Ends { let g = KernelGame::from_fen(variant, fen).unwrap(); let s = g.initial(); ends_by_game(&g, &s, fen) }

    #[test]
    fn chess_through_the_interface_says_what_the_chess_reading_says_of_the_queen_sacrifice() {
        let e = read("chess", "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1");
        let (w, b) = (&e.sides[0], &e.sides[1]);
        // their win at once, and our 16 moves against it: the same 9, the same 2, 5 open
        let t = w.ties.iter().find(|t| t.landing == "h8h1").unwrap();
        assert!(w.landings.iter().any(|l| l.now.as_deref() == Some("h8h1") && l.mate));
        assert_eq!((t.lets_in.len(), t.draws.clone(), w.open), (9, vec!["h1f2".to_string(), "h1g3".to_string()], (5, 16)), "{t:?}");
        // our threats: the queen's check and the two promotions, each answered by the rook alone
        for now in ["a3f8", "d7d8q", "d7d8r"] {
            let l = b.landings.iter().find(|l| l.now.as_deref() == Some(now)).unwrap_or_else(|| panic!("{now}"));
            let holds: Vec<&str> = l.answers.iter().filter(|r| r.then == "holds").map(|r| r.uci.as_str()).collect();
            assert!(!l.mate && holds.len() == 1 && holds[0].starts_with("h8"), "{l:?}");
        }
        let tie = b.ties.iter().find(|t| t.landing == "d7d8q").unwrap();
        // the rook's one way off its rank: here it is said as what it is, a win at once of theirs (the chess reading calls it leaving with check)
        assert!(tie.keeps.contains(&"h8h1".to_string()) && tie.leaves_with_check.is_empty() && tie.lets_in.len() == 6, "{tie:?}");
    }

    #[test]
    fn the_same_code_reads_a_game_won_another_way() {
        // king of the hill: a king on one of the four middle places wins. The king of e3 wins at once by two moves.
        let e = read("kingofthehill", "k7/8/8/8/8/4K3/8/7r w - - 0 1");
        let wins: Vec<&str> = e.sides[1].landings.iter().filter(|l| l.mate).filter_map(|l| l.now.as_deref()).collect();
        assert_eq!(wins, vec!["e3d4", "e3e4"], "{:?}", e.sides[1].landings);
        // one step further off: the king's step to e3 is a THREAT (were they to pass, it wins at once), and the rook to the fourth rank is the one answer that holds
        let e = read("kingofthehill", "k7/8/8/8/8/8/4K3/7r w - - 0 1");
        let l = e.sides[1].landings.iter().find(|l| l.now.as_deref() == Some("e2e3")).unwrap_or_else(|| panic!("{:?}", e.sides[1].landings));
        let holds: Vec<&str> = l.answers.iter().filter(|r| r.then == "holds").map(|r| r.uci.as_str()).collect();
        assert_eq!((l.mate, holds), (false, vec!["h1h4"]), "{l:?}");
        println!("OBS game ends, king of the hill: the threat e2e3 has {} answers, {} hold", l.answers.len(), 1);
    }
}
