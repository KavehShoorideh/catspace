//! THE LAMBDA SEARCH, STANDING ALONE: EVERY THREAT OF A SIDE BY ITS ORDER (2026-12-25, stage AK; SYSTEM_SPEC 9, 'DERIVED FACTS', (48);
//! Kaveh: "one iteration of the engine should therefore start with the lambda search of order 0 and 1 ... we should have ... a clean
//! interface to the lambda search. So lambda search should be able to be standalone").
//!
//! WHAT IT IS. The method is the one of `reader.rs` and is not written again: Thomsen, "Lambda-search in game trees", 2000, definitions
//! 1 and 2 (SYSTEM_SPEC 9, "THE THREAT BY ORDER"); every yes or no below is asked of `reader::Trees`. What is new is only WHAT IS ASKED
//! OF IT: `reader::most_at_stake` gives the one heaviest line of a side and, as it is called, runs two searches by proof number beside
//! the trees; this gives EVERY first move of the attacker that is a threat, each with its order, what is at stake, and whether a reply
//! meets it, by the trees alone and nothing else.
//!
//! THE REPLIES ARE NOT PART OF THE LOOK (stage AM; Kaveh 2026-12-25: "Why does the Lambda search have the responses? Like, I don't want
//! to go that deep. Like, the Lambda search just should identify the most immediate threats"). `replies` false, the kind asked by the
//! first look: a row of order 1 says only THAT the move threatens and what it pokes at (`line`: the move, then the move of order 0
//! that would carry it out): `forced` is -1 (not read), no `answers`, the depth is not used; a check is a row with nothing at stake said. `replies` true, the kind before, kept: the method's whole tree of order 1, asked
//! by a topic that was given energy ("does a reply meet it"). Why not always: it answers for every threat a question nobody chose to ask.
//!
//! INTERFACE. `threats(pos, attacker, order, depth, replies, fuse) -> Threats`
//!   takes  a position; the attacker; the highest order asked (0 or 1); the depth in plies the trees of order 1 are read to (3 is the
//!          least: the threat, a reply, the goal; more follows the line of threats on); the most positions the trees may make.
//!   gives  `passed`: the attacker was not to move, so the side to move was passed (what stands against it were it to pass). `no_pass`:
//!          that side is in check and has no pass: nothing is read, and that is said. `rows`, one a first move that is a threat:
//!            order 0  the move obtains the goal itself: mate, or material by the exchange on its place (`reader::stake_of`);
//!            order 1  the move obtains nothing itself and, the other side passing, a move of order 0 follows. `stake`: the most that
//!                     then follows. `forced`: the most that follows against EVERY reply within the depth (0: some reply meets it).
//!                     `answers`: the replies after which nothing follows at once, where it is not forced. `check`: the move gives
//!                     check, so there is no pass and the threat is that the check must be met; its stake is then what is forced.
//!          The rows heaviest first: mate, then the stake, the lower order before the higher. `made`: positions the trees made.
//!          `fused`: the fuse was met and the rows are what was found by then.
//! A STAKE is in pawns by the standard worths, `limits::MATE` for mate, counted SINCE THE ROOT (a unit given up on the way is counted),
//! and asked floor by floor from mate down through a queen's worth to one pawn, each floor a set of trees of its own (`Trees::new`).
//! Who calls: `lib.rs` (`cs_threats.lambda_threats`), `catspace/engine/lambda_search.py`. It decides no move.
//! NOT IN IT, said: an order above 1; the goal of a draw; a threat whose first move is itself a taking that wins (it is the row of order 0,
//! and what it threatens beyond is not read); the caution of the method: where having no move is the defender's best, a tree may be wrong.

use shakmaty::{Chess, Color, Position};

use crate::limits as L;
use crate::reader::{stake_of, Fuse, Goal, Trees};
use crate::rules::{game_over, legal, pass, play, uci, Hist};

pub struct Threat {
    pub first: String,
    pub order: usize,
    pub stake: i32,
    pub forced: i32,
    pub check: bool,
    pub line: Vec<String>,
    pub answers: Vec<String>,
}

pub struct Threats {
    pub passed: bool,
    pub no_pass: bool,
    pub rows: Vec<Threat>,
    pub made: u64,
    pub fused: bool,
}

/// The floors asked, heaviest first: mate, then every whole amount from a queen's worth down to a pawn.
fn floors() -> Vec<i32> {
    std::iter::once(L::MATE).chain((1..=L::WORTH.q).rev()).collect()
}

pub fn threats(pos: &Chess, attacker: Color, order: usize, depth: i32, replies: bool, fuse: u64) -> Threats {
    let mut out = Threats { passed: false, no_pass: false, rows: Vec::new(), made: 0, fused: false };
    let passed_pos;
    let pos = if pos.turn() == attacker {
        pos
    } else if pos.is_check() {
        out.no_pass = true;
        return out;
    } else {
        out.passed = true;
        passed_pos = pass(pos);
        &passed_pos
    };
    let root = Hist::root(pos);
    let moves = legal(pos);
    // order 0: what each move obtains itself
    let mut later = Vec::new();
    for m in &moves {
        let g = stake_of(pos, m);
        if g > 0 {
            out.rows.push(Threat { first: uci(m), order: 0, stake: g, forced: g, check: false, line: vec![uci(m)], answers: Vec::new() });
        } else if order >= 1 {
            later.push(m.clone());
        }
    }
    // order 1: floor by floor from the heaviest; a move's stake is the first floor at which it threatens, its forced amount the first
    // floor at which the trees after it have value 1
    let mut found: Vec<Option<Threat>> = later.iter().map(|_| None).collect();
    let mut open: Vec<bool> = later.iter().map(|_| true).collect(); // forced not yet found
    'floors: for f in floors() {
        let mut t = Trees::new(attacker, f, Goal::Win, true, fuse.saturating_sub(out.made).max(1));
        if t.value(&root, 0, 1).is_err() { // sets the root of the trees: material is counted since here
            out.fused = true;
            break;
        }
        for (i, m) in later.iter().enumerate() {
            if !open[i] {
                continue;
            }
            let c = play(pos, m);
            let hc = root.child(&c, Some(m));
            if game_over(&hc) {
                open[i] = false; // not mate (order 0 above): a draw by the rules gives the attacker nothing
                continue;
            }
            let check = c.is_check();
            let asked = (|| -> Result<(bool, bool, Vec<String>), Fuse> {
                if !replies {
                    // THE LOOK WITHOUT THE REPLIES: only whether the move threatens at this floor. A check has no pass, so what it
                    // threatens is not defined without the replies: it is a row with nothing at stake said, marked a check.
                    if check {
                        return Ok((true, false, Vec::new()));
                    }
                    if !t.threatens(&hc, 1, 1)? {
                        return Ok((false, false, Vec::new()));
                    }
                    // WHAT IT POKES AT: the move of order 0 that follows the pass (none where the threat is by the other side
                    // having no good move, a boxed king)
                    let passed = pass(&c);
                    let hp = hc.child(&passed, None);
                    let v = t.value(&hp, 0, 1)?;
                    return Ok((true, false, if v.v { v.line.ucis() } else { Vec::new() }));
                }
                if found[i].is_none() && !check && !t.threatens(&hc, 1, depth - 2)? {
                    return Ok((false, false, Vec::new()));
                }
                let v = t.value(&hc, 1, depth - 1)?;
                Ok((true, v.v, if v.v { std::iter::once(uci(m)).chain(v.line.ucis()).collect() } else { Vec::new() }))
            })();
            let (threat, forced, line) = match asked {
                Ok(x) => x,
                Err(Fuse) => {
                    out.made += t.made;
                    out.fused = true;
                    break 'floors;
                }
            };
            if !threat || (replies && check && !forced) {
                continue; // with the replies read, a check is a threat only by what it forces
            }
            let row = found[i].get_or_insert_with(|| Threat { first: uci(m), order: 1, stake: if check && !replies { 0 } else { f }, forced: if replies { 0 } else { -1 }, check, line: vec![uci(m)], answers: Vec::new() });
            if !replies {
                row.line.extend(line); // the move that carries it out, where there is one
                open[i] = false; // found at its heaviest floor: nothing more is asked of it here
                continue;
            }
            if forced {
                row.forced = f;
                row.line = line;
                open[i] = false;
            }
        }
        out.made += t.made;
    }
    // the replies that meet a threat not forced: after them nothing of a pawn or more follows at once
    for (i, m) in later.iter().enumerate() {
        let Some(row) = found[i].as_mut() else { continue };
        if replies && row.forced == 0 && !out.fused {
            let c = play(pos, m);
            let hc = root.child(&c, Some(m));
            let mut t = Trees::new(attacker, 1, Goal::Win, true, fuse);
            let _ = t.value(&root, 0, 1);
            for r in &legal(&c) {
                let cc = play(&c, r);
                let hcc = hc.child(&cc, Some(r));
                if game_over(&hcc) || matches!(t.value(&hcc, 0, 1), Ok(v) if !v.v) {
                    row.answers.push(uci(r));
                }
            }
            out.made += t.made;
        }
    }
    out.rows.extend(found.into_iter().flatten());
    out.rows.sort_by(|a, b| (b.stake.max(b.forced), a.order, b.forced).cmp(&(a.stake.max(a.forced), b.order, a.forced)).then(a.first.cmp(&b.first)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::parse_fen;

    fn of(fen: &str, white: bool, order: usize, depth: i32) -> Threats {
        threats(&parse_fen(fen).unwrap(), Color::from_white(white), order, depth, true, 400_000)
    }

    #[test]
    fn a_mate_at_once_is_order_0_and_stands_against_the_side_were_it_to_pass() {
        // the queen sacrifice: white to move; black, were white to pass, mates on h1
        let q = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1";
        let t = of(q, false, 0, 3);
        assert!(t.passed && !t.no_pass);
        assert_eq!((t.rows[0].first.as_str(), t.rows[0].order, t.rows[0].stake), ("h8h1", 0, L::MATE));
        // a side in check has no pass
        let c = of("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1", false, 1, 3);
        assert!(c.no_pass && c.rows.is_empty());
    }

    #[test]
    fn a_quiet_move_that_threatens_is_order_1_with_the_replies_that_meet_it() {
        // the rook on the first rank mates at once on the back rank: order 0
        let t = of("6k1/5ppp/8/8/8/8/8/1R2K3 w - - 0 1", true, 1, 3);
        let r = t.rows.iter().find(|r| r.first == "b1b8").expect("the mate is a row");
        assert_eq!((r.order, r.stake), (0, L::MATE));
        // the rook on h3 is two moves from the back rank: Ra3 obtains nothing and threatens Ra8 mate; a pawn's step makes room and meets it
        let two = "6k1/5ppp/8/8/8/7R/8/4K3 w - - 0 1";
        let t = of(two, true, 1, 3);
        let r = t.rows.iter().find(|r| r.first == "h3a3").expect("the lift to the a file is a row");
        assert_eq!((r.order, r.stake, r.forced, r.check), (1, L::MATE, 0, false));
        assert!(r.answers.contains(&"h7h6".to_string()) && !r.answers.contains(&"g8h8".to_string()));
        assert!(!t.rows.iter().any(|r| r.first == "h3g3"), "the g file is shut by its pawn: no threat");
        // asked for order 0 alone, nothing of order 1 is read
        assert!(of(two, true, 0, 3).rows.is_empty());
    }

    #[test]
    fn without_the_replies_a_threat_is_only_named() {
        let p = parse_fen("6k1/5ppp/8/8/8/7R/8/4K3 w - - 0 1").unwrap();
        let t = threats(&p, Color::White, 1, 3, false, 400_000);
        let r = t.rows.iter().find(|r| r.first == "h3a3").expect("the lift is a row");
        assert_eq!((r.order, r.stake, r.forced, r.answers.len()), (1, L::MATE, -1, 0));
        assert_eq!(r.line, vec!["h3a3".to_string(), "a3a8".to_string()], "the move, then what carries it out");
        // a pawn pushed that bears on a knight: it pokes at the knight, and the taking is named
        let k = parse_fen("4k3/8/5n2/8/4P3/8/8/4K3 w - - 0 1").unwrap();
        let t = threats(&k, Color::White, 1, 3, false, 400_000);
        let r = t.rows.iter().find(|r| r.first == "e4e5").expect("the push is a row");
        assert_eq!((r.stake, r.line.clone()), (3, vec!["e4e5".to_string(), "e5f6".to_string()]));
        // a check is named with nothing at stake said
        let f = parse_fen("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1").unwrap();
        let t = threats(&f, Color::White, 1, 3, false, 400_000);
        let r = t.rows.iter().find(|r| r.first == "b5c7").expect("the check is a row");
        assert_eq!((r.check, r.stake, r.forced), (true, 0, -1));
    }

    #[test]
    fn a_fork_with_check_is_a_threat_of_order_1_whose_stake_is_what_it_forces() {
        // the knight to c7 checks the king and bears on the rook: a check, forced to win the rook's worth less nothing (the knight is safe)
        let t = of("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1", true, 1, 3);
        let r = t.rows.iter().find(|r| r.first == "b5c7").expect("the fork is a row");
        assert_eq!((r.order, r.check, r.stake, r.forced), (1, true, 5, 5));
        assert_eq!(r.line[0], "b5c7");
    }
}
