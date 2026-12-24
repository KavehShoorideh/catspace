//! THE GOALS OF A SIDE AS DATA, AND WHO SETS THEM (stage K; SYSTEM_SPEC 9, the bullet "DERIVED FACTS", (19); docs/ANALYST_PLAN.md, the note of
//! 2026-12-23 "GOALS BEHIND ONE INTERFACE"; Kaveh: "build the interface, and then hand-populate with some goals, with the potential to switch to
//! learned goals later"; the decision of 2026-12-09: the goal setter behind an interface, hand-made now, learned later). A child of `ask.rs`.
//!
//! WHAT IT IS. A GOAL is a value, not code: what a side wants a position to be. THE SETTER is the one who names the goals of both sides for a
//! position. The game under a frame (`frame_game.rs`) reads the goals and knows nothing of who set them.
//!
//! INTERFACE (written before the body; who calls: `frame_game.rs`; `lib.rs`, the Python door `cs_threats.frame_game(goals=...)`).
//!   `Goal`, the kinds there are today, each with its text (the form a setter outside Rust writes):
//!     `mate`            the other side is to move, in check, with no move (read by the table: `options` 0 and `check` 1);
//!     `no move`         the other side is to move, not in check, with no move: the draw by having no move. A goal of the side that would lose;
//!     `gain:<n>`        at a position where the side is to move (the other has replied): it is not in check, no mate of the other side stands
//!                       were it to pass, and its units less the other's, by the standard worths, LESS WHAT HANGS (`hangs`: the most the other
//!                       side wins by one exchange), are at least n more than at the start;
//!     `unit:<f>:<t>`    the unit that stands on f at the start stands on t after a move of the side (a segment of a plan: "the knight to f6").
//!   `Goals { ours, theirs, steps }`. `ours`: any one of them met is the end. `steps` (2026-12-23, stage M): goals of ours IN A SEQUENCE, the
//!     segments of a plan: the first must be met, then the second from where the first was met, and the last met is the end. A step is
//!     `unit:<f>:<t>` (f the unit's place AT THE START, whatever steps came before) or `gain:<n>` (n ahead of the count where the step began, so a
//!     unit given up in an earlier step is not held against a later one). A step may say the most own moves it may take: `unit:h1:f6@9`. Read by the kind `Opening::Proof` only (`frame_proof.rs`).
//!   `trait Setter { fn name(&self) -> &'static str; fn goals(&self, root: &Chess) -> Goals }`.
//!     `ByHand`: ours `mate` and `gain:GAIN_STANDS`; theirs `mate` and `no move`. Written by hand, the same for every position.
//!     `Given(Goals)`: the goals handed in from outside (a person today; a LEARNED setter later comes through this door with the same texts).
//!   `Goal::parse(text)`, `Goal::text()`, `balance(pos, side)`.
//!   `steps_of_line(root, line) -> Vec<Goal>` (2026-12-24, stage N; SYSTEM_SPEC 9, 'DERIVED FACTS', (23)): THE STEPS READ OFF A LINE, the first
//!     setter that is not a person. The line is a teacher's (the outside program's, in the learning; no decision reads it). ONE RULE: the line
//!     is cut where our count of units RISES at a position of ours not in check (a stretch), and at its end where it ends in mate. Each stretch
//!     gives, in the order they were reached, `unit:<f>:<t>` for each unit of ours that moved in it, t the last place it came to by a move that
//!     neither took nor promoted nor mated (a taking, a promotion and the mate are the stretch's end, not a place to stand); then `gain:<n>`, n
//!     the count ahead of where the last of those units arrived, less what hangs; or `mate`. Who calls: `lib.rs`, the Python door
//!     `cs_threats.steps_of_line(fen, line)`; the steps come back in as texts through `Given`, so that the caller may drop one the proof refutes.
//!   `steps_after(root, steps, line) -> Result<Vec<String>, String>` (2026-12-24, stage S; SYSTEM_SPEC 9, 'DERIVED FACTS', (28)): THE STEPS
//!     CARRIED ACROSS THE MOVES PLAYED. `steps` are those set at `root` (their texts, `@n` kept); `line` the moves played since, ending where
//!     we are to move. The steps met on the way are dropped, by the proof's own reading of a step met (`frame_proof.rs`: a unit brought to its
//!     place with no mate at once against us; a gain standing at a position of ours); what is left is said for the position now: a unit by
//!     the place it stands on now, the first gain less what was gained since its step began, the first step's own moves less those used. An
//!     error where a unit a step names was taken. Who calls: `lib.rs`, the Python door `cs_threats.steps_after`; the move loop
//!     (`experiments/explain/move_loop.py`), which holds a plan from move to move.
//!   `mate` MAY BE THE LAST STEP (the same day): the steps before it met, the other side is to be mated within the step's moves.
//!   A `gain` among `ours`, where there are steps, is counted from where the step now asked began (with no steps that is the start): the way
//!     out of a plan where the other side departs from the line and gives up units for it.
//!   A GOAL OF THEIRS may be `gain:<n>` (2026-12-24, stage R): at a position where they are to move, not in check, no mate of ours standing
//!     were they to pass, they are n ahead of the start with what hangs taken off. It ends a line against us, in both kinds of the opening.
//! NOT IN IT, said: a goal of theirs other than `mate`, `no move` and `gain` (the game refuses it); steps that branch (one plan where the other side does this, another where it does that); steps kept across the moves of a game;
//! a goal over facts of the table (a pattern a miner would give); the chance or the worth of a goal.
use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Goal { Mate, NoMove, Gain { by: i32 }, UnitOn { from: Square, to: Square } }

impl Goal {
    pub fn text(&self) -> String {
        match self { Goal::Mate => "mate".into(), Goal::NoMove => "no move".into(), Goal::Gain { by } => format!("gain:{by}"), Goal::UnitOn { from, to } => format!("unit:{from}:{to}") }
    }
    pub fn parse(text: &str) -> Result<Goal, String> {
        let parts: Vec<&str> = text.trim().split(':').collect();
        let sq = |s: &str| s.parse::<Square>().map_err(|_| format!("`{s}` is not a place, in the goal `{text}`"));
        match parts.as_slice() {
            ["mate"] => Ok(Goal::Mate),
            ["no move"] => Ok(Goal::NoMove),
            ["gain", n] => n.parse().map(|by| Goal::Gain { by }).map_err(|_| format!("`{n}` is not a count, in the goal `{text}`")),
            ["unit", f, t] => Ok(Goal::UnitOn { from: sq(f)?, to: sq(t)? }),
            _ => Err(format!("the goal `{text}` is none of: mate, no move, gain:<n>, unit:<from>:<to>")),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Goals { pub ours: Vec<Goal>, pub theirs: Vec<Goal>, /** THE STEPS: goals of ours in a sequence (the head) */ pub steps: Vec<Goal>, /** the most own moves each step may take; 0: the caller's */ pub step_moves: Vec<u32> }

impl Goals {
    /// From texts; a goal of theirs the game cannot read is refused here.
    pub fn parse(ours: &[String], theirs: &[String]) -> Result<Goals, String> {
        let g = Goals { ours: ours.iter().map(|x| Goal::parse(x)).collect::<Result<_, _>>()?, theirs: theirs.iter().map(|x| Goal::parse(x)).collect::<Result<_, _>>()?, steps: vec![], step_moves: vec![] };
        if let Some(x) = g.theirs.iter().find(|x| !matches!(x, Goal::Mate | Goal::NoMove | Goal::Gain { .. })) { return Err(format!("a goal of the other side may be `mate`, `no move` or `gain:<n>`, not `{}`", x.text())); }
        Ok(g)
    }
    /// The same with the steps of ours, in their order; a step is `gain:<n>` or `unit:<f>:<t>`.
    pub fn with_steps(mut self, steps: &[String]) -> Result<Goals, String> {
        // `<goal>@<n>`: the step may take n own moves at most
        let split = |x: &String| -> Result<(Goal, u32), String> {
            match x.split_once('@') {
                Some((g, n)) => Ok((Goal::parse(g)?, n.trim().parse().map_err(|_| format!("`{n}` is not a count of moves, in the step `{x}`"))?)),
                None => Ok((Goal::parse(x)?, 0)),
            }
        };
        let both: Vec<(Goal, u32)> = steps.iter().map(split).collect::<Result<_, _>>()?;
        self.steps = both.iter().map(|(g, _)| g.clone()).collect();
        self.step_moves = both.iter().map(|(_, n)| *n).collect();
        let n = self.steps.len();
        if let Some((_, x)) = self.steps.iter().enumerate().find(|(i, x)| !(matches!(x, Goal::Gain { .. } | Goal::UnitOn { .. }) || (**x == Goal::Mate && i + 1 == n))) { return Err(format!("a step may be `gain:<n>` or `unit:<f>:<t>`, and the last may be `mate`, not `{}`", x.text())); }
        Ok(self)
    }
}

pub trait Setter {
    fn name(&self) -> &'static str;
    fn goals(&self, root: &Chess) -> Goals;
}

/// The goals written by hand, the same for every position (the head).
pub struct ByHand;

impl Setter for ByHand {
    fn name(&self) -> &'static str { "by hand" }
    fn goals(&self, _root: &Chess) -> Goals { Goals { ours: vec![Goal::Mate, Goal::Gain { by: L::GAIN_STANDS }], theirs: vec![Goal::Mate, Goal::NoMove], steps: vec![], step_moves: vec![] } }
}

/// The goals handed in from outside (the head): the door a learned setter comes through.
pub struct Given(pub Goals);

impl Setter for Given {
    fn name(&self) -> &'static str { "given" }
    fn goals(&self, _root: &Chess) -> Goals { self.0.clone() }
}

/// The units of `side` less the other side's, by the standard worths.
pub fn balance(pos: &Chess, side: Color) -> i32 {
    let b = pos.board();
    let sum = |c: Color| -> i32 { b.by_color(c).into_iter().filter_map(|s| b.role_at(s)).map(worth).sum() };
    sum(side) - sum(!side)
}

/// WHAT HANGS: the most the other side would be ahead by, by the standard worths, through one exchange begun by a taking of its own, were the
/// side to move of `pos` to pass (the swap algorithm of `reader::exchange_gain`; 0 where no taking gains). Asked only where the side to move is
/// not in check. A gain STANDS only where it is still there with this taken off (2026-12-23, traced on the queen sacrifice: a knight left to be
/// taken was counted as kept for one more move).
pub fn hangs(pos: &Chess) -> i32 {
    let passed = crate::rules::pass(pos);
    passed.legal_moves().iter().filter(|m| m.is_capture()).map(|m| crate::reader::exchange_gain(&passed, m)).max().unwrap_or(0).max(0)
}

/// THE STEPS READ OFF A LINE (the head). `line` is played from `root`; a move that is not legal there is an error.
pub fn steps_of_line(root: &Chess, line: &[String]) -> Result<Vec<Goal>, String> {
    let us = root.turn();
    let mut pos = root.clone();
    // where each unit of ours stood at the start, by where it stands now
    let mut began: rustc_hash::FxHashMap<Square, Square> = root.board().by_color(us).into_iter().map(|s| (s, s)).collect();
    // the places to stand of the stretch: the unit (its place at the start), the place, our count after the move
    let mut marks: Vec<(Square, Square, i32)> = vec![];
    let (mut base, mut before, mut rose, mut out) = (balance(root, us), balance(root, us), false, vec![]);
    let mut flush = |marks: &mut Vec<(Square, Square, i32)>, base: &mut i32, out: &mut Vec<Goal>| {
        for (from, to, count) in marks.drain(..) { out.push(Goal::UnitOn { from, to }); *base = count; }
    };
    for text in line {
        let m = pos.legal_moves().into_iter().find(|m| &crate::rules::uci(m) == text).ok_or_else(|| format!("`{text}` is not a move of the line's position"))?;
        let next = crate::rules::play(&pos, &m);
        if pos.turn() == us {
            // the unit that moved (for castling, the king) and where it now stands
            let (from, to) = match &m { Move::Castle { king, .. } => (*king, next.board().king_of(us).unwrap_or(*king)), _ => (m.from().unwrap_or(m.to()), m.to()) };
            let unit = began.remove(&from).unwrap_or(from);
            began.insert(to, unit);
            if !m.is_capture() && !m.is_promotion() && !next.is_checkmate() { marks.retain(|x| x.0 != unit); marks.push((unit, to, balance(&next, us))); }
        } else {
            began.remove(&m.to());
            let now = balance(&next, us);
            rose |= now > before;
            if rose && !next.is_check() {
                flush(&mut marks, &mut base, &mut out);
                out.push(Goal::Gain { by: now - base - hangs(&next) });
                (base, rose) = (now, false);
            }
            before = now;
        }
        pos = next;
    }
    if pos.is_checkmate() && pos.turn() != us { flush(&mut marks, &mut base, &mut out); out.push(Goal::Mate); }
    Ok(out)
}

/// THE STEPS CARRIED ACROSS THE MOVES PLAYED (the head).
pub fn steps_after(root: &Chess, steps: &[String], line: &[String]) -> Result<Vec<String>, String> {
    let us = root.turn();
    let goals = Goals::default().with_steps(steps)?;
    // where the unit of each step `unit` stands now (None: taken)
    let mut units: Vec<Option<Square>> = goals.steps.iter().map(|g| match g { Goal::UnitOn { from, .. } => Some(*from), _ => None }).collect();
    let (mut pos, mut stage, mut base, mut used) = (root.clone(), 0usize, balance(root, us), 0u32);
    let mated_at_once = |p: &Chess| p.legal_moves().iter().any(|r| crate::rules::play(p, r).is_checkmate());
    for text in line {
        let m = pos.legal_moves().into_iter().find(|m| &crate::rules::uci(m) == text).ok_or_else(|| format!("`{text}` is not a move of the line's position"))?;
        let next = crate::rules::play(&pos, &m);
        if pos.turn() == us {
            let (from, to) = match &m { Move::Castle { king, .. } => (*king, next.board().king_of(us).unwrap_or(*king)), _ => (m.from().unwrap_or(m.to()), m.to()) };
            let arrived = matches!(goals.steps.get(stage), Some(Goal::UnitOn { to: t, .. }) if units[stage] == Some(from) && *t == to) && !mated_at_once(&next);
            for u in units.iter_mut() { if *u == Some(from) { *u = Some(to); } }
            if arrived { stage += 1; base = balance(&next, us); used = 0; } else { used += 1; }
        } else {
            for u in units.iter_mut() { if *u == Some(m.to()) { *u = None; } }
            if let Some(Goal::Gain { by }) = goals.steps.get(stage) {
                let now = balance(&next, us);
                let threat = !next.is_check() && { let p = crate::rules::pass(&next); p.legal_moves().iter().any(|r| crate::rules::play(&p, r).is_checkmate()) };
                if !next.is_check() && now - base >= *by && now - base - hangs(&next) >= *by && !threat { stage += 1; base = now; used = 0; }
            }
        }
        pos = next;
    }
    if pos.turn() != us { return Err("the line ends where the other side is to move".into()); }
    let mut out = vec![];
    for (i, g) in goals.steps.iter().enumerate().skip(stage) {
        let own = goals.step_moves.get(i).copied().unwrap_or(0);
        let own = if i == stage && own > 0 { own.saturating_sub(used).max(1) } else { own };
        let text = match g {
            Goal::UnitOn { to, .. } => Goal::UnitOn { from: units[i].ok_or_else(|| format!("the unit of the step `{}` was taken", g.text()))?, to: *to }.text(),
            Goal::Gain { by } if i == stage => Goal::Gain { by: by - (balance(&pos, us) - base) }.text(),
            other => other.text(),
        };
        out.push(if own > 0 { format!("{text}@{own}") } else { text });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_goal_is_its_text_and_back_and_a_goal_of_theirs_the_game_cannot_read_is_refused() {
        for t in ["mate", "no move", "gain:3", "unit:h1:f6"] { assert_eq!(Goal::parse(t).expect(t).text(), t); }
        assert!(Goal::parse("unit:h1").is_err() && Goal::parse("win").is_err());
        assert!(Goals::parse(&["mate".into()], &["gain:1".into()]).is_ok() && Goals::parse(&["mate".into()], &["unit:a1:a2".into()]).is_err());
        let g = ByHand.goals(&Chess::default());
        assert_eq!(g.ours.iter().map(Goal::text).collect::<Vec<_>>(), vec!["mate".to_string(), format!("gain:{}", L::GAIN_STANDS)]);
        assert_eq!(balance(&Chess::default(), Color::White), 0);
    }

    #[test]
    fn the_steps_read_off_a_line_are_the_places_units_came_to_stand_then_the_gain_and_at_the_end_the_mate() {
        use shakmaty::{fen::Fen, CastlingMode};
        // the queen sacrifice and the outside program's line on it (mate in 30 by its own search, 2026-12-24)
        let root: Chess = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1".parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap();
        let line = "a3f8 h8f8 h1f2 f8h8 f2h3 h8f8 h3f4 f8h8 f4h5 h8f8 h5f6 g7f6 a1b1 f8h8 b1c1 f6f5 c1d1 f5f4 g6g7 h8g8 d1e2 g8d8 e2f3 d8g8 f3f4 g8d8 f4e3 d8g8 e3d2 g8d8 d2c3 d8g8 c3b3 g8d8 b3c4 d8g8 c4d5 g8d8 d5e6 d8g8 b2b4 g8d8 b4b5 d8g8 b5b6 a7b6 e6f7 g8d8 g7g8q d8g8 f7g8 b8a7 d7d8q a7a6 d8d5 a6a7 d5a2 a7b8 a2a8";
        let line: Vec<String> = line.split(' ').map(String::from).collect();
        let steps: Vec<String> = steps_of_line(&root, &line).expect("a line").iter().map(Goal::text).collect();
        println!("OBS steps of the line: {steps:?}");
        assert_eq!(steps, ["unit:a3:f8", "unit:h1:f6", "unit:g6:g7", "unit:a1:f3", "gain:1", "unit:a1:c3", "gain:1", "unit:b2:b6", "unit:a1:f7", "gain:3", "gain:7", "unit:d7:a2", "mate"]);
        assert!(Goals::default().with_steps(&steps).is_ok() && Goals::default().with_steps(&["mate".into(), "gain:1".into()]).is_err());
        assert!(steps_of_line(&root, &["a3a8".into(), "a1a1".into()]).is_err());
        // carried across the moves played: after the queen is given and taken its step is met and the knight's is said from where it stands
        let after = |n: usize| steps_after(&root, &steps, &line[..n]).expect("steps");
        assert_eq!(after(2)[..2], ["unit:h1:f6".to_string(), "unit:g6:g7".to_string()]);
        assert_eq!(after(4)[0], "unit:f2:f6");
        // the knight has come to f6 and been taken: the pawn's step is next, the knight's is gone
        assert_eq!(after(12)[0], "unit:g6:g7");
        // the king has taken on f4 and the rook has moved: the gain of that step is met, the king's next step is said from f4
        assert_eq!(after(26)[..2], ["unit:f4:c3".to_string(), "gain:1".to_string()]);
        assert!(steps_after(&root, &steps, &line[..3]).is_err(), "it must end where we are to move");
    }
}
