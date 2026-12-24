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
//! NOT IN IT, said: a goal of theirs other than `mate` and `no move` (the game refuses it); steps that branch (one plan where the other side does this, another where it does that); steps kept across the moves of a game;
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
        if let Some(x) = g.theirs.iter().find(|x| !matches!(x, Goal::Mate | Goal::NoMove)) { return Err(format!("a goal of the other side may be `mate` or `no move` today, not `{}`", x.text())); }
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
        if let Some(x) = self.steps.iter().find(|x| !matches!(x, Goal::Gain { .. } | Goal::UnitOn { .. })) { return Err(format!("a step may be `gain:<n>` or `unit:<f>:<t>`, not `{}`", x.text())); }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_goal_is_its_text_and_back_and_a_goal_of_theirs_the_game_cannot_read_is_refused() {
        for t in ["mate", "no move", "gain:3", "unit:h1:f6"] { assert_eq!(Goal::parse(t).expect(t).text(), t); }
        assert!(Goal::parse("unit:h1").is_err() && Goal::parse("win").is_err());
        assert!(Goals::parse(&["mate".into()], &["gain:1".into()]).is_err());
        let g = ByHand.goals(&Chess::default());
        assert_eq!(g.ours.iter().map(Goal::text).collect::<Vec<_>>(), vec!["mate".to_string(), format!("gain:{}", L::GAIN_STANDS)]);
        assert_eq!(balance(&Chess::default(), Color::White), 0);
    }
}
