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
//!                       were it to pass, and its units less the other's, by the standard worths, are at least n more than at the start;
//!     `unit:<f>:<t>`    the unit that stands on f at the start stands on t after a move of the side (a segment of a plan: "the knight to f6").
//!   `Goals { ours, theirs }`.
//!   `trait Setter { fn name(&self) -> &'static str; fn goals(&self, root: &Chess) -> Goals }`.
//!     `ByHand`: ours `mate` and `gain:GAIN_STANDS`; theirs `mate` and `no move`. Written by hand, the same for every position.
//!     `Given(Goals)`: the goals handed in from outside (a person today; a LEARNED setter later comes through this door with the same texts).
//!   `Goal::parse(text)`, `Goal::text()`, `balance(pos, side)`.
//! NOT IN IT, said: a goal of theirs other than `mate` and `no move` (the game refuses it); goals in a sequence (one segment after another, kept
//! across moves); a goal over facts of the table (a pattern a miner would give); the chance or the worth of a goal.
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
pub struct Goals { pub ours: Vec<Goal>, pub theirs: Vec<Goal> }

impl Goals {
    /// From texts; a goal of theirs the game cannot read is refused here.
    pub fn parse(ours: &[String], theirs: &[String]) -> Result<Goals, String> {
        let g = Goals { ours: ours.iter().map(|x| Goal::parse(x)).collect::<Result<_, _>>()?, theirs: theirs.iter().map(|x| Goal::parse(x)).collect::<Result<_, _>>()? };
        if let Some(x) = g.theirs.iter().find(|x| !matches!(x, Goal::Mate | Goal::NoMove)) { return Err(format!("a goal of the other side may be `mate` or `no move` today, not `{}`", x.text())); }
        Ok(g)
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
    fn goals(&self, _root: &Chess) -> Goals { Goals { ours: vec![Goal::Mate, Goal::Gain { by: L::GAIN_STANDS }], theirs: vec![Goal::Mate, Goal::NoMove] } }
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
