//! PLAN 88 stage L (SYSTEM_SPEC 11, the blocks on the working space; SYSTEM_SPEC 9, "The gate and the ledger of the sleep", THE WHOLE CYCLE; ledger row 145;
//! piece: the learning that fits the working space's estimate, and the loop around it). AN EXPERIMENT ON A BRANCH. Game-free: a game is read through `Game`,
//! `Placed` and `StateText`, the facts through the cycle's rows; nothing here names an object of any game.
//!
//! WHAT IT IS. The kinds the working space (`cs_workspace`) is handed by the learning, the assembly of a working space, a mover that plays by it, and THE LOOP
//! that fits its estimate, built whole before anything is asked of it (Kaveh 2026-12-16: "the loop has to exist before we can expect anything of it"). The loop
//! is turned by hand; nothing here measures how well anything plays.
//!
//! INTERFACE, written before the bodies; who calls whom.
//!   `KeptFacts::new(bodies, definitions, fuse)`  the kept facts (their bodies in the ledger's order, and their texts), the definitions in force, the matcher's fuse.
//!   `Marks::new(kit, kept)`, `at(state) -> Arc<At>`  for each legal move of a position, the kept facts that mark it, read as `player::Player` reads them
//!                     (`pattern::RowMaker` over the union of the bodies, `pattern::holds`), held by the key of the position while the holder lives.
//!   `SpaceFacts { marks }`  A KIND OF THE DOOR `cs_workspace::Facts`: the texts of the kept facts that mark at least one legal move of the position (none at an
//!                     ended one). It feeds only the printed record of a decision.
//!   `SpaceModel`      the fitted weights, a row a column, an entry a class (win, draw, loss); `spread(x)`; `write(path)`, `read(path)`: one text file, a line a
//!                     column with its name, so that a person can read it; `lines()`: the print "column, weight win, weight draw, weight loss".
//!   `SpaceEstimate::new(model, marks, source of goals)`  A KIND OF THE DOOR `cs_workspace::Estimate` (see THE ESTIMATE). Send and Sync.
//!   `parts(goal kit, facts, estimate, limits) -> Parts`  THE ASSEMBLY, written in this one place.
//!   `SpaceMover::new(model, kept, source of goals, make, limits, cycle limits)`  A KIND OF THE BONE `player::Mover`: at a position, `cs_workspace::decide` over `parts`.
//!   THE LOOP, four stages, each usable alone, each printing lines `OBS 88 <tag> ...` with its own seconds and its counts:
//!     `seed(corpus, make, kept, source, teacher, target, far reading, ..)`  the first estimate, before any log exists: the fit with no columns of what stands, from
//!                     every position the corpus holds of the first games (the games the fit reads).
//!     `play(corpus, make, kept, source, model, games, ..)`  the working space decides at every position of the first games, in the order of play; then the
//!                     cells of the decision's table are SETTLED (below); a line of JSON a decision.
//!     `compare(corpus, kit, log, teacher, facts alone, fit games, ..)`  the log beside the teacher: counts, each with its denominator, and the expected score
//!                     given up a decision; printed once for the games the fit reads and once for the games held out of it.
//!     `fit(log, teacher, kinds, fit games, out, ..)`       the estimate fitted again on the logged columns of the games it reads, written where `play` reads it.
//!   One turn of the crank: seed (once), then play, compare, fit, and round again with the new file. The harness: `tests/space_88.rs`, `the_crank`.
//!   PLAN 88 stage S1, THE LEARNING SEES THE TRUTH (ledger rows 146, 147, 149):
//!   `After`, `after_of`, `afters`  a legal move with the position after it as the corpus words it and, where the game is over there by the rules, the class
//!                     of the outcome for the side that moved. The stage `play` logs it for every column.
//!   `move_label(after, teacher, limits) -> Option<(class, expected score)>`  THE CLASS AND THE EXPECTED SCORE OF A MOVE for the side that moves it (see THE
//!                     TARGET OF THE FIT). Called by the kind `EveryMove` and by `compare`.
//!   `to_ask`, `asks_of_corpus`, `asks_of_log`  the texts of the positions the teacher is asked for on all cores (`teach::ask_all`) before `seed`, `compare`
//!                     and `fit` read its answers: each position and the position after each of its legal moves.
//!   `settle(g, s, table, calculator, allowance)`  every cell of a decision's table that takes part and is not answered for good, asked again (see `play`).
//!   THE DOOR `Target`, kinds `EveryMove` (used) and `TeachersLines` (kept): which legal moves of a position get a row of the fit, and their classes.
//!   THE DOOR `FittedList`, kinds `ReadSettled` (used) and `ReadAgainst` (kept): which list of a logged column the fit reads.
//!   `FitKinds`        the kinds the fit is told (the reading of a column, the target, the list), by default the ones used.
//!   PLAN 88 stage S2, THE FAR GOALS SET BY HAND (SYSTEM_SPEC 11, the block "The goals come through a door"; ledger rows 150 and 147):
//!   THE DOOR `GoalSource` (`name`, `goals` the names in order, `counts(kit, position, side)` one count a goal), kinds `HandGoals` (used: read from a goals file
//!                     held with the game's given data, each goal a named generic COUNT KIND, `CountKind`) and `NoGoals` (kept); a mined kind is owed.
//!   `far_of_moves(kit, source, position)`  for each legal move, for each goal, the change the move makes in the mover's count less the others' (THE FAR COLUMNS).
//!   `goal_lines(source, kit, position, side)`  the print for a person: each goal's name and count.
//!   The stages `seed`, `play`, the estimate and the mover are handed the source; `play` logs the far values of every column; `seed`, `fit` and `compare` read them.
//!   PLAN 88 stage S2b, THE POSITION AS IT STANDS AND THE THREATS A MOVE MAKES (SYSTEM_SPEC 11, the blocks on the working space; ledger rows 147 and 150):
//!   THE DOOR `FarReading` (`name`, `read(before, after)`): how a far goal is read for a move, from its value at the position before the move and at the position after
//!                     it (each the mover's count less the others'). Kinds `LevelAfter` (used: the value after the move, a column that says how the position stands) and
//!                     `ChangeMade` (kept: after less before, the build of stage S2). The kind is named in the estimate's file (`# far reading: `); a file with no
//!                     such line reads as `ChangeMade`. `far_levels(kit, source, position) -> FarLevels` the value before and the value after each legal move; `play`
//!                     logs both (`far_before` once a decision, `far_after` a column), so either kind is fitted from one log; `FitKinds::far` and `seed` name the kind.
//!   THE COUNT KIND `worth_of_units`: the sum of the worths of the side's units by the kit's table (every unit one where the kit has none); a goal of the hand
//!                     list reads it (its first), so its level after a move is the balance of worth after the move.
//!   WHERE THE OTHER SIDE'S THREATS ARE LOOKED FOR, a choice by name in the assembly (`Kinds::threats`, `THREATS`): kind used "at the root and after each move" (the
//!                     two producers by order as before, and `cs_workspace::kinds::after_each::AfterEachMove` for each side, whose items, found under one first move,
//!                     take part only in its column and have the goals `GOAL_KEEPS_AFTER` or `GOAL_TAKES_AFTER`); kind kept "at the root" (its why-not at `THREATS`).
//!   PLAN 88 stage S2c, THE FIT WITHIN THE POSITION, THE FINISHED TABLE, THE REFERENCE POINTS (SYSTEM_SPEC 11, the blocks on the working space; ledger row 147):
//!   THE DOOR `Fitting` (`name`, `loss_unit`, `fit(rows, width, limits) -> Fitted`): the way the weights are fitted from the rows (`Row`: the columns, the class, the
//!                     teacher's expected score of the move, the number of its position). Kinds `ScoreWithinPosition` (used: the within estimator of a linear model with a
//!                     fixed effect for each position, its weights written as a spread) and `ClassAcrossPositions` (kept: the multinomial logit on the class, every row
//!                     alike). The kind is named in the estimate's file (`# fitting: `); a file with no such line reads as the kind kept. `FitKinds::fitting` names the
//!                     kind for `fit` and for `seed`, which now takes the `FitKinds`. A `Label::Class` carries the move's expected score beside its class.
//!   `finish(g, s, table, parts, limit, ws) -> (Table, FinishCount)`  THE FINISHING: after a decision, every producer not done is stepped on until it is done or
//!                     `limit` positions are spent, and what it posts is added to a copy of the decision's table (`table::add`) and filled as the controller fills
//!                     (`cs_workspace::fill`). The stage `play` settles the FINISHED table; the decision's own lines (the move chosen, the stop, the positions spent, the
//!                     ranges, the lists taken against us and for us) stay the decision's; the items and the list `settled` are the finished table's.
//!   `compare` also prints THE REFERENCE POINTS, each the expected score given up a decision over the same decisions: a move at random (the mean over the legal
//!                     moves), the first move in the game's order, the human's own move (the move played next, where the corpus holds the position after it), and the
//!                     move of each estimate handed in (`others`, each with no columns of what stands, read as the estimate of the facts alone is read).
//!   PLAN 88, THE REPAIR OF THE UNREAD COLUMN (SYSTEM_SPEC 11, the blocks on the working space): WHAT AN UNREAD COLUMN HOLDS, a choice by name in the assembly
//!                     (`Kinds::unread`, `UNREAD`): kind used "the worst stands" (`cs_workspace::unread::WorstUnread`, handed `top_unit_worth`: while the other
//!                     side's producer after each move has not finished reading under a move, its column is taken against us to hold the loss of the deciding
//!                     side's most valuable unit); kind kept "nothing stands" (`NothingUnread`, its why-not in its head). `SpaceMover::with_kinds` sets the kinds a
//!                     mover's decisions are assembled with (the default kinds otherwise).
//!   PLAN 88 stage S8, A STAKE IS PROVEN BY A GOAL THAT NAMES IT (SYSTEM_SPEC 11, the blocks on the working space):
//!   `LevelsOfWorth::new(kit)`  THE KIND OF THE DOOR `cs_workspace::Levels` the assembly uses: for a root and a side, the won end and each worth of the kit's table,
//!                     each a goal of one move ("the balance stands at least w above today's, net of the exchange on the place the move ends on"), read by lambda
//!                     search's trees once for each level.
//!   WHERE THE THREATS ARE LOOKED FOR, the kind used is now "by levels of worth, after each move and at the root for ourselves" (`THREATS`): the producers
//!                     `cs_workspace::kinds::levels::{ByOrderByLevels, AfterEachMoveByLevels}` (goals `GOAL_LEVEL`, `GOAL_LEVEL_AFTER`, added to `GOALS`), whose
//!                     items carry the stake of the level proven; the ends at the root in each side's own decision. The four kinds before are kept by name.
//!   `CalculatedFirst` reads our own proven lines (the levels and the won end) beside the other side's worst: max(the move's own change or the other side's
//!                     worst where less, our best proven level).
//!   The unread of our own side (`cs_workspace::unread::WorstUnread`, its second half): while our own producer has not read under a move, that move's high holds
//!                     the worth of the other side's most valuable unit, for us.
//!   PLAN 88 stage S17, THE FINDER OF FAR GOALS (SYSTEM_SPEC 11, the block "The finder of far goals"; it serves the loop, section 9, and the door `GoalSource`):
//!   `candidate_goals(kinds of unit) -> goals file`  THE CANDIDATES: the balance of worth first (`FINDER_START`), then every count kind that reads no list of
//!                     places, alone and with each one kind of unit (`candidate_name`), in the hand file's form, so that `HandGoals` reads it as the source of the
//!                     seed and the play.
//!   `LogRows::read(log, teacher, fit kinds, fit games, ..)`  a log read once with every label asked; `fit_on(far)` THE STAGE FIT WITH ONLY THE FAR GOALS
//!                     NUMBERED IN `far` (nothing written; `fit` is unchanged and gives the same weights with all of them); `given_up(model)` the expected score
//!                     given up a decision by the estimate's own order of the moves, the fitted games and the held-out games apart (`GivenUp`).
//!   `find_goals(rows, start, ..) -> Found`  THE SELECTION: forward selection on the fitted loss, the stop decided on the held-out games (since plan 88 stage
//!                     S19 by the door `Keep`, that rule its kind `TheHeldOutFalls`); prints `OBS 88 finder`.
//!   `found_goals_file(candidates, found) -> goals file`  the goals found, in the order found, in the hand file's form. The harness: `tests/space_88.rs`,
//!                     `the_finder`.
//!   PLAN 88 stage S19, THE KEEP OF A FAR GOAL IS THE GATE'S, ON THE ENGINE'S OWN GAMES (SYSTEM_SPEC 11, the block of that name; pieces 2, 3 (a), the candidate and
//!   the door `Keep`; the door and its kinds, the candidate and the measure are in `cycle::keep`):
//!   `first_value(calculated, least, expected)`  THE ONE FORMULA by which the calculated balance comes first and the estimate orders among equals, read by
//!                     `CalculatedFirst::of_move` and by the engine's own order read from a log. `least_of(kit)` the least worth it reads.
//!   `play` logs for every column `calculated` (the calculated balance of its move as the decision read it) and once a decision `first` and `least`.
//!   `LogRows::given_up_by_engine(model)`  for each decision, the expected score given up by the move THE ENGINE puts first under `model` (`first_by_engine`,
//!                     its column), read from the log; a log written before this stage is read for the fit as before and refused here only. `decision_games`,
//!                     `far_levels`, `labelled`, `log_key`.
//!   `find_goals(rows, start, keep, ..)`  the stop is the door `Keep`'s; `FinderStep::said` is what it answered, in words.
//!
//! THE ESTIMATE. A multinomial logistic regression over three classes, win, draw and loss for the side that moves (Theil 1969, "A multinomial extension of the
//! linear logit model"), fitted by maximum likelihood with a ridge (le Cessie and van Houwelingen 1992, "Ridge estimators in logistic regression") by Newton's
//! method with halving: the method of `claim::fit_outcomes`, written again here (`fit_logit`) because that fit takes one move a decision, through a `Design`
//! of a corpus, with columns that are only present or absent, while these rows are several moves a position with counts among the columns; the Cholesky solve
//! is the cycle's own (`student::solve`). The class draw is the reference (its weights are 0). PLAN 88 stage S2c: that fit is now the kind KEPT of the door
//! `Fitting` (`ClassAcrossPositions`); the kind USED is `ScoreWithinPosition`, the within estimator of the expected score with a fixed effect for each position,
//! its weights written in the same three-a-column form (see the door). THE COLUMNS: always (1); each kept fact (1 where it marks the
//! move, else 0); and from what stands in the move's column of the table, for each goal of the assembly (`GOALS`), of ours and of theirs, the greatest chance
//! among the standing items of that goal and side, and their count. THE FAR COLUMNS (plan 88 stage S2), after the fact columns and before the columns of what
//! stands, one a far goal of the model (`SpaceModel::far`, column kind `far goal`): for a move, the value of (the mover's count less the other sides' counts) at the
//! position after the move and at the position before it, read by the model's kind of the door `FarReading` (plan 88 stage S2b: the kind used, `LevelAfter`, the value
//! after the move; the kind kept, `ChangeMade`, after less before, the build of stage S2); the counts come from the source of goals the estimate is handed,
//! each position's moves counted once a decision (a memory inside the estimate by the key of the position). `of_move` is that model for the side that
//! moves; asked for another side, win and loss are exchanged. `of_state(s)`: at an ended position the rules' class for the deciding side (its entry above
//! every other side's: win; below one: loss; else draw), with all its weight; else the side to move plays its best move by the model with nothing standing
//! (the greatest win + draw / 2, a tie to the earlier move: one ply of lookahead on the estimate; the far columns read), and where that side is not the
//! deciding one, win and loss are exchanged.
//! THE TARGET OF THE FIT, a door (`Target`). The teacher (`teach::ByText`) holds, for a position, the lines of its multi-line mode: for each, the first move,
//! a score in the teacher's own unit, and its expected score of the game for the side to move (0 lost, a half drawn, 1 won). The expected score is read, not
//! the score in the teacher's unit, for it is on the scale of the three outcomes and asks no unit of worth; a class is read off an expected score by the two
//! thresholds `Limits::space_win_at` and `space_loss_at` (INVENTED). THE KIND USED, `EveryMove` (plan 88 stage S1): a row for EVERY legal move of a position,
//! its class by `move_label`: where the game is over after the move, the rules' class; else the teacher is asked, on demand, for the position after the move,
//! and the move's expected score is 1 less the expected score of the teacher's first (best) line there, the other side being the one to move there (a game of
//! two sides, as the teacher's lines are). A move whose position after it the teacher does not hold has no row, and is counted. THE KIND KEPT,
//! `TeachersLines`: a row only for the moves among the teacher's lines at the position. In `compare`'s counts of the first build alone, a move outside the
//! lines is read as no better than the teacher's last line (the multi-line mode lists its best lines first), so it is counted as losing where that line is.
//! WHICH LIST OF A COLUMN IS FITTED, a door (`FittedList`). The log keeps three lists of a column: its unanswered cells taken against us, the same taken for us,
//! and SETTLED: after the decision is logged, the stage `play` asks the calculator again, with `Limits::space_settle` positions, every cell of the table that
//! takes part and is not answered for good (in the learning there is no clock); the list `settled` gives each standing item the chance the calculator gave,
//! and a cell it still could not answer keeps its value taken against us. The decision is not changed by the settling. The kind used reads `settled`; the
//! kind kept reads the list taken against us.
//! DETERMINISTIC: a decision of `play` is a function of its position, the estimate and the limits (the parts and the marks are made afresh for each, and the
//! settling asks the cells in table order with the same calculator); the decisions run on all cores, each thread with its own kit, and the lines are written
//! in the order of the games and of their plies.
//! IT DOES NOT: measure how well anything plays (the stage `compare` prints counts and the expected score given up beside the teacher, nothing more); ask the
//! teacher but through `teach::ByText` (the caller hands in the kind: on demand, or the memory alone); read senses; fit the clock; read the list of a column
//! taken for us in the fit; build producers for more than two sides.
use std::cell::Cell;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cs_game::placed::{Kind, Place, Placed};
use cs_game::rules::StateText;
use cs_game::{Game, Role};
use cs_rep::lemma::Lit;
use cs_rep::matcher::FactIndex;
use cs_workspace::aim::ToWin;
use cs_workspace::clock::EvenShare;
use cs_workspace::kinds::after_each::AfterEachMove;
use cs_workspace::kinds::by_order::{ByOrderCalculator, ByOrderProducer, Goal};
use cs_workspace::kinds::ends::{EndsCalculator, EndsProducer};
use cs_workspace::kinds::levels::{AfterEachMoveByLevels, ByOrderByLevels};
use cs_workspace::kinds::{won, Both, InItsOwnDecision};
use cs_workspace::{Level, Levels};
use cs_workspace::record::line_names;
use cs_workspace::table::{answered, chance, standing_rows, takes_part};
use cs_workspace::unread::{NothingUnread, WorstUnread};
use cs_workspace::{decide, Answer, Calculator, Did, Estimate, Facts, How, Parts, Producer, Standing, Stop, Table, Time, Unread, Wdl};
use serde_json::{json, Value};

use super::corpus::{Corpus, Decision, Kit, MakeKit};
use super::keep::{Keep, KeepAsked};
use super::limits::Limits;
use super::pattern::{holds, text_of, Definition, RowMaker};
use super::player::{Mover, Seat};
use super::student::solve;
use super::teach::ByText;

/// The limits of the working space's own decision (its one limits file, `cs_workspace::limits`).
pub type WsLimits = cs_workspace::Limits;

/// The names of the producers of the assembly (an item's `from`) and of their goals: plain words.
pub const BY_ORDER_FIRST: &str = "by order for the first side";
pub const BY_ORDER_SECOND: &str = "by order for the second side";
pub const ENDS_FIRST: &str = "ends for the first side";
pub const ENDS_SECOND: &str = "ends for the second side";
pub const GOAL_TAKES: &str = "takes a unit";
pub const GOAL_WON: &str = "won";
pub const GOAL_SHARED: &str = "shared";
/// The goal "takes a unit and keeps it" (the kind used of the near goal of the producers by order; see `near_goal`).
pub const GOAL_KEEPS: &str = "takes a unit and keeps it";
/// PLAN 88 stage S2b: the names of the producers of the other side's threats after each first move of the deciding side (`AfterEachMove`), one for each side, and
/// the goals of their items: the near goal, found after our move, a goal name of its own so that the estimate weighs these items apart from the root's.
pub const AFTER_FIRST: &str = "after each move for the first side";
pub const AFTER_SECOND: &str = "after each move for the second side";
pub const GOAL_KEEPS_AFTER: &str = "takes a unit and keeps it, after our move";
pub const GOAL_TAKES_AFTER: &str = "takes a unit, after our move";
/// PLAN 88 stage S8: the names of the producers BY LEVELS OF WORTH (`cs_workspace::kinds::levels`), at the root for the side to move (`ByOrderByLevels`) and after
/// each move of the deciding side (`AfterEachMoveByLevels`), one of each for each side, and the goals of their items: a level of worth proven, at the root and
/// after our move. Each item carries the stake of its level.
pub const LEVELS_FIRST: &str = "by levels of worth for the first side";
pub const LEVELS_SECOND: &str = "by levels of worth for the second side";
pub const LEVELS_AFTER_FIRST: &str = "by levels of worth after each move for the first side";
pub const LEVELS_AFTER_SECOND: &str = "by levels of worth after each move for the second side";
pub const GOAL_LEVEL: &str = "a level of worth proven";
pub const GOAL_LEVEL_AFTER: &str = "a level of worth proven, after our move";
/// The goals of the assembly, in the order of the estimate's columns of what stands. Plan 88 stage S8 added the last two; an estimate's file written before names
/// six and is read as it was written (a goal it has no column for is not read: `SpaceModel::standing_x`).
pub const GOALS: [&str; 8] = [GOAL_KEEPS, GOAL_TAKES, GOAL_WON, GOAL_SHARED, GOAL_KEEPS_AFTER, GOAL_TAKES_AFTER, GOAL_LEVEL, GOAL_LEVEL_AFTER];

/// The classes, in the order of a `Wdl` and of a row of weights.
pub const CLASS_WIN: usize = 0;
pub const CLASS_DRAW: usize = 1;
pub const CLASS_LOSS: usize = 2;

/// The class of a move by the teacher's expected score of the game for the mover after it (see THE TARGET OF THE FIT).
pub fn class_of(expected: f64, l: &Limits) -> usize {
    if expected >= l.space_win_at { CLASS_WIN } else if expected <= l.space_loss_at { CLASS_LOSS } else { CLASS_DRAW }
}

/// The words of the classes in the log.
fn class_word(k: usize) -> &'static str { match k { CLASS_WIN => "win", CLASS_LOSS => "loss", _ => "draw" } }
fn class_of_word(w: &str) -> Option<usize> { match w { "win" => Some(CLASS_WIN), "draw" => Some(CLASS_DRAW), "loss" => Some(CLASS_LOSS), _ => None } }

// ------------------------------------------------------------------------------------------------------------------------------------------ labels for every move

/// PLAN 88 stage S1, LABELS FOR EVERY MOVE ON DEMAND (SYSTEM_SPEC 11, the blocks on the working space; ledger row 146): one legal move of a position as the
/// labels read it: its name, the position after it as the corpus words it, and, where the game is over there by the rules, the class of the outcome for the
/// side that moved (`CLASS_WIN`, `CLASS_DRAW`, `CLASS_LOSS`).
#[derive(Clone, Debug, PartialEq)]
pub struct After { pub name: String, pub text: String, pub over: Option<usize> }

/// The class of an ended position for `side`, by the rules (`of_outcome`).
pub fn class_of_end(o: &[i64], side: Role) -> usize {
    let w = of_outcome(o, side);
    if w.win > 0.5 { CLASS_WIN } else if w.loss > 0.5 { CLASS_LOSS } else { CLASS_DRAW }
}

/// The move `m` of the side to move at `s`, with the position after it (see `After`).
pub fn after_of<G: Game + StateText>(g: &G, s: &G::State, m: &G::Move) -> After {
    let c = g.apply(s, m);
    After { name: g.move_name(s, m), text: g.state_text(&c), over: g.outcome(&c).map(|o| class_of_end(&o, g.turn(s))) }
}

/// Every legal move of `s`, in the game's order (the order of the table's columns and of the marks), with the position after it.
pub fn afters<G: Game + StateText>(g: &G, s: &G::State) -> Vec<After> { g.moves(s).iter().map(|m| after_of(g, s, m)).collect() }

/// THE CLASS AND THE EXPECTED SCORE OF A MOVE for the side that moves it (plan 88 stage S1; ledger row 146): where the game is over after the move, the rules'
/// class, its expected score 1 won, a half shared, 0 lost; else the teacher is asked for the position after the move (on demand where its kind asks the outside
/// program), and the expected score is 1 less the expected score of its first (best) line there, the other side being the one to move there; the class by the
/// thresholds (`class_of`). None where the teacher holds nothing for that position.
pub fn move_label(after: &After, teacher: &dyn ByText, l: &Limits) -> Option<(usize, f64)> {
    if let Some(k) = after.over { return Some((k, match k { CLASS_WIN => 1.0, CLASS_LOSS => 0.0, _ => 0.5 })); }
    let best = teacher.told(&after.text)?.into_iter().next()?;
    let e = 1.0 - best.expected;
    Some((class_of(e, l), e))
}

/// The texts the teacher is asked for at a position before the stages read its answers: the position itself (the counts of the first build read its lines)
/// and the position after each legal move where the game is not over there (the label of every move).
pub fn to_ask(position: &str, moves: &[After]) -> Vec<String> {
    std::iter::once(position.to_string()).chain(moves.iter().filter(|a| a.over.is_none()).map(|a| a.text.clone())).collect()
}

/// The texts of `v` with each kept once, in the order of first meeting.
fn once_each(v: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    v.into_iter().filter(|x| seen.insert(x.clone())).collect()
}

/// What the teacher is asked for before `seed` reads every position of the first `games` games of the corpus (`to_ask` at each), once each; the positions
/// after the moves are made on `threads` threads.
pub fn asks_of_corpus<G>(corpus: &Corpus<G>, make: &MakeKit<G>, games: usize, threads: usize) -> Vec<String>
where G: Game + StateText + 'static, G::State: Send + Sync, G::Move: Send + Sync {
    let n = games.min(corpus.games.len());
    let ids: Vec<usize> = corpus.games[..n].iter().flat_map(|sp| sp.from..sp.to).collect();
    let per: Vec<Vec<String>> = spread_over(make, ids.len(), threads, |i, kit| { let d = &corpus.decisions[ids[i]]; to_ask(&kit.game.state_text(&d.state), &afters(&kit.game, &d.state)) });
    once_each(per.into_iter().flatten())
}

/// What the teacher is asked for before `compare` and `fit` read a log (`to_ask` at each logged decision), once each.
pub fn asks_of_log(log: &Path) -> Result<Vec<String>, String> {
    let logged = read_log(log)?;
    Ok(once_each(logged.iter().flat_map(|d| to_ask(&d.position, &d.columns.iter().map(|c| c.after.clone()).collect::<Vec<_>>()))))
}

/// What a kind of target says of one legal move: its class and its expected score for the mover (plan 88 stage S2c: the score the kind `ScoreWithinPosition` of
/// `Fitting` is fitted to); not scored by this kind; or the teacher does not hold what the kind asks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Label { Class(usize, f64), NotScored, NotHeld }

/// THE DOOR OF THE TARGET OF THE FIT (plan 88 stage S1; SYSTEM_SPEC 11, the blocks on the working space; ledger rows 146 and 147): which legal moves of a
/// position get a row of the fit, and the class of each. `labels` is handed the position as the corpus words it and its legal moves with the positions after
/// them (`After`), in the game's order, and answers a `Label` for each in that order. WHO CALLS IT: the stages `seed` and `fit`, told the kind by the caller.
pub trait Target: Send + Sync {
    fn name(&self) -> &'static str;
    fn labels(&self, position: &str, moves: &[After], teacher: &dyn ByText, l: &Limits) -> Vec<Label>;
}

/// KIND OF `Target`, THE ONE USED (plan 88 stage S1; SYSTEM_SPEC 11, the blocks on the working space; ledger rows 146 and 147): a row for every legal move, its class by `move_label` (the rules where the game is over after the move; else the teacher asked for
/// the position after it). A move whose position after it the teacher does not hold is `NotHeld`.
pub struct EveryMove;
/// KIND OF `Target`, KEPT AND NOT USED (the first build of plan 88; SYSTEM_SPEC 11, the blocks on the working space; ledger row 147): a row only for the moves among the teacher's lines at the position, the class by the line's expected
/// score; a move outside the lines is `NotScored`; a position the teacher does not hold gives `NotHeld` for every move. WHY NOT: the teacher's memory holds
/// three lines a position, so the estimate is fitted on at most three moves a position, nearly all good ones, and never sees a weak move.
pub struct TeachersLines;

impl Target for EveryMove {
    fn name(&self) -> &'static str { "every move" }
    fn labels(&self, _position: &str, moves: &[After], teacher: &dyn ByText, l: &Limits) -> Vec<Label> {
        moves.iter().map(|a| move_label(a, teacher, l).map_or(Label::NotHeld, |(k, e)| Label::Class(k, e))).collect()
    }
}
impl Target for TeachersLines {
    fn name(&self) -> &'static str { "the teacher's lines" }
    fn labels(&self, position: &str, moves: &[After], teacher: &dyn ByText, l: &Limits) -> Vec<Label> {
        let Some(lines) = teacher.told(position).filter(|x| !x.is_empty()) else { return vec![Label::NotHeld; moves.len()] };
        moves.iter().map(|a| lines.iter().find(|t| t.mv == a.name).map_or(Label::NotScored, |t| Label::Class(class_of(t.expected, l), t.expected))).collect()
    }
}
/// The kinds of target, the one used first.
pub fn targets() -> [&'static dyn Target; 2] { [&EveryMove, &TeachersLines] }
/// The kind of target of a name; None where no kind has it.
pub fn target_of(name: &str) -> Option<&'static dyn Target> { targets().into_iter().find(|t| t.name() == name) }

// ------------------------------------------------------------------------------------------------------------------------------------------ the kept facts read

/// THE KEPT FACTS AND HOW THEY ARE READ: their bodies (in the ledger's order), their texts, the definitions in force (the base set and one for each kept fact,
/// as the cycle's harnesses make them), the matcher's fuse.
pub struct KeptFacts { pub bodies: Vec<Vec<Lit>>, pub texts: Vec<String>, pub defs: Vec<Definition>, pub fuse: u64, union: Vec<Lit> }

impl KeptFacts {
    pub fn new(bodies: Vec<Vec<Lit>>, defs: Vec<Definition>, fuse: u64) -> KeptFacts {
        let texts = bodies.iter().map(|b| text_of(b)).collect();
        let union = bodies.iter().flatten().cloned().collect();
        KeptFacts { bodies, texts, defs, fuse, union }
    }
}

/// What the kept facts mark at one position: its legal moves, and for each the kept facts (by index) that mark it.
pub struct At<G: Game> { pub moves: Vec<G::Move>, pub marks: Vec<Vec<u16>> }

/// The kept facts on each legal move of `s`, read as the player of the kept facts reads them (`player::Player`). An ended position has no move.
pub fn read_marks<G: Game + Placed>(kit: &Kit<G>, kept: &KeptFacts, s: &G::State) -> At<G> {
    let g = &kit.game;
    if g.outcome(s).is_some() { return At { moves: vec![], marks: vec![] }; }
    let moves = g.moves(s);
    if kept.bodies.is_empty() || moves.is_empty() { let n = moves.len(); return At { moves, marks: vec![vec![]; n] }; }
    let maker = RowMaker::new(kit, Some(&kept.union), &kept.defs, kept.fuse);
    let d = Decision::new(s.clone(), moves.clone(), None, 0, 0, 0);
    let mut at = maker.at(&d);
    let mut cut = 0u64;
    let marks = (0..moves.len()).map(|i| {
        let idx = FactIndex::from_facts(maker.option(&mut at, &d, i));
        (0..kept.bodies.len()).filter(|f| holds(&kept.bodies[*f], &idx, kept.fuse, &mut cut)).map(|f| f as u16).collect()
    }).collect();
    At { moves, marks }
}

/// The marks of the positions met, held by the key of the position (a function of the position, so holding them changes no answer).
pub struct Marks<'k, G: Game> { pub kit: &'k Kit<G>, pub kept: &'k KeptFacts, held: Mutex<HashMap<u64, Arc<At<G>>>> }

impl<'k, G: Game + Placed> Marks<'k, G> {
    pub fn new(kit: &'k Kit<G>, kept: &'k KeptFacts) -> Self { Marks { kit, kept, held: Mutex::new(HashMap::new()) } }
    pub fn at(&self, s: &G::State) -> Arc<At<G>> {
        let key = self.kit.game.key(s);
        if let Some(a) = self.held.lock().unwrap().get(&key) { return a.clone(); }
        let a = Arc::new(read_marks(self.kit, self.kept, s));
        self.held.lock().unwrap().insert(key, a.clone());
        a
    }
}

/// THE KIND `SpaceFacts` OF THE DOOR `Facts` (see the head).
pub struct SpaceFacts<'a, G: Game> { pub marks: &'a Marks<'a, G> }

impl<G: Game + Placed> Facts<G> for SpaceFacts<'_, G> {
    fn of(&self, _g: &G, s: &G::State, _deciding: Role) -> Vec<String> {
        let at = self.marks.at(s);
        let mut on = vec![false; self.marks.kept.texts.len()];
        for m in &at.marks { for f in m { on[*f as usize] = true; } }
        self.marks.kept.texts.iter().zip(&on).filter(|(_, x)| **x).map(|(t, _)| t.clone()).collect()
    }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the far goals

/// THE DOOR OF THE SOURCE OF THE FAR GOALS (plan 88 stage S2; SYSTEM_SPEC 11, the block "The goals come through a door"; ledger rows 150 and 147). A source names
/// the far goals the working space works toward, in order (`goals`), and gives, for a position and a side, one count a goal in that order (`counts`): a number
/// about the whole position, read by the estimate for a move through the door `FarReading` (THE FAR COLUMNS, see THE ESTIMATE); it adds a column, never an item.
/// WHO CALLS IT: `far_levels` (for the estimate, its memory, and the stages `seed` and `play`) and the print `goal_lines`.
/// KIND USED, `HandGoals`: goals set by hand from what players commonly know, read from a goals file held with the game's given data (Kaveh 2026-12-16: "set
/// some goals in terms of regular hand knowledge ... for now, and then later replace it with things that are mined"). KIND KEPT, `NoGoals` (why not in its
/// head). KIND OWED: goals MINED from the long course of games; the miner is owed and no design of it exists.
pub trait GoalSource<G: Game>: Send + Sync {
    fn name(&self) -> &'static str;
    /// The names of the goals, in order.
    fn goals(&self) -> Vec<String>;
    /// One count a goal, in the order of `goals`, of the position `s` for `side`.
    fn counts(&self, kit: &Kit<G>, s: &G::State, side: Role) -> Vec<f64>;
}

/// KIND OF `GoalSource`, KEPT AND NOT USED (the build before plan 88 stage S2; SYSTEM_SPEC 11, the block "The goals come through a door"; ledger rows 150 and
/// 147): no far goal, so no far column. WHY NOT: with only units taken and ends as goals, 116 of 243 decisions had an empty table and nothing but the kept facts
/// told quiet moves apart (read 2026-12-16, one run).
pub struct NoGoals;
impl<G: Game> GoalSource<G> for NoGoals {
    fn name(&self) -> &'static str { "none" }
    fn goals(&self) -> Vec<String> { vec![] }
    fn counts(&self, _kit: &Kit<G>, _s: &G::State, _side: Role) -> Vec<f64> { vec![] }
}

/// THE COUNT KINDS a goal of the hand list names by its field `count` (plan 88 stage S2; SYSTEM_SPEC 11, the block "The goals come through a door"; ledger row
/// 150): generic counts of a position for a side, written once over the door `Placed` and the kit, each a small function below with a line saying what it
/// counts; the names of kinds of unit and of places they read come from the goals file, never from this code.
/// PLAN 88 stage S2b (ledger rows 147, 150): `WorthOfUnits`, the balance of worth as a far goal (read as a level, it is the balance after the move).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CountKind { UnitsOffTheirStart, BearsOn, MayMove, BearsNearTheOtherLeader, FewerUnitsWhenAhead, WorthOfUnits }

/// The count kinds, in the order of their names below.
pub const COUNT_KINDS: [CountKind; 6] = [CountKind::UnitsOffTheirStart, CountKind::BearsOn, CountKind::MayMove, CountKind::BearsNearTheOtherLeader, CountKind::FewerUnitsWhenAhead, CountKind::WorthOfUnits];
/// THE SOURCE TEXT OF THE COUNT KINDS (plan 88 stage S19): the text of the file that owns `CountKind` and the functions that count, which the key of a far goal
/// as a candidate of the gate rests on (`cycle::keep::FarGoal`). No narrower text owns them, so any change of this file expires the verdicts on far goals.
pub const COUNT_KINDS_SOURCE: &str = include_str!("space.rs");

impl CountKind {
    /// Its name in a goals file.
    pub fn name(self) -> &'static str {
        match self {
            CountKind::UnitsOffTheirStart => "units_off_their_start",
            CountKind::BearsOn => "bears_on",
            CountKind::MayMove => "may_move",
            CountKind::BearsNearTheOtherLeader => "bears_near_the_other_leader",
            CountKind::FewerUnitsWhenAhead => "fewer_units_when_ahead",
            CountKind::WorthOfUnits => "worth_of_units",
        }
    }
    /// The count kind of a name; None where no kind has it.
    pub fn of_name(name: &str) -> Option<CountKind> { COUNT_KINDS.into_iter().find(|k| k.name() == name) }
    /// Whether it reads a list of kinds of unit (`kinds`).
    fn reads_kinds(self) -> bool { !matches!(self, CountKind::FewerUnitsWhenAhead | CountKind::WorthOfUnits) }
    /// Whether it reads a list of places (`places`), and must be given one.
    fn reads_places(self) -> bool { self == CountKind::BearsOn }
}

/// Is a unit of kind `k` among `kinds` (None: every kind is).
fn listed(kinds: &Option<Vec<Kind>>, k: Kind) -> bool { kinds.as_ref().is_none_or(|v| v.contains(&k)) }

/// COUNT `units_off_their_start`: the side's units of the listed kinds (every kind where none is listed) that do not stand on a place where a unit of that side
/// and kind stood at the start (`start`: the cells of `Game::initial`).
fn units_off_their_start<G: Placed>(g: &G, s: &G::State, side: Role, kinds: &Option<Vec<Kind>>, start: &[(Role, Kind, Place)]) -> f64 {
    g.cells(s).into_iter().filter(|(o, k, p)| *o == side && listed(kinds, *k) && !start.contains(&(*o, *k, *p))).count() as f64
}

/// COUNT `bears_on`: how many times the side's units (of the listed kinds, every kind where none is listed) bear on the listed places (`Placed::bearing_from`),
/// a unit counted once for each listed place it bears on.
fn bears_on<G: Placed>(g: &G, s: &G::State, side: Role, kinds: &Option<Vec<Kind>>, places: &[Place]) -> f64 {
    g.cells(s).into_iter().filter(|(o, k, _)| *o == side && listed(kinds, *k)).map(|(o, k, at)| g.bearing_from(s, o, k, at).into_iter().filter(|p| places.contains(p)).count()).sum::<usize>() as f64
}

/// COUNT `may_move`: how many places the side's units of the listed kinds (every kind where none is listed) can reach in one move (`Placed::reach_from`),
/// summed over the units.
fn may_move<G: Placed>(g: &G, s: &G::State, side: Role, kinds: &Option<Vec<Kind>>) -> f64 {
    g.cells(s).into_iter().filter(|(o, k, _)| *o == side && listed(kinds, *k)).map(|(o, k, at)| g.reach_from(s, o, k, at).len()).sum::<usize>() as f64
}

/// COUNT `bears_near_the_other_leader`: how many times the side's units (of the listed kinds, every kind where none is listed) bear on a place that a leader of
/// another side bears on (the leader is the kit's `leader` kind); 0 where the kit has none or no leader of another side stands.
fn bears_near_the_other_leader<G: Game + Placed>(kit: &Kit<G>, s: &G::State, side: Role, kinds: &Option<Vec<Kind>>) -> f64 {
    let g = &kit.game;
    let Some(leader) = kit.leader.and_then(|l| g.kind_names().iter().position(|n| n == l.text())).map(|i| i as Kind) else { return 0.0 };
    let cells = g.cells(s);
    let near: BTreeSet<Place> = cells.iter().filter(|(o, k, _)| *o != side && *k == leader).flat_map(|(o, k, at)| g.bearing_from(s, *o, *k, *at)).collect();
    if near.is_empty() { return 0.0; }
    cells.iter().filter(|(o, k, _)| *o == side && listed(kinds, *k)).map(|(o, k, at)| g.bearing_from(s, *o, *k, *at).into_iter().filter(|p| near.contains(p)).count()).sum::<usize>() as f64
}

/// COUNT `fewer_units_when_ahead`: 0 unless the side's balance of worth (`balance`, by the kit's table) is above 0; then minus the number of units on the board
/// (every side's).
fn fewer_units_when_ahead<G: Game + Placed>(kit: &Kit<G>, s: &G::State, side: Role) -> f64 {
    if balance(kit, s, side) > 0.0 { -(kit.game.cells(s).len() as f64) } else { 0.0 }
}

/// COUNT `worth_of_units` (plan 88 stage S2b): the sum of the worths of the side's units by the kit's table of worths (`worth_of`: a kind the table does not name
/// counts nothing; with no table every unit counts one). Read as ours less theirs it is the balance of worth (`balance`).
fn worth_of_units<G: Game + Placed>(kit: &Kit<G>, s: &G::State, side: Role) -> f64 {
    let names = kit.game.kind_names();
    kit.game.cells(s).into_iter().filter(|(o, _, _)| *o == side).map(|(_, k, _)| worth_of(kit, &names, k as usize)).sum()
}

/// One goal of the hand list: its name, its count kind, the kinds of unit it reads (None: every kind) and the places (by number).
#[derive(Clone, Debug, PartialEq)]
struct HandGoal { name: String, count: CountKind, kinds: Option<Vec<Kind>>, places: Vec<Place> }

/// KIND OF `GoalSource`, THE ONE USED (plan 88 stage S2; SYSTEM_SPEC 11, the block "The goals come through a door"; ledger rows 150 and 147): THE FAR GOALS SET
/// BY HAND, read from the text of a goals file (the form of the hand list held with the game's given data: an array `goals`, each with a `name`, a `count`
/// naming a count kind of `CountKind`, and optional `kinds`, the game's names of kinds of unit, and `places`, the game's names of places; other fields, such as
/// `says`, are for a person). An unknown count kind, kind name or place name, a field the count kind does not read, a count of places with none listed, or two
/// goals of one name are errors at reading the file, never a silent 0. The kind before, `NoGoals`, is kept and not used: with only units taken and ends as
/// goals, 116 of 243 decisions had an empty table and nothing but the kept facts told quiet moves apart (read 2026-12-16, one run).
#[derive(Clone, Debug, PartialEq)]
pub struct HandGoals { goals: Vec<HandGoal>, start: Vec<(Role, Kind, Place)> }

impl HandGoals {
    /// The goals of a goals file's text, the names of kinds and places read by `game` (`Placed::kind_names`, `place_names`), the start by `Game::initial`.
    pub fn of_text<G: Game + Placed>(text: &str, game: &G) -> Result<HandGoals, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("the goals file: {e}"))?;
        let (kind_names, place_names) = (game.kind_names(), game.place_names());
        let mut goals: Vec<HandGoal> = vec![];
        for (n, x) in v["goals"].as_array().ok_or("the goals file has no array `goals`")?.iter().enumerate() {
            let name = x["name"].as_str().ok_or_else(|| format!("goal {}: no `name`", n + 1))?.to_string();
            if goals.iter().any(|g| g.name == name) { return Err(format!("two goals are named `{name}`")); }
            let word = x["count"].as_str().ok_or_else(|| format!("goal `{name}`: no `count`"))?;
            let count = CountKind::of_name(word).ok_or_else(|| format!("goal `{name}`: no count kind `{word}` (the kinds: {})", COUNT_KINDS.map(|k| k.name()).join(", ")))?;
            let texts = |field: &str| -> Result<Option<Vec<String>>, String> {
                match &x[field] {
                    Value::Null => Ok(None),
                    Value::Array(a) => a.iter().map(|y| y.as_str().map(str::to_string).ok_or_else(|| format!("goal `{name}`: `{field}` holds a value that is not a name"))).collect::<Result<Vec<_>, _>>().map(Some),
                    _ => Err(format!("goal `{name}`: `{field}` is not a list of names")),
                }
            };
            let kinds = match texts("kinds")? {
                None => None,
                Some(_) if !count.reads_kinds() => return Err(format!("goal `{name}`: the count `{word}` reads no kinds")),
                Some(v) => Some(v.iter().map(|k| kind_names.iter().position(|x| x == k).map(|i| i as Kind).ok_or_else(|| format!("goal `{name}`: the game has no kind of unit `{k}`"))).collect::<Result<Vec<_>, _>>()?),
            };
            let places = match texts("places")? {
                None if count.reads_places() => return Err(format!("goal `{name}`: the count `{word}` needs `places`")),
                None => vec![],
                Some(_) if !count.reads_places() => return Err(format!("goal `{name}`: the count `{word}` reads no places")),
                Some(v) => v.iter().map(|p| place_names.iter().position(|x| x == p).map(|i| i as Place).ok_or_else(|| format!("goal `{name}`: the game has no place `{p}`"))).collect::<Result<Vec<_>, _>>()?,
            };
            if count.reads_places() && places.is_empty() { return Err(format!("goal `{name}`: the count `{word}` needs at least one place")); }
            goals.push(HandGoal { name, count, kinds, places });
        }
        let mut start = game.cells(&game.initial());
        start.sort();
        Ok(HandGoals { goals, start })
    }
    /// The goals of a goals file (see `of_text`).
    pub fn read<G: Game + Placed>(path: &Path, game: &G) -> Result<HandGoals, String> {
        HandGoals::of_text(&std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?, game).map_err(|e| format!("{}: {e}", path.display()))
    }
}

impl<G: Game + Placed> GoalSource<G> for HandGoals {
    fn name(&self) -> &'static str { "hand" }
    fn goals(&self) -> Vec<String> { self.goals.iter().map(|g| g.name.clone()).collect() }
    fn counts(&self, kit: &Kit<G>, s: &G::State, side: Role) -> Vec<f64> {
        let g = &kit.game;
        self.goals.iter().map(|x| match x.count {
            CountKind::UnitsOffTheirStart => units_off_their_start(g, s, side, &x.kinds, &self.start),
            CountKind::BearsOn => bears_on(g, s, side, &x.kinds, &x.places),
            CountKind::MayMove => may_move(g, s, side, &x.kinds),
            CountKind::BearsNearTheOtherLeader => bears_near_the_other_leader(kit, s, side, &x.kinds),
            CountKind::FewerUnitsWhenAhead => fewer_units_when_ahead(kit, s, side),
            CountKind::WorthOfUnits => worth_of_units(kit, s, side),
        }).collect()
    }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the finder of far goals: its candidates

/// THE GOAL THE FINDER OF FAR GOALS STARTS FROM (plan 88 stage S17; SYSTEM_SPEC 11, the block "The finder of far goals"): the balance of worth, held before any
/// candidate is tried; the first goal of the candidates (`candidate_goals`), named by `candidate_name(FINDER_START, None)`.
pub const FINDER_START: CountKind = CountKind::WorthOfUnits;

/// The name of a candidate goal (plan 88 stage S17): the count kind's name alone where it reads every kind of unit, else the count kind's name, a space and the
/// name of the one kind of unit it reads (as the game words it).
pub fn candidate_name(count: CountKind, kind: Option<&str>) -> String {
    match kind { Some(k) => format!("{} {k}", count.name()), None => count.name().to_string() }
}

/// THE CANDIDATES OF THE FINDER OF FAR GOALS (plan 88 stage S17; SYSTEM_SPEC 11, the block "The finder of far goals"). TAKES the names of the game's kinds of
/// unit (`Placed::kind_names`, handed in by the caller, so nothing here names an object of a game). RETURNS a goals file of the hand file's form (an array
/// `goals`, each with `name`, `count`, `kinds` where it reads one kind, and `says` for a person), which `HandGoals::of_text` reads: FIRST the balance of worth
/// (`FINDER_START`, the goal held at the start); then, in the order of `COUNT_KINDS`, every count kind that reads no list of places, once with no kind of unit
/// (it reads every kind) and, where it reads kinds of unit, once with each one kind of unit, in the game's order of kinds. Where the game has one kind of unit
/// only, the count with that kind is the count with every kind, so it is not written twice. WHO CALLS IT: the harness of the finder (`tests/space_88.rs`,
/// `the_finder`), which writes it as a file, reads it as the source of goals of the seed and the play, and later picks the goals found from it
/// (`found_goals_file`). IT DOES NOT: write a count that needs a list of places (`bears_on`: places cannot yet be named without a person), a count over two or
/// more kinds of unit together, or a count kind that does not exist.
pub fn candidate_goals(kinds_of_unit: &[String]) -> Value {
    let goal = |count: CountKind, kind: Option<&String>| -> Value {
        let says = match kind {
            Some(k) => format!("the count `{}` of the side's units of the kind `{k}`; read for a move as ours less theirs (a candidate of the finder of far goals)", count.name()),
            None => format!("the count `{}` of the side's units of every kind; read for a move as ours less theirs (a candidate of the finder of far goals)", count.name()),
        };
        let mut g = json!({ "name": candidate_name(count, kind.map(String::as_str)), "count": count.name(), "says": says });
        if let Some(k) = kind { g["kinds"] = json!([k]); }
        g
    };
    let mut goals = vec![goal(FINDER_START, None)];
    for count in COUNT_KINDS.into_iter().filter(|c| !c.reads_places() && *c != FINDER_START) {
        goals.push(goal(count, None));
        if count.reads_kinds() && kinds_of_unit.len() > 1 { goals.extend(kinds_of_unit.iter().map(|k| goal(count, Some(k)))); }
    }
    json!({
        "what": "PLAN 88 stage S17 (SYSTEM_SPEC 11, the block 'The finder of far goals'). THE CANDIDATES OF THE FINDER OF FAR GOALS, written by `candidate_goals` from the count kinds the engine knows and the game's kinds of unit: the balance of worth first (the goal held at the start), then each count kind that reads no list of places, alone and with each one kind of unit. Written by a program; not a hand list.",
        "goals": goals,
    })
}

/// THE GOALS FOUND AS A GOALS FILE (plan 88 stage S17): the goals of `candidates` (a file `candidate_goals` wrote) named in `found`, in the order of `found`,
/// in the hand file's form, so that `HandGoals::of_text` reads it and the source of goals stays one door. Err where a name of `found` is not a candidate.
/// WHO CALLS IT: the harness of the finder, with the goals `find_goals` kept.
pub fn found_goals_file(candidates: &Value, found: &[String]) -> Result<Value, String> {
    let all = candidates["goals"].as_array().ok_or("the candidates have no array `goals`")?;
    let goals = found.iter().map(|n| all.iter().find(|g| g["name"].as_str() == Some(n.as_str())).cloned().ok_or_else(|| format!("no candidate is named `{n}`"))).collect::<Result<Vec<_>, String>>()?;
    Ok(json!({
        "what": "PLAN 88 stage S17 (SYSTEM_SPEC 11, the block 'The finder of far goals'). THE FAR GOALS FOUND by the finder (`find_goals`, forward selection with the stop decided on the held-out games), in the order found, the goal held at the start first. Written by a program; not a hand list.",
        "goals": goals,
    }))
}

/// The value of each goal at `s` for `side`: its count less the other sides' counts summed (with two sides: ours less theirs). Also the reading of a far goal at
/// an opening for our seat (`cycle::paired::FarGoalAtOpenings`, plan 88 stage S21).
pub fn far_value<G: Game>(kit: &Kit<G>, source: &dyn GoalSource<G>, s: &G::State, side: Role) -> Vec<f64> {
    let mut v = source.counts(kit, s, side);
    for o in (0..kit.game.roles().len()).filter(|o| *o != side) {
        for (x, c) in v.iter_mut().zip(source.counts(kit, s, o)) { *x -= c; }
    }
    v
}

/// THE DOOR OF HOW A FAR GOAL IS READ FOR A MOVE (plan 88 stage S2b; SYSTEM_SPEC 11, the blocks on the working space; ledger rows 147 and 150). `read` is handed a
/// far goal's value (the mover's count less the other sides', `far_value`) at the position before the move and at the position after it, and gives the value of the
/// move's far column. The kind is named in the estimate's file (as the kind of `ColumnReading` is), so a file is read by the kind it was fitted with; a file with no
/// such line was written before the door and reads as the kind kept. WHO CALLS IT: the estimate (`SpaceEstimate`), and the stages `seed`, `fit` (told the kind)
/// and `compare` (the kind of the estimate of the facts alone).
pub trait FarReading: Send + Sync {
    fn name(&self) -> &'static str;
    fn read(&self, before: f64, after: f64) -> f64;
}
/// KIND OF `FarReading`, THE ONE USED (plan 88 stage S2b; SYSTEM_SPEC 11, the blocks on the working space; ledger rows 147 and 150): THE LEVEL AFTER THE MOVE, the
/// value at the position after it: a column that says how the position stands after the move (with a goal of the count `worth_of_units`, the balance of worth after it), so that the
/// estimate's columns of a move need not be fitted to tell positions apart.
pub struct LevelAfter;
/// KIND OF `FarReading`, KEPT AND NOT USED (plan 88 stage S2; SYSTEM_SPEC 11, the blocks on the working space; ledger rows 147 and 150): THE CHANGE THE MOVE MAKES,
/// the value after less the value before. WHY NOT: read 2026-12-16, one run on twelve games, the held-out expected score given up a decision was 0.1347 with the
/// far goals read so, against 0.1000 without them; the goal of the count `units_off_their_start` was fitted to -0.94 for win and -0.61 for loss, telling positions apart and not
/// moves (the estimate had no column of how the position stands, so its columns of a move were fitted to stand in for one).
pub struct ChangeMade;
impl FarReading for LevelAfter {
    fn name(&self) -> &'static str { "level after" }
    fn read(&self, _before: f64, after: f64) -> f64 { after }
}
impl FarReading for ChangeMade {
    fn name(&self) -> &'static str { "change made" }
    fn read(&self, before: f64, after: f64) -> f64 { after - before }
}
/// The kinds of far reading, the one used first.
pub fn far_readings() -> [&'static dyn FarReading; 2] { [&LevelAfter, &ChangeMade] }
/// The kind of far reading of a name; None where no kind has it.
pub fn far_reading_of(name: &str) -> Option<&'static dyn FarReading> { far_readings().into_iter().find(|r| r.name() == name) }
/// The far columns' values of one move by `reading`, from the values before it and after it, goal by goal in their order.
pub fn far_values(reading: &dyn FarReading, before: &[f64], after: &[f64]) -> Vec<f64> { before.iter().zip(after).map(|(b, a)| reading.read(*b, *a)).collect() }

/// THE FAR LEVELS OF A POSITION (plan 88 stage S2b): `before`, for each goal of the source in its order, the value (`far_value`) at the position for the side to
/// move; `after`, for each legal move in the game's order, the value at the position after the move for the same side (the side that moved). What a kind of
/// `FarReading` reads.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FarLevels { pub before: Vec<f64>, pub after: Vec<Vec<f64>> }
impl FarLevels {
    /// The far columns' values of the legal move numbered `i` by `reading` (none where there is no such move).
    pub fn of_move(&self, i: usize, reading: &dyn FarReading) -> Vec<f64> { self.after.get(i).map(|a| far_values(reading, &self.before, a)).unwrap_or_default() }
}

/// THE FAR LEVELS OF THE MOVES OF A POSITION (plan 88 stage S2b; see THE ESTIMATE and `FarLevels`): none at an ended position; with no goal, an empty `before` and an
/// empty list a legal move, nothing counted.
pub fn far_levels<G: Game>(kit: &Kit<G>, source: &dyn GoalSource<G>, s: &G::State) -> FarLevels {
    let g = &kit.game;
    if g.outcome(s).is_some() { return FarLevels::default(); }
    let moves = g.moves(s);
    if source.goals().is_empty() { return FarLevels { before: vec![], after: vec![vec![]; moves.len()] }; }
    let side = g.turn(s);
    FarLevels { before: far_value(kit, source, s, side), after: moves.iter().map(|m| far_value(kit, source, &g.apply(s, m), side)).collect() }
}

/// THE PRINT FOR A PERSON (plan 88 stage S2): for a position and a side, a line a goal, "name: count", so that a hand list can be checked by eye.
pub fn goal_lines<G: Game>(source: &dyn GoalSource<G>, kit: &Kit<G>, s: &G::State, side: Role) -> Vec<String> {
    source.goals().into_iter().zip(source.counts(kit, s, side)).map(|(n, c)| format!("{n}: {c}")).collect()
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the model

/// THE FITTED WEIGHTS (see THE ESTIMATE): `facts` the texts of the fact columns, `far` the names of the far goals of the far columns (plan 88 stage S2; none: no
/// such columns), `goals` the goals of the items of the columns of what stands (none: no such columns), `w` a row a column in the order of `columns()`, an
/// entry a class. `reading`: the name of the kind of `ColumnReading` of the columns of what stands; `far_reading` (plan 88 stage S2b): the name of the kind of
/// `FarReading` of the far columns; `fitting` (plan 88 stage S2c): the name of the kind of `Fitting` its weights were fitted by (the weights are read by `spread`
/// alike whatever the kind; the name says what they mean).
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceModel { pub facts: Vec<String>, pub far: Vec<String>, pub goals: Vec<String>, pub w: Vec<[f64; 3]>, pub reading: &'static str, pub far_reading: &'static str, pub fitting: &'static str }

const ALWAYS: &str = "always";
const FACT: &str = "fact";
/// The kind of a far column in the estimate's file (plan 88 stage S2).
const FAR: &str = "far goal";
const READING: &str = "# reading: ";
/// The line of the estimate's file that names its kind of `FarReading` (plan 88 stage S2b).
const FAR_READING: &str = "# far reading: ";
/// The line of the estimate's file that names its kind of `Fitting` (plan 88 stage S2c).
const FITTING: &str = "# fitting: ";

/// THE DOOR OF HOW A COLUMN OF THE TABLE IS READ BY THE ESTIMATE (Kaveh 2026-12-16: "this should be an abstract class"; "As should all modifications of this sort").
/// What stands in a move's column, for one goal, becomes a few named numbers of the model. `columns` names them in order; `read` is handed the standing items of
/// that goal, ours and theirs, and gives one value for each name. A kind is named in the estimate's file, so a file is always read by the kind it was fitted with.
/// WHO CALLS IT: `SpaceModel` only (the width, the names, `standing_x`); the stage `fit` is told which kind to fit.
pub trait ColumnReading: Send + Sync {
    fn name(&self) -> &'static str;
    fn columns(&self) -> &'static [&'static str];
    fn read(&self, ours: &[&Standing], theirs: &[&Standing]) -> Vec<f64>;
}

/// KIND, THE ONE USED (plan 88 stage S4; SYSTEM_SPEC 11, the block "How the estimate reads a column"; ledger row 151): three numbers for each side of a goal.
/// THE MOST: the stake times the chance of the one item where that is greatest in size (a side carries out one line, so the largest is what it stands to get).
/// THE SUM: the stake times the chance added over the items (the reading of `StakeByChance`). THE NUMBER: the chances added over the items, how many of them are
/// expected to come true whatever their stakes. The answer to one question moves the sum by that item's stake and the number by 1, so the controller's worth of
/// a question still follows the stake. An item whose stake was not asked counts in the number only.
pub struct MostSumAndNumber;
/// KIND, KEPT AND NOT USED (the one used from the review of the labels to plan 88 stage S4): each item counts on its own, as its stake times the chance that it
/// comes true, added up over the items of the goal for each side. WHY NOT: the sum alone counts ten standing lines of the other side as though all ten came
/// true, and does not say how many stand; read from the log of one run (plan 88 stage S4, lines "OBS 88 diag5", 289 held-out decisions) the number that stand
/// carried more than the sum of their stakes.
pub struct StakeByChance;
/// KIND, KEPT AND NOT USED: the greatest chance among the items of the goal and how many there are, for each side (the first build of plan 88). WHY NOT: with
/// several items standing, the answer to one question changes neither number, so the controller's rule finds no question worth asking and calculates almost
/// nothing (traced 2026-12-16: a median of 145 questions open at the stop of 243 decisions, one run).
pub struct MostAndCount;

impl ColumnReading for StakeByChance {
    fn name(&self) -> &'static str { "stake by chance" }
    fn columns(&self) -> &'static [&'static str] { &["stake by chance ours", "stake by chance theirs"] }
    fn read(&self, ours: &[&Standing], theirs: &[&Standing]) -> Vec<f64> {
        let sum = |v: &[&Standing]| v.iter().map(|s| s.stake.unwrap_or(0.0) * s.chance).sum::<f64>();
        vec![sum(ours), sum(theirs)]
    }
}
impl ColumnReading for MostSumAndNumber {
    fn name(&self) -> &'static str { "most, sum and number" }
    fn columns(&self) -> &'static [&'static str] { &["most at stake ours", "stake by chance ours", "number ours", "most at stake theirs", "stake by chance theirs", "number theirs"] }
    fn read(&self, ours: &[&Standing], theirs: &[&Standing]) -> Vec<f64> {
        let at = |s: &Standing| s.stake.unwrap_or(0.0) * s.chance;
        let most = |v: &[&Standing]| v.iter().map(|s| at(s)).fold(0.0, |m: f64, x| if x.abs() > m.abs() { x } else { m });
        let sum = |v: &[&Standing]| v.iter().map(|s| at(s)).sum::<f64>();
        let number = |v: &[&Standing]| v.iter().map(|s| s.chance).sum::<f64>();
        vec![most(ours), sum(ours), number(ours), most(theirs), sum(theirs), number(theirs)]
    }
}
impl ColumnReading for MostAndCount {
    fn name(&self) -> &'static str { "most and count" }
    fn columns(&self) -> &'static [&'static str] { &["most chance ours", "count ours", "most chance theirs", "count theirs"] }
    fn read(&self, ours: &[&Standing], theirs: &[&Standing]) -> Vec<f64> {
        let most = |v: &[&Standing]| v.iter().map(|s| s.chance).fold(0.0, f64::max);
        vec![most(ours), ours.len() as f64, most(theirs), theirs.len() as f64]
    }
}
/// The kinds, the one used first.
pub fn readings() -> [&'static dyn ColumnReading; 3] { [&MostSumAndNumber, &StakeByChance, &MostAndCount] }
/// The kind of a name; None where no kind has it.
pub fn reading_of(name: &str) -> Option<&'static dyn ColumnReading> { readings().into_iter().find(|r| r.name() == name) }

/// The lists of one logged column that the fit may read: its standing items with their chances taken against us, and SETTLED (see the head).
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnLists { pub against: Vec<Standing>, pub settled: Vec<Standing> }

/// THE DOOR OF WHICH LIST OF A LOGGED COLUMN THE FIT READS (plan 88 stage S1; SYSTEM_SPEC 11, the blocks on the working space; ledger row 147). `pick` hands
/// back the list the fit reads the columns of what stands from. WHO CALLS IT: the stage `fit`, told the kind by the caller.
pub trait FittedList: Send + Sync {
    fn name(&self) -> &'static str;
    fn pick<'c>(&self, lists: &'c ColumnLists) -> &'c [Standing];
}
/// KIND OF `FittedList`, THE ONE USED (plan 88 stage S1; SYSTEM_SPEC 11, the blocks on the working space; ledger row 147): the list `settled`, each cell asked again of the calculator after the decision with `Limits::space_settle` positions (a cell still not
/// answered keeps its value taken against us). So an item of ours the calculator answers true counts in the fit as true.
pub struct ReadSettled;
/// KIND OF `FittedList`, KEPT AND NOT USED (the first build of plan 88; SYSTEM_SPEC 11, the blocks on the working space; ledger row 147): the list taken against us, the reading behind the move's low. WHY NOT: an unanswered item of ours has
/// chance 0 taken against us, so its column is 0 in every row, its weight is fitted to 0, the controller then finds no worth in asking it, and it is never
/// answered (traced 2026-12-16, one run: 2964 of 2964 cells of our items "not asked").
pub struct ReadAgainst;
impl FittedList for ReadSettled {
    fn name(&self) -> &'static str { "settled" }
    fn pick<'c>(&self, lists: &'c ColumnLists) -> &'c [Standing] { &lists.settled }
}
impl FittedList for ReadAgainst {
    fn name(&self) -> &'static str { "against" }
    fn pick<'c>(&self, lists: &'c ColumnLists) -> &'c [Standing] { &lists.against }
}
/// The kinds of list, the one used first.
pub fn fitted_lists() -> [&'static dyn FittedList; 2] { [&ReadSettled, &ReadAgainst] }
/// The kind of list of a name; None where no kind has it.
pub fn fitted_list_of(name: &str) -> Option<&'static dyn FittedList> { fitted_lists().into_iter().find(|t| t.name() == name) }

// ------------------------------------------------------------------------------------------------------------------------------------------ the way the weights are fitted

/// A ROW OF THE FIT (plan 88 stage S2c): one legal move of one position: its columns other than always as (column, value); its class (by the thresholds); the
/// teacher's expected score of the game for its mover after it (`move_label`; for the kind of target kept, its line's); and the number of its position among the
/// positions the fit reads (the rows of one position share it).
#[derive(Clone, Debug, PartialEq)]
pub struct Row { pub x: Vec<(usize, f64)>, pub class: usize, pub expected: f64, pub position: usize }

/// What a kind of `Fitting` hands back: the weights (a row a column of the model, an entry a class), the steps it took, its final loss in its own unit
/// (`Fitting::loss_unit`), and the rows it used (a kind may leave some out).
#[derive(Clone, Debug, PartialEq)]
pub struct Fitted { pub w: Vec<[f64; 3]>, pub steps: usize, pub loss: f64, pub used: usize }

/// THE DOOR OF THE WAY THE WEIGHTS ARE FITTED (plan 88 stage S2c; SYSTEM_SPEC 11, the blocks on the working space; ledger row 147: a change of how a part of the
/// system does its job is a new kind behind a door). `fit` is handed the rows of the fit and the width of the model (always first, then the other columns) and gives the weights in
/// the one form every estimate's file keeps: three a column, one a class, read by `SpaceModel::spread` as a multinomial logit with draw the reference, so the door
/// `Estimate` hands a `Wdl` whatever the kind. The kind is named in the estimate's file (`# fitting: `); a file with no such line was written before the door and
/// reads as the kind kept. WHO CALLS IT: the stages `seed` and `fit`, told the kind in `FitKinds`.
pub trait Fitting: Send + Sync {
    fn name(&self) -> &'static str;
    /// The words of the unit of the final loss, for the print.
    fn loss_unit(&self) -> &'static str;
    fn fit(&self, rows: &[Row], width: usize, l: &Limits) -> Fitted;
}

/// KIND OF `Fitting`, THE ONE USED (plan 88 stage S2c; SYSTEM_SPEC 11, the blocks on the working space; ledger row 147): THE SCORE WITHIN THE POSITION.
/// THE PUBLISHED METHOD: the WITHIN estimator of a linear model of the teacher's expected score of a move with a FIXED EFFECT for each position, the textbook
/// fixed-effects (or "within") least-squares estimator of panel data (Wooldridge, "Econometric Analysis of Cross Section and Panel Data", ch. 10, the fixed effects
/// estimator by the time-demeaning transformation; here the "unit" is a position and its "periods" are its legal moves): for every position, each column and the
/// expected score of each move are taken as their difference from their mean over the moves of that position that have a row, and one weight a column is solved for
/// by ridge least squares (`student::solve`, the Cholesky solve of the cycle; the ridge is `Limits::student_ridge`, the fit's ridge, reused). NO INTERCEPT: it is 0
/// by construction (the column always is the same for every move of a position, so it is 0 after the difference, and its weights are written 0). A position with one
/// row adds nothing (every difference there is 0) and is left out of `used`.
/// HOW ITS WEIGHTS BECOME A SPREAD (so that the door `Estimate` still hands a `Wdl` and the file keeps three weights a column): a column of weight `w` is written as
/// the row `[K w, 0, -K w]` (win, draw, loss) and the column always as `[0, 0, 0]`, with `K = SCORE_TO_LOGIT = 3`. THE DERIVATION: with the logits `(K u, 0, -K u)`
/// the spread is win = e^(K u) / Z, draw = 1 / Z, loss = e^(-K u) / Z, with Z = e^(K u) + 1 + e^(-K u); its expected score E(u) = win + draw / 2 is 1/2 at u = 0
/// (each class 1/3), and its slope there is K/3 (d win / du = K/3 and d draw / du = 0 at u = 0). So with K = 3 the slope is 1: near an even score the spread's
/// expected score moves by u, the sum of the weights times the columns, which is the fitted difference of the move's expected score from its position's mean. E stays
/// between 0 and 1 for every u and rises with u.
/// WHAT IT DOES NOT GIVE. It ranks the moves of a position and says how far apart they are; it does NOT say how the position stands (every position is centred on an
/// even score, so `of_state`, and a stake read from it, is no standing), and its spread is NOT a confidence in the move: the learner of win, draw, loss for the move
/// chosen is OWED (Kaveh's, separate). Under it the two kinds of `FarReading` give the same weights: the value before the move is one number for every move of a
/// position, so the difference from the mean takes it out.
pub struct ScoreWithinPosition;
/// KIND OF `Fitting`, KEPT AND NOT USED (the build of plan 88 before stage S2c; SYSTEM_SPEC 11, the blocks on the working space; ledger row 147): THE CLASS ACROSS
/// POSITIONS: the multinomial logit on the class of the position after the move (THE ESTIMATE in the head: Theil 1969, with the ridge of le Cessie and van
/// Houwelingen 1992, by Newton's method with halving, `fit_logit`), every row alike, whatever position it is of. WHY NOT: the class differs far more between
/// positions than among the moves of one position, so the columns are fitted to tell positions apart rather than moves; read 2026-12-16 on twelve games, held out,
/// one run: 0.1270 given up a decision where a fit within the position on the same columns gave 0.1005.
pub struct ClassAcrossPositions;

/// THE FACTOR FROM A FITTED DIFFERENCE IN EXPECTED SCORE TO THE LOGIT OF WIN (and minus it of loss) of the kind `ScoreWithinPosition`: 3, DERIVED, not a limit (see
/// that kind's head: with it the spread's expected score has slope 1 at an even score).
pub const SCORE_TO_LOGIT: f64 = 3.0;

impl Fitting for ScoreWithinPosition {
    fn name(&self) -> &'static str { "score within the position" }
    fn loss_unit(&self) -> &'static str { "the mean squared residual of the expected score within the position, over the rows used (one solve)" }
    fn fit(&self, rows: &[Row], width: usize, l: &Limits) -> Fitted {
        let n = width.saturating_sub(1);
        let mut w = vec![[0.0; 3]; width];
        // the rows of each position by its number, a position in the order of its number
        let mut of: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
        for (i, r) in rows.iter().enumerate() { of.entry(r.position).or_default().push(i); }
        let dense = |r: &Row| -> Vec<f64> { let mut v = vec![0.0; n]; for (j, x) in &r.x { if (1..width).contains(j) { v[j - 1] += x; } } v };
        // each column and the expected score as their difference from the mean over the rows of the position
        let mut within: Vec<(Vec<f64>, f64)> = vec![];
        for idx in of.values().filter(|v| v.len() >= 2) {
            let xs: Vec<Vec<f64>> = idx.iter().map(|i| dense(&rows[*i])).collect();
            let k = idx.len() as f64;
            let mx: Vec<f64> = (0..n).map(|j| xs.iter().map(|x| x[j]).sum::<f64>() / k).collect();
            let my = idx.iter().map(|i| rows[*i].expected).sum::<f64>() / k;
            for (x, i) in xs.into_iter().zip(idx) { within.push((x.iter().zip(&mx).map(|(a, b)| a - b).collect(), rows[*i].expected - my)); }
        }
        if n == 0 || within.is_empty() { return Fitted { w, steps: 0, loss: 0.0, used: within.len() }; }
        // the ridge least squares: (X'X + ridge I) b = X'y
        let mut a = vec![vec![0.0; n]; n];
        for (j, row) in a.iter_mut().enumerate() { row[j] = l.student_ridge; }
        let mut b = vec![0.0; n];
        for (x, y) in &within {
            for j in (0..n).filter(|j| x[*j] != 0.0) { b[j] += x[j] * y; for k in 0..n { a[j][k] += x[j] * x[k]; } }
        }
        let beta = solve(a, &b);
        for (wj, bj) in w.iter_mut().skip(1).zip(&beta) { *wj = [SCORE_TO_LOGIT * bj, 0.0, -SCORE_TO_LOGIT * bj]; }
        let loss = within.iter().map(|(x, y)| { let f: f64 = x.iter().zip(&beta).map(|(a, b)| a * b).sum(); (y - f) * (y - f) }).sum::<f64>() / within.len() as f64;
        Fitted { w, steps: 1, loss, used: within.len() }
    }
}
impl Fitting for ClassAcrossPositions {
    fn name(&self) -> &'static str { "class across positions" }
    fn loss_unit(&self) -> &'static str { "nats a row, the mean negative log likelihood of the class (Newton's method)" }
    fn fit(&self, rows: &[Row], width: usize, l: &Limits) -> Fitted { let (w, steps, loss) = fit_logit(rows, width, l); Fitted { w, steps, loss, used: rows.len() } }
}
/// The kinds of fitting, the one used first.
pub fn fittings() -> [&'static dyn Fitting; 2] { [&ScoreWithinPosition, &ClassAcrossPositions] }
/// The kind of fitting of a name; None where no kind has it.
pub fn fitting_of(name: &str) -> Option<&'static dyn Fitting> { fittings().into_iter().find(|f| f.name() == name) }

/// The kinds the stages `fit` and `seed` are told (plan 88 stage S1; ledger row 147): how a column of what stands is read, the target, the list of a logged column,
/// (plan 88 stage S2b) how a far goal is read for a move, and (plan 88 stage S2c) the way the weights are fitted. The default is the kind used of each.
#[derive(Clone, Copy)]
pub struct FitKinds { pub reading: &'static dyn ColumnReading, pub target: &'static dyn Target, pub list: &'static dyn FittedList, pub far: &'static dyn FarReading, pub fitting: &'static dyn Fitting }
impl Default for FitKinds { fn default() -> Self { FitKinds { reading: readings()[0], target: targets()[0], list: fitted_lists()[0], far: far_readings()[0], fitting: fittings()[0] } } }
const HEAD: &str = "# space estimate v1: weights over win, draw, loss for the side that moves, read as a multinomial logit (draw the reference), fitted by the kind on the line `# fitting:`; a line a column: kind, name, weight win, weight draw, weight loss, a tab between";

impl SpaceModel {
    /// Every weight 0: the even spread. No far column.
    pub fn nothing(facts: Vec<String>, goals: Vec<String>) -> SpaceModel { SpaceModel::nothing_read(facts, goals, readings()[0]) }
    /// Every weight 0, with the columns of what stands read by the kind `reading`. No far column.
    pub fn nothing_read(facts: Vec<String>, goals: Vec<String>, reading: &'static dyn ColumnReading) -> SpaceModel { SpaceModel::nothing_with(facts, vec![], goals, reading) }
    /// Every weight 0, with the far columns of the goals `far` (plan 88 stage S2) read by the kind of far reading used (stage S2b; see `far_read_by`) and the
    /// columns of what stands read by the kind `reading`.
    pub fn nothing_with(facts: Vec<String>, far: Vec<String>, goals: Vec<String>, reading: &'static dyn ColumnReading) -> SpaceModel { let mut m = SpaceModel { facts, far, goals, w: vec![], reading: reading.name(), far_reading: far_readings()[0].name(), fitting: fittings()[0].name() }; m.w = vec![[0.0; 3]; m.width()]; m }
    /// The same model with its far columns read by the kind `far` (plan 88 stage S2b).
    pub fn far_read_by(self, far: &dyn FarReading) -> SpaceModel { SpaceModel { far_reading: far.name(), ..self } }
    /// The same model named as fitted by the kind `fitting` (plan 88 stage S2c).
    pub fn fitted_by(self, fitting: &dyn Fitting) -> SpaceModel { SpaceModel { fitting: fitting.name(), ..self } }
    /// The kind this model's weights were fitted by (plan 88 stage S2c).
    pub fn how_fitted(&self) -> &'static dyn Fitting { fitting_of(self.fitting).expect("a model is made only with the name of a kind") }
    /// The kind that reads this model's columns of what stands.
    pub fn how_read(&self) -> &'static dyn ColumnReading { reading_of(self.reading).expect("a model is made only with the name of a kind") }
    /// The kind that reads this model's far columns (plan 88 stage S2b).
    pub fn how_far(&self) -> &'static dyn FarReading { far_reading_of(self.far_reading).expect("a model is made only with the name of a kind") }
    pub fn width(&self) -> usize { 1 + self.facts.len() + self.far.len() + self.how_read().columns().len() * self.goals.len() }
    /// The column of the far goal numbered `k` in `far`.
    pub fn far_column(&self, k: usize) -> usize { 1 + self.facts.len() + k }
    /// The kind and the name of each column, in order: always, the facts, the far goals, then the columns of each goal of what stands.
    pub fn columns(&self) -> Vec<(&'static str, String)> {
        let mut c = vec![(ALWAYS, "-".to_string())];
        c.extend(self.facts.iter().map(|f| (FACT, f.clone())));
        c.extend(self.far.iter().map(|f| (FAR, f.clone())));
        for g in &self.goals { for k in self.how_read().columns() { c.push((*k, g.clone())); } }
        c
    }
    /// The spread for the side that moves, of a move whose columns other than always are `x` (column, value).
    pub fn spread(&self, x: &[(usize, f64)]) -> Wdl {
        let mut z = self.w[0];
        for (j, v) in x { for (k, zk) in z.iter_mut().enumerate() { *zk += self.w[*j][k] * v; } }
        let top = z.iter().cloned().fold(f64::MIN, f64::max);
        let e = z.map(|v| (v - top).exp());
        let sum: f64 = e.iter().sum();
        Wdl { win: e[CLASS_WIN] / sum, draw: e[CLASS_DRAW] / sum, loss: e[CLASS_LOSS] / sum }
    }
    /// The columns of what stands in a move's column (see THE ESTIMATE); a column whose value is 0 is left out. An item of a goal the model has no column for is not read.
    pub fn standing_x(&self, standing: &[Standing]) -> Vec<(usize, f64)> {
        let (how, mut x) = (self.how_read(), vec![]);
        for (gi, goal) in self.goals.iter().enumerate() {
            let base = 1 + self.facts.len() + self.far.len() + how.columns().len() * gi;
            let of = |ours: bool| -> Vec<&Standing> { standing.iter().filter(|s| s.ours == ours && &s.goal == goal).collect() };
            for (k, v) in how.read(&of(true), &of(false)).into_iter().enumerate() { if v != 0.0 { x.push((base + k, v)); } }
        }
        x
    }
    /// The text of the file: a head line, the names of the kinds of reading and of fitting, then a line a column.
    pub fn text(&self) -> String {
        let mut out = format!("{HEAD}\n{READING}{}\n{FAR_READING}{}\n{FITTING}{}\n", self.reading, self.far_reading, self.fitting);
        for ((kind, name), w) in self.columns().iter().zip(&self.w) { out.push_str(&format!("{kind}\t{name}\t{}\t{}\t{}\n", w[0], w[1], w[2])); }
        out
    }
    /// The model a text gives; Err where a line is not a column or the columns are not in their order.
    pub fn of_text(text: &str) -> Result<SpaceModel, String> {
        let (mut facts, mut far, mut goals, mut w, mut kinds) = (vec![], vec![], vec![], vec![], vec![]);
        // a file with no line of the reading is one of the first build: the kind it was fitted with
        let named = text.lines().find_map(|l| l.strip_prefix(READING)).unwrap_or(MostAndCount.name());
        let how = reading_of(named.trim()).ok_or_else(|| format!("the estimate names a reading `{named}` that no kind has"))?;
        // a file with no line of the far reading (written before plan 88 stage S2b) is read as the kind it was fitted with, the kind kept
        let far_named = text.lines().find_map(|l| l.strip_prefix(FAR_READING)).unwrap_or(ChangeMade.name());
        let how_far = far_reading_of(far_named.trim()).ok_or_else(|| format!("the estimate names a far reading `{far_named}` that no kind has"))?;
        // a file with no line of the fitting (written before plan 88 stage S2c) is read as the kind it was fitted with, the kind kept
        let fit_named = text.lines().find_map(|l| l.strip_prefix(FITTING)).unwrap_or(ClassAcrossPositions.name());
        let how_fitted = fitting_of(fit_named.trim()).ok_or_else(|| format!("the estimate names a fitting `{fit_named}` that no kind has"))?;
        for (n, line) in text.lines().enumerate() {
            if line.is_empty() || line.starts_with('#') { continue; }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() != 5 { return Err(format!("estimate line {}: {} fields, 5 wanted", n + 1, f.len())); }
            let num = |i: usize| f[i].parse::<f64>().map_err(|e| format!("estimate line {}: the weight `{}`: {e}", n + 1, f[i]));
            w.push([num(2)?, num(3)?, num(4)?]);
            if f[0] == FACT { facts.push(f[1].to_string()); }
            // a file with no line of a far goal (written before plan 88 stage S2) reads as having none
            if f[0] == FAR { far.push(f[1].to_string()); }
            if f[0] == how.columns()[0] { goals.push(f[1].to_string()); }
            kinds.push((f[0].to_string(), f[1].to_string()));
        }
        let m = SpaceModel { facts, far, goals, w, reading: how.name(), far_reading: how_far.name(), fitting: how_fitted.name() };
        let want: Vec<(String, String)> = m.columns().into_iter().map(|(k, n)| (k.to_string(), n)).collect();
        if want != kinds { return Err("the estimate's columns are not in their order (always, the facts, the far goals, then the columns of each goal of what stands)".into()); }
        Ok(m)
    }
    pub fn write(&self, path: &Path) -> Result<(), String> { std::fs::write(path, self.text()).map_err(|e| format!("{}: {e}", path.display())) }
    pub fn read(path: &Path) -> Result<SpaceModel, String> { SpaceModel::of_text(&std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?) }
    /// The print, a line a column: "column, weight win, weight draw, weight loss".
    pub fn lines(&self) -> Vec<String> {
        self.columns().iter().zip(&self.w).map(|((kind, name), w)| {
            let col = if *kind == ALWAYS { ALWAYS.to_string() } else { format!("{kind} `{name}`") };
            format!("{col}, {:+.4}, {:+.4}, {:+.4}", w[0], w[1], w[2])
        }).collect()
    }
}

/// For each kept fact (by its index), the model's column of it (None: the model has none). Err where a fact column of the model is not a kept fact.
pub fn column_map(model: &SpaceModel, kept: &KeptFacts) -> Result<Vec<Option<usize>>, String> {
    if let Some(f) = model.facts.iter().find(|f| !kept.texts.contains(f)) { return Err(format!("the estimate has a column for the fact `{f}`, which is not among the kept facts")); }
    Ok(kept.texts.iter().map(|t| model.facts.iter().position(|x| x == t).map(|f| 1 + f)).collect())
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the estimate

/// For each far goal of the model (by its index), the index of that goal among the source's goals. Err where the model has a far column for a goal the source
/// does not name.
pub fn far_map<G: Game>(model: &SpaceModel, source: &dyn GoalSource<G>) -> Result<Vec<usize>, String> {
    let names = source.goals();
    model.far.iter().map(|f| names.iter().position(|x| x == f).ok_or_else(|| format!("the estimate has a column for the far goal `{f}`, which the source of goals `{}` does not name", source.name()))).collect()
}

/// THE KIND `SpaceEstimate` OF THE DOOR `Estimate` (see THE ESTIMATE). `source`: the source of the far goals (plan 88 stage S2); `far`: the far levels of the
/// moves of each position met (`far_levels`, plan 88 stage S2b), held by the key of the position, so each position's moves are counted once a decision; they are
/// read by the model's kind of `FarReading`.
pub struct SpaceEstimate<'a, G: Game> { pub model: Arc<SpaceModel>, marks: &'a Marks<'a, G>, column: Vec<Option<usize>>, source: &'a dyn GoalSource<G>, far_index: Vec<usize>, far: Mutex<HashMap<u64, Arc<FarLevels>>> }

impl<'a, G: Game + Placed> SpaceEstimate<'a, G> {
    /// Err where a fact column of the model is not among the kept facts the marks read, or a far column of it is not a goal of `source`.
    pub fn new(model: Arc<SpaceModel>, marks: &'a Marks<'a, G>, source: &'a dyn GoalSource<G>) -> Result<Self, String> {
        let column = column_map(&model, marks.kept)?;
        let far_index = far_map(&model, source)?;
        Ok(SpaceEstimate { model, marks, column, source, far_index, far: Mutex::new(HashMap::new()) })
    }
    fn facts_x(&self, marks: &[u16]) -> Vec<(usize, f64)> { marks.iter().filter_map(|f| self.column[*f as usize]).map(|c| (c, 1.0)).collect() }
    /// The far levels of `s` and of its legal moves, in the game's order, a value for each goal of the source (`far_levels`), from the memory where held.
    pub fn far_of(&self, s: &G::State) -> Arc<FarLevels> {
        let key = self.marks.kit.game.key(s);
        if let Some(v) = self.far.lock().unwrap().get(&key) { return v.clone(); }
        let v = Arc::new(far_levels(self.marks.kit, self.source, s));
        self.far.lock().unwrap().insert(key, v.clone());
        v
    }
    /// The model's far columns of the legal move numbered `i` of `s`, read by the model's kind of `FarReading` (a column whose value is 0 is left out); nothing is
    /// counted where the model has none.
    fn far_x(&self, s: &G::State, i: usize) -> Vec<(usize, f64)> {
        if self.far_index.is_empty() { return vec![]; }
        let levels = self.far_of(s);
        let Some(after) = levels.after.get(i) else { return vec![] };
        let how = self.model.how_far();
        self.far_index.iter().enumerate().filter_map(|(k, src)| {
            let (b, a) = (levels.before.get(*src)?, after.get(*src)?);
            Some(how.read(*b, *a)).filter(|x| *x != 0.0).map(|x| (self.model.far_column(k), x))
        }).collect()
    }
    pub fn write(&self, path: &Path) -> Result<(), String> { self.model.write(path) }
    pub fn lines(&self) -> Vec<String> { self.model.lines() }
}

/// The expected score of a spread for the side it is of, win + draw / 2: the measure of the best move in `of_state` (the sum the aim `ToWin` makes, written
/// here because one piece calls no other door).
fn expected(w: &Wdl) -> f64 { w.win + w.draw / 2.0 }
/// A spread for the side that moves, said for the deciding side.
fn for_side(w: Wdl, mover: Role, deciding: Role) -> Wdl { if mover == deciding { w } else { Wdl { win: w.loss, draw: w.draw, loss: w.win } } }

/// The rules' class of an ended position for `side`, with all the weight on it.
pub fn of_outcome(o: &[i64], side: Role) -> Wdl {
    let mine = o.get(side).copied().unwrap_or(i64::MIN);
    match o.iter().enumerate().filter(|(r, _)| *r != side).map(|(_, x)| *x).max() {
        Some(t) if mine > t => Wdl { win: 1.0, draw: 0.0, loss: 0.0 },
        Some(t) if mine < t => Wdl { win: 0.0, draw: 0.0, loss: 1.0 },
        _ => Wdl { win: 0.0, draw: 1.0, loss: 0.0 },
    }
}

impl<G: Game + Placed> Estimate<G> for SpaceEstimate<'_, G> {
    fn name(&self) -> &'static str { "space logit" }
    fn of_move(&self, g: &G, s: &G::State, deciding: Role, m: &G::Move, standing: &[Standing], _senses: &[(&'static str, f64)]) -> Wdl {
        let at = self.marks.at(s);
        let mut x = vec![];
        if let Some(i) = at.moves.iter().position(|y| y == m) { x = self.facts_x(&at.marks[i]); x.extend(self.far_x(s, i)); }
        x.extend(self.model.standing_x(standing));
        for_side(self.model.spread(&x), g.turn(s), deciding)
    }
    fn of_state(&self, g: &G, s: &G::State, deciding: Role) -> Wdl {
        if let Some(o) = g.outcome(s) { return of_outcome(&o, deciding); }
        let at = self.marks.at(s);
        let mut best: Option<Wdl> = None;
        for (i, marks) in at.marks.iter().enumerate() {
            let mut x = self.facts_x(marks);
            x.extend(self.far_x(s, i));
            let w = self.model.spread(&x);
            if best.is_none_or(|b| expected(&w) > expected(&b)) { best = Some(w); }
        }
        for_side(best.unwrap_or_else(|| self.model.spread(&[])), g.turn(s), deciding)
    }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the assembly and the mover

/// THE CALCULATED BALANCE COMES FIRST (plan 88 stage S7; SYSTEM_SPEC 11, the block "The calculated balance comes first"; ledger row 154). A KIND OF THE DOOR
/// `cs_workspace::Estimate` that wraps another: the score of a move is first what was CALCULATED of it, in points of worth, and only among moves equal in that the
/// estimate it wraps (Kaveh 2026-11-19: calculate what is near, estimate what is far; the result first). THE CALCULATED BALANCE of a move (plan 88 stage S8, a
/// stake is proven by a goal that names it), from three numbers: OWN, the change the move makes in the balance of worth (`balance`); THEIRS, the least stake
/// times chance among the other side's items standing in its column (0 where none; a stake is measured against today, so it counts our move too; an unread
/// column's worst is in the list taken against us); OURS, the greatest stake times chance among OUR items in the column whose goal is a proven kind: a level of
/// worth (`GOAL_LEVEL`, `GOAL_LEVEL_AFTER`) or the won end (`GOAL_WON`) (0 where none; our own producer's unread best is in the list taken for us). Calculated =
/// max(first, OURS) where OURS > 0, else first, with first = min(OWN, THEIRS) where THEIRS < 0, else OWN. WHY THE MAX: a line of ours proven at level w already
/// holds against every reply of the other side, its takings included (the level is measured against today, net of what the other side takes in between and of
/// the exchange on the place of our last move), so the other side's lines under that move do not lower it below w; where no such line stands, the other side's
/// worst line lowers what the move itself makes. (Stage S7 added the won end to the first number instead of taking the max; a won end outweighs every count of
/// units either way.) THE ESTIMATE WITHIN IT: the wrapped estimate's expected score less one half, times the LEAST WORTH of a unit (`least_worth`): balances
/// differ by at least that, and the estimate moves the sum by less than half of it either way, so it never turns two calculated balances round (DERIVED, exact
/// where every worth is a whole multiple of the least). The sum is mapped onto the scale of the score by a straight line over twice `top_worth` either way, so it
/// stays inside 0 and 1; the spread handed back is that score as win and the rest as loss, NOT a spread of win, draw, loss (the learner of win, draw, loss for the
/// move chosen is owed, as before). `of_state` is the wrapped estimate's.
/// It does NOT count an item of ours of a goal that is not proven at a level (a taking of ours by the near goal is in the move's own change of balance), and it
/// reads the other side's lines of two moves only where the assembly's kind of `THREATS` posts them.
///
/// A WON END SOONER STANDS ABOVE ONE LATER (plan 88 stage S11; ledger row 158; `sooner`, the kind used). An item of either side whose stake times chance reaches
/// the top worth, the won end, counts as TWICE THE TOP LESS THE LEAST WORTH FOR EACH MOVE of its side until it comes (`Standing::soon`), with its sign. This is
/// the usual score of a forced end in a search of games, the end's worth less its distance. Two won ends a move apart differ by the least worth, so the estimate
/// does not turn them round; a won end stays above every balance while its moves times the least worth are below the top. The other side's won end against us
/// reads the same way, so one that comes later is the lesser loss. WHY NOT THE KIND BEFORE (`sooner` false, kept under its name in `FIRSTS`): every won end
/// counted the same whatever its length, so a move that kept a won end two moves off scored with the move that ended the game, the estimate chose among them,
/// and the game was not ended (traced 2026-12-17 in the printed game of 200 against an outside program: at ply 236 two moves ended the game at once, 26 more
/// kept the end two moves off, all at 0.750, and the leader stepped to and fro for 100 moves; 16 of 34 games not ended stood ahead by 5 or more).
pub struct CalculatedFirst<'a, G: Game> { pub inner: &'a dyn Estimate<G>, kit: Arc<Kit<G>>, top: f64, least: f64, sooner: bool }
/// The least worth above 0 of a kind of unit by the kit's table (1 with no table).
pub fn least_worth<G: Game>(kit: &Kit<G>) -> f64 {
    match &kit.worth { Some(t) => t.values().map(|w| *w as f64).filter(|w| *w > 0.0).fold(f64::INFINITY, f64::min), None => 1.0 }
}
/// THE LEAST WORTH `CalculatedFirst` READS (plan 88 stage S19: one owner, read by it and logged by `play`): `least_worth`, or 1 where the kit's table has no
/// worth above 0.
pub fn least_of<G: Game>(kit: &Kit<G>) -> f64 { let least = least_worth(kit); if least.is_finite() { least } else { 1.0 } }
/// THE ONE FORMULA BY WHICH THE CALCULATED BALANCE COMES FIRST AND THE ESTIMATE ORDERS AMONG EQUALS (plan 88 stage S7; made one function in plan 88 stage S19,
/// SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games", piece 3 (a): one owner, `first_value`). TAKES the calculated
/// balance of a move in points of worth (`CalculatedFirst::calculated`; 0 where the kind of `FIRSTS` in force is the estimate alone), the least worth
/// (`least_of`) and the expected score the estimate gives the move (win + draw / 2, in [0, 1]). RETURNS the calculated balance plus the least worth times the
/// expected score less one half: the estimate moves it by less than half the least worth either way (see `CalculatedFirst`). The greater value is the move put
/// first. WHO CALLS IT: `CalculatedFirst::of_move` (the decision) and `LogRows::given_up_by_engine` (the order the engine puts the moves of a logged decision in).
/// It does NOT map the value onto the scale of the score; that is `of_move`'s, and it keeps the order but where it clamps.
pub fn first_value(calculated: f64, least: f64, expected: f64) -> f64 { calculated + least * (expected - 0.5) }
/// Whether the kind of `FIRSTS` named `first` reads the calculated balance, and whether a won end sooner stands above one later: Some(true) for the kind used,
/// Some(false) for the calculated balance with every won end alike, None for the estimate alone; a name of no kind panics. The one place a name of `FIRSTS`
/// becomes a kind (plan 88 stage S19: `estimate_of` and `play`'s log read it).
fn sooner_of(first: &str) -> Option<bool> {
    match first {
        x if x == FIRSTS[0] => Some(true),
        x if x == FIRSTS[1] => Some(false),
        x if x == FIRSTS[2] => None,
        x => panic!("no kind of what comes first `{x}`"),
    }
}
impl<'a, G: Game + Placed> CalculatedFirst<'a, G> {
    pub fn new(inner: &'a dyn Estimate<G>, kit: &Arc<Kit<G>>, sooner: bool) -> Self { CalculatedFirst { inner, kit: kit.clone(), top: top_worth(kit), least: least_of(kit), sooner } }
    /// The least worth it reads (`least_of`).
    pub fn least(&self) -> f64 { self.least }
    /// The calculated balance of `m` (see the head), in points of worth.
    pub fn calculated(&self, g: &G, s: &G::State, deciding: Role, m: &G::Move, standing: &[Standing]) -> f64 {
        let own = balance(&self.kit, &g.apply(s, m), deciding) - balance(&self.kit, s, deciding);
        let (top, least, sooner) = (self.top, self.least, self.sooner);
        let at = |x: &Standing| {
            let v = x.stake.unwrap_or(0.0) * x.chance;
            // a won end, of either side: twice the top less the least worth for each move until it comes
            if sooner && v.abs() >= top { v.signum() * (2.0 * top - least * x.soon.max(1) as f64).max(top) } else { v }
        };
        let theirs = standing.iter().filter(|x| !x.ours).map(at).fold(0.0, f64::min);
        let proven = |goal: &str| goal == GOAL_LEVEL || goal == GOAL_LEVEL_AFTER || goal == GOAL_WON;
        let ours = standing.iter().filter(|x| x.ours && proven(&x.goal)).map(at).fold(0.0, f64::max);
        // PLAN 88 stage S9, CORRECTED (ledger row 156): a proven line of ours short of the won end does NOT set the other side's items under the move aside. Its
        // proof says that after every reply we still have a move that reaches the level; it does not say the other side has no won end or greater taking of its
        // own meanwhile (traced: 9 mates in one against us in 200 games, each after a taking of ours whose own item, the taking itself, stood above the other
        // side's won end). Only a won end of ours stands whatever the other side has: it holds against every reply and ends the game.
        if ours >= self.top { return ours; }
        let best = own.max(ours);
        if theirs < 0.0 { best.min(theirs) } else { best }
    }
}
impl<G: Game + Placed> Estimate<G> for CalculatedFirst<'_, G> {
    fn name(&self) -> &'static str { if self.sooner { FIRSTS[0] } else { FIRSTS[1] } }
    fn of_move(&self, g: &G, s: &G::State, deciding: Role, m: &G::Move, standing: &[Standing], senses: &[(&'static str, f64)]) -> Wdl {
        let v = first_value(self.calculated(g, s, deciding, m, standing), self.least, expected(&self.inner.of_move(g, s, deciding, m, standing, senses)));
        let p = (0.5 + v / (4.0 * self.top + 2.0)).clamp(0.0, 1.0);
        Wdl { win: p, draw: 0.0, loss: 1.0 - p }
    }
    fn of_state(&self, g: &G, s: &G::State, deciding: Role) -> Wdl { self.inner.of_state(g, s, deciding) }
}
/// The estimate the assembly decides by: `inner` under the kind of `FIRSTS` named in `kinds.first`.
pub fn estimate_of<'a, G: Game + Placed>(inner: &'a dyn Estimate<G>, kit: &Arc<Kit<G>>, kinds: &Kinds) -> Box<dyn Estimate<G> + 'a> {
    match sooner_of(&kinds.first) {
        Some(sooner) => Box::new(CalculatedFirst::new(inner, kit, sooner)),
        None => Box::new(Passed { inner }),
    }
}
/// The wrapped estimate as it is (the kind kept of `FIRSTS`).
struct Passed<'a, G: Game> { inner: &'a dyn Estimate<G> }
impl<G: Game> Estimate<G> for Passed<'_, G> {
    fn name(&self) -> &'static str { self.inner.name() }
    fn of_move(&self, g: &G, s: &G::State, deciding: Role, m: &G::Move, standing: &[Standing], senses: &[(&'static str, f64)]) -> Wdl { self.inner.of_move(g, s, deciding, m, standing, senses) }
    fn of_state(&self, g: &G, s: &G::State, deciding: Role) -> Wdl { self.inner.of_state(g, s, deciding) }
}

/// The goal "this move takes a unit". The door of a goal (`by_order::Goal`) owns what it reads, so it holds the game through a shared kit.
fn takes<G: Game + 'static>(kit: &Arc<Kit<G>>) -> Goal<G> where Kit<G>: Send + Sync {
    let k = kit.clone();
    Box::new(move |s: &G::State, m: &G::Move| !k.game.captured(s, m).is_empty())
}

/// THE NEAR GOAL OF THE PRODUCERS BY ORDER, BY ITS NAME (the goals come through a door, set by hand for now: ledger row 150; a change of how a piece does its
/// job is a kind: row 147). The door is the cycle's own `line::Goal` ("is the goal reached by this move"). KIND USED, `GOAL_KEEPS`: the move takes a unit and
/// comes out ahead by the exchange on the place it ends on, by the kit's table of worths (`line::TakesAUnitAndKeepsIt`, the exchange of layer 4, Lean's
/// exchange law). KIND KEPT AND NOT USED, `GOAL_TAKES`: the move takes a unit. WHY NOT: it posts every line that takes something, kept or not (read
/// 2026-12-16, one run: 2414 of 2964 items of ours were worth one point, and of 7112 questions about their items 7080 came back "still stands").
pub fn near_goal<G: Game + Placed + 'static>(kit: &Arc<Kit<G>>, name: &str) -> Goal<G> where Kit<G>: Send + Sync {
    if name == GOAL_TAKES { return takes(kit); }
    assert_eq!(name, GOAL_KEEPS, "no kind of near goal `{name}`");
    use super::line::Goal as Reached;
    let (k, how) = (kit.clone(), super::line::TakesAUnitAndKeepsIt::by_worth(kit.worth.clone()));
    Box::new(move |s: &G::State, m: &G::Move| how.reached(&k, s, m))
}

/// The kinds the assembly is made of where there is a choice, each by its name; the default is the kind used of each. `threats` (plan 88 stage S2b): where the
/// other side's threats are looked for, a name of `THREATS`. `unread` (plan 88, the repair of the unread column): what a column holds while a producer has not
/// finished reading under its move, a name of `UNREAD`.
#[derive(Debug, Clone, PartialEq)]
pub struct Kinds { pub stake: String, pub goal: String, pub threats: String, pub unread: String, pub first: String, pub level_order: String, pub level_set: String }
impl Default for Kinds { fn default() -> Self { Kinds { stake: STAKES[0].into(), goal: GOAL_KEEPS.into(), threats: THREATS[0].into(), unread: UNREAD[0].into(), first: FIRSTS[0].into(), level_order: LEVEL_ORDERS[0].into(), level_set: LEVEL_SETS[0].into() } } }
/// WHICH LEVELS OF WORTH THE PRODUCERS BY LEVELS READ, A CHOICE BY NAME (plan 88 stage S13; ledger row 160): the kind used, one level for each distinct worth
/// of a kind of unit (`LevelsOfWorth::new`); the kind kept, every whole multiple of the least worth up to the greatest (`LevelsOfWorth::every_point`), which
/// proves a gain between two worths at what it is. WHY NOT the kind kept, though it is the more exact: read one level after the other it costs a reading more
/// for each point a line gains, and it did not score higher (read 2026-12-17, 200 games against an outside program held to a strength, one run each: with lines
/// of two moves 0.405 against 0.420, with lines of three 0.302 against 0.427, 53 games not ended where 23). OWED: the level a line reaches found by halving the
/// range of levels, not one after the other; then this kind is measured again.
pub const LEVEL_SETS: [&str; 2] = ["the worths of the kinds of unit", "every whole point up to the greatest worth"];
/// THE ORDER THE PRODUCERS BY LEVELS READ THE LEVELS IN WITHIN AN ORDER, A CHOICE BY NAME (plan 88 stage S12; ledger row 159; the head of
/// `cs_workspace::kinds::levels`): the kind used first, the kind kept after it with its why-not there.
pub const LEVEL_ORDERS: [&str; 2] = ["the lowest level first", "the highest level first"];

/// WHAT AN UNREAD COLUMN HOLDS, A CHOICE BY NAME IN THE ASSEMBLY (plan 88, the repair of the unread column; SYSTEM_SPEC 11, the blocks on the working space), the
/// kinds of the door `cs_workspace::Unread`, the one used first.
/// KIND USED, "the worst stands" (`cs_workspace::unread::WorstUnread`): while a producer of the other side has not finished reading under a move, the controller
/// takes that column, against us, to hold one item of that side sure to come true whose stake is minus the standard worth of the deciding side's most valuable
/// unit on the board (`top_unit_worth`; the leader has no worth), so that a column not yet read cannot look clean; the controller reads under the held move and
/// the contenders before it may stop by separation.
/// KIND KEPT AND NOT USED, "nothing stands" (`NothingUnread`): an unread column holds nothing. WHY NOT: read 2026-12-16, one printed game: the controller stopped by
/// separation after one step of the producer after each move (2000 positions, 37 items under other moves, none under the move played, 8720 positions in all); the
/// column of the move played had not been read, so it looked clean, and the deciding side's most valuable unit went to a place where a step of one of the other
/// side's least units cut it off.
/// PLAN 88 stage S10 (ledger row 157): the third name is the kind kept in which what stands for the unread still counts when the clock stops the decision
/// (its why-not at `cs_workspace::unread::WorstUnread`).
pub const UNREAD: [&str; 3] = ["the worst stands", "nothing stands", "the worst stands, also at the clock"];

/// WHERE THE OTHER SIDE'S THREATS ARE LOOKED FOR, A CHOICE BY NAME IN THE ASSEMBLY (plan 88 stage S2b; SYSTEM_SPEC 11, the blocks on the working space; ledger rows
/// 147 and 150), the one used first.
/// KIND USED, "at the root and after each move": the two producers by order at the position as it stands (as before), and the producer
/// `cs_workspace::kinds::after_each::AfterEachMove` for each side (the one of the deciding side posts nothing), which finds the other side's lines to the near goal at
/// the position after each first move of the deciding side, an item under that move only, its goal `GOAL_KEEPS_AFTER` (or `GOAL_TAKES_AFTER` with the near goal
/// `GOAL_TAKES`). So a threat that our own move makes, and the size of what it loses, stand in that move's column.
/// KIND KEPT AND NOT USED, "at the root": the producers by order and of ends at the position as it stands only (the build before stage S2b). WHY NOT: read
/// 2026-12-16, one run on twelve games: at 34 of the 82 held-out decisions whose move was in the teacher's class loss no item of theirs stood in the move's column,
/// and an item found at the root still stands after nearly every move, so its column cannot tell moves apart.
/// PLAN 88 stage S6 (ledger row 153): the kind used is now "after each move": the other side's lines are read after each of our moves only, each with its own
/// stake; the producer by order of the other side posts nothing in our decision (`cs_workspace::kinds::InItsOwnDecision`). WHY NOT "at the root and after each
/// move": a root item of the other side stood in a column with the stake of its own line where another, smaller line was what was left (its why-not at the wrapper).
/// PLAN 88 stage S7 (ledger row 154): the kind used is now "after each move, one move deep": under each of our moves only the other side's lines of ONE move
/// (order 0: a taking it keeps by the exchange). WHY NOT the deeper "after each move": a line of two moves is found as "after every reply of ours the side still
/// has SOME line that has the goal", and is given the stake of the line played against a pass; what is left after our best reply is often a far smaller taking, so
/// the stake is not what was proven (read from one log, lines "OBS 88 diag9": under the teacher's best move such an item of stake below -3 stood at 295 of 2563
/// decisions). A line of two moves needs a stake that is proven (a tree for each level of worth); OWED.
/// PLAN 88 stage S8 (a stake is proven by a goal that names it): the kind used is now "by levels of worth, after each move and at the root for ourselves": under
/// each of our moves the other side's lines of orders 0 and 1 (`WsLimits::line_moves`) read once for each level of worth (`LevelsOfWorth`: the won end, then
/// each worth of the kit's table), each item carrying the stake of the level proven (`AfterEachMoveByLevels`, goal `GOAL_LEVEL_AFTER`); our own lines at the root
/// read the same way, each item under its first move with the stake of its level (`ByOrderByLevels`, goal `GOAL_LEVEL`, in our own decision only); the ends the
/// rules give at the root, the shared end with them, in each side's own decision only (the other side's won ends come as the top level after each move). The
/// producers by order and after each move are not made. WHY NOT "after each move, one move deep": a line of two moves was not counted at all (the measure that
/// moved this: of 432 moves of ours dropping 3.5 pawns or more in 200 games against an outside program held to a strength, 137 lost worth within the other
/// side's next two moves, and 19 allowed a mate in one, the other side's ends being looked for at the root after a pass).
pub const THREATS: [&str; 5] = ["by levels of worth, after each move and at the root for ourselves", "after each move, one move deep", "after each move", "at the root and after each move", "at the root"];
/// WHAT COMES FIRST IN THE SCORE OF A MOVE, A CHOICE BY NAME IN THE ASSEMBLY (plan 88 stage S7; SYSTEM_SPEC 11, the block "The calculated balance comes first";
/// ledger row 154; Kaveh 2026-11-19: calculate what is near, estimate what is far). Kind used, "the calculated balance first" (`CalculatedFirst`). Kind kept,
/// "the estimate alone": the fitted estimate over every column, the build before. WHY NOT: fitted by least squares to the teacher's score, a point of worth lost
/// to a proven taking weighed 0.005 of a game, so a unit was given away for a small gain elsewhere (traced in two printed games and in the log, lines "OBS 88
/// diag11": the same weights with the calculated balance put first gave up 0.083 a decision held out where the fit alone gave up 0.100, one run).
/// PLAN 88 stage S11 (ledger row 158): the kind used is now "the calculated balance first, a won end sooner above one later"; "the calculated balance first",
/// where every won end counted the same, is kept (its why-not in the head of `CalculatedFirst`).
pub const FIRSTS: [&str; 3] = ["the calculated balance first, a won end sooner above one later", "the calculated balance first", "the estimate alone"];

/// The names of the kinds of stake the assembly can make, the one used first (`cs_workspace::stake`): `ByBalanceAndEnd` (plan 88 stage S1, ledger row 149),
/// `ByBalance` and `ByEstimate` (kept, their why-not in their heads).
pub const STAKES: [&str; 3] = ["by balance and end", "by balance", "by estimate"];
/// The worth of a unit of kind `kind` by the kit's table (a kind the table does not name counts nothing; with no table every unit counts one).
fn worth_of<G: Game>(kit: &Kit<G>, names: &[String], kind: usize) -> f64 {
    match &kit.worth { Some(t) => t.get(&names[kind]).copied().unwrap_or(0) as f64, None => 1.0 }
}
/// The balance of worth of a position for a side: the worth of its units less the worth of the others', by the kit's table of worths (`worth_of`).
pub fn balance<G: Game + Placed>(kit: &Kit<G>, s: &G::State, side: Role) -> f64 { balance_by(&kind_worths(kit), &kit.game, s, side) }
/// The worth of each kind of unit by the kit's table, in the order of the game's kinds (`worth_of`; plan 88 stage S8: made once, for a reading asked of many positions).
fn kind_worths<G: Game + Placed>(kit: &Kit<G>) -> Vec<f64> { let names = kit.game.kind_names(); (0..names.len()).map(|k| worth_of(kit, &names, k)).collect() }
/// The balance of `side` at `s` by the worths of the kinds `worths` (`kind_worths`): the one sum `balance` makes.
fn balance_by<G: Game + Placed>(worths: &[f64], g: &G, s: &G::State, side: Role) -> f64 {
    g.cells(s).into_iter().map(|(owner, kind, _)| { let w = worths.get(kind as usize).copied().unwrap_or(0.0); if owner == side { w } else { -w } }).sum()
}

/// THE LEVELS OF WORTH, THE KIND OF THE DOOR `cs_workspace::Levels` THE ASSEMBLY USES (plan 88 stage S8: a stake is proven by a goal that names it; SYSTEM_SPEC 11,
/// the blocks on the working space). For a root R (the decision's position, today) and a side A, the levels in falling order of stake: THE WON END (stake
/// `top_worth`), then each distinct positive worth of a kind of unit by the kit's table, the greatest first (every unit one where the kit has no table: the one
/// level 1). THE GOAL OF A LEVEL w, a goal of one move (the boolean goal lambda search reads, Thomsen 2000): a move x of A at a position q has it where the position
/// after x is over and won for A (at every level); or, the game not over there and w not the won end, where the balance of worth after x for A (`balance`), less
/// what the other side then wins back by the exchange on the place x ends on (`line::TakesAUnitAndKeepsIt::won_back`, the exchange and the table the near goal
/// reads, shared), is at least the balance at R for A plus w. A position over and not won for A has no level (CHOICE MADE HERE: a shared end is not a level of
/// worth, whatever the balance stands at). So a quiet move has a level once the balance already stands w above today's and the move does not give it back on its
/// own place; a taking has it where it brings the balance there and keeps it; and since the balance is measured against TODAY, what the other side took in
/// between is netted. A goal of a level holds for its root only: the producers ask the door again at each decision.
pub struct LevelsOfWorth<G: Game> { kit: Arc<Kit<G>>, keeps: Arc<super::line::TakesAUnitAndKeepsIt>, worths_of_kinds: Arc<Vec<f64>>, top: f64, levels: Vec<f64> }

impl<G: Game + Placed + 'static> LevelsOfWorth<G> where Kit<G>: Send + Sync {
    pub fn new(kit: &Arc<Kit<G>>) -> Self {
        let mut levels: Vec<f64> = match &kit.worth { Some(t) => t.values().map(|w| *w as f64).filter(|w| *w > 0.0).collect(), None => vec![1.0] };
        levels.sort_by(|a, b| b.total_cmp(a));
        levels.dedup();
        LevelsOfWorth { kit: kit.clone(), keeps: Arc::new(super::line::TakesAUnitAndKeepsIt::by_worth(kit.worth.clone())), worths_of_kinds: Arc::new(kind_worths(kit)), top: top_worth(kit), levels }
    }
    /// THE KIND KEPT OF `LEVEL_SETS`, its why-not there (plan 88 stage S13; ledger row 160): EVERY WHOLE MULTIPLE OF THE LEAST WORTH UP TO THE GREATEST WORTH of a kind of unit (by
    /// the given table 1, 2, ... 9), so a gain that falls between two worths of units is proven at what it is (a unit of 3 for one of 1 is 2, a unit of 5 for
    /// one of 3 is 2, a unit of 5 for one of 1 is 4), where `new` rounds it down to the worth below. Read lowest first, a first move is read at a level only
    /// where it holds the one below, so the added levels are read only for first moves that already gain.
    pub fn every_point(kit: &Arc<Kit<G>>) -> Self {
        let mut x = Self::new(kit);
        let least = least_worth(kit);
        if let (Some(most), true) = (x.levels.first().copied(), least.is_finite() && least > 0.0) {
            let n = (most / least).round() as u32;
            x.levels = (1..=n).rev().map(|i| i as f64 * least).collect();
        }
        x
    }
    /// The stakes of the levels below the won end, in falling order.
    pub fn worths(&self) -> &[f64] { &self.levels }
}

impl<G: Game + Placed + 'static> Levels<G> for LevelsOfWorth<G> where Kit<G>: Send + Sync {
    fn name(&self) -> &'static str { "levels of worth" }
    fn of(&self, _g: &G, root: &G::State, side: Role) -> Vec<Level<G>> {
        let today = balance_by(&self.worths_of_kinds, &self.kit.game, root, side);
        let k = self.kit.clone();
        let mut out = vec![Level { stake: self.top, goal: Box::new(move |q: &G::State, x: &G::Move| k.game.outcome(&k.game.apply(q, x)).is_some_and(|o| won(&o, side))) as cs_workspace::Goal<G> }];
        for &w in &self.levels {
            let (k, keeps, worths, at_least) = (self.kit.clone(), self.keeps.clone(), self.worths_of_kinds.clone(), today + w);
            out.push(Level { stake: w, goal: Box::new(move |q: &G::State, x: &G::Move| {
                let g = &k.game;
                let after = g.apply(q, x);
                if let Some(o) = g.outcome(&after) { return won(&o, side); }
                // the exchange can only take from the balance, so it is read only where the balance after the move reaches the level
                let b = balance_by(&worths, g, &after, side);
                b >= at_least && b - keeps.won_back(&k, q, x, &after) as f64 >= at_least
            }) });
        }
        out
    }
}
/// A worth above all the units of the start position together, the `top` of the kind of stake used (`ByBalanceAndEnd`): 1 plus the sum of the worths of every
/// unit of the initial position by the kit's table (`worth_of`).
pub fn top_worth<G: Game + Placed>(kit: &Kit<G>) -> f64 {
    let names = kit.game.kind_names();
    1.0 + kit.game.cells(&kit.game.initial()).into_iter().map(|(_, kind, _)| worth_of(kit, &names, kind as usize)).sum::<f64>()
}
/// The worth of `side`'s most valuable unit on the board at `s`, by the kit's table (`worth_of`), the leader (the kit's `leader` kind) left out: it has no worth;
/// 0 where the side has no other unit. Handed to the kind used of `UNREAD` as the greatest worth the other side could take from `side` (plan 88, the repair of the
/// unread column), in the unit of the stakes of the kind used of `STAKES` (points of worth).
pub fn top_unit_worth<G: Game + Placed>(kit: &Kit<G>, s: &G::State, side: Role) -> f64 {
    let names = kit.game.kind_names();
    let leader = kit.leader.and_then(|l| names.iter().position(|n| n == l.text()));
    kit.game.cells(s).into_iter().filter(|(o, k, _)| *o == side && Some(*k as usize) != leader).map(|(_, k, _)| worth_of(kit, &names, k as usize)).fold(0.0, f64::max)
}

/// THE ASSEMBLY. The producers by `kinds.threats` (`THREATS`): THE KIND USED (plan 88 stage S8), by levels of worth: for each side a producer of its own lines at
/// the root by levels (`ByOrderByLevels`, goal `GOAL_LEVEL`, in its own decision only), then for each side a producer of its lines after each move of the deciding
/// side by levels (`AfterEachMoveByLevels`, goal `GOAL_LEVEL_AFTER`; the one of the deciding side posts nothing), both handed one `LevelsOfWorth` over the kit,
/// then for each side a producer of ends (in its own decision only); the near goal `kinds.goal` is not read there. THE KINDS KEPT: two producers by order (one
/// for each side, in their own decisions only where the kind says so) whose goal is the near goal of `kinds.goal`, two producers of ends, and where the kind reads
/// after each move (plan 88 stage S2b) two producers after each move (one for each side, the same near goal, made last so that the producers at the root are
/// stepped first in each round). The calculator `Both` routing each item to the calculator of its kind (an item found under a move is asked of none); the facts
/// and the estimate handed in, the stake of `kinds.stake` (asked only for an item whose producer set no stake), no senses, the clock `EvenShare`, the aim `ToWin`,
/// and what an unread column holds by `kinds.unread` (plan 88, the repair of the unread column: the kind used is handed `top_unit_worth`). `goals`: the kit the
/// goal doors, the levels, the stake and the unread kind read the game through.
pub fn parts<'a, G: Game + Placed + 'static>(goals: &Arc<Kit<G>>, facts: &'a dyn Facts<G>, estimate: &'a dyn Estimate<G>, l: &WsLimits, kinds: &Kinds) -> Parts<'a, G> where Kit<G>: Send + Sync {
    let (stake, goal) = (kinds.stake.as_str(), kinds.goal.as_str());
    let goal_name: &str = if goal == GOAL_TAKES { GOAL_TAKES } else { GOAL_KEEPS };
    let after_name: &str = if goal == GOAL_TAKES { GOAL_TAKES_AFTER } else { GOAL_KEEPS_AFTER };
    let threats = THREATS.iter().position(|x| *x == kinds.threats).unwrap_or_else(|| panic!("no kind of where the threats are looked for `{}`", kinds.threats));
    let k = goals.clone();
    let by_balance: Box<dyn Fn(&G::State, Role) -> f64 + 'a> = Box::new(move |s, side| balance(&k, s, side));
    let how: Box<dyn cs_workspace::Stake<G> + 'a> = match stake {
        x if x == STAKES[0] => Box::new(cs_workspace::stake::ByBalanceAndEnd { balance: by_balance, top: top_worth(goals) }),
        x if x == STAKES[1] => Box::new(cs_workspace::stake::ByBalance { balance: by_balance }),
        x if x == STAKES[2] => Box::new(cs_workspace::stake::ByEstimate),
        _ => panic!("no kind of stake `{stake}`"),
    };
    let k = goals.clone();
    let unread: Box<dyn Unread<G> + 'a> = match kinds.unread.as_str() {
        // where the producers read by levels of worth (the kind used of `THREATS`) the worst that an unread column could hold is the top level, the won end
        // (`top_worth`): a bound below it let a decision separate with a won end of the other side still unread (found by the builder of plan 88 stage S9)
        x if (x == UNREAD[0] || x == UNREAD[2]) && kinds.threats == THREATS[0] => { let top = top_worth(goals); Box::new(WorstUnread::<G> { worst: Box::new(move |_g: &G, _s: &G::State, _side: Role| top), at_the_clock: x == UNREAD[2] }) }
        x if x == UNREAD[0] || x == UNREAD[2] => Box::new(WorstUnread::<G> { worst: Box::new(move |_g: &G, s: &G::State, side: Role| top_unit_worth(&k, s, side)), at_the_clock: x == UNREAD[2] }),
        x if x == UNREAD[1] => Box::new(NothingUnread),
        x => panic!("no kind of what an unread column holds `{x}`"),
    };
    let mut routes: Vec<(Vec<&'static str>, Box<dyn Calculator<G> + 'a>)> = vec![];
    routes.push((vec![BY_ORDER_FIRST, BY_ORDER_SECOND], Box::new(ByOrderCalculator::new(near_goal(goals, goal), l))));
    routes.push((vec![ENDS_FIRST, ENDS_SECOND], Box::new(EndsCalculator::new(GOAL_SHARED, l))));
    let mut producers: Vec<Box<dyn Producer<G> + 'a>> = vec![];
    if threats == 0 {
        // the kind used (see `THREATS`): every line read by levels of worth, each item with the stake of its level; the levels made once for the parts
        let levels: Arc<dyn Levels<G> + 'a> = Arc::new(match kinds.level_set.as_str() { x if x == LEVEL_SETS[0] => LevelsOfWorth::new(goals), x if x == LEVEL_SETS[1] => LevelsOfWorth::every_point(goals), x => panic!("no kind of the set of levels `{x}`") });
        let lowest = match kinds.level_order.as_str() { x if x == LEVEL_ORDERS[0] => true, x if x == LEVEL_ORDERS[1] => false, x => panic!("no kind of the order of the levels `{x}`") };
        let at_root = |name: &'static str, side: Role| { let p = ByOrderByLevels::new(name, GOAL_LEVEL, levels.clone(), side, l); if lowest { p } else { p.highest_first() } };
        let after = |name: &'static str, side: Role| { let p = AfterEachMoveByLevels::new(name, GOAL_LEVEL_AFTER, levels.clone(), side, l); if lowest { p } else { p.highest_first() } };
        producers.push(Box::new(InItsOwnDecision::new(at_root(LEVELS_FIRST, 0), 0)));
        producers.push(Box::new(InItsOwnDecision::new(at_root(LEVELS_SECOND, 1), 1)));
        producers.push(Box::new(after(LEVELS_AFTER_FIRST, 0)));
        producers.push(Box::new(after(LEVELS_AFTER_SECOND, 1)));
        producers.push(Box::new(InItsOwnDecision::new(EndsProducer::new(ENDS_FIRST, GOAL_WON, GOAL_SHARED, 0, l), 0)));
        producers.push(Box::new(InItsOwnDecision::new(EndsProducer::new(ENDS_SECOND, GOAL_WON, GOAL_SHARED, 1, l), 1)));
    } else {
        // the kinds kept: "after each move, one move deep", "after each move", "at the root and after each move", "at the root"
        let (own_decision_only, after_each) = (threats == 1 || threats == 2, threats <= 3);
        if own_decision_only {
            producers.push(Box::new(InItsOwnDecision::new(ByOrderProducer::new(BY_ORDER_FIRST, goal_name, near_goal(goals, goal), 0, l), 0)));
            producers.push(Box::new(InItsOwnDecision::new(ByOrderProducer::new(BY_ORDER_SECOND, goal_name, near_goal(goals, goal), 1, l), 1)));
        } else {
            producers.push(Box::new(ByOrderProducer::new(BY_ORDER_FIRST, goal_name, near_goal(goals, goal), 0, l)));
            producers.push(Box::new(ByOrderProducer::new(BY_ORDER_SECOND, goal_name, near_goal(goals, goal), 1, l)));
        }
        producers.push(Box::new(EndsProducer::new(ENDS_FIRST, GOAL_WON, GOAL_SHARED, 0, l)));
        producers.push(Box::new(EndsProducer::new(ENDS_SECOND, GOAL_WON, GOAL_SHARED, 1, l)));
        if after_each {
            // "after each move, one move deep" reads under each move the other side's lines of one move only (see `THREATS`)
            let deep = WsLimits { line_moves: if threats == 1 { 1 } else { l.line_moves }, ..*l };
            producers.push(Box::new(AfterEachMove::new(AFTER_FIRST, after_name, near_goal(goals, goal), 0, &deep)));
            producers.push(Box::new(AfterEachMove::new(AFTER_SECOND, after_name, near_goal(goals, goal), 1, &deep)));
        }
    }
    Parts {
        producers,
        calculator: Box::new(Both { routes }),
        facts,
        estimate,
        stake: how,
        senses: vec![],
        clock: Box::new(EvenShare::new(l)),
        aim: Box::new(ToWin),
        unread,
    }
}

/// THE KIND `SpaceMover` OF THE BONE `Mover`: at each position, `cs_workspace::decide` for the side to move over `parts`, with `Time { left: space_left, spent: 0,
/// played: the choices this seat made before }`. The parts are made afresh for each choice, of the mover's `kinds` (the default kinds unless `with_kinds` set
/// others; plan 88, the repair of the unread column). The goal doors read the game through a kit of the mover's own (made once by `make`), for the door of a goal
/// must own what it reads; the facts are read through the kit the seat is given.
/// WHAT ITS DECISIONS READ (plan 88 stage S16; Kaveh 2026-12-17: the engine is measured at a fixed, small number of positions a decision): `read` counts, over
/// every choice of every seat of this mover, the decisions, the positions they read (`Decision::spent`) and the decisions the clock stopped (`Stop::TimeRisk`);
/// `read_counts` hands them back. A decision's share of positions is `left` over the working space's `moves_to_go`, the same at every move.
pub struct SpaceMover<G: Game> { pub model: Arc<SpaceModel>, pub kept: Arc<KeptFacts>, pub source: Arc<dyn GoalSource<G>>, goals: Arc<Kit<G>>, ws: WsLimits, left: u64, kinds: Kinds, read: Arc<[std::sync::atomic::AtomicU64; 3]> }

impl<G: Game + Placed + 'static> SpaceMover<G> where Kit<G>: Send + Sync {
    /// Err where a fact column of the model is not among the kept facts, or a far column of it is not a goal of `source`.
    pub fn new(model: Arc<SpaceModel>, kept: Arc<KeptFacts>, source: Arc<dyn GoalSource<G>>, make: &MakeKit<G>, ws: WsLimits, l: &Limits) -> Result<Self, String> {
        column_map(&model, &kept)?;
        far_map(&model, &*source)?;
        Ok(SpaceMover { model, kept, source, goals: Arc::new(make()), ws, left: l.space_left, kinds: Kinds::default(), read: Arc::new([0, 0, 0].map(std::sync::atomic::AtomicU64::new)) })
    }
    /// The same mover, its decisions assembled of `kinds`.
    pub fn with_kinds(self, kinds: Kinds) -> Self { SpaceMover { kinds, ..self } }
    /// The decisions made so far, the positions they read, and the decisions the clock stopped (see the head).
    pub fn read_counts(&self) -> (u64, u64, u64) { let o = std::sync::atomic::Ordering::Relaxed; (self.read[0].load(o), self.read[1].load(o), self.read[2].load(o)) }
    /// The positions one decision may read before the clock weighs in: `left` over `moves_to_go`.
    pub fn share(&self) -> u64 { self.left / (self.ws.moves_to_go.max(1) as u64) }
}

impl<G: Game + Placed + 'static> Mover<G> for SpaceMover<G> where Kit<G>: Send + Sync {
    fn name(&self) -> String { format!("the working space's decision over an estimate of {} columns", self.model.width()) }
    fn seat<'k>(&'k self, kit: &'k Kit<G>) -> Box<dyn Seat<G> + 'k> { Box::new(SpaceSeat { mover: self, marks: Marks::new(kit, &self.kept), played: Cell::new(0) }) }
}

struct SpaceSeat<'k, G: Game> { mover: &'k SpaceMover<G>, marks: Marks<'k, G>, played: Cell<u32> }

impl<G: Game + Placed + 'static> Seat<G> for SpaceSeat<'_, G> where Kit<G>: Send + Sync {
    fn choose(&self, state: &G::State, moves: &[G::Move], _salt: u64) -> usize {
        let m = self.mover;
        // the columns were matched when the mover was made
        let Ok(est) = SpaceEstimate::new(m.model.clone(), &self.marks, &*m.source) else { return 0 };
        let facts = SpaceFacts { marks: &self.marks };
        let first = estimate_of(&est, &m.goals, &m.kinds);
        let mut p = parts(&m.goals, &facts, &*first, &m.ws, &m.kinds);
        let g = &self.marks.kit.game;
        let time = Time { left: m.left, spent: 0, played: self.played.get() };
        self.played.set(self.played.get() + 1);
        let d = decide(g, state, g.turn(state), &mut p, &time, &m.ws);
        let o = std::sync::atomic::Ordering::Relaxed;
        m.read[0].fetch_add(1, o);
        m.read[1].fetch_add(d.spent, o);
        if d.stop == cs_workspace::Stop::TimeRisk { m.read[2].fetch_add(1, o); }
        moves.iter().position(|x| *x == d.played).unwrap_or(0)
    }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the loop

/// `f(i, kit)` for i in 0..n on `threads` threads, each with its own kit (the way the cycle's harnesses spread work); the results in the order of i.
fn spread_over<G: Game, T: Send>(make: &MakeKit<G>, n: usize, threads: usize, f: impl Fn(usize, &Arc<Kit<G>>) -> T + Sync) -> Vec<T> {
    spread_with(n, threads, || Arc::new(make()), f)
}

/// `f(i, own)` for i in 0..n on `threads` threads, each thread with its own `own()` made once when it starts; the results in the order of i. What `spread_over`
/// does with a kit as each thread's own (plan 88 stage S17: also the finder's fits, whose threads need nothing of their own).
fn spread_with<S, T: Send>(n: usize, threads: usize, own: impl Fn() -> S + Sync, f: impl Fn(usize, &S) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut out: Vec<(usize, T)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads.clamp(1, n.max(1))).map(|_| sc.spawn(|| {
            let k = own();
            let mut v = vec![];
            loop { let i = next.fetch_add(1, Ordering::Relaxed); if i >= n { break; } v.push((i, f(i, &k))); }
            v
        })).collect();
        hs.into_iter().flat_map(|h| h.join().expect("a worker of the working space's loop")).collect()
    });
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

fn how_word(h: How) -> &'static str { match h { How::Calculated => "calculated", How::Estimated => "estimated", How::NotAsked => "not asked" } }
fn how_of(w: &str) -> How { match w { "calculated" => How::Calculated, "estimated" => How::Estimated, _ => How::NotAsked } }
const STOP_WORDS: [&str; 4] = ["one move", "separated", "nothing left", "time"];
fn stop_index(s: Stop) -> usize { match s { Stop::OneMove => 0, Stop::Separated => 1, Stop::NothingLeft => 2, Stop::TimeRisk => 3 } }
fn stop_word(s: Stop) -> &'static str { STOP_WORDS[stop_index(s)] }

/// The line of the log for one decision (see `play`). `finished` (plan 88 stage S2c): the finished table (`finish`) and its cells after the settling (`settle`),
/// row for row: the items logged are the finished table's (each marked `finished` where the finishing added it), and so is the list `settled`; the lists taken
/// against us and for us, the move chosen, the stop, the positions spent, the ranges and the spreads are the decision's own. `far`: the names of the far goals,
/// and their levels (plan 88 stage S2b: the value at the position, and for each legal move in the game's order, the order of the table's columns, the value
/// after it). `first` (plan 88 stage S19): the name of the kind of `FIRSTS` in force, the least worth it reads (`least_of`) and, where that kind reads the
/// calculated balance, the `CalculatedFirst` the decision was made by; each column logs `calculated`, the calculated balance of its move with the list the
/// decision read for its low (the list taken against us, as logged), 0 where the kind is the estimate alone.
#[allow(clippy::too_many_arguments)]
fn decision_line<G: Game + Placed + StateText>(g: &G, gi: usize, d: &Decision<G>, dd: &cs_workspace::Decision<G>, finished: (&Table<G>, &[Vec<Answer>]), at: &At<G>, facts: &[String], far: (&[String], &FarLevels), first: (&str, f64, Option<&CalculatedFirst<G>>)) -> String {
    let s = &d.state;
    let deciding = g.turn(s);
    let t = &dd.table;
    let (first_name, least, calculator) = first;
    let (ft, settled) = finished;
    let names: Vec<String> = t.moves.iter().map(|m| g.move_name(s, m)).collect();
    // the items of the decision keep their ids in the finished table; an item the finishing added has an id past them
    let items: Vec<Value> = ft.items.iter().map(|it| json!({
        "id": it.id, "side": if it.side == deciding { "ours" } else { "theirs" }, "goal": it.goal, "from": it.from,
        "under": it.under.as_ref().map(|u| g.move_name(s, u)),
        "line": line_names(g, s, it).split(' ').filter(|x| !x.is_empty()).collect::<Vec<_>>(), "stake": it.stake, "soon": it.soon,
        "finished": it.id as usize >= t.items.len(),
    })).collect();
    let columns: Vec<Value> = (0..t.moves.len()).map(|j| {
        let entry = |id: u32, st: &Standing, chance: f64, how: How| json!({ "item": id, "goal": st.goal, "ours": st.ours, "chance": chance, "how": how_word(how) });
        let list = |against: bool| -> Vec<Value> { standing_rows(t, deciding, j, against).into_iter().map(|(i, st)| entry(t.items[i].id, &st, st.chance, st.how)).collect() };
        // the list SETTLED: the items of the FINISHED table that take part in the column (the decision's, and those the finishing added), each with the chance of
        // its cell after the settling (an unanswered cell taken against us)
        let settled_list: Vec<Value> = standing_rows(ft, deciding, j, true).into_iter().map(|(i, st)| { let a = &settled[i][j]; entry(ft.items[i].id, &st, chance(a, st.ours, true), a.how) }).collect();
        let range: Vec<f64> = dd.ranges.get(j).map(|r| vec![r.low, r.high]).unwrap_or_default();
        let spread: Vec<f64> = dd.spreads.get(j).map(|w| vec![w.win, w.draw, w.loss]).unwrap_or_default();
        let holds: Vec<u16> = at.moves.iter().position(|m| *m == t.moves[j]).map(|i| at.marks[i].clone()).unwrap_or_default();
        let after = after_of(g, s, &t.moves[j]);
        let far_after: &[f64] = far.1.after.get(j).map(|v| v.as_slice()).unwrap_or(&[]);
        // the calculated balance of the move as the decision read it (plan 88 stage S19): the list taken against us, the one behind the column's low
        let calculated = calculator.map_or(0.0, |c| c.calculated(g, s, deciding, &t.moves[j], &cs_workspace::table::standing(t, deciding, j, true)));
        json!({ "move": names[j], "after": after.text, "over": after.over.map(class_word), "range": range, "spread": spread, "against": list(true), "for": list(false), "settled": settled_list, "holds": holds, "far_after": far_after, "calculated": calculated })
    }).collect();
    json!({
        "game": gi, "ply": d.ply, "position": g.state_text(s), "moves": names, "chosen": g.move_name(s, &dd.played), "stop": stop_word(dd.stop),
        "spent": dd.spent, "facts": facts, "far": far.0, "far_before": far.1.before, "first": first_name, "least": least, "items": items, "columns": columns,
    }).to_string()
}

/// What the settling of decisions' tables did (see `play`): the cells asked again; those it answered, by whose item it is and by the answer (1 the item comes
/// true under the move, 0 it does not); those it still could not answer; the positions it read.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SettleCount { pub asked: usize, pub ours_true: usize, pub ours_false: usize, pub theirs_true: usize, pub theirs_false: usize, pub unknown: usize, pub positions: u64 }
impl SettleCount {
    fn add(&mut self, o: &SettleCount) {
        self.asked += o.asked; self.ours_true += o.ours_true; self.ours_false += o.ours_false; self.theirs_true += o.theirs_true; self.theirs_false += o.theirs_false;
        self.unknown += o.unknown; self.positions += o.positions;
    }
    pub fn settled(&self) -> usize { self.ours_true + self.ours_false + self.theirs_true + self.theirs_false }
}

/// SETTLE one decision's table (plan 88 stage S1; SYSTEM_SPEC 11, the blocks on the working space; see `play`): every cell that takes part and is not answered
/// for good is asked of the calculator again with `allowance` positions, in table order (rows, then columns); a cell it answers takes its answer, the positions
/// of both askings summed; a cell it still cannot answer keeps what it held. The deciding side is the side to move at `s`. Hands back the cells and the counts;
/// the table itself (the decision's) is not touched.
pub fn settle<G: Game, C: Calculator<G> + ?Sized>(g: &G, s: &G::State, t: &Table<G>, calc: &mut C, allowance: u64) -> (Vec<Vec<Answer>>, SettleCount) {
    let deciding = g.turn(s);
    let mut cells = t.cells.clone();
    let mut c = SettleCount::default();
    for (i, item) in t.items.iter().enumerate() {
        for (j, m) in t.moves.iter().enumerate() {
            let a = t.cells[i][j];
            if !takes_part(&a) || answered(&a) { continue; }
            c.asked += 1;
            let got = calc.ask(g, s, item, m, allowance);
            c.positions += got.spent;
            if !answered(&got) { c.unknown += 1; continue; }
            cells[i][j] = Answer { spent: a.spent.saturating_add(got.spent), ..got };
            match (item.side == deciding, got.low > 0.5) {
                (true, true) => c.ours_true += 1,
                (true, false) => c.ours_false += 1,
                (false, true) => c.theirs_true += 1,
                (false, false) => c.theirs_false += 1,
            }
        }
    }
    (cells, c)
}

/// What THE FINISHING of the producers did (plan 88 stage S2c; see `finish`): the steps taken, the items the producers posted, those added to the table (the rest
/// were the same as one held, or came past the cap of the table: `capped` those posted when the table held the cap), of them those found under a first move, and
/// of those the ones whose line holds two moves (a line of order 1 or more); the positions read; the decisions cut by the limit with a producer not done; the
/// finished tables at the cap.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FinishCount { pub steps: usize, pub posted: usize, pub added: usize, pub capped: usize, pub under: usize, pub under_two: usize, pub positions: u64, pub cut: usize, pub full: usize }
impl FinishCount {
    fn add(&mut self, o: &FinishCount) {
        self.steps += o.steps; self.posted += o.posted; self.added += o.added; self.capped += o.capped; self.under += o.under; self.under_two += o.under_two;
        self.positions += o.positions; self.cut += o.cut; self.full += o.full;
    }
}

/// THE FINISHING OF THE PRODUCERS (plan 88 stage S2c; SYSTEM_SPEC 11, the blocks on the working space; ledger row 147). In the learning there is no clock: after a
/// decision is made (its table `t`, its parts `parts` as `cs_workspace::decide` left them: it takes `&mut Parts`, so the producers keep where they stopped), every
/// producer that is not done is stepped on, in turns as the controller steps them (each once a turn, in the parts' order, with at most
/// `ws.producer_step` positions), until it is done or `limit` positions are spent by the finishing; a step that reads nothing and adds nothing is taken as done, as
/// the controller takes it. What a step posts is added to a COPY of `t` as the controller adds it (`table::add`, with the cap and the calculator's `asks`) and
/// filled by the controller's own function (`cs_workspace::fill`: the stake through the door `Stake`, the facts through the door `Facts`); then the copy is
/// ordered by stake (`table::order`), as the controller orders after a round. The items of `t` keep their ids; an added item gets the next. The deciding side is the
/// side to move at `s`. A producer the decision never started (a position with one legal move) has nothing to find and is done at once. Hands back the finished
/// table and the counts; `t` is not touched.
pub fn finish<G: Game>(g: &G, s: &G::State, t: &Table<G>, parts: &mut Parts<G>, limit: u64, ws: &WsLimits) -> (Table<G>, FinishCount) {
    let deciding = g.turn(s);
    let mut t = t.clone();
    let mut c = FinishCount::default();
    let now = parts.facts.of(g, s, deciding);
    let mut done = vec![false; parts.producers.len()];
    while done.iter().any(|d| !d) {
        if c.positions >= limit { c.cut = 1; break; }
        for i in 0..parts.producers.len() {
            if done[i] { continue; }
            let left = limit.saturating_sub(c.positions);
            if left == 0 { break; }
            let step = parts.producers[i].step(g, s, left.min(ws.producer_step));
            c.steps += 1;
            c.positions = c.positions.saturating_add(step.spent);
            c.posted += step.items.len();
            let spent = step.spent;
            let mut added = 0usize;
            for item in step.items {
                let (under, two) = (item.under.is_some(), item.line.len() >= 2);
                match cs_workspace::table::add(g, s, &mut t, item, &*parts.calculator, ws) {
                    Some(r) => {
                        added += 1;
                        if under { c.under += 1; if two { c.under_two += 1; } }
                        cs_workspace::fill(g, s, deciding, parts, &mut t.items[r], &now);
                    }
                    None if t.items.len() >= ws.items => c.capped += 1,
                    None => {}
                }
            }
            c.added += added;
            done[i] = step.done || (spent == 0 && added == 0);
        }
    }
    cs_workspace::table::order(&mut t);
    if t.items.len() >= ws.items { c.full = 1; }
    (t, c)
}

/// What `play` counted. `settle` and `settle_seconds` are the settling's, apart from the decisions' own. Plan 88 stage S2b: `posted` the items the producers
/// posted (those not in the tables were the same as one held, or came past the cap `items` of the working space's limits), `under` the items in the tables found
/// under a first move, `full` the decisions whose table reached the cap. Plan 88 stage S2c: `finish` and `finish_seconds` are the finishing's (`finish`), apart from
/// the decisions' own; `columns` the columns of the decisions' tables; `cols_two` the columns with at least one item found under their move whose line holds two
/// moves, in the decisions' tables and in the finished tables; `under_two` such items in the decisions' tables.
#[derive(Debug, Default, Clone, Copy)]
pub struct PlayCount { pub games: usize, pub decisions: usize, pub positions: u64, pub items: usize, pub stops: [usize; 4], pub seconds: f64, pub decision_seconds: f64, pub settle: SettleCount, pub settle_seconds: f64, pub posted: usize, pub under: usize, pub full: usize, pub finish: FinishCount, pub finish_seconds: f64, pub columns: usize, pub cols_two: [usize; 2], pub under_two: usize }

/// One decision of `play`, as a thread hands it back.
struct Played { game: usize, line: String, spent: u64, stop: Stop, items: usize, posted: usize, under: usize, seconds: f64, settle: SettleCount, settle_seconds: f64, finish: FinishCount, finish_seconds: f64, columns: usize, cols_two: [usize; 2], under_two: usize }

/// The columns of a table with at least one item found under their move whose line holds two moves (plan 88 stage S2c: a line of order 1 or more).
fn columns_under_two<G: Game>(t: &Table<G>) -> usize { t.moves.iter().filter(|m| t.items.iter().any(|it| it.under.as_ref() == Some(*m) && it.line.len() >= 2)).count() }

/// STAGE PLAY. For the first `games` games of the corpus, at EVERY position of the game in the order of play (both sides), `cs_workspace::decide` for the side to move over `parts` with the estimate
/// of `model`, `Time { left: l.space_left, spent: 0, played: the ply over the count of sides }`. THEN THE SETTLING (plan 88 stage S1): with the decision made
/// and nothing of it changed, every cell of its table that takes part and is not answered for good is asked again of the same calculator with
/// `l.space_settle` positions (`settle`). PLAN 88 stage S2c: between the two, THE FINISHING (`finish`, at most `l.space_finish` positions a decision): the
/// decision's producers stepped on until done, what they post added to a copy of the table; the settling then asks the cells of that FINISHED table, and the items
/// and the list `settled` logged are its own, while the rest of the line is the decision's. One line of JSON a decision is written to `log`: the game (its number in the corpus) and the ply, the position as the
/// corpus words it, the legal moves by name, the move chosen, why it stopped, the positions spent (the decision's), the kept facts' texts, the items (side ours
/// or theirs, goal, producer, line by move names, stake) and for every column its move, the position after it as the corpus words it and the class of the
/// outcome for the mover where the game is over there (`over`, else null), its range, its spread, its standing lists taken against us, for us, and settled,
/// and the kept facts (by index) that mark that move. PLAN 88 stage S2: the names of the far goals of `source` once a decision (`far`); stage S2b: their values
/// at the position once a decision (`far_before`) and, for every column, their values at the position after its move (`far_after`) (`far_levels`), whatever far
/// columns the model has and however it reads them, so that either kind of `FarReading` is fitted from one log; for an item, the move it was found under (`under`,
/// null for one found at the position). PLAN 88 stage S19 (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games", piece 3
/// (a)): for every column the calculated balance of its move as the decision read it (`calculated`: `CalculatedFirst::calculated` with the list taken against
/// us, the list logged as `against`; 0 where `kinds.first` is the estimate alone), and once a decision the kind of `FIRSTS` in force (`first`) and the least
/// worth it reads (`least`, `least_of`), so that the order the engine puts the moves in is read from the log (`LogRows::given_up_by_engine`). The decisions run on `threads`
/// threads, each with its own kit, the parts and the marks made afresh for each; the lines in the order of the games and plies.
#[allow(clippy::too_many_arguments)]
pub fn play<G>(corpus: &Corpus<G>, make: &MakeKit<G>, kept: &KeptFacts, source: &dyn GoalSource<G>, model: &Arc<SpaceModel>, games: usize, log: &Path, l: &Limits, ws: &WsLimits, kinds: &Kinds, threads: usize, tag: &str) -> Result<PlayCount, String>
where G: Game + Placed + StateText + 'static, Kit<G>: Send + Sync, G::State: Send + Sync, G::Move: Send + Sync {
    let t0 = Instant::now();
    column_map(model, kept)?;
    far_map(model, source)?;
    let far_names = source.goals();
    let n = games.min(corpus.games.len());
    // EVERY position of the game in the order of play, for both sides (Kaveh 2026-12-16: a sequence is gone over from its start, not sampled)
    let ids: Vec<(usize, usize)> = (0..n).flat_map(|gi| (corpus.games[gi].from..corpus.games[gi].to).map(move |di| (gi, di))).collect();
    let played: Vec<Played> = spread_over(make, ids.len(), threads, |i, kit| {
        let (gi, di) = ids[i];
        let d = &corpus.decisions[di];
        let marks = Marks::new(kit.as_ref(), kept);
        let est = SpaceEstimate::new(model.clone(), &marks, source).expect("the columns were matched before the threads");
        let facts = SpaceFacts { marks: &marks };
        let g = &kit.game;
        let sides = g.roles().len().max(1) as u32;
        let t = Instant::now();
        let first = estimate_of(&est, kit, kinds);
        let mut p = parts(kit, &facts, &*first, ws, kinds);
        let time = Time { left: l.space_left, spent: 0, played: d.ply / sides };
        let dd = decide(g, &d.state, g.turn(&d.state), &mut p, &time, ws);
        let seconds = t.elapsed().as_secs_f64();
        // THE FINISHING (plan 88 stage S2c), after the decision and apart from it: the decision's own producers stepped on until done or the limit spent
        let t = Instant::now();
        let (finished, fc) = finish(g, &d.state, &dd.table, &mut p, l.space_finish, ws);
        let finish_seconds = t.elapsed().as_secs_f64();
        // the settling of the finished table, after the decision and apart from it: the calculator of the decision's own parts, which keeps what it read
        let t = Instant::now();
        let (settled, sc) = settle(g, &d.state, &finished, &mut *p.calculator, l.space_settle);
        let settle_seconds = t.elapsed().as_secs_f64();
        let at = marks.at(&d.state);
        let far = est.far_of(&d.state);
        let posted = dd.trace.iter().map(|x| if let Did::Produced { items, .. } = x { *items } else { 0 }).sum();
        let under = dd.table.items.iter().filter(|x| x.under.is_some()).count();
        let under_two = dd.table.items.iter().filter(|x| x.under.is_some() && x.line.len() >= 2).count();
        let cols_two = [columns_under_two(&dd.table), columns_under_two(&finished)];
        // what comes first, as the decision read it (plan 88 stage S19): the kind's name, the least worth, and the calculated balance where the kind reads it
        let calculator = sooner_of(&kinds.first).map(|sooner| CalculatedFirst::new(&est, kit, sooner));
        let first_of = (kinds.first.as_str(), least_of(kit), calculator.as_ref());
        Played { game: gi, line: decision_line(g, gi, d, &dd, (&finished, &settled), &at, &kept.texts, (&far_names, &far), first_of), spent: dd.spent, stop: dd.stop, items: dd.table.items.len(), posted, under, seconds, settle: sc, settle_seconds, finish: fc, finish_seconds, columns: dd.table.moves.len(), cols_two, under_two }
    });
    let mut c = PlayCount::default();
    let mut text = String::new();
    let mut last_game = None;
    for x in &played {
        if last_game != Some(x.game) { c.games += 1; last_game = Some(x.game); }
        text.push_str(&x.line);
        text.push('\n');
        c.decisions += 1;
        c.positions += x.spent;
        c.items += x.items;
        c.posted += x.posted;
        c.under += x.under;
        if x.items >= ws.items { c.full += 1; }
        c.stops[stop_index(x.stop)] += 1;
        c.decision_seconds += x.seconds;
        c.settle.add(&x.settle);
        c.settle_seconds += x.settle_seconds;
        c.finish.add(&x.finish);
        c.finish_seconds += x.finish_seconds;
        c.columns += x.columns;
        c.under_two += x.under_two;
        for k in 0..2 { c.cols_two[k] += x.cols_two[k]; }
    }
    std::fs::write(log, text).map_err(|e| format!("{}: {e}", log.display()))?;
    c.seconds = t0.elapsed().as_secs_f64();
    let per = |x: f64| x / c.decisions.max(1) as f64;
    println!("OBS 88 {tag} play: {} games, {} decisions at every position of the games in the order of play; positions spent {} in all ({:.0} a decision); items in the tables {} in all ({:.1} a decision), of them {} found under a first move of ours ({:.1} a decision; where the threats are looked for: `{}`); items posted by the producers {} (the rest were the same as one held or came past the cap of {} items a table; {} decisions reached the cap); stopped: one move {}, separated {}, nothing left {}, time {}; {:.1} s wall on {threads} threads (the finishing and the settling included), {:.1} s of decisions summed over the threads ({:.2} s a decision); the far goals of the source `{}` logged for every column (the level before and after the move): {} goals, of them {} read by the estimate's far columns as `{}`; the log {}",
        c.games, c.decisions, c.positions, per(c.positions as f64), c.items, per(c.items as f64), c.under, per(c.under as f64), kinds.threats, c.posted, ws.items, c.full, c.stops[0], c.stops[1], c.stops[2], c.stops[3], c.seconds, c.decision_seconds, per(c.decision_seconds), source.name(), far_names.len(), model.far.len(), model.far_reading, log.display());
    let f = &c.finish;
    println!("OBS 88 {tag} finish: after each decision is logged, apart from it, every producer not done stepped on (at most {} positions a step, the producers in turn) until done or {} positions spent by the finishing of that decision: {} steps; {} items posted, {} added to the tables ({:.1} a decision; of the rest {} came when the table held the cap of {} items, {} were the same as one held; {} finished tables at the cap), of them {} found under a first move ({} with a line of two moves); {} positions read ({:.0} a decision) apart from the decisions' own {} ({:.0} a decision); {} decisions cut by the limit with a producer not done; the columns with an item found under their move whose line holds two moves: {} of {} in the decisions' tables ({} such items), {} of {} in the finished tables; {:.1} s summed over the threads ({:.2} s a decision), apart from the decisions' own {:.1} s",
        ws.producer_step, l.space_finish, f.steps, f.posted, f.added, per(f.added as f64), f.capped, ws.items, f.posted - f.added - f.capped, f.full, f.under, f.under_two, f.positions, per(f.positions as f64), c.positions, per(c.positions as f64), f.cut, c.cols_two[0], c.columns, c.under_two, c.cols_two[1], c.columns, c.finish_seconds, per(c.finish_seconds), c.decision_seconds);
    let s = &c.settle;
    println!("OBS 88 {tag} settle: after each decision and its finishing, apart from them, the cells of the FINISHED table that take part and were not answered for good asked again of the calculator with {} positions each: {} cells asked; settled {} (ours: {} true, {} false; theirs: {} true, {} false); still unknown {} (their chance in the list `settled` is the one taken against us); {} positions read ({:.0} a decision); {:.1} s summed over the threads ({:.2} s a decision), apart from the decisions' own {:.1} s",
        l.space_settle, s.asked, s.settled(), s.ours_true, s.ours_false, s.theirs_true, s.theirs_false, s.unknown, s.positions, per(s.positions as f64), c.settle_seconds, per(c.settle_seconds), c.decision_seconds);
    Ok(c)
}

/// One column of a logged decision, as `compare` and `fit` read it. `far_after`: the far goals' values at the position after its move, in the order of the
/// decision's `far` (plan 88 stage S2b). `calculated`: the calculated balance of its move as the decision read it (plan 88 stage S19; None in a log written
/// before, which the fit reads as before).
struct LoggedColumn { mv: String, after: After, lists: ColumnLists, holds: Vec<usize>, far_after: Vec<f64>, calculated: Option<f64> }
/// One logged decision, as `compare` and `fit` read it. `ours_first`: the first move of each item of ours of the decision's own table. `far`: the names of the far goals (a log written
/// before plan 88 stage S2 has none); `far_before`: their values at the position (plan 88 stage S2b). `first`, `least`: the kind of `FIRSTS` in force and the least
/// worth it reads (plan 88 stage S19; None in a log written before).
struct Logged { game: usize, ply: u32, position: String, moves: Vec<String>, chosen: String, stop: usize, facts: Vec<String>, far: Vec<String>, far_before: Vec<f64>, first: Option<String>, least: Option<f64>, ours_first: Vec<String>, columns: Vec<LoggedColumn> }

fn logged(line: &str, n: usize) -> Result<Logged, String> {
    let v: Value = serde_json::from_str(line).map_err(|e| format!("log line {n}: {e}"))?;
    let bad = |what: &str| format!("log line {n}: no {what}");
    let text = |x: &Value, what: &str| x.as_str().map(str::to_string).ok_or_else(|| bad(what));
    let texts = |x: &Value, what: &str| -> Result<Vec<String>, String> { x.as_array().ok_or_else(|| bad(what))?.iter().map(|y| text(y, what)).collect() };
    let items = v["items"].as_array().ok_or_else(|| bad("items"))?;
    // the first moves of the decision's own items of ours (plan 88 stage S2c: an item the finishing added is not the decision's; a log written before has none)
    let ours_first = items.iter().filter(|it| it["side"] == "ours" && !it["finished"].as_bool().unwrap_or(false)).filter_map(|it| it["line"].get(0).and_then(|x| x.as_str()).map(str::to_string)).collect();
    let list = |c: &Value, key: &str| -> Result<Vec<Standing>, String> {
        c[key].as_array().ok_or_else(|| bad(key))?.iter().map(|e| -> Result<Standing, String> { let item = e["item"].as_u64().and_then(|id| items.iter().find(|it| it["id"].as_u64() == Some(id))); Ok(Standing {
            goal: text(&e["goal"], "goal")?, ours: e["ours"].as_bool().ok_or_else(|| bad("ours"))?,
            stake: item.and_then(|it| it["stake"].as_f64()),
            // how soon (plan 88 stage S11): a log written before has none, read as one move
            soon: item.and_then(|it| it["soon"].as_u64()).unwrap_or(1) as u32,
            chance: e["chance"].as_f64().ok_or_else(|| bad("chance"))?, how: how_of(e["how"].as_str().unwrap_or("")),
        }) }).collect()
    };
    // the far goals (plan 88 stage S2): a log written before has none; their levels (stage S2b): a log with far goals written before has none and is refused
    let far = match &v["far"] { Value::Null => vec![], x => texts(x, "far")? };
    let numbers = |x: &Value, what: &str| -> Result<Vec<f64>, String> { x.as_array().ok_or_else(|| bad(what))?.iter().map(|y| y.as_f64().ok_or_else(|| bad(what))).collect() };
    let far_before = match &v["far_before"] { Value::Null if far.is_empty() => vec![], Value::Null => return Err(bad("far_before (a log written before plan 88 stage S2b)")), x => numbers(x, "far_before")? };
    if far_before.len() != far.len() { return Err(format!("log line {n}: {} values before for {} far goals", far_before.len(), far.len())); }
    let mut columns = vec![];
    for c in v["columns"].as_array().ok_or_else(|| bad("columns"))? {
        let holds = c["holds"].as_array().ok_or_else(|| bad("holds"))?.iter().map(|x| x.as_u64().map(|u| u as usize).ok_or_else(|| bad("holds"))).collect::<Result<Vec<_>, String>>()?;
        let over = match &c["over"] { Value::Null => None, x => Some(x.as_str().and_then(class_of_word).ok_or_else(|| bad("class of `over`"))?) };
        let mv = text(&c["move"], "move")?;
        let after = After { name: mv.clone(), text: text(&c["after"], "after (a log written before plan 88 stage S1)")?, over };
        let far_after: Vec<f64> = match &c["far_after"] { Value::Null if far.is_empty() => vec![], Value::Null => return Err(bad("far_after of a column (a log written before plan 88 stage S2b)")), x => numbers(x, "far_after of a column")? };
        if far_after.len() != far.len() { return Err(format!("log line {n}: the column `{mv}` has {} far values for {} far goals", far_after.len(), far.len())); }
        // the calculated balance (plan 88 stage S19): a log written before has none
        let calculated = match &c["calculated"] { Value::Null => None, x => Some(x.as_f64().ok_or_else(|| bad("calculated of a column as a number"))?) };
        columns.push(LoggedColumn { mv, after, lists: ColumnLists { against: list(c, "against")?, settled: list(c, "settled")? }, holds, far_after, calculated });
    }
    let stop = v["stop"].as_str().and_then(|w| STOP_WORDS.iter().position(|x| *x == w)).ok_or_else(|| bad("stop"))?;
    // what came first and the least worth (plan 88 stage S19): a log written before has neither
    let first = match &v["first"] { Value::Null => None, x => Some(text(x, "first as a name")?) };
    let least = match &v["least"] { Value::Null => None, x => Some(x.as_f64().ok_or_else(|| bad("least as a number"))?) };
    Ok(Logged {
        game: v["game"].as_u64().ok_or_else(|| bad("game"))? as usize, ply: v["ply"].as_u64().ok_or_else(|| bad("ply"))? as u32,
        position: text(&v["position"], "position")?, moves: texts(&v["moves"], "moves")?, chosen: text(&v["chosen"], "chosen")?, stop,
        facts: texts(&v["facts"], "facts")?, far, far_before, first, least, ours_first, columns,
    })
}

fn read_log(path: &Path) -> Result<Vec<Logged>, String> { read_log_text(path).map(|x| x.1) }
/// The text of a log and its decisions (plan 88 stage S19: `LogRows` keeps the hash of the text, the key the gate's measure of a far goal rests on).
fn read_log_text(path: &Path) -> Result<(String, Vec<Logged>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let logged = text.lines().enumerate().filter(|(_, l)| !l.is_empty()).map(|(i, l)| logged(l, i + 1)).collect::<Result<Vec<_>, String>>()?;
    Ok((text, logged))
}

/// What `compare` counted for one part of the games (see `compare`). The first build's counts, then (plan 88 stage S1) the expected score given up: `measured`
/// decisions with every legal move labelled, `labels_missing` without; the sums over the measured decisions of the expected score given up by the move chosen
/// and by the move of the facts alone; how many of them chose a move in the class loss; how often the two moves are the same; the stops of every decision.
/// PLAN 88 stage S2c, THE REFERENCE POINTS, sums over the same measured decisions: `given_up_random` a move at random (the mean over the legal moves of what each
/// gives up), `given_up_first` the first move in the game's order, `given_up_others` the move of each estimate handed in (in the order handed); and the human's own
/// move (the move played next in the corpus) where the corpus holds the position after it: `human_measured` such decisions, `human_missing` the others, the sums
/// `given_up_human` and `given_up_chosen_human` (the controller's over the same decisions).
#[derive(Debug, Default, Clone)]
pub struct CompareCount {
    pub decisions: usize, pub labelled: usize, pub accepted: usize, pub not_held: usize,
    pub best_wins: usize, pub opportunity_missed: usize,
    pub loses_by_line: usize, pub loses_by_bound: usize, pub threat_missed: usize, pub class_unknown: usize,
    pub measured: usize, pub labels_missing: usize, pub given_up_chosen: f64, pub given_up_facts: f64, pub chosen_loss: usize, pub facts_loss: usize, pub same_move: usize,
    pub given_up_random: f64, pub given_up_first: f64, pub given_up_others: Vec<f64>,
    pub human_measured: usize, pub human_missing: usize, pub given_up_human: f64, pub given_up_chosen_human: f64,
    pub stops: [usize; 4],
    pub seconds: f64,
}

/// The column of the human's own move at a logged decision (plan 88 stage S2c): the move played next in the game, read as the column whose position after it is
/// the position of the corpus's decision of the same game at the next ply (as the corpus words it); None where the corpus holds no decision there (the game ended,
/// the next position had one legal move, or the ply is not one the corpus keeps) or no column leads to it.
fn human_column<G: Game + StateText>(corpus: &Corpus<G>, kit: &Kit<G>, d: &Logged) -> Option<usize> {
    let sp = corpus.games.get(d.game)?;
    let next = corpus.decisions[sp.from..sp.to].iter().find(|x| x.ply == d.ply + 1)?;
    let text = kit.game.state_text(&next.state);
    d.columns.iter().position(|c| c.after.text == text)
}

/// The far columns of the log's far goals in `model` (None where it has none of a goal); Err where `model` reads a far goal the log does not hold, or has columns
/// of what stands (it would not be an estimate of the facts alone).
fn alone_columns(model: &SpaceModel, d: &Logged, what: &str) -> Result<(Vec<Option<usize>>, Vec<Option<usize>>), String> {
    if !model.goals.is_empty() { return Err(format!("{what} has columns of what stands")); }
    if let Some(f) = model.far.iter().find(|f| !d.far.contains(f)) { return Err(format!("{what} reads the far goal `{f}`, which the log does not hold (game {}, ply {})", d.game, d.ply)); }
    let far_column = d.far.iter().map(|t| model.far.iter().position(|x| x == t).map(|k| model.far_column(k))).collect();
    let fact_column = d.facts.iter().map(|t| model.facts.iter().position(|x| x == t).map(|k| 1 + k)).collect();
    Ok((fact_column, far_column))
}

/// The move of the facts alone at a logged decision: the column of the greatest win + draw / 2 by `facts_alone` (a model with no columns of what stands)
/// over the kept facts that mark each move and, where the model has far columns (plan 88 stage S2: then it is the move of the facts and the far goals alone),
/// the logged far levels read by the model's own kind of `FarReading` (plan 88 stage S2b); a tie to the earlier column. `fact_column[f]`: the model's column of
/// the log's fact `f`; `far_column[k]`: the model's column of the log's far goal `k`; `far_before`: the log's far values at the position.
fn facts_alone_move(facts_alone: &SpaceModel, fact_column: &[Option<usize>], far_column: &[Option<usize>], far_before: &[f64], columns: &[LoggedColumn]) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    let how = facts_alone.how_far();
    for (j, c) in columns.iter().enumerate() {
        let mut x: Vec<(usize, f64)> = c.holds.iter().filter_map(|f| fact_column.get(*f).copied().flatten()).map(|k| (k, 1.0)).collect();
        x.extend(far_values(how, far_before, &c.far_after).into_iter().zip(far_column).filter_map(|(v, k)| k.filter(|_| v != 0.0).map(|k| (k, v))));
        let v = expected(&facts_alone.spread(&x));
        if best.is_none_or(|b| v > b.1) { best = Some((j, v)); }
    }
    best.map(|b| b.0)
}

/// STAGE COMPARE. Each logged decision beside the teacher; counts, each with its denominator, PRINTED TWICE: once for the games numbered below `fit_games`
/// (the games the fit reads) and once for the rest (held out of the fit). ACCEPTED: the move chosen is one the corpus's labels accept (the decision of that
/// game and ply). Then, at a position the teacher's memory holds: A MISS OF THE OPPORTUNITY SIDE, the teacher's best move (its first line) is in its class win
/// and no item of ours has it as its first move; A MISS OF THE THREAT SIDE, the move chosen is in the teacher's class loss (by its own line, or, outside the
/// lines, by the teacher's last line) and no item of theirs stood in its column with chance above 0 in the list taken against us.
/// PLAN 88 stage S1, THE EXPECTED SCORE GIVEN UP: every legal move labelled by `move_label` (the rules where the game is over after it, else the teacher at the
/// position after it); at a decision where every legal move is labelled, the expected score for the mover of the best of them less that of the move chosen,
/// and less that of THE MOVE OF THE FACTS ALONE (`facts_alone`, an estimate fitted with no columns of what stands, read over the log's columns of kept facts;
/// no new decision is made); how many of each are in the class loss; the counts of the stops. `facts_alone` with columns of what stands is refused. PLAN 88
/// stage S2: `facts_alone` may have far columns, read from the log's far values (stage S2b: the log's levels before and after each move, read by the kind of
/// `FarReading` its file names); it is then THE MOVE OF THE FACTS AND THE FAR GOALS ALONE, and the lines say which; a far column of it that the log does not
/// hold is refused. PLAN 88 stage S2c, THE REFERENCE POINTS over the same measured decisions (see `CompareCount`): a move at random, the first move in the game's
/// order, the human's own move (`human_column`; counted where the corpus does not hold it), and the move of each estimate of `others` (its name, its model; each
/// read as the estimate of the facts alone is read, by the log's facts and far values its file names; refused as that one is).
#[allow(clippy::too_many_arguments)]
pub fn compare<G: Game + StateText>(corpus: &Corpus<G>, kit: &Kit<G>, log: &Path, teacher: &dyn ByText, facts_alone: &SpaceModel, others: &[(&str, &SpaceModel)], fit_games: usize, l: &Limits, tag: &str) -> Result<[CompareCount; 2], String> {
    let t0 = Instant::now();
    if !facts_alone.goals.is_empty() { return Err("the estimate of the facts alone has columns of what stands".into()); }
    let fresh = || CompareCount { given_up_others: vec![0.0; others.len()], ..CompareCount::default() };
    let mut parts_of = [fresh(), fresh()];
    for d in read_log(log)? {
        let (fact_column, far_column) = alone_columns(facts_alone, &d, "the estimate of the facts alone")?;
        let mut other_moves = vec![];
        for (name, m) in others {
            let (fc, gc) = alone_columns(m, &d, &format!("the estimate `{name}`"))?;
            other_moves.push(facts_alone_move(m, &fc, &gc, &d.far_before, &d.columns));
        }
        let c = &mut parts_of[if d.game < fit_games { 0 } else { 1 }];
        c.decisions += 1;
        c.stops[d.stop] += 1;
        // the expected score given up (plan 88 stage S1)
        let labels: Vec<Option<(usize, f64)>> = d.columns.iter().map(|x| move_label(&x.after, teacher, l)).collect();
        let chosen = d.columns.iter().position(|x| x.mv == d.chosen);
        let alone = facts_alone_move(facts_alone, &fact_column, &far_column, &d.far_before, &d.columns);
        match (labels.iter().all(|x| x.is_some()), chosen, alone) {
            (true, Some(jc), Some(jf)) => {
                let e = |j: usize| labels[j].map_or(0.0, |x| x.1);
                let best = (0..labels.len()).map(e).fold(f64::NEG_INFINITY, f64::max);
                c.measured += 1;
                c.given_up_chosen += best - e(jc);
                c.given_up_facts += best - e(jf);
                if labels[jc].is_some_and(|x| x.0 == CLASS_LOSS) { c.chosen_loss += 1; }
                if labels[jf].is_some_and(|x| x.0 == CLASS_LOSS) { c.facts_loss += 1; }
                if jc == jf { c.same_move += 1; }
                // the reference points (plan 88 stage S2c), over the same decision
                c.given_up_random += (0..labels.len()).map(|j| best - e(j)).sum::<f64>() / labels.len() as f64;
                c.given_up_first += best - e(0);
                for (sum, jo) in c.given_up_others.iter_mut().zip(&other_moves) { *sum += jo.map_or(0.0, |j| best - e(j)); }
                match human_column(corpus, kit, &d) {
                    Some(jh) => { c.human_measured += 1; c.given_up_human += best - e(jh); c.given_up_chosen_human += best - e(jc); }
                    None => c.human_missing += 1,
                }
            }
            _ => c.labels_missing += 1,
        }
        let labelled = corpus.games.get(d.game).and_then(|sp| corpus.decisions[sp.from..sp.to].iter().find(|x| x.ply == d.ply)).filter(|x| x.labelled());
        if let Some(dec) = labelled {
            c.labelled += 1;
            if dec.moves.iter().zip(dec.accepted()).any(|(m, a)| *a && kit.game.move_name(&dec.state, m) == d.chosen) { c.accepted += 1; }
        }
        let Some(lines) = teacher.told(&d.position).filter(|x| !x.is_empty()) else { c.not_held += 1; continue };
        let lines = &lines[..];
        let best = &lines[0];
        if class_of(best.expected, l) == CLASS_WIN {
            c.best_wins += 1;
            if !d.ours_first.iter().any(|f| *f == best.mv) { c.opportunity_missed += 1; }
        }
        // the class of the move chosen: its own line; outside the lines, no better than the last line, so losing where that line is
        let chosen = match lines.iter().find(|x| x.mv == d.chosen) {
            Some(x) => Some((class_of(x.expected, l), false)),
            None if lines.len() < d.moves.len() => lines.last().map(|x| class_of(x.expected, l)).filter(|k| *k == CLASS_LOSS).map(|k| (k, true)),
            None => None,
        };
        match chosen {
            None => c.class_unknown += 1,
            Some((CLASS_LOSS, by_bound)) => {
                if by_bound { c.loses_by_bound += 1 } else { c.loses_by_line += 1 }
                let threatened = d.columns.iter().find(|x| x.mv == d.chosen).is_some_and(|x| x.lists.against.iter().any(|st| !st.ours && st.chance > 0.0));
                if !threatened { c.threat_missed += 1; }
            }
            Some(_) => {}
        }
    }
    let seconds = t0.elapsed().as_secs_f64();
    for c in parts_of.iter_mut() { c.seconds = seconds; }
    let names = [format!("THE FITTED GAMES (games numbered below {fit_games}, the games the fit reads)"), format!("THE HELD-OUT GAMES (games numbered {fit_games} and on, not read by the fit)")];
    let alone = if facts_alone.far.is_empty() { "the move of the facts alone".to_string() } else { format!("the move of the facts and the far goals alone ({} far columns read as `{}`)", facts_alone.far.len(), facts_alone.far_reading) };
    let other_names: Vec<String> = others.iter().map(|(n, m)| format!("the move of the estimate `{n}` ({} kept facts, {} far goals, fitted by `{}`)", m.facts.len(), m.far.len(), m.fitting)).collect();
    for (c, part) in parts_of.iter().zip(&names) { print_compare(tag, part, c, l, &alone, &other_names); }
    Ok(parts_of)
}

fn print_compare(tag: &str, part: &str, c: &CompareCount, l: &Limits, alone: &str, others: &[String]) {
    println!("OBS 88 {tag} compare, {part}: {} decisions in the log; the move chosen is one the teacher's labels accept at {} of the {} decisions with a label; {} decisions at a position the teacher's memory does not hold (skipped in the two lines of misses); {:.2} s for the whole stage",
        c.decisions, c.accepted, c.labelled, c.not_held, c.seconds);
    println!("OBS 88 {tag} compare, {part}: misses of the opportunity side: {} of the {} decisions where the teacher's best move is in its class win (expected score at or above {}) and no item of ours has it as its first move",
        c.opportunity_missed, c.best_wins, l.space_win_at);
    println!("OBS 88 {tag} compare, {part}: misses of the threat side: {} of the {} decisions where the move chosen is in the teacher's class loss (expected score at or below {}; {} by the move's own line, {} by the teacher's last line, the move being outside its lines) and no item of theirs stood in its column with chance above 0 (the list taken against us); the class of the move chosen is not known at {} decisions (outside the teacher's lines, its last line not in the class loss)",
        c.threat_missed, c.loses_by_line + c.loses_by_bound, l.space_loss_at, c.loses_by_line, c.loses_by_bound, c.class_unknown);
    let mean = |x: f64| if c.measured == 0 { "none (no decision measured)".to_string() } else { format!("{:.4}", x / c.measured as f64) };
    println!("OBS 88 {tag} compare, {part}: THE EXPECTED SCORE GIVEN UP a decision (the teacher's expected score for the mover of the best of all legal moves less that of the move, every move labelled by the position after it): the controller's move {}, {alone} (the greatest win + draw/2 by the estimate fitted with no columns of what stands) {}; over {} decisions with every legal move labelled ({} not measured: a move's label not held); a move in the class loss (expected score at or below {}): the controller's at {} decisions, {alone}'s at {}; the two moves are the same at {}",
        mean(c.given_up_chosen), mean(c.given_up_facts), c.measured, c.labels_missing, l.space_loss_at, c.chosen_loss, c.facts_loss, c.same_move);
    let of = |x: f64, n: usize| if n == 0 { "none".to_string() } else { format!("{:.4}", x / n as f64) };
    let rest: String = others.iter().zip(&c.given_up_others).map(|(n, x)| format!("; {n} {}", of(*x, c.measured))).collect();
    println!("OBS 88 {tag} compare, {part}: THE REFERENCE POINTS, the expected score given up a decision over the same {} decisions: a move at random (the mean over the legal moves) {}; the first move in the game's order {}; the controller's move {}; {alone} {}{rest}; the human's own move (the move played next in the corpus) {} over the {} of them where the corpus holds the position after it (the controller's over the same {}; {} decisions where it does not)",
        c.measured, of(c.given_up_random, c.measured), of(c.given_up_first, c.measured), of(c.given_up_chosen, c.measured), of(c.given_up_facts, c.measured), of(c.given_up_human, c.human_measured), c.human_measured, of(c.given_up_chosen_human, c.human_measured), c.human_missing);
    println!("OBS 88 {tag} compare, {part}: the controller stopped: one move {}, separated {}, nothing left {}, time {} (of {} decisions)", c.stops[0], c.stops[1], c.stops[2], c.stops[3], c.decisions);
}

/// What a fit counted (`seed`, `fit`): the positions read and, of them, those where no move got a class (`not_held`); the logged decisions of games held out
/// of the fit (`held_out`, not read); the moves with no row because the teacher did not hold what the target asks (`moves_not_held`) or because the target
/// does not score them (`not_scored`); the rows, by class; the columns; the steps and the final loss of the kind of `Fitting` (plan 88 stage S2c: in its own
/// unit) and the rows it used; the seconds.
#[derive(Debug, Default, Clone, Copy)]
pub struct FitCount { pub positions: usize, pub not_held: usize, pub held_out: usize, pub moves_not_held: usize, pub not_scored: usize, pub rows: usize, pub by_class: [usize; 3], pub columns: usize, pub steps: usize, pub loss: f64, pub used: usize, pub seconds: f64 }

/// The rows of one position, numbered `position`: for each legal move the target gives a class, its columns other than always (`x_of(the move's index)`), the
/// class and the expected score; the moves without one counted.
fn rows_of(labels: &[Label], x_of: impl Fn(usize) -> Result<Vec<(usize, f64)>, String>, position: usize, rows: &mut Vec<Row>, c: &mut FitCount) -> Result<(), String> {
    if !labels.iter().any(|x| matches!(x, Label::Class(..))) { c.not_held += 1; }
    for (i, lab) in labels.iter().enumerate() {
        match lab {
            Label::Class(k, e) => rows.push(Row { x: x_of(i)?, class: *k, expected: *e, position }),
            Label::NotHeld => c.moves_not_held += 1,
            Label::NotScored => c.not_scored += 1,
        }
    }
    Ok(())
}

/// The classes with weights of their own; draw is the reference (its weights are 0).
const FREE: [usize; 2] = [CLASS_WIN, CLASS_LOSS];

/// THE FIT OF THE KIND KEPT `ClassAcrossPositions` (see THE ESTIMATE): maximum likelihood with a ridge (`student_ridge`), Newton's method with halving (at most
/// `student_steps` steps of at most `space_halvings` halvings; it stops when no weight moves by more than `student_still`), the likelihood being concave. Returns
/// the weights (a row a column of `width`), the steps, and the mean negative log likelihood of a row at the end (nats; 0 with no row).
fn fit_logit(rows: &[Row], width: usize, l: &Limits) -> (Vec<[f64; 3]>, usize, f64) {
    let n = FREE.len() * width;
    let at = |s: usize, j: usize| s * width + j;
    let xs: Vec<Vec<(usize, f64)>> = rows.iter().map(|r| { let mut v = vec![(0usize, 1.0)]; v.extend(r.x.iter().cloned()); v }).collect();
    let chances = |th: &[f64], x: &[(usize, f64)]| -> [f64; 3] {
        let mut z = [0.0; 3];
        for (s, k) in FREE.iter().enumerate() { z[*k] = x.iter().map(|(j, v)| th[at(s, *j)] * v).sum(); }
        let top = z.iter().cloned().fold(f64::MIN, f64::max);
        let e = z.map(|v| (v - top).exp());
        let sum: f64 = e.iter().sum();
        e.map(|v| v / sum)
    };
    let fit_of = |th: &[f64]| -> f64 { xs.iter().zip(rows).map(|(x, r)| chances(th, x)[r.class].max(f64::MIN_POSITIVE).ln()).sum::<f64>() };
    let like = |th: &[f64]| -> f64 { fit_of(th) - 0.5 * l.student_ridge * th.iter().map(|v| v * v).sum::<f64>() };
    let mut th = vec![0.0; n];
    let mut steps = 0;
    if !rows.is_empty() {
        let mut now = like(&th);
        for _ in 0..l.student_steps {
            steps += 1;
            let mut grad: Vec<f64> = th.iter().map(|v| -l.student_ridge * v).collect();
            let mut a = vec![vec![0.0; n]; n];
            for (i, row) in a.iter_mut().enumerate() { row[i] = l.student_ridge; }
            for (x, r) in xs.iter().zip(rows) {
                let p = chances(&th, x);
                for (s, k) in FREE.iter().enumerate() {
                    let gk = (if r.class == *k { 1.0 } else { 0.0 }) - p[*k];
                    for (j, v) in x { grad[at(s, *j)] += gk * v; }
                    for (t, m) in FREE.iter().enumerate() {
                        let h = p[*k] * ((if k == m { 1.0 } else { 0.0 }) - p[*m]);
                        for (j, vj) in x { for (i, vi) in x { a[at(s, *j)][at(t, *i)] += h * vj * vi; } }
                    }
                }
            }
            let step = solve(a, &grad);
            let mut t = 1.0;
            let mut moved = false;
            for _ in 0..l.space_halvings {
                let next: Vec<f64> = th.iter().zip(&step).map(|(v, s)| v + t * s).collect();
                let ln = like(&next);
                if ln >= now { let far = step.iter().map(|s| (t * s).abs()).fold(0.0, f64::max); th = next; now = ln; moved = far > l.student_still; break; }
                t *= 0.5;
            }
            if !moved { break; }
        }
    }
    let mut w = vec![[0.0; 3]; width];
    for (j, wj) in w.iter_mut().enumerate() { for (s, k) in FREE.iter().enumerate() { wj[*k] = th[at(s, j)]; } }
    let loss = if rows.is_empty() { 0.0 } else { -fit_of(&th) / rows.len() as f64 };
    (w, steps, loss)
}

/// The model of `skeleton`'s columns fitted on `rows` by the kind of `Fitting` it names (plan 88 stage S2c), written to `out`, and the counts.
fn fit_and_write(skeleton: SpaceModel, rows: &[Row], out: &Path, l: &Limits, c: &mut FitCount) -> Result<SpaceModel, String> {
    let model = fit_rows(skeleton, rows, l, c);
    model.write(out)?;
    Ok(model)
}

/// The model of `skeleton`'s columns fitted on `rows` by the kind of `Fitting` it names, and the counts; nothing written (plan 88 stage S17: what
/// `fit_and_write` does before it writes, also called by the finder's fits on a subset of the far goals, `LogRows::fit_on`).
fn fit_rows(mut skeleton: SpaceModel, rows: &[Row], l: &Limits, c: &mut FitCount) -> SpaceModel {
    let f = skeleton.how_fitted().fit(rows, skeleton.width(), l);
    skeleton.w = f.w;
    c.rows = rows.len();
    c.columns = skeleton.width();
    c.steps = f.steps;
    c.loss = f.loss;
    c.used = f.used;
    for r in rows { c.by_class[r.class] += 1; }
    skeleton
}

#[allow(clippy::too_many_arguments)]
fn print_fit(tag: &str, stage: &str, m: &SpaceModel, c: &FitCount, l: &Limits, target: &str, list: &str, also: &str, out: &Path) {
    println!("OBS 88 {tag} {stage}: {} positions read ({} with no move labelled; {} logged decisions of games held out, not read); the target `{target}`: {} rows ({} win, {} draw, {} loss by the thresholds {} and {} on the expected score for the mover); {} moves with no row for want of the teacher's answer, {} moves the target does not score; the columns of what stands from the list `{list}`; {} columns ({} kept facts, {} far goals read as `{}`, {} goals by {} columns of what stands read by `{}`, and always); FITTED BY `{}`: {} rows used, {} steps; final loss {:.4} ({}); {:.2} s{also}; written {}",
        c.positions, c.not_held, c.held_out, c.rows, c.by_class[CLASS_WIN], c.by_class[CLASS_DRAW], c.by_class[CLASS_LOSS], l.space_win_at, l.space_loss_at, c.moves_not_held, c.not_scored, c.columns, m.facts.len(), m.far.len(), m.far_reading, m.goals.len(), m.how_read().columns().len(), m.reading, m.fitting, c.used, c.steps, c.loss, m.how_fitted().loss_unit(), c.seconds, out.display());
}

/// The far columns of one move as a row of the fit reads them: its far values (in the order of `far` of the model, already read by the model's kind of
/// `FarReading`) at the model's far columns, a value of 0 left out.
fn far_row(m: &SpaceModel, values: &[f64]) -> Vec<(usize, f64)> {
    values.iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(k, v)| (m.far_column(k), *v)).collect()
}

/// STAGE FIT. The estimate fitted again on a log: for each logged decision of a game numbered below `fit_games` (the others are HELD OUT, not read, and
/// counted), a row for each legal move the target `kinds.target` gives a class (see THE TARGET OF THE FIT): the kept facts that mark it, its logged far levels
/// read by `kinds.far` (plan 88 stages S2, S2b) and the columns of what stood in its column (the list `kinds.list` picks, read by `kinds.reading`), its class.
/// The columns: always, the log's kept facts, the log's far goals, the columns of each goal of `GOALS`. Fitted by `kinds.fitting` (plan 88 stage S2c). Written to
/// `out`, with the names of its kinds of reading and of fitting.
#[allow(clippy::too_many_arguments)]
pub fn fit(log: &Path, teacher: &dyn ByText, kinds: &FitKinds, fit_games: usize, out: &Path, l: &Limits, tag: &str) -> Result<(SpaceModel, FitCount), String> {
    let t0 = Instant::now();
    let logged = read_log(log)?;
    let facts = logged.first().map(|d| d.facts.clone()).unwrap_or_default();
    if let Some(d) = logged.iter().find(|d| d.facts != facts) { return Err(format!("the log names two lists of kept facts (game {}, ply {})", d.game, d.ply)); }
    let far = logged.first().map(|d| d.far.clone()).unwrap_or_default();
    if let Some(d) = logged.iter().find(|d| d.far != far) { return Err(format!("the log names two lists of far goals (game {}, ply {})", d.game, d.ply)); }
    let skeleton = SpaceModel::nothing_with(facts.clone(), far, GOALS.iter().map(|g| g.to_string()).collect(), kinds.reading).far_read_by(kinds.far).fitted_by(kinds.fitting);
    let mut c = FitCount::default();
    let mut rows: Vec<Row> = vec![];
    for d in &logged {
        if d.game >= fit_games { c.held_out += 1; continue; }
        let position = c.positions;
        c.positions += 1;
        let moves: Vec<After> = d.columns.iter().map(|x| x.after.clone()).collect();
        let labels = kinds.target.labels(&d.position, &moves, teacher, l);
        rows_of(&labels, |i| {
            let col = &d.columns[i];
            if let Some(f) = col.holds.iter().find(|f| **f >= facts.len()) { return Err(format!("the log marks a fact {f} of {} (game {}, ply {})", facts.len(), d.game, d.ply)); }
            let mut x: Vec<(usize, f64)> = col.holds.iter().map(|f| (1 + f, 1.0)).collect();
            x.extend(far_row(&skeleton, &far_values(kinds.far, &d.far_before, &col.far_after)));
            x.extend(skeleton.standing_x(kinds.list.pick(&col.lists)));
            Ok(x)
        }, position, &mut rows, &mut c)?;
    }
    let model = fit_and_write(skeleton, &rows, out, l, &mut c)?;
    c.seconds = t0.elapsed().as_secs_f64();
    print_fit(tag, "fit", &model, &c, l, kinds.target.name(), kinds.list.name(), "", out);
    Ok((model, c))
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the finder of far goals: fits on a subset

/// One logged column as the fits on a subset read it (plan 88 stage S17): the kept facts that mark its move, the values of every far goal of the log at the
/// position after its move (in the log's order), and the list of what stood in it that the fit reads (`FitKinds::list`). Plan 88 stage S19: the list the
/// decision read for its low (`against`, whatever list the fit reads) and the calculated balance of its move as the decision read it (None in a log written
/// before).
struct ReadColumn { holds: Vec<usize>, far_after: Vec<f64>, standing: Vec<Standing>, against: Vec<Standing>, calculated: Option<f64> }
/// One logged decision as the fits on a subset read it (plan 88 stage S17): its game; the far values at the position; its columns; the target's label of each
/// move (`FitKinds::target`, for the rows of a fit); and the expected score of each move for its mover by `move_label` where every move has one (None where one
/// has none), as `compare` reads it. Plan 88 stage S19: its ply, the kind of `FIRSTS` it was made by and the least worth that kind read (None in a log written
/// before).
struct ReadDecision { game: usize, ply: u32, far_before: Vec<f64>, columns: Vec<ReadColumn>, labels: Vec<Label>, expected: Option<Vec<f64>>, first: Option<String>, least: Option<f64> }

/// A LOG READ ONCE, FOR FITS ON A SUBSET OF ITS FAR GOALS (plan 88 stage S17; SYSTEM_SPEC 11, the block "The finder of far goals"). TAKES a log of `play`, the
/// teacher, the kinds of the fit and the split of the games (`fit_games`: the games numbered below it are the fitted games, the rest HELD OUT). `read` asks the
/// teacher for every label once, so that many fits on the same log ask nothing again. `fit_on(far)` is the stage `fit` with only the far goals of the log
/// numbered in `far`, in that order, as the model's far columns: the same rows (the kept facts, those far columns read by `FitKinds::far`, the columns of what
/// stands from `FitKinds::list` read by `FitKinds::reading`, every goal of `GOALS`), fitted by `FitKinds::fitting`, nothing written and nothing printed; with
/// every far goal in the log's order it gives the weights `fit` gives (a fast test holds it). `given_up(model)` is the expected score given up a decision by
/// the estimate's own order of the moves (see `GivenUp`). WHO CALLS IT: the finder (`find_goals`) and the harness that hands it the log. IT DOES NOT: change
/// `fit`, which reads the log as it did; write a file; read a far goal the log does not hold.
/// PLAN 88 stage S19 (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games", piece 3 (a)): THE ENGINE'S OWN ORDER.
/// `given_up_by_engine(model)`, for each decision in the log's order, the expected score given up by the move THE ENGINE puts first under `model`: the column of
/// the greatest `first_value(calculated, least, expected score of model's spread)`, the spread read over the columns the decision reads (the kept facts, the
/// model's far columns, and the columns of what stands from the list taken against us, `against`, whatever list the fit reads), a tie to the earlier column;
/// None where a move's label is missing. A log written before this stage has no `calculated`: it is read for the fit as before, and only this order refuses it
/// (`engine_order_readable`). Beside it, for the gate's pieces over the log (`cycle::keep`): `log_key` (the sha256 of the log's text), `fit_games`,
/// `kinds`, `decision_games` (the game of each decision, so a caller groups decisions by game), `far_levels(k)` (the level of far goal `k` at each decision,
/// from `far_before`), `labelled` (whether every move of each decision has a label), `firsts` (the kinds of `FIRSTS` the decisions were made by).
pub struct LogRows { pub facts: Vec<String>, pub far: Vec<String>, kinds: FitKinds, fit_games: usize, decisions: Vec<ReadDecision>, pub held_out: usize, pub seconds: f64, pub log_key: String }

/// THE EXPECTED SCORE GIVEN UP A DECISION BY AN ESTIMATE'S OWN ORDER OF THE MOVES, over one part of the games (plan 88 stage S17): `measured` the decisions
/// where every legal move has a label (`move_label`), `missing` the others, `sum` over the measured of the teacher's expected score for the mover of the best
/// move less that of the move the estimate puts first (the greatest win + draw / 2 of its spread, a tie to the earlier column). This is what `compare` counts
/// for each estimate handed to it in `others`, here with the estimate's columns of what stands read too (from the list the fit reads), since the finder's
/// estimates have them.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct GivenUp { pub measured: usize, pub missing: usize, pub sum: f64 }
impl GivenUp {
    /// The mean a measured decision; None where none is measured.
    pub fn mean(&self) -> Option<f64> { (self.measured > 0).then(|| self.sum / self.measured as f64) }
}

impl LogRows {
    /// The log read once and every label asked of the teacher (see `LogRows`). Err where the log names two lists of kept facts or of far goals, or a column
    /// marks a fact the log does not name.
    pub fn read(log: &Path, teacher: &dyn ByText, kinds: &FitKinds, fit_games: usize, l: &Limits) -> Result<LogRows, String> {
        let t0 = Instant::now();
        let (text, logged) = read_log_text(log)?;
        let log_key = cs_rep::sha::sha256_hex(text.as_bytes());
        drop(text);
        let facts = logged.first().map(|d| d.facts.clone()).unwrap_or_default();
        if let Some(d) = logged.iter().find(|d| d.facts != facts) { return Err(format!("the log names two lists of kept facts (game {}, ply {})", d.game, d.ply)); }
        let far = logged.first().map(|d| d.far.clone()).unwrap_or_default();
        if let Some(d) = logged.iter().find(|d| d.far != far) { return Err(format!("the log names two lists of far goals (game {}, ply {})", d.game, d.ply)); }
        let mut decisions = vec![];
        let mut held_out = 0;
        for d in logged {
            if d.game >= fit_games { held_out += 1; }
            let moves: Vec<After> = d.columns.iter().map(|x| x.after.clone()).collect();
            let labels = kinds.target.labels(&d.position, &moves, teacher, l);
            let expected = moves.iter().map(|a| move_label(a, teacher, l).map(|x| x.1)).collect::<Option<Vec<f64>>>();
            let mut columns = vec![];
            for c in d.columns {
                if let Some(f) = c.holds.iter().find(|f| **f >= facts.len()) { return Err(format!("the log marks a fact {f} of {} (game {}, ply {})", facts.len(), d.game, d.ply)); }
                columns.push(ReadColumn { standing: kinds.list.pick(&c.lists).to_vec(), against: c.lists.against, holds: c.holds, far_after: c.far_after, calculated: c.calculated });
            }
            decisions.push(ReadDecision { game: d.game, ply: d.ply, far_before: d.far_before, columns, labels, expected, first: d.first, least: d.least });
        }
        Ok(LogRows { facts, far, kinds: *kinds, fit_games, decisions, held_out, seconds: t0.elapsed().as_secs_f64(), log_key })
    }

    /// The columns other than always of the move numbered `i` of `d` in `m`: the kept facts (`fact_column[f]`, the model's column of the log's fact `f`), the far
    /// goals (`far_index[k]`, the log's far goal of the model's far column `k`, read by the model's own kind of `FarReading`), and what stood in the column, the
    /// list `standing` (the fit's list, or for the engine's own order the list taken against us), read by the model's own kind of `ColumnReading`; a value of 0
    /// left out.
    fn x_of(m: &SpaceModel, fact_column: &[Option<usize>], far_index: &[usize], d: &ReadDecision, i: usize, standing: &[Standing]) -> Vec<(usize, f64)> {
        let col = &d.columns[i];
        let how = m.how_far();
        let mut x: Vec<(usize, f64)> = col.holds.iter().filter_map(|f| fact_column[*f]).map(|k| (k, 1.0)).collect();
        x.extend(far_row(m, &far_index.iter().map(|k| how.read(d.far_before[*k], col.far_after[*k])).collect::<Vec<_>>()));
        x.extend(m.standing_x(standing));
        x
    }

    /// The model's columns of the log's kept facts and the log's far goal of each of the model's far columns, matched by name; Err where the model reads a fact
    /// or a far goal the log does not hold.
    fn columns_of(&self, model: &SpaceModel) -> Result<(Vec<Option<usize>>, Vec<usize>), String> {
        if let Some(f) = model.facts.iter().find(|f| !self.facts.contains(f)) { return Err(format!("the estimate reads the fact `{f}`, which the log does not hold")); }
        let far_index = model.far.iter().map(|f| self.far.iter().position(|x| x == f).ok_or_else(|| format!("the estimate reads the far goal `{f}`, which the log does not hold"))).collect::<Result<Vec<usize>, String>>()?;
        let fact_column: Vec<Option<usize>> = self.facts.iter().map(|t| model.facts.iter().position(|x| x == t).map(|k| 1 + k)).collect();
        Ok((fact_column, far_index))
    }

    /// WHETHER THE ENGINE'S OWN ORDER CAN BE READ FROM THIS LOG (plan 88 stage S19): every decision logs the kind of `FIRSTS` it was made by and its least worth,
    /// and every column its `calculated` balance (a log of `play` since this stage). Err naming the first decision that does not, and why.
    pub fn engine_order_readable(&self) -> Result<(), String> {
        for (i, d) in self.decisions.iter().enumerate() {
            let mut lacks: Vec<&str> = vec![];
            if d.columns.iter().any(|c| c.calculated.is_none()) { lacks.push("the calculated balance of a column (`calculated`)"); }
            if d.first.is_none() { lacks.push("the kind of what comes first (`first`)"); }
            if d.least.is_none() { lacks.push("the least worth (`least`)"); }
            if !lacks.is_empty() {
                return Err(format!("the engine's own order cannot be read from this log: its decision {i} (game {}, ply {}) has no {}; the log was written by `play` before plan 88 stage S19, play the games again", d.game, d.ply, lacks.join(", no ")));
            }
        }
        Ok(())
    }

    /// The column the engine puts first at `d` under `m` (see `LogRows`): the greatest `first_value` of a column, a tie to the earlier column; None where the
    /// decision has no column or lacks what the order reads (`engine_order_readable` says which).
    fn engine_first(m: &SpaceModel, fact_column: &[Option<usize>], far_index: &[usize], d: &ReadDecision) -> Option<usize> {
        let least = d.least?;
        let mut first: Option<(usize, f64)> = None;
        for (j, c) in d.columns.iter().enumerate() {
            let v = first_value(c.calculated?, least, expected(&m.spread(&Self::x_of(m, fact_column, far_index, d, j, &c.against))));
            if first.is_none_or(|b| v > b.1) { first = Some((j, v)); }
        }
        first.map(|b| b.0)
    }

    /// THE EXPECTED SCORE GIVEN UP BY THE MOVE THE ENGINE PUTS FIRST under `model` (see `LogRows`), a decision a number, in the log's order: the teacher's expected
    /// score for the mover of the best move less that of the move put first, in [0, 1]; None where a move's label is missing. `model`'s kept facts and far goals
    /// are matched to the log's by name. Err where the log cannot give the engine's order (`engine_order_readable`), or `model` reads a fact or a far goal the
    /// log does not hold. WHO CALLS IT: the measure `cycle::keep::OwnOrderOnTheLog`. IT DOES NOT: decide again (what stands is what the decision read, under the
    /// estimate it was played with; a goal changes what is read only through the order of reading, which is not replayed).
    pub fn given_up_by_engine(&self, model: &SpaceModel) -> Result<Vec<Option<f64>>, String> {
        let first = self.first_by_engine(model)?;
        Ok(self.decisions.iter().zip(first).map(|(d, j)| {
            let e = d.expected.as_ref().filter(|e| !e.is_empty())?;
            let best = e.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            Some(best - e[j?])
        }).collect())
    }

    /// THE ENGINE'S OWN ORDER (see `LogRows`): for each decision in the log's order, the index of the column (the legal move, in the game's order) the engine puts
    /// first under `model`; None only where a decision has no column. Err as `given_up_by_engine`.
    pub fn first_by_engine(&self, model: &SpaceModel) -> Result<Vec<Option<usize>>, String> {
        self.engine_order_readable()?;
        let (fact_column, far_index) = self.columns_of(model)?;
        Ok(self.decisions.iter().map(|d| Self::engine_first(model, &fact_column, &far_index, d)).collect())
    }

    /// The game of each decision, in the log's order (plan 88 stage S19), so that a caller groups the decisions by game.
    pub fn decision_games(&self) -> Vec<usize> { self.decisions.iter().map(|d| d.game).collect() }
    /// The games numbered below this are the fitted games; the rest are held out.
    pub fn fit_games(&self) -> usize { self.fit_games }
    /// The kinds the fits on this log are made with.
    pub fn kinds(&self) -> FitKinds { self.kinds }
    /// The level of the log's far goal numbered `k` at each decision, in the log's order (its `far_before`: the mover's count less the others' at the position);
    /// Err where the log has no far goal `k` (plan 88 stage S19, read by `cycle::keep::FarGoal`).
    pub fn far_levels(&self, k: usize) -> Result<Vec<f64>, String> {
        if k >= self.far.len() { return Err(format!("no far goal numbered {k} in a log of {}", self.far.len())); }
        Ok(self.decisions.iter().map(|d| d.far_before[k]).collect())
    }
    /// Whether every legal move of each decision has a label (`move_label`), in the log's order (plan 88 stage S19).
    pub fn labelled(&self) -> Vec<bool> { self.decisions.iter().map(|d| d.expected.as_ref().is_some_and(|e| !e.is_empty())).collect() }
    /// The sha256 of every label the log was read with, decision by decision (the target's labels and the expected scores), so that a measure over this log
    /// rests on its labels as well as on its text (plan 88 stage S19).
    pub fn labels_key(&self) -> String {
        let mut text = String::new();
        for d in &self.decisions { text.push_str(&format!("{:?}|{:?}\n", d.labels, d.expected)); }
        cs_rep::sha::sha256_hex(text.as_bytes())
    }
    /// The kinds of `FIRSTS` the decisions were made by, each once, in the order first met; a decision of a log written before plan 88 stage S19 names none.
    pub fn firsts(&self) -> Vec<String> { let mut v: Vec<String> = vec![]; for f in self.decisions.iter().filter_map(|d| d.first.as_ref()) { if !v.contains(f) { v.push(f.clone()); } } v }

    /// THE STAGE FIT ON A SUBSET OF THE FAR GOALS (see `LogRows`): the model whose far columns are the log's far goals numbered in `far`, in that order, fitted on
    /// the fitted games, and its counts (as `fit` counts; the seconds of this fit). Err where a number of `far` is not a far goal of the log.
    pub fn fit_on(&self, far: &[usize], l: &Limits) -> Result<(SpaceModel, FitCount), String> {
        let t0 = Instant::now();
        if let Some(k) = far.iter().find(|k| **k >= self.far.len()) { return Err(format!("no far goal numbered {k} in a log of {}", self.far.len())); }
        let k = &self.kinds;
        let skeleton = SpaceModel::nothing_with(self.facts.clone(), far.iter().map(|x| self.far[*x].clone()).collect(), GOALS.iter().map(|g| g.to_string()).collect(), k.reading).far_read_by(k.far).fitted_by(k.fitting);
        let fact_column: Vec<Option<usize>> = (0..self.facts.len()).map(|f| Some(1 + f)).collect();
        let mut c = FitCount { held_out: self.held_out, ..FitCount::default() };
        let mut rows: Vec<Row> = vec![];
        for d in self.decisions.iter().filter(|d| d.game < self.fit_games) {
            let position = c.positions;
            c.positions += 1;
            rows_of(&d.labels, |i| Ok(Self::x_of(&skeleton, &fact_column, far, d, i, &d.columns[i].standing)), position, &mut rows, &mut c)?;
        }
        let model = fit_rows(skeleton, &rows, l, &mut c);
        c.seconds = t0.elapsed().as_secs_f64();
        Ok((model, c))
    }

    /// The expected score given up a decision by `model`'s own order of the moves (see `GivenUp`), [the fitted games, the held-out games]. `model`'s kept facts
    /// and far goals are matched to the log's by name; Err where it reads a fact or a far goal the log does not hold.
    pub fn given_up(&self, model: &SpaceModel) -> Result<[GivenUp; 2], String> {
        let (fact_column, far_index) = self.columns_of(model)?;
        let mut parts = [GivenUp::default(); 2];
        for d in &self.decisions {
            let p = &mut parts[if d.game < self.fit_games { 0 } else { 1 }];
            let Some(e) = d.expected.as_ref().filter(|e| !e.is_empty()) else { p.missing += 1; continue };
            // the move the estimate puts first, a tie to the earlier column
            let mut first: Option<(usize, f64)> = None;
            for j in 0..d.columns.len() {
                let v = expected(&model.spread(&Self::x_of(model, &fact_column, &far_index, d, j, &d.columns[j].standing)));
                if first.is_none_or(|b| v > b.1) { first = Some((j, v)); }
            }
            let best = e.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            p.measured += 1;
            p.sum += best - first.map_or(best, |b| e[b.0]);
        }
        Ok(parts)
    }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the finder of far goals: the selection

/// One step of the finder (plan 88 stage S17): the candidate that most lowered the fitted loss among `candidates` tried, the fitted loss and the held-out
/// expected score given up a decision before it and with it, whether it was kept, and the seconds of the step (its fits and its evaluation). `said` (plan 88
/// stage S19): what the finder's keep answered, in words (`cycle::keep::KeepAnswer::words`: kept; not kept, with what refused it and the reason; not decided,
/// with why), the words of the printed line.
#[derive(Debug, Clone, PartialEq)]
pub struct FinderStep { pub goal: String, pub candidates: usize, pub loss_before: f64, pub loss_after: f64, pub held_before: f64, pub held_after: f64, pub kept: bool, pub said: String, pub seconds: f64 }

/// What the finder returns (plan 88 stage S17): the goals held at the end, the start first, then the goals kept in the order found; its steps; the model fitted
/// with the goals held; the seconds of the whole selection.
#[derive(Debug, Clone)]
pub struct Found { pub goals: Vec<String>, pub steps: Vec<FinderStep>, pub model: SpaceModel, pub seconds: f64 }

/// THE FINDER OF FAR GOALS, ITS SELECTION (plan 88 stage S17; SYSTEM_SPEC 11, the block "The finder of far goals"). TAKES a log read once (`LogRows`: a log
/// played with every candidate as a far column, the teacher's labels, the split into fitted and held-out games), the names of the goals held at the start
/// (the balance of worth, `FINDER_START`), the limits of the fit and the threads. DOES FORWARD SELECTION AS PUBLISHED (greedy stepwise regression: the
/// forward-stepwise selection of Hastie, Tibshirani and Friedman, "The Elements of Statistical Learning", 2nd ed., section 3.3.2, which "starts with the
/// intercept, and then sequentially adds into the model the predictor that most improves the fit"; the forward half of the stepwise regression of Efroymson
/// 1960, which also drops; here the start is not the intercept alone but the kept facts, the columns of what stands and the balance of worth, and the fit is
/// the fitting kind's own, with its ridge): from the goals held, every candidate not yet held is fitted with them (`fit_on`: the
/// kept facts, the columns of what stands and the far columns of the goals held plus that one; the fitting `FitKinds::fitting`, by default
/// `ScoreWithinPosition`) on the fitted games, the fits spread over `threads`; the candidate whose fit has the least loss is taken (a tie to the earlier in the
/// log's order); THE STOP IS THE KEEP'S (plan 88 stage S19; SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games": the door
/// `cycle::keep::Keep`, handed in as `keep`): the keep is asked once a step, of the candidate taken, with the goals held, the fitted loss before and with it
/// and the held-out expected score given up a decision by the estimate's own order of the moves (`given_up`) before and with it; the candidate is held where
/// the keep answers kept, and the selection ends at the first candidate it does not keep (refused or not decided), or when no candidate is left. With the kind
/// `TheHeldOutFalls` (the rule of stage S17: kept where the fitted loss and the held-out given up both fall) the lines and the result are those of before.
/// PRINTS a line `OBS 88 finder start` (the goals held, their fitted loss and held-out given up), a line `OBS 88 finder step` a step (the goal, the fitted loss
/// before and after, the held-out given up before and after, what the keep answered in words, the seconds), and a line `OBS 88 finder found` (the goals in the
/// order found). Err where a goal of `start` is not a far goal of the log, no held-out decision has every move labelled, or the keep errs (it could not ask, or
/// not write what it said).
/// WHO CALLS IT: the harness of the finder (`the_finder`); the crank later, between `play` and `fit`. IT DOES NOT: read the engine's own lost games, propose a
/// count kind that does not exist, try a goal again once it was passed over, take out a goal once held (no backward step), or decide the stop itself.
pub fn find_goals(rows: &LogRows, start: &[String], keep: &mut dyn Keep, l: &Limits, threads: usize) -> Result<Found, String> { find_goals_taking(rows, start, &TheFittedLoss, keep, l, threads) }

/// BY WHAT THE FINDER TAKES ITS CANDIDATE OF A STEP: a kind behind the door `Take` (plan 88 stage S19; SYSTEM_SPEC 11, the block "The keep of a far goal is
/// the gate's, on the engine's own games", the paragraph "by what the candidate is taken"). `worth`: a number for the estimate `model` fitted with a candidate
/// (`count` its fit's counts), THE LESS THE BETTER; the candidate of the least is taken, a tie to the earlier in the log's order. `what`: the words of the
/// printed step. It reads the fitted games only: the held-out games are the keep's.
pub trait Take: Send + Sync {
    fn name(&self) -> &'static str;
    fn what(&self) -> &'static str;
    fn worth(&self, rows: &LogRows, model: &SpaceModel, count: &FitCount) -> Result<f64, String>;
}
/// THE KIND KEPT, forward selection as published: the fitted loss. WHY NOT (one run, 60 of the engine's own games, 2026-12-17): it ranks by the mean fit over
/// every legal move of every position, while the engine reads the estimate only among the moves its calculation leaves equal; its first pick there was not
/// among the candidates that most lowered the score the engine's own order gives up.
pub struct TheFittedLoss;
impl Take for TheFittedLoss {
    fn name(&self) -> &'static str { "the fitted loss" }
    fn what(&self) -> &'static str { "the most lowering of the fitted loss" }
    fn worth(&self, _: &LogRows, _: &SpaceModel, count: &FitCount) -> Result<f64, String> { Ok(count.loss) }
}
/// The mean expected score given up a decision by THE ENGINE'S OWN ORDER (`LogRows::given_up_by_engine`) on the fitted games: where the engine's own moves cost
/// most, by the teacher's grades. Err where the log cannot give the engine's order or no fitted decision is labelled.
pub struct TheEnginesOrder;
impl Take for TheEnginesOrder {
    fn name(&self) -> &'static str { "the engine's own order" }
    fn what(&self) -> &'static str { "the most lowering of the expected score the engine's own order gives up on the fitted games" }
    fn worth(&self, rows: &LogRows, model: &SpaceModel, _: &FitCount) -> Result<f64, String> {
        let (mut sum, mut n) = (0.0, 0usize);
        for (g, x) in rows.decision_games().iter().zip(rows.given_up_by_engine(model)?) { if *g < rows.fit_games() { if let Some(x) = x { sum += x; n += 1; } } }
        if n == 0 { return Err("no decision of the fitted games has every legal move labelled".into()); }
        Ok(sum / n as f64)
    }
}
pub fn kinds_of_take() -> [&'static dyn Take; 2] { [&TheFittedLoss, &TheEnginesOrder] }
pub fn take_of(name: &str) -> Option<&'static dyn Take> { kinds_of_take().into_iter().find(|t| t.name() == name) }

/// `find_goals` with the kind of `Take` named (see `find_goals`, which is this with `TheFittedLoss`; the fitted loss printed and handed to the keep is the
/// fit's whatever the kind).
pub fn find_goals_taking(rows: &LogRows, start: &[String], take: &dyn Take, keep: &mut dyn Keep, l: &Limits, threads: usize) -> Result<Found, String> {
    let t0 = Instant::now();
    let names = |ks: &[usize]| ks.iter().map(|k| format!("`{}`", rows.far[*k])).collect::<Vec<_>>().join(", ");
    let mut held = start.iter().map(|n| rows.far.iter().position(|x| x == n).ok_or_else(|| format!("the goal `{n}` held at the start is not a far goal of the log"))).collect::<Result<Vec<usize>, String>>()?;
    let (mut model, mut count) = rows.fit_on(&held, l)?;
    let given = rows.given_up(&model)?;
    let mut held_given = given[1].mean().ok_or("no decision of the held-out games has every legal move labelled: the finder decides its stop there (hold games out of the fit)")?;
    println!("OBS 88 finder start: the goals held {}; the fitted loss {:.8} ({}) on {} rows of {} positions of the fitted games ({} columns: {} kept facts, {} far goals, the columns of what stands from the list `{}`); THE HELD-OUT EXPECTED SCORE GIVEN UP a decision by the estimate's own order {:.4} over {} decisions ({} not measured: a move's label not held); on the fitted games {}; {} candidates; the log read in {:.2} s; {:.2} s",
        names(&held), count.loss, model.how_fitted().loss_unit(), count.rows, count.positions, count.columns, model.facts.len(), model.far.len(), rows.kinds.list.name(), held_given, given[1].measured, given[1].missing, given[0].mean().map_or("none".to_string(), |x| format!("{x:.4}")), rows.far.len() - held.len(), rows.seconds, t0.elapsed().as_secs_f64());
    let mut steps = vec![];
    loop {
        let t = Instant::now();
        let left: Vec<usize> = (0..rows.far.len()).filter(|k| !held.contains(k)).collect();
        if left.is_empty() { println!("OBS 88 finder step {}: no candidate left", steps.len() + 1); break; }
        let fits = spread_with(left.len(), threads, || (), |i, _| { let mut with = held.clone(); with.push(left[i]); rows.fit_on(&with, l) });
        let mut taken: Option<(usize, SpaceModel, FitCount, f64)> = None;
        for (i, f) in fits.into_iter().enumerate() {
            let (m, c) = f?;
            let w = take.worth(rows, &m, &c)?;
            if taken.as_ref().is_none_or(|b| w < b.3) { taken = Some((i, m, c, w)); }
        }
        let (i, m, c, _) = taken.expect("a candidate is left");
        let after = rows.given_up(&m)?[1].mean().expect("the held-out decisions measured do not depend on the estimate");
        // THE STOP IS THE KEEP'S (plan 88 stage S19)
        let answer = keep.keep(&KeepAsked { rows, held: &held, start: start.len(), candidate: left[i], loss_before: count.loss, loss_after: c.loss, held_before: held_given, held_after: after })?;
        let (kept, said) = (answer.kept(), answer.words());
        let step = FinderStep { goal: rows.far[left[i]].clone(), candidates: left.len(), loss_before: count.loss, loss_after: c.loss, held_before: held_given, held_after: after, kept, said, seconds: t.elapsed().as_secs_f64() };
        println!("OBS 88 finder step {}: `{}`, {} among {} candidates fitted with the goals held: the fitted loss {:.8} -> {:.8}; the held-out expected score given up a decision {:.4} -> {:.4}; {}; {:.2} s on {threads} threads",
            steps.len() + 1, step.goal, take.what(), step.candidates, step.loss_before, step.loss_after, step.held_before, step.held_after, step.said, step.seconds);
        steps.push(step);
        if !kept { break; }
        held.push(left[i]);
        model = m;
        count = c;
        held_given = after;
    }
    let seconds = t0.elapsed().as_secs_f64();
    println!("OBS 88 finder found: {} goals in the order found (the goal held at the start first): {}; the held-out expected score given up a decision {:.4}; {} steps; {:.2} s for the selection",
        held.len(), names(&held), held_given, steps.len(), seconds);
    Ok(Found { goals: held.iter().map(|k| rows.far[*k].clone()).collect(), steps, model, seconds })
}

/// One candidate of the finder set beside the goals held (plan 88 stage S19): the fitted loss with it; the mean expected score given up a decision by THE
/// ENGINE'S OWN ORDER under the estimate fitted with it, on the fitted games and on the held-out games (None where the log cannot give the engine's order or
/// no decision there is labelled); and the same by the estimate's own order, held out.
#[derive(Debug, Clone, PartialEq)]
pub struct Ranked { pub goal: String, pub loss: f64, pub engine_fitted: Option<f64>, pub engine_held: Option<f64>, pub estimate_held: Option<f64> }

/// THE TABLE OF EVERY CANDIDATE (plan 88 stage S19; SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games"). TAKES a log
/// read once, the goals held, the limits of the fit, the threads. For the goals held alone (the first row, its goal named `(the goals held)`) and for each
/// candidate not held fitted with them (`fit_on`), the numbers of `Ranked`. PRINTS a line `OBS 88 finder table` a row, in the log's order of the goals.
/// RETURNS the rows. WHO CALLS IT: the harness of the finder, before the selection, so that a reader sees where each candidate stands by the fitted loss the
/// selection takes by and by the score the engine's own order gives up. IT DOES NOT: select, keep, or ask the gate; its held-out numbers are read by a person
/// and by no stop.
pub fn rank_candidates(rows: &LogRows, held: &[String], l: &Limits, threads: usize) -> Result<Vec<Ranked>, String> {
    let held_at = held.iter().map(|n| rows.far.iter().position(|x| x == n).ok_or_else(|| format!("the goal `{n}` held is not a far goal of the log"))).collect::<Result<Vec<usize>, String>>()?;
    let left: Vec<usize> = (0..rows.far.len()).filter(|k| !held_at.contains(k)).collect();
    let by_engine = rows.engine_order_readable().is_ok();
    let games = rows.decision_games();
    let one = |with: Option<usize>| -> Result<Ranked, String> {
        let mut far = held_at.clone();
        far.extend(with);
        let (m, c) = rows.fit_on(&far, l)?;
        let (mut fitted, mut out) = ((0.0, 0usize), (0.0, 0usize));
        if by_engine {
            for (g, x) in games.iter().zip(rows.given_up_by_engine(&m)?) {
                let Some(x) = x else { continue };
                let p = if *g < rows.fit_games() { &mut fitted } else { &mut out };
                p.0 += x;
                p.1 += 1;
            }
        }
        let mean = |p: (f64, usize)| (p.1 > 0).then(|| p.0 / p.1 as f64);
        Ok(Ranked { goal: with.map_or("(the goals held)".to_string(), |k| rows.far[k].clone()), loss: c.loss, engine_fitted: mean(fitted), engine_held: mean(out), estimate_held: rows.given_up(&m)?[1].mean() })
    };
    let mut table = vec![one(None)?];
    for r in spread_with(left.len(), threads, || (), |i, _| one(Some(left[i]))) { table.push(r?); }
    let show = |x: Option<f64>| x.map_or("none".to_string(), |v| format!("{v:.5}"));
    for r in &table {
        println!("OBS 88 finder table: `{}`: the fitted loss {:.8}; the expected score given up a decision by the engine's own order: fitted games {}, held-out games {}; by the estimate's own order, held-out games {}",
            r.goal, r.loss, show(r.engine_fitted), show(r.engine_held), show(r.estimate_held));
    }
    Ok(table)
}

/// STAGE SEED. The first estimate, before any log: for EVERY position the corpus holds of the first `games` games (as `play` decides at them; plan 88 stage
/// S1: the seed is the estimate of the facts alone that `compare` sets beside the controller, so it reads the positions the fit reads), a row for each legal
/// move the target `kinds.target` gives a class: the kept facts that mark it, its far levels by `source` read by the kind `kinds.far` (plan 88 stages S2, S2b:
/// `far_levels`; with `NoGoals`, none), its class and expected score; fitted by the kind `kinds.fitting` (plan 88 stage S2c; the kinds of reading a column and of
/// the list are not read: there are no columns of what stands). The facts, the far levels and the positions after the moves are read on `threads` threads; the
/// teacher is asked through `teacher` (the caller asks it on all cores first, `asks_of_corpus`).
#[allow(clippy::too_many_arguments)]
pub fn seed<G>(corpus: &Corpus<G>, make: &MakeKit<G>, kept: &KeptFacts, source: &dyn GoalSource<G>, teacher: &dyn ByText, kinds: &FitKinds, games: usize, out: &Path, l: &Limits, threads: usize, tag: &str) -> Result<(SpaceModel, FitCount), String>
where G: Game + Placed + StateText + 'static, G::State: Send + Sync, G::Move: Send + Sync {
    let (target, far) = (kinds.target, kinds.far);
    let t0 = Instant::now();
    let n = games.min(corpus.games.len());
    let ids: Vec<usize> = corpus.games[..n].iter().flat_map(|sp| sp.from..sp.to).collect();
    let read: Vec<(String, Vec<After>, Vec<Vec<u16>>, FarLevels)> = spread_over(make, ids.len(), threads, |i, kit| {
        let d = &corpus.decisions[ids[i]];
        let at = read_marks(kit, kept, &d.state);
        (kit.game.state_text(&d.state), afters(&kit.game, &d.state), at.marks, far_levels(kit, source, &d.state))
    });
    let s_read = t0.elapsed().as_secs_f64();
    let skeleton = SpaceModel::nothing_with(kept.texts.clone(), source.goals(), vec![], readings()[0]).far_read_by(far).fitted_by(kinds.fitting);
    let mut c = FitCount::default();
    let mut rows: Vec<Row> = vec![];
    for (text, moves, marks, levels) in &read {
        if moves.len() != marks.len() { return Err(format!("the marks of a position name {} moves, its legal moves are {}", marks.len(), moves.len())); }
        if moves.len() != levels.after.len() { return Err(format!("the far values of a position name {} moves, its legal moves are {}", levels.after.len(), moves.len())); }
        let position = c.positions;
        c.positions += 1;
        let labels = target.labels(text, moves, teacher, l);
        rows_of(&labels, |i| { let mut x: Vec<(usize, f64)> = marks[i].iter().map(|f| (1 + *f as usize, 1.0)).collect(); x.extend(far_row(&skeleton, &levels.of_move(i, far))); Ok(x) }, position, &mut rows, &mut c)?;
    }
    let model = fit_and_write(skeleton, &rows, out, l, &mut c)?;
    c.seconds = t0.elapsed().as_secs_f64();
    print_fit(tag, "seed", &model, &c, l, target.name(), "-", &format!(" ({s_read:.2} s reading the facts, the far levels by the source `{}` and the positions after the moves of {} games on {threads} threads)", source.name(), n), out);
    Ok((model, c))
}

/// The positions of a log, as the corpus words them, in the log's order: what the teacher is asked on demand before the stages `compare` and `fit` read it.
pub fn positions_of(log: &Path) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(log).map_err(|e| format!("{}: {e}", log.display()))?;
    text.lines().enumerate().filter(|(_, x)| !x.trim().is_empty()).map(|(n, x)| logged(x, n).map(|d| d.position)).collect()
}
