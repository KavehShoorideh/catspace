//! PLAN 79.90 THE METER, layer 4 (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN" (7); ledger rows 96, 94). The points of the tactical reasoner, each a name and the layer number 4 (`cs_base::meter`; the guard sits at the top of the function named). Nothing here computes: no reasoning reads a point.
//!   the roots' maker, the three entries of the reading (`analyse`, `decide`, `theirs_after`), the end read, an imagined end made, a picture read and opened, the arena's run, a goal made and its defects read, the stretch's opening and expanding of a position, the mirror's reading of the replies, the exchange.
use cs_base::meter::Point;

pub static ROOTS_MADE: Point = Point::new("tactics.roots_made", 4);
pub static ANALYSE: Point = Point::new("tactics.analyse", 4);
pub static DECIDE: Point = Point::new("tactics.decide", 4);
pub static END_READ: Point = Point::new("tactics.end_read", 4);
pub static THEIRS_AFTER: Point = Point::new("tactics.theirs_after", 4);
pub static END_IMAGINED: Point = Point::new("tactics.end_imagined", 4);
pub static END_IMAGINED_AT: Point = Point::new("tactics.end_imagined_at", 4);
pub static PICTURE_READ: Point = Point::new("tactics.picture_read", 4);
pub static PICTURE_OPENED: Point = Point::new("tactics.picture_opened", 4);
pub static STRETCH_POSITION_READ: Point = Point::new("tactics.stretch_position_read", 4);
pub static STRETCH_POSITION_EXPANDED: Point = Point::new("tactics.stretch_position_expanded", 4);
pub static ARENA_RUN: Point = Point::new("tactics.arena_run", 4);
pub static GOAL_MADE: Point = Point::new("tactics.goal_made", 4);
pub static GOAL_READ_DEFECTS: Point = Point::new("tactics.goal_read_defects", 4);
pub static MIRROR_REPLIES: Point = Point::new("tactics.mirror_replies", 4);
pub static MIRROR_END_HAD: Point = Point::new("tactics.mirror_end_had", 4);
pub static MIRROR_GAIN_KEPT: Point = Point::new("tactics.mirror_gain_kept", 4);
pub static MIRROR_GAIN_TAKEN: Point = Point::new("tactics.mirror_gain_taken", 4);
pub static MIRROR_EXCHANGE_LOSS: Point = Point::new("tactics.mirror_exchange_loss", 4);
pub static EXCHANGE: Point = Point::new("tactics.exchange", 4);

// PLAN 79.91: the doors of the shell (shell.rs). The guard sits at the call of a door in the loop, so a replaced door is metered as the one it replaces.
pub static PROPOSER_TOP: Point = Point::new("tactics.proposer_top", 4);
// PLAN 79.95 (A): `proposer_top` spans `Proposer::top` only; the making of a proposal's goals when its turn comes (`Proposer::make`) is a point of its own, and so is the making of the end's roots inside `Cx::end_proposal` (the imagining of the ends of their leader, which the proposal of our end is ordered by).
pub static PROPOSER_MAKE: Point = Point::new("tactics.proposer_make", 4);
pub static END_ROOTS_MADE: Point = Point::new("tactics.end_roots_made", 4);
pub static PROPOSER_BELOW: Point = Point::new("tactics.proposer_below", 4);
pub static SEARCHER_SEARCH: Point = Point::new("tactics.searcher_search", 4);
pub static DECIDER_CHOOSE: Point = Point::new("tactics.decider_choose", 4);
pub static DECIDER_ENOUGH: Point = Point::new("tactics.decider_enough", 4);
pub static GATHER_ROW: Point = Point::new("tactics.gather_row", 4);

// PLAN 79.93: the worth door (shell.rs `Worth`) and the state a step leaves (replies.rs `state_left`).
pub static WORTH_OF: Point = Point::new("tactics.worth_of", 4);
pub static STATE_LEFT: Point = Point::new("tactics.state_left", 4);

// PLAN 79.94: the replies of the other side the stretch opened (a position made of each).
pub static STRETCH_REPLY: Point = Point::new("tactics.stretch_reply", 4);

// PLAN 79.96 (C): the counts for the chance to come, gathered and not used: replies answered by a line standing, replies opened as defences, defences that broke the step.
pub static REPLY_ANSWERED: Point = Point::new("tactics.reply_answered", 4);
pub static DEFENCE_OPENED: Point = Point::new("tactics.defence_opened", 4);
pub static DEFENCE_BROKE: Point = Point::new("tactics.defence_broke", 4);

// PLAN 79.92: the imagined ends kept in the working memory (`subgoal::kept`): a reading found again where its entry stands unmarked, and made anew (counted beside `tactics.end_imagined`, which is the making).
pub static KEPT_FOUND: Point = Point::new("tactics.kept_found", 4);
pub static KEPT_MADE: Point = Point::new("tactics.kept_made", 4);
/// The pictures of an end at a place made through the one door (`kept::pictures_at`, not kept as entries), counted apart from the lists (`kept_found` and `kept_made` are the lists).
pub static KEPT_PICTURE_MADE: Point = Point::new("tactics.kept_picture_made", 4);

// PLAN 79.98: the readings set aside for a proposal of a higher key (`roots::decide_through`), and taken up again from their kept arena; the rank of the end without its price (`kept::rank`); the rows of progress gathered, read by no decision.
pub static ASIDE_SET: Point = Point::new("tactics.aside_set", 4);
pub static ASIDE_TAKEN_UP: Point = Point::new("tactics.aside_taken_up", 4);
pub static END_RANK: Point = Point::new("tactics.end_rank", 4);
pub static PROGRESS_KEPT: Point = Point::new("tactics.progress_kept", 4);
pub static PROGRESS_LOST: Point = Point::new("tactics.progress_lost", 4);
pub static PROGRESS_KEPT_PROVEN: Point = Point::new("tactics.progress_kept_proven", 4);
pub static PROGRESS_LOST_PROVEN: Point = Point::new("tactics.progress_lost_proven", 4);

// PLAN 79.99: the rows of calibration of the weight of a line, by halvings of the weight (row 0: weight 1; row n: from 2^-n up to under 2^-(n-1); the last row every lighter one): positions the maker read, and of them those under the settled strategy of a proven goal. Gathered, read by no decision.
pub static WEIGHT_READ_0: Point = Point::new("tactics.weight_read_0", 4);
pub static WEIGHT_READ_1: Point = Point::new("tactics.weight_read_1", 4);
pub static WEIGHT_READ_2: Point = Point::new("tactics.weight_read_2", 4);
pub static WEIGHT_READ_3: Point = Point::new("tactics.weight_read_3", 4);
pub static WEIGHT_READ_4: Point = Point::new("tactics.weight_read_4", 4);
pub static WEIGHT_READ_5: Point = Point::new("tactics.weight_read_5", 4);
pub static WEIGHT_READ_6: Point = Point::new("tactics.weight_read_6", 4);
pub static WEIGHT_READ_7: Point = Point::new("tactics.weight_read_7", 4);
pub static WEIGHT_READ_8: Point = Point::new("tactics.weight_read_8", 4);
pub static WEIGHT_READ_9: Point = Point::new("tactics.weight_read_9", 4);
pub static WEIGHT_PROVEN_0: Point = Point::new("tactics.weight_proven_0", 4);
pub static WEIGHT_PROVEN_1: Point = Point::new("tactics.weight_proven_1", 4);
pub static WEIGHT_PROVEN_2: Point = Point::new("tactics.weight_proven_2", 4);
pub static WEIGHT_PROVEN_3: Point = Point::new("tactics.weight_proven_3", 4);
pub static WEIGHT_PROVEN_4: Point = Point::new("tactics.weight_proven_4", 4);
pub static WEIGHT_PROVEN_5: Point = Point::new("tactics.weight_proven_5", 4);
pub static WEIGHT_PROVEN_6: Point = Point::new("tactics.weight_proven_6", 4);
pub static WEIGHT_PROVEN_7: Point = Point::new("tactics.weight_proven_7", 4);
pub static WEIGHT_PROVEN_8: Point = Point::new("tactics.weight_proven_8", 4);
pub static WEIGHT_PROVEN_9: Point = Point::new("tactics.weight_proven_9", 4);
pub static WEIGHT_READ: [&Point; 10] = [&WEIGHT_READ_0, &WEIGHT_READ_1, &WEIGHT_READ_2, &WEIGHT_READ_3, &WEIGHT_READ_4, &WEIGHT_READ_5, &WEIGHT_READ_6, &WEIGHT_READ_7, &WEIGHT_READ_8, &WEIGHT_READ_9];
pub static WEIGHT_PROVEN: [&Point; 10] = [&WEIGHT_PROVEN_0, &WEIGHT_PROVEN_1, &WEIGHT_PROVEN_2, &WEIGHT_PROVEN_3, &WEIGHT_PROVEN_4, &WEIGHT_PROVEN_5, &WEIGHT_PROVEN_6, &WEIGHT_PROVEN_7, &WEIGHT_PROVEN_8, &WEIGHT_PROVEN_9];

// PLAN 79.117: the door `setter` (subgoal/setter.rs): the setter's one asking of the sequences of a position, and one segment of a sequence read on a position of the setter's own.
pub static SETTER_SET: Point = Point::new("tactics.setter_set", 4);
pub static SETTER_SEGMENT: Point = Point::new("tactics.setter_segment", 4);
