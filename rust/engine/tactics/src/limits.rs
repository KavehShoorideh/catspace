//! PLAN 79.78 (SYSTEM_SPEC 11 block "Every numbered limit in code is a named variable exposed in one file of its crate"; ledger row 87; piece: tactical reasoner, layer 4).
//! THE ONE LIMITS FILE OF LAYER 4. Every number that bounds work in this crate is a named field or constant HERE, with its default and one line saying what it bounds. A caller passes a `Limits` in (the drivers take theirs from this file or from a command-line flag that defaults to it);
//! no number that bounds work is written bare in a body and none is read from the environment. A limit stays a debt against the rule of principled limits (2026-10-10): this file makes each one visible, it does not justify any of them.
//! Not limits (said, so that they are not read as ones): `subgoal::arena::INF` (the sentinel of an unreachable sum), the number of places or kinds a game has, the width of a printed list.

/// The limits of one analysis and of the stretch search that shares its heap. `Limits::default()` is the table of defaults below; `Limits::new(k, nodes)` is the default with those two set (what every caller that names only them gives).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// the own moves a goal may take to be had whole (the tree's depth of removal)
    pub k: u32,
    /// the goals the arena may open in one analysis (what was the environment variable READ_NODES)
    pub nodes: u64,
    /// the assignments of means to the parts of an 'and' tried at one reading
    pub assign_fuse: u32,
    /// the candidate ways kept for a goal when an 'and' is composed
    pub cand_keep: usize,
    /// the ways an 'and' is had that are kept (the cheapest)
    pub and_keep: usize,
    /// the own moves one ASKING of a stretch reads to (PLAN 79.94: the argument of the asking, given by the proposal; a line longer than this is left UNREAD, never refuted; the default is the depth a first asking of a plain stretch starts from)
    pub stretch_depth: u32,
    /// the positions of all the stretches of one analysis that may be opened
    pub stretch_nodes: u64,
    /// PLAN 79.94: the own moves the FIRST asking of the end of the game for us reads to (the stretch for a root of the stake `Win`); it is no limit of how far: a reading that comes back unread at `n` own moves is offered again at `n + 1` by the proposer (`Proposer::below`), as deep as the order of the agenda and the decider's stop allow
    pub win_first: u32,
    /// PLAN 79.83: the positions the stretch of the first stage may open
    pub win_nodes: u64,
    /// PLAN 79.94: the own moves the FIRST asking of a gain reads to (the stretch for a root of gain: a taking that keeps its gain after every reply); no limit of how far, as `win_first`
    pub gain_first: u32,
    /// PLAN 79.86: the positions the stretch of a worth stage may open
    pub gain_nodes: u64,
    /// PLAN 79.93: the given worth a taking must be at least, for the stretch for a gain to count it (the group of units a proposal is about; 0: every taking counts). DEBT: a given table of worths, ledger rows 99 and 94, which the exchange also reads.
    pub gain_least: i64,
    /// PLAN 79.93: the chance that a goal not yet read is had, for each own move it is said to need (the chance of an unread goal is this to the power of its own moves). DEBT: stands for the counted chance that a goal of this kind at this nearness is had, from the gathered in-game rows, ledger rows 86 and 95.
    pub unread_per_move: f64,
    /// PLAN 79.94: the seconds one move of the decision may use before the decider stops it (the clock is read once per proposal, in `roots::decide_through`; what it cut is listed unread in the `Decision`). The caller sets it from the clock of the game. DEBT: this default stands where a caller gives none; it is a number of time, not a depth, and no answer is read from it.
    pub move_seconds: f64,
    /// PLAN 79.98 (SYSTEM_SPEC 11 "Progress is a rank on the goal ..."; ledger row 103): a proposal's reading is SET ASIDE, unread, when its best item's key falls below the key of the next proposal in the agenda, and taken up again from its kept arena when its turn comes; false: every proposal is read whole before the next is looked at (as before 79.98). For the measure of the one against the other (`kept_print` and `puzzle_print` take `--aside on|off`).
    /// 79.98 READ: FALSE BY DEFAULT. Built and equal on its tests, but it saves no seconds (a reading set aside is nearly always taken up again: the decider may not stop while an unread end could change the choice) and with it on a step proven by the test of one move is no longer said as the end won; on again when a calibrated chance lets a goal be left unread for good (ledger rows 102, 103).
    pub aside_between: bool,
    /// PLAN 79.99 (SYSTEM_SPEC 11 "The weight of a line ..."; ledger rows 104, 103, 92): the chance of an UNREAD position of a stretch in the arena's key is the WEIGHT of its line (its parent's weight over the count of legal replies the defending side had there; root 1; a forced reply keeps it whole) in place of the placeholder; false: the placeholder as before (79.99 BUILT: FALSE BY DEFAULT: the fixture counts hold at their floors with it on (property (b)) but on the 12 held lines 3 lines that ended no longer do (property (f)); the weight is made and its calibration rows gathered either way, read by no decision). DEBT: pictures, defects and the proposals not yet made have no line of replies and keep their chance.
    /// 79.99 READ, DIAGNOSED 2026-12-06: TRUE BY DEFAULT. With it on the kept set of ends in three reads 82 and 81 of 100 against 38. The walk took the FIRST stretch that settled, so the order of the reading was its choice among stretches that all met the target and any change of order changed its line (the weight was asked off by the walk's driver: a split). PLAN 79.100 (1), (3): the walk keeps reading after the first stretch settles and takes the best by one order (`subgoal::stretch`'s `order_key`), the split is removed, and the weight is asked of the walk as of every other reading.
    pub weight_orders: bool,
    /// PLAN 79.96 (A): at a step of ours after which ONE own move is left, the lines standing after it (our steps that reach the floor with the other side given no move) are read first, and a reply is opened only where no line standing holds after it; false: every reply is opened. The check of the plan passed (first step and verdict equal, record by record, with it on and off, the clock off: 300 records of ends in one, ends in two and easy, 0 differ). FALSE BY DEFAULT since the 79.96 READ: under the clock it is dearer than what it saves (the goal of the end is imagined anew at the position after every reply, where opening the reply only makes a position), see that READ; to be on again when the test of a line is cheaper than the opening it saves. DEBT: a replay of the lines, not yet the cohesion chance of ledger row 102.
    pub lines_first: bool,
    /// PLAN 79.94: the instant the seconds of the move end (set by `roots::decide_through` from `move_seconds` where it starts; None: no clock). A stretch that reaches it stops opening positions, as at the end of its budget of positions: what it leaves is UNREAD (`DropStats::spent`). It is the same clock as the loop's, given down so that one deeper asking cannot use more than the move's seconds; it decides no answer.
    pub read_until: Option<std::time::Instant>,
    /// PLAN 79.101 (SYSTEM_SPEC 11 block "How ideas are handled, and the bench"; ledger rows 105, 104, 103, 98): THE WHOLE READING, a MEASURING MODE of the bench (off by default, and it is meant to be: it is not a part of the engine left switched off). On: nothing ends the reading early (not the stop on a proven answer, not the decider's "nothing left could change it", not the prune of an item by the key of a plan or a stretch found, not the closing of what hangs below a settled or dead step, not the rules' end bound, not the skip of a step another picture already holds); the reading goes on until the heap is empty, or the items ONE reading (one arena of the decision) may open, `BENCH_NODES`, or the seconds of the move are spent, and every item made is recorded (`subgoal::bench`). The driver `decision/examples/bench_print.rs` sets it; no decision reads what it records.
    pub whole_reading: bool,
    /// PLAN 79.103 (SYSTEM_SPEC 11 block "A searcher answers in bounds ...", its correction (iii); ledger row 107): how the ONE stretch for a gain is read, set by the searcher by bounds in the limits it hands to the stretch, as `gain_least` is: true, the stretch does not stop at the first first step that settles; every first step that settles is kept with the net its worst line leaves, a first step is closed by the cut (a reply read that leaves it a net no greater than the best proven), and the reading ends when a net meets the greatest the rules allow or no open item is left. It is NOT the choice of which kind of searcher answers (that is made in one place, `roots::STANDARD_SEARCHER`): the searcher that returns the first proof leaves it false. No number: the cut is alpha-beta's at the root.
    pub settled_kept: bool,
    /// PLAN 79.102 (SYSTEM_SPEC 11 block "Every functional piece of a decision gives a standard output that can be printed"; ledger row 106): THE RECORD SWITCH given down to the pieces: on, each piece of a decision makes its standard record (`subgoal::record`); off (the default, on purpose: a measure), nothing is made. `roots::decide_through` sets it from the gathering switch (`Gathering::On`); no decision reads it.
    pub record: bool,
    /// PLAN 79.105 (SYSTEM_SPEC 11 block "The other side is read by the same decision, the asker turned round ...", (f)): THE DEPTH OF THE QUESTION AGAINST A STEP: how many times the other side's reading may itself ask what stands against its own steps by the kind `same_decision`; a decision of this depth 0 asks by the reference kind `end_and_exchange`. The other side's reading (the question against our step) is given one less. One to begin with; deeper is the same call.
    pub against_depth: u32,
    /// PLAN 79.105 (f), "the bound to beat": a PARAMETER of one inner decision, not a limit of work: the score, for the side that decides, at which the step the decision is asked about is already below the asker's next best candidate. The loop stops (`Stop::Beaten`) when a step of its own is proven to reach it. None: no bound (every decision but the one asked through `against`).
    pub to_beat: Option<f64>,
    /// PLAN 79.105 (8): a SWITCH FOR THE PRINT AND THE TESTS, never on in a decision: the door `against` is asked of EVERY candidate, so that a step that does not lead can be looked at. It changes no default.
    pub against_all: bool,
    /// PLAN 79.106 (SYSTEM_SPEC 11 block "The goals take turns ...", step (a); ledger row 111): A DEEPER ASKING OF A GOAL CONTINUES THE READING THAT WAS KEPT (the searcher keeps the reading of the end of the game for the length of the decision; what the count of own moves closed is opened again, nothing else is read again). ON by default. Off: every asking is a reading from the start. It exists for the test of sameness and for the comparison (the print), and is not a default anyone turns off.
    pub continue_reading: bool,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { k: DEFAULT_K, nodes: DEFAULT_NODES, assign_fuse: ASSIGN_FUSE, cand_keep: CAND_KEEP, and_keep: AND_KEEP, stretch_depth: STRETCH_DEPTH, stretch_nodes: STRETCH_NODES, win_first: WIN_FIRST, win_nodes: WIN_NODES, gain_first: GAIN_FIRST, gain_nodes: GAIN_NODES, gain_least: 0, unread_per_move: UNREAD_PER_MOVE, move_seconds: MOVE_SECONDS, lines_first: false, aside_between: false, weight_orders: true, read_until: None, whole_reading: false, settled_kept: false, record: false, against_depth: AGAINST_DEPTH, to_beat: None, against_all: false, continue_reading: true }
    }
}

impl Limits {
    /// The default with the own-move limit and the arena's budget given.
    pub fn new(k: u32, nodes: u64) -> Limits { Limits { k, nodes, ..Limits::default() } }
}

/// PLAN 79.105: the depth of the question against a step (`Limits::against_depth`): the other side's reading of a step of ours is itself a decision that asks, of its own steps, what stands against them by the reference kind. One; deeper is the same call.
pub const AGAINST_DEPTH: u32 = 1;
/// The own moves a goal may take, where the caller names none.
pub const DEFAULT_K: u32 = 3;
/// The goals the arena may open in one analysis, where the caller names none.
pub const DEFAULT_NODES: u64 = 4000;
/// The assignments of means to the parts of an 'and' tried at one reading (counted in `Stats::assign_fuse` when hit).
pub const ASSIGN_FUSE: u32 = 48;
/// The candidates kept per goal when an 'and' is composed.
pub const CAND_KEEP: usize = 40;
/// The ways an 'and' is had that are kept.
pub const AND_KEEP: usize = 6;
/// The own moves a first asking of a plain stretch reads to (the argument of an asking; a deeper asking is the proposer's).
pub const STRETCH_DEPTH: u32 = 2;
/// The positions a stretch search may open in one analysis.
pub const STRETCH_NODES: u64 = 1500;
/// PLAN 79.94: the own moves the first asking of the end of the game for us reads to (the end forced against every reply within this many own moves); a first asking only: a line left unread at it is asked again one own move deeper.
pub const WIN_FIRST: u32 = 2;
/// PLAN 79.83: the positions the stretch of the first stage may open in one analysis.
pub const WIN_NODES: u64 = 1500;
/// PLAN 79.94: the own moves the first asking of a gain reads to (the gain forced against every reply within this many own moves); a first asking only, as `WIN_FIRST`.
pub const GAIN_FIRST: u32 = 2;
/// PLAN 79.86: the positions the stretch of a worth stage may open in one analysis.
pub const GAIN_NODES: u64 = 1500;
/// PLAN 79.93: the chance of a goal not yet read, for each own move it needs (`Limits::unread_per_move`). DEBT: stands for the counted chance that a goal of this kind at this nearness is had, from the gathered in-game rows, ledger rows 86 and 95.
pub const UNREAD_PER_MOVE: f64 = 0.5;
/// PLAN 79.94: the seconds one move of the decision may use (`Limits::move_seconds`). DEBT: a stand-in for the seconds the clock of the game gives a move, which the caller sets; chosen as a little above the longest record of the fixtures before this plan (7.86 s, the units-won set, one core) so that no record is cut by it that was not before.
pub const MOVE_SECONDS: f64 = 8.0;
/// The nodes of the assignment of our units to the stops of a picture visited at most this many times for one picture (`subgoal::assign_stops`'s fuse, called from `drive::picture_way`).
pub const PICTURE_ASSIGN_FUSE: u32 = 20_000;
/// The nodes arrival's price of an end may use (the makers' `end_nodes`; a driver passes it to `drive::goal_at`, `held_goal`).
pub const END_NODES: u64 = 400_000;
/// The nodes the plan tree's walk may make (a root only: the driver plays the line itself).
pub const WALK_NODES: u64 = 1;
/// The own moves a driver plays down one line before it stops.
pub const LINE_MOVES: usize = 30;
/// How many of the heap's first openings a driver prints.
pub const PRINT_OPENINGS: usize = 30;
/// The seconds the other side's plain search is given a move in a driver's played line (the opponent's, not a bound on the reasoning of this layer).
pub const OPPONENT_SECONDS: f64 = 0.05;
/// PLAN 79.87: the positions the other side's plain search (the proof and the ledger reading together) is given a move in a driver's played line: about what `OPPONENT_SECONDS` read on this machine on 2026-12-05 (the median of the moves that used the whole clock in two played starts: the OBS lines of `subgoal_drive_print drive --seconds 0.05`), so a played line is the same on any machine.
pub const OPPONENT_NODES: u64 = 180_000;
/// PLAN 79.81: the seconds one puzzle of `decision/examples/puzzle_print.rs` may take; a puzzle that took longer counts as none (measured after the fact: the reading itself is bounded by its own budgets).
pub const PUZZLE_SECONDS: f64 = 30.0;
/// PLAN 79.81: the nodes the imagined end of a root may use when `puzzle_print` makes the roots of a position (`roots::Params::end_nodes`).
pub const PUZZLE_END_NODES: u64 = 200_000;
/// PLAN 79.81: the nodes the other side's reading of a root may use when `puzzle_print` makes the roots (`roots::Params::tree_nodes`).
pub const PUZZLE_TREE_NODES: u64 = 4000;
/// PLAN 79.83: the own moves the end imagined at the LAST own move of a stretch for the end of the game may take (one own move is left there: `roots::end_maker`).
pub const END_LEAF_K: u32 = 1;
/// PLAN 79.93: the own moves a kind of unit is said to need, before anything is read, where the side that would take a unit of it bears on one now (it takes it next move). A guess, `Near::read` false; stands for the nearness a proposer will count (ledger rows 86 and 95).
pub const NEAR_UNIT_BEARING: u32 = 1;
/// PLAN 79.93: the same where no unit of the kind is borne on (to bear on it, then to take it).
pub const NEAR_UNIT_FAR: u32 = 2;
/// PLAN 79.93: the own moves their end of our leader is said to need before it is read (the nearest it can be: imagining it from their side costs more than the rest of a decision, so the order is given by this guess and the reading is made only when the order asks).
pub const NEAR_THEIR_END: u32 = 1;

/// PLAN 79.99: the number of rows the calibration of the weight is printed in (halvings of the weight: 1, then below one down to a half, a quarter, and so on; the last row holds all that is lighter). A width of a printed table, not a limit of work.
pub const WEIGHT_ROWS: usize = 10;

/// PLAN 79.101: the items ONE reading (one arena of the decision, one heap) may open in the whole reading; the driver gives it as the budget of every kind (`nodes`, `stretch_nodes`, `win_nodes`, `gain_nodes`). An arena that reaches it leaves items unread and its position is saved `whole: false` and is not scored (`Limits::whole_reading`). A first value chosen from the smoke run of the plan so that most of its positions are read whole (at most 1,896 items made in one arena there, 10,474 opened over all the arenas of the largest position); a bound of the measuring mode, no part of any decision.
pub const BENCH_NODES: u64 = 20_000;
/// PLAN 79.101: the wall seconds the whole reading of ONE position may take in `bench_print record`; a position over it is saved `whole: false`. A first value chosen from the same smoke run (the longest position took 30.2 s on one core while five ran together); a bound of the measuring mode.
pub const BENCH_SECONDS: f64 = 60.0;

/// PLAN 79.111: the resolution of the integer values of the negamax reading of the other side (`subgoal::negamax`, kind `againsts::negamax`): a score of the game (0 to 1) is turned to the integer `round((score - 0.5) * VALUE_RESOLUTION)`, which is nought where the sides stand level and changes sign with the side. A unit of representation (a million parts to the score), not a limit of work and not a worth; it only has to be finer than any difference the worth makes.
pub const VALUE_RESOLUTION: f64 = 1_000_000.0;
/// PLAN 79.114: the own moves a goal may take in the reading that gives THE FIRST STEPS THE GOALS PROPOSE at a position (`subgoal::first_steps`, `FirstStepsBudget::own_moves`, which sets `Limits::k` there). NOT TUNED: the smallest value there is, a goal had at its first own move; chosen so that the question costs no more than the proposals answered at once (the first askings of `win_first` and `gain_first` are the proposers' and are not set by it). A value that lets the first steps equal a whole decision's is a question for the main agent's measure, not set here.
pub const FIRST_STEPS_OWN_MOVES: u32 = 1;
/// PLAN 79.117 STAGE 1: whether the rule of committing (`subgoal::setter::works`) accepts a sequence that is only PLANNED (shown by no proof and by no frame: the frames are stage 2). Said in the plan: stage 1 accepts it and the answer says "planned, not shown"; stage 2 turns it off when the frames exist. A choice of the plan, not tuned.
pub const ACCEPT_PLANNED_SEQUENCE: bool = true;
/// PLAN 79.118 (A): the most WAYS to the top goal the setter `end_first_hand_made` tries (a way is the choice of one means for each part of the goal that does not hold; way number 0 is tried first and another only where the shape of the sequence built on it fails). Unit: ways. NOT TUNED: a bound on work; the clock of the move ends the trying sooner.
pub const SETTER_WAYS_MOST: u32 = 4;
/// PLAN 79.118 (C): the most own moves the setter asks the nearest end of the other side's leader with (it asks with the decision's own `k` first and one own move more each time until an end is listed, the clock of the move is spent, or this many). Unit: own moves. NOT TUNED: a bound on work; where no end is listed within it the top goal has none.
pub const SETTER_END_OWN_MOVES_MOST: u32 = 5;
