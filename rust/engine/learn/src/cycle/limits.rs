//! PLAN 81 (SYSTEM_SPEC 9, THE WHOLE CYCLE; SYSTEM_SPEC 11, every numbered limit a named variable in one file of its piece). THE LIMITS OF THE CYCLE'S PIECES.
//! EVERY NUMBER HERE IS INVENTED FOR AN EXPERIMENT ON A BRANCH (ledger row 105 (c): invented numbers are allowed inside experiments and nowhere on main). None is
//! justified; each is named so that it can be seen and changed.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    // ---------------------------------------------------------------------------------------------------------------------------- the split of the games
    /// the shares, in tenths, of the games by the hash of a game's name: the proposer's own, the measure's fitting games, the choosing set, the sealed set
    pub share_propose: u64,
    pub share_fit: u64,
    pub share_choosing: u64,
    pub share_sealed: u64,
    // ---------------------------------------------------------------------------------------------------------------------------- the student
    /// the weight of the squared size of the weights in the fit (a ridge): it keeps a weight finite where a fact marks only accepted moves
    pub student_ridge: f64,
    /// the most steps of the fit (Newton's method with halving)
    pub student_steps: usize,
    /// the fit stops when no weight moves by more than this
    pub student_still: f64,
    // ---------------------------------------------------------------------------------------------------------------------------- the proposer
    /// how many of the proposer's decisions are read in one cycle (every option of each)
    pub propose_decisions: usize,
    /// how many of those decisions are read again to write the shortlist out in full
    pub propose_write_decisions: usize,
    /// how many candidates one cycle hands to the gate
    pub propose_per_cycle: usize,
    /// how many of the best counted patterns are written out in full before the choice among them
    pub propose_shortlist: usize,
    /// of how many of the best patterns the forms with one row negated are also scored
    pub propose_negated: usize,
    /// the rows examined at most by one matching of one fact on one option (the matcher's fuse)
    pub match_fuse: u64,
    // ---------------------------------------------------------------------------------------------------------------------------- the reader of a line (plan 83)
    /// the most plies one line is followed
    pub line_most_plies: usize,
    /// the teacher's depth and its count of lines where a kind of the reader asks it
    pub line_teacher_depth: u32,
    pub line_teacher_lines: u32,
    /// the score, in the teacher's own unit, given to a line it words as a forced end
    pub line_end_score: f64,
    /// the positions one question of a threat by order may make (INVENTED, a fuse: past it the kind says nothing and the line ends as not said)
    pub line_order_fuse: u64,
    // ---------------------------------------------------------------------------------------------------------------------------- the reader by small trees
    /// INVENTED, all three (an experiment's numbers; `cycle::trees`): the depth of a tree, the count of trees, the share of a leaf's step that is taken
    pub trees_depth: usize,
    pub trees_rounds: usize,
    pub trees_rate: f64,
    /// INVENTED, both (an experiment's numbers; `cycle::bound`): the least options of the fitting games a shape of an instance must stand on to get a weight; the most bindings of one fact read on one option
    pub bound_least: u64,
    pub bound_most: usize,
    // ---------------------------------------------------------------------------------------------------------------------------- the working space's learning (plan 88, `cycle::space`)
    /// INVENTED, both: the class of a move the teacher scored, read off the teacher's expected score of the game for the mover after that move (0 lost, a half
    /// drawn, 1 won): at or above `space_win_at` the class win, at or below `space_loss_at` the class loss, between them draw. They bound which of the three
    /// classes the estimate is fitted to for a move, and which moves the stage `compare` counts as winning or losing.
    pub space_win_at: f64,
    pub space_loss_at: f64,
    /// INVENTED: the positions the deciding side is taken to have left for the game at every position the stage `play` decides, and for the mover (`Time::left`;
    /// the clock `EvenShare` shares it over the moves still to go)
    pub space_left: u64,
    /// INVENTED: the most halvings of one Newton step of the estimate's fit (past them the step is not taken and the fit stops)
    pub space_halvings: usize,
    /// INVENTED (plan 88 stage S1): the positions one asking of the calculator may read in THE SETTLING of the stage `play`, where, after a decision is logged,
    /// every cell of its table that takes part and is not answered for good is asked again (in the learning there is no clock). It bounds the work of the
    /// settling, one cell at a time; a cell that runs past it stays unknown and is counted. Its value is the cycle's fuse for one question of a threat by
    /// order (`line_order_fuse`), forty times the first allowance of a cell in a decision (`cs_workspace::Limits::ask_step`).
    pub space_settle: u64,
    /// INVENTED (plan 88 stage S2c): the positions THE FINISHING of the stage `play` may read for one decision, where, after the decision is logged, every
    /// producer not done is stepped on (in slices of `cs_workspace::Limits::producer_step`, the producers in turn as the controller steps them) until it is done or
    /// this is spent (in the learning there is no clock). A decision cut by it is counted. Its value is twenty times the share of one decision of the positions
    /// the side is taken to have left (`space_left` over `cs_workspace::Limits::moves_to_go`, 10_000), with no reason beyond being well above it.
    pub space_finish: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { share_propose: 1, share_fit: 2, share_choosing: 5, share_sealed: 2, student_ridge: 1.0, student_steps: 30, student_still: 1e-6, propose_decisions: 400, propose_write_decisions: 44, propose_per_cycle: 8, propose_shortlist: 200, propose_negated: 60, match_fuse: 200_000, line_most_plies: 40, line_teacher_depth: 12, line_teacher_lines: 3, line_end_score: 10_000.0, line_order_fuse: 20_000, trees_depth: 2, trees_rounds: 40, trees_rate: 0.3, bound_least: 30, bound_most: 16, space_win_at: 0.75, space_loss_at: 0.25, space_left: 300_000, space_halvings: 20, space_settle: 20_000, space_finish: 200_000 }
    }
}

/// PLAN 88 stage S21 (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games", piece 3 (b)): THE LIMITS OF THE MEASURE OF
/// PAIRED GAMES (`cycle::paired`), kept apart from `Limits` so that adding them changes the key of no measure made before (`OwnOrderOnTheLog` hashes `Limits`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairedLimits {
    /// INVENTED (the number the match harness `the_games` has played since plan 88 stage S3, "so that the games differ"): the plies drawn at random from the
    /// game's start by the hash of an opening's seed (`player::play`'s `random_plies`) that make an opening; every game of the measure starts there.
    pub random_plies: usize,
}

impl Default for PairedLimits {
    fn default() -> Self { PairedLimits { random_plies: 2 } }
}
