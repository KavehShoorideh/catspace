"""THE ONE LIMITS FILE of the experiment `explain` (branch `explain`, 2026-12-18). Every number is named here. INVENTED marks a number nobody derived: a
debt, visible here, that may live only on this branch."""

# THE POOL: the strong players' games (`macro_states/limits.POOLS["2500"]`), where what is not material shows most.
POOL = "2500"

# INVENTED. How many games are looked through for mistakes, and how many mistakes are kept from one game (one: the mistakes of a game are not independent).
GAMES = 500
MISTAKES_A_GAME = 1

# INVENTED. No move before this ply is looked at (the opening is known by heart, not reasoned).
FIRST_PLY = 10

# INVENTED. The depth of the outside program's first look at every move of a game. A mistake it finds is then asked again at the setting of the branch
# `threats` (`threats/limits.OUTSIDE_DEPTH`, `OUTSIDE_LINES`), and kept only if the fall is still there.
SCAN_DEPTH = 10

# INVENTED. The most positions one question of the reader may make here (the reader's own fuse is 400000; at this one a middlegame position costs about
# ten seconds). What the reader does not decide within it counts as not explained.
FUSE_POSITIONS = 30_000

# How many plies of the outside program's line are read for what it wins (the kinds of mistake). INVENTED.
LINE_PLIES = 6

SEED = 20261218

# INVENTED. How many plies on the two lines of a contrast are read (the line after the mistake, the line after the outside program's best move).
CONTRAST_PLIES = 10

# INVENTED. The settings of the reader that `deeper.py` asks in turn: a name, the fuse, and the depth in plies of each order (the highest order is the
# last one named). The first is the setting of the measure so far. At a fuse of 3000000 the first deeper setting had not ended in 20 minutes on 11
# workers and was stopped; ten times the first fuse is what is asked.
LADDER = [("as it was", 30_000, {0: 1, 1: 7, 2: 7}),
          ("more positions", 300_000, {0: 1, 1: 7, 2: 7}),
          ("longer lines", 300_000, {0: 1, 1: 11, 2: 11}),
          ("a third order", 300_000, {0: 1, 1: 11, 2: 11, 3: 9})]

# INVENTED. `puzzle.py`: the seconds the outside program is given for each move of the position, when it is asked what every move comes to (the
# crutch beside the reader's word; Kaveh 2026-12-18: "you don't need to be running any heavy loads").
PUZZLE_SECONDS_A_MOVE = 1.0

# THE KINDS OF THE READER that `kinds_table.py` asks side by side: a name, and the numbers of the reader's limits file it sets (`threats/limits.py`).
KINDS = [("by order alone, the kind kept", {"MATE_PROOF_POSITIONS": 0, "MATERIAL_PROOF_POSITIONS": 0, "MATERIAL_BY_ORDER": True}),
         ("mate by proof, material by order", {"MATE_PROOF_POSITIONS": 20_000, "MATERIAL_PROOF_POSITIONS": 0, "MATERIAL_BY_ORDER": True}),
         ("mate and material by proof", {"MATE_PROOF_POSITIONS": 20_000, "MATERIAL_PROOF_POSITIONS": 20_000, "MATERIAL_BY_ORDER": False}),
         ("mate by proof, material by both", {"MATE_PROOF_POSITIONS": 20_000, "MATERIAL_PROOF_POSITIONS": 20_000, "MATERIAL_BY_ORDER": True})]

# `first_numbers.py`. INVENTED: how many games that ended in mate are read (the pool `all`), how many plies before the mate the positions are taken
# (the mating side to move), and the fuse of each asking.
# (The first asking did not end in 25 minutes and was stopped by its limit: the proof search had no limit of depth then; see
# `threats/limits.PROOF_OWN_MOVES`.)
FIRST_GAMES = 300
FIRST_PLIES_BEFORE = (3, 5, 7, 9, 11)
FIRST_FUSE = 50_000
FIRST_KINDS = ("default", "mobility", "conditions", "region")

# ------------------------------------------------------------------------------------------------------------ what a quiet position is (`quiet.py`)
# INVENTED. How many games of the pool are read, and how many positions are drawn from each (from `FIRST_PLY` on).
QUIET_GAMES = 100
QUIET_POSITIONS_A_GAME = 10
# INVENTED. A move is NEAR the best when its expected score is within so much of the best move's (two readings, printed side by side).
QUIET_NEAR = (0.05, 0.10)
# INVENTED. The edges of the groups by how many plies down the outside program's best line the first taking, check or promotion comes.
QUIET_EDGES = (0, 1, 2, 4, 6, 10)
# INVENTED. The most seconds the outside program may take on one position with every move scored; a position cut by it is counted and kept with
# the depth it reached (2026-12-19: a first run with no such limit and no record of its progress did not come back within its hour).
QUIET_SECONDS_MOST = 20.0
# INVENTED. The depth the outside program scores every move to here (Kaveh: "you don't need to be running any heavy loads"). WHY NOT the 14 of
# `threats/limits.OUTSIDE_DEPTH_ALL_MOVES`: measured 2026-12-19 at 10 s of one core a position with a long tail.
QUIET_DEPTH = 12

# ------------------------------------------------------------------- when a fact becomes true, a fact about the future (`leads_to.py`)
# INVENTED. How many games of the pool are read (`QUIET_POSITIONS_A_GAME` positions each, scored as in `quiet.py`: `QUIET_DEPTH`, `QUIET_SECONDS_MOST`).
LEADS_GAMES = 300
# INVENTED. How many plies of the outside program's line after a move are THE FUTURE of that move (read on past it while the line goes on taking).
LEADS_HORIZON = 8
# INVENTED. A claim is printed only where at least so many positions of EACH half of the games hold both a move that makes the fact change and one
# that does not.
LEADS_LEAST_POSITIONS = 30
# INVENTED. How many claims a table prints.
LEADS_SHOWN = 15
# Material is WON or LOST in the future of a move when the balance has moved by at least the standard worth of the smallest unit (not invented).
LEADS_MATERIAL = 1

# --------------------------------------------------------------------------- do the claims choose a move (`claims_choose.py`)
# THE KINDS OF THE CHOOSER, asked side by side. `sum`: the score of a move is the sum, over the changes it makes, of the difference the claim was
# counted at (near the best with the change less without, `leads_to.table`). `logit`: the conditional logit of discrete choice (McFadden 1974), one
# weight a change, fitted so that a move near the best is the one chosen among the quiet moves of its position.
CHOOSER_KINDS = ("sum", "logit")
# INVENTED. The penalty on the squared weights of the kind `logit`.
CHOOSER_PENALTY = 1.0
# INVENTED. A position is NARROW when at most so many of its quiet moves are near the best (and at least one is).
CHOOSER_NARROW = 2

# ------------------------------------------------------------------------------- the ladder of claims and their context (`ladder.py`)
# INVENTED. The penalty on the squared weights of the fit that gives each change its own part of a future fact (ridge regression).
LADDER_PENALTY = 1.0
# INVENTED. Two facts are ONE EVENT when, of the safe quiet moves that change either, at least this share change both.
LADDER_TIE = 0.5
# INVENTED. How many claims are followed at each level back from material won (the first number: level 1).
LADDER_WIDTH = (6, 3, 2)
# INVENTED. A context is printed only where the claim can be compared in at least so many positions on each side of it, in each half of the games;
# and how many contexts a claim prints.
LADDER_CONTEXT_LEAST = 20
LADDER_CONTEXTS = 2

# ------------------------------------------------------------------ how a move stands to a goal: reaches, threatens, allows, denies (`goal_reach.py`)
# THE FAMILIES asked side by side, each a set of the ways a move stands to the goals that the claims name.
REACH_FAMILIES = (("reaches", ("now",)), ("reaches, threatens", ("now", "threat")), ("reaches, allows, denies", ("now", "allows", "denies")),
                  ("reaches, threatens, allows, denies", ("now", "threat", "allows", "denies")))

# --------------------------------------------------------------------------------- the player on claims (`claim_player.py`)
# What a move is scored on among the moves the reader holds equal: a family of `REACH_FAMILIES`, by its readings (set after the table of
# `goal_reach.py` of 2026-12-19; the kinds stay side by side there).
# WHY NOT the wider families: on 3000 positions they chose no better than `reaches` alone (near the best 56.6 percent against 57.8, 56.3 and 56.6).
PLAYER_FAMILY = ("now",)
# The claims are learned on the games from this number on (the 300 of `leads_to.py`) and the player is asked on the games before it (the 100 of
# `quiet.py`, whose every legal move the outside program scored).
PLAYER_LEARNS_FROM_GAME = 100
# INVENTED. How many of the claims that fired are said with a move.
PLAYER_REASONS = 3

# ------------------------------------------------------------------------------------------------------------ the race for a target (`pawn_race.py`)
# INVENTED. How many moves of its own a unit is rolled forward to bear on a target (`discovery/regress.reach_price`).
RACE_MOVES = 3
# INVENTED. How many plies of the game from the position a pawn is watched for being taken.
RACE_PLIES = 24
# THE DOOR: WHAT COUNTS AS BEARING ON A SQUARE NOW in the race (`pawn_race.arrivals`; 2026-12-22, SYSTEM_SPEC 9, "DERIVED FACTS"). `geometry`, the kind
# kept: a unit that attacks the square bears on it. `bears`: a unit TIED OFF the square (`rules/derived/chess_ties.gdl`: tied on a line the square is
# not on) does not bear and is left out of the race. SET by a printed table (`derived_choose.py race`, one run, 3000 positions): `bears` asked. The
# marks of the plan differ in 4.11 percent of the moves, in 888 positions; the quiet choice is level (57.92 against 57.79 percent near the best,
# 0.1665 against 0.1674 expected score given up). WHY NOT `geometry`: it counts as a guard a unit that cannot take; it is kept for the comparison.
RACE_BEARING_KINDS = ("geometry", "bears")
RACE_BEARING = "bears"
# INVENTED. How many games of the pool are read (`QUIET_POSITIONS_A_GAME` positions each).
RACE_GAMES = 300

# THE TACTIC OF THE SIDE TO MOVE, ASKED BEFORE THE CLAIMS: a door with two kinds (SYSTEM_SPEC 9, "TACTICS FIRST, GOAL REGRESSION WHERE THERE IS NONE";
# Kaveh 2026-12-20). `tree`: the reader is asked the most the mover obtains by a tree of its own threats; where that is above the best of the safe
# moves its first move is played. `none`, the kind kept: the mover is counted only what a move takes at once. WHY NOT `none` (2026-12-19,
# `missed.py`): where the best move was held equal and the lines parted in material, the best move won by a quiet move the account could not say.
# Which is asked is set by the printed table of `tactic_first.py`.
PLAYER_TACTIC_KINDS = ("tree", "none")
PLAYER_TACTIC = "tree"

# INVENTED. `deep_quiet.py`: the least expected score given up for a quiet loss to be read deeper, the depth the outside program is asked to there,
# and the most seconds a move.
DEEP_GIVEN_UP = 0.30
DEEP_DEPTH = 22
DEEP_SECONDS_MOST = 15.0

# THE QUIET CHOICE OF THE PLAYER, a door with kinds (SYSTEM_SPEC 9, "THE PLAN OF EACH SIDE, AND THE QUIET CHOICE BY THE RACE OF THE TWO PLANS"; Kaveh
# 2026-12-20: "Build it"). Set by the printed table of `plan_choose.py` (3000 positions, each half asked by the weights of the other, one run):
# `plan_learned` (asked): the marks of the race of the two plans scored with the claims; near the best 57.8 percent, both halves above the claims.
# `claims`, the kind kept: 56.6 percent. WHY NOT: it reads neither side's plan.
# `plan_rule`: 53.7 percent. WHY NOT: where the mover is first it throws out moves that meet the other side's plan, which the learned weights hold
# worth as much as advancing its own.
# `plan_wide` (2026-12-21, the table of `plan_wide_choose.py`, the same 3000 positions, one run): the three widenings together 56.7 percent, each
# alone 57.9 (`wide`), 57.1 (`held`), 57.9 (`shown`), against 57.8 for `plan_learned` read again. WHY NOT: none is above the kind asked.
# With `held_first` in place of `held` (the defect traced): 57.8 alone and 57.8 for the three together: level with the kind asked, not above.
# `plan_wide_rule`, the loop as a rule: 51.4 percent. WHY NOT: as `plan_rule`, it throws out moves the learned weights hold good.
PLAYER_QUIET_KINDS = ("plan_learned", "claims", "plan_rule", "plan_wide", "plan_wide_rule")
PLAYER_QUIET = "plan_learned"

# THE PLAN WIDER, HELD AND SHOWN: three doors of `plan_wide.py` (SYSTEM_SPEC 9, "THE PLAN WIDER, HELD AND SHOWN"; Kaveh 2026-12-21: "Ok fix these").
# Which is asked is set by the printed table of `plan_wide_choose.py`; the kinds before are kept, each with its why-not.
# THE KINDS OF WISH a plan is read on, of `plan_wide.WISHES`. The kind kept: `("unit",)`. WHY NOT: the traced quiet losses need a line toward the
# king, a king kept safe, a unit shut in, and a unit is none of them.
PLAN_WISHES = ("unit", "shut", "king")
# `held`: the plan a side had when it was last to move stays its plan while a wish on that target stands. `nearest`, the kind kept: read fresh each
# move. WHY NOT: a move was read for whichever wish was nearest after it, not for what it did to the wish the side was after.
# `held_first` (2026-12-21): the held plan only while no wish of the side is nearer. WHY NOT `held`, traced position by position (91 better, 110
# worse than `nearest`): it followed the held target alone, so a move that gave the other side a new, nearer wish bore no mark `allows` (10413 such
# marks lost on 87740 moves), and a side was read as after a slower wish while a unit fell now.
PLAN_HELD_KINDS = ("held_first", "held", "nearest")
PLAN_HELD = "held_first"
# `shown`: the other side's plan is said with certainty where the move it just made advanced it, and the race is apart by that. `none`, the kind
# kept: its nearest wish is taken for its plan. WHY NOT: a guess and a plan the other side acted on were held alike.
PLAN_SURE_KINDS = ("shown", "none")
PLAN_SURE = "shown"

# INVENTED. The seconds and the threads the outside program gets on one position of the suite `assets/suites/ENGINE_BLIND.epd` (`engine_blind.py`): "a
# reasonable value", not a load. A claimed draw is counted as misjudged when the program's score is at least this many hundredths of a pawn from level.
BLIND_SECONDS = 2.0
BLIND_THREADS = 8
BLIND_OFF_LEVEL = 100
# INVENTED, the validation `engine_blind deep`: the positions of the one long look, the positions a move and the most plies of a game the program plays
# against itself, the megabytes of its table, and the seconds after which one question is given up (THE EXPIRY).
BLIND_THINK_POSITIONS = 100_000_000
BLIND_PLAY_POSITIONS = 500_000
BLIND_PLAY_PLIES = 300
BLIND_HASH_MB = 256
BLIND_TASK_SECONDS = 1800

# THE JUDGING OF THE WAYS (`ask_judge.py`; SYSTEM_SPEC 9, "DERIVED FACTS", the bones, stage C). INVENTED: the size of a measurement, no setting of the player.
JUDGE_GAMES = 30           # games of the pool read, every position of each (about 2300 positions, under 20 s; 200 was asked for once a stage)
JUDGE_TASK_SECONDS = 300   # THE EXPIRY of one game
JUDGE_SHOWN = 12           # the largest disagreements printed

# WHICH MOVES ARE HELD EQUAL BEFORE THE QUIET CHOICE (`claim_player.Player.choose`, step (1); SYSTEM_SPEC 9, "DERIVED FACTS", (12) to (14)). A door.
#   `reader`            the reader's safe moves alone. WHY NOT (`ask_net`, 2026-12-22, 1000 positions, one run): among the moves it held equal the
#                       reasoning's account (what the move takes less the other side's `gain` after it, by the way `joint`) drops some in 15.6
#                       percent of the positions, and there one of the kept at random is near the best in 55.6 percent against 50.4.
#   `reader_then_ask`   of the reader's equal moves, those with the greatest account by the reasoning (`ask_net.kept`).
PLAYER_EQUAL_KINDS = ("reader", "reader_then_ask")
PLAYER_EQUAL = "reader_then_ask"

# ------------------------------------------------------------------- how long a fact lasts (`life.py`; SYSTEM_SPEC 9, 'DERIVED FACTS', (73))
# INVENTED. How many games of the pool are read, whole, from `FIRST_PLY` on.
LIFE_GAMES = 2000
# The plies at which the share of episodes still standing is printed (a choice of what to show, powers of two).
LIFE_PLIES = (1, 2, 4, 8, 16)
# INVENTED. A row is printed only where it rests on at least so many episodes.
LIFE_LEAST = 200

# THE SAYINGS BESIDE THE OUTSIDE PROGRAM (`explain/sayings.py`, roadmap R8). INVENTED, both.
SAYINGS_LEAST = 30       # a line of the table is read only where at least this many positions hold both kinds of move
SAYINGS_ERRORS = 2.0     # a saying is told apart where its mean is past this many standard errors, with one sign in both halves of the games
SAYINGS_WAIT_GAMES = 300 # the games `sayings wait` reads (every position from `FIRST_PLY` on, every legal move marked: about half a second a position)
SAYINGS_CHOOSING_GAMES = 2000   # INVENTED: the games numbered below this choose the sayings shown; the rest are held out and read once
