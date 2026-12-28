"""THE ONE LIMITS FILE of the experiment `macro_states` (branch `macro-states`, 2026-12-18). Every number is named here. INVENTED marks a number nobody
derived: a debt, visible here, that may live only on this branch."""

# THE POOLS OF PLAYERS (a choice, named: "chances against whom"). Human games of one month, every time control the records hold, the games that ended
# in the normal way (not by the clock, not abandoned). `all`: the first file as it lies, every rating. `2500`: every file, both players rated 2500 or
# more on the site's own scale (Kaveh 2026-12-18: "human games, but filtered at very high level, let's say 2500 and above"); in these records those are
# three-minute games, and the site's scale is not the federation's.
RECORDS = "lichess_2019-01"
TERMINATION = "Normal"
POOLS = {"all": {"least_rating": 0, "files": 1}, "2500": {"least_rating": 2500, "files": None}}

# INVENTED. How many games are read and how many positions are taken from each (a few a game: positions of one game are not independent).
GAMES = 4000
POSITIONS_A_GAME = 5

# INVENTED. No position is taken before this ply: the first moves are one state for every game.
FIRST_PLY = 10

# How far on the next cell of a position is read: 2 plies, the same side to move again (the least step that keeps the mover).
FUTURE_PLIES = 2

# INVENTED. The outside program for the second target: a modest fixed depth, one thread a worker (Kaveh 2026-12-18: "you don't need to be running any heavy
# loads. Just set stockfish to some reasonable value").
OUTSIDE_PROGRAM = "/opt/homebrew/bin/stockfish"
OUTSIDE_DEPTH = 10

# The share of the games held out, never seen by a tree. INVENTED.
HELD_OUT = 0.3

# INVENTED. The fewest positions a cell may hold: below it a cell's chances are not worth a number.
LEAST_IN_A_CELL = 150

# The folds, by game, that choose how far a tree is pruned (the standard number; the pruning itself is cost-complexity pruning, Breiman et al. 1984).
FOLDS = 5

SEED = 20261218

# THE VOCABULARY OF THE FACTS IS A DOOR WITH KINDS (2026-12-19; SYSTEM_SPEC 9, "THE VOCABULARY OF A MACRO STATE IS THE KNOWN CONCEPTS OF THE GAME"):
#   "base"      the 17 facts of 2026-12-18 (material, checks, the king's squares, units that can move, takings, the passed pawn), the kind kept.
#   "concepts"  those and the known concepts of chess (`concepts.py`). A file made with a kind other than "base" carries the kind in its name.
# Which is set is decided by the printed table of `cells.py` on both.
VOCABULARIES = ("base", "concepts")
VOCABULARY = "base"

