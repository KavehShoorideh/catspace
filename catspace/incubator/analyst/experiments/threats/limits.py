"""THE ONE LIMITS FILE of the experiment `threats` (branch `threats`, 2026-12-18). Every number of the reader is named here. INVENTED marks a number nobody
derived: it is a debt, visible here, and may live only on this branch."""

# The worth of the kinds of unit, in pawns: the standard values (Kaveh: standard piece values for the stake). The king has none: it is never taken.
WORTH = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9}

# The highest order of threat read (Kaveh 2026-12-18: orders 0, 1 and 2).
MAX_ORDER = 2

# INVENTED. The depth in plies a tree of order n is searched to (Thomsen 2000, section 3.1: the order n and the depth d are the two whole numbers of a search;
# an order n needs d of at least 2n - 1). Deeper finds longer forced lines and costs more.
DEPTH_OF_ORDER = {0: 1, 1: 7, 2: 7}

# INVENTED. The most positions one question (one side, one order) may make before it says "not decided".
FUSE_POSITIONS = 400_000

# INVENTED. The depth the outside program is asked to, when it is asked what stands (its own search, a crutch: Kaveh 2026-12-18).
OUTSIDE_DEPTH = 18

# The least fall of the outside program's score, in pawns, that is read as material lost: one pawn, the least unit there is (not invented: the goal is
# "losing material", and nothing smaller than a pawn can be lost).
OUTSIDE_FALL = 1.0

OUTSIDE_PROGRAM = "/opt/homebrew/bin/stockfish"
OUTSIDE_THREADS = 8
