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
OUTSIDE_DEPTH = 16

# The least fall of the outside program's score, in pawns, that is read as material lost: one pawn, the least unit there is (not invented: the goal is
# "losing material", and nothing smaller than a pawn can be lost).
OUTSIDE_FALL = 1.0

OUTSIDE_PROGRAM = "/opt/homebrew/bin/stockfish"
OUTSIDE_THREADS = 4

# ------------------------------------------------------------------------------------------------------------ the knowledge store of day one
# INVENTED. The least expected score of a side for each class, highest first (below the last: lost). The classes are those people use (=, slightly better,
# clearly better, winning, and the same for the other side); they have no agreed numbers. The learning is to replace these.
CLASS_EDGES = [(0.90, 3), (0.75, 2), (0.60, 1), (0.40, 0), (0.25, -1), (0.10, -2)]

# INVENTED. How many classes a side falls when the other side obtains material worth at least so many pawns, most first. The learning is to replace these
# ("when they queen, I'm expected to lose this % of the time, roughly": Kaveh 2026-12-18).
CLASSES_BY_MATERIAL = [(5, 3), (3, 2), (1, 1)]

# INVENTED. The depth the outside program is asked to when every move of a side is read at once (the answers of a threat).
OUTSIDE_DEPTH_ALL_MOVES = 14

# The lines the outside program is asked for at once. Three is where it found, on one traced position, a move it set aside with one line; the number is
# INVENTED beyond that one trace.
OUTSIDE_LINES = 3

# INVENTED. Inside the goal `draw`, a reply that does not leave the mover without a move must be mated: the highest order that mate is looked for at (1: a
# mate at once, or by a run of moves each threatening mate at once). Higher costs much, since it is asked of every reply inside every tree.
DRAW_MATE_ORDER = 1

# INVENTED. The highest order the goal `draw` is looked for at (1: a move that draws at once, or a run of moves each threatening to). Order 2 cost 78 s on
# one traced position against a few seconds at order 1.
DRAW_ORDER = 1

# INVENTED. The draw by what is missing (`requirements.forced_no_move`) is looked for only where at most so many units of the side can still move. The
# depth of that look needs no number (each step leaves fewer units free); this is its cost limit, since the cost grows with every unit that is free.
NO_MOVE_FREE_MOST = 2

# INVENTED. THE MATE QUESTION IS A DOOR WITH TWO KINDS (SYSTEM_SPEC 9, "THE MATE QUESTION IS A DOOR: BY ORDER, AND BY PROOF NUMBER"): by order (the
# trees of lambda search, the kind kept), and by proof number (df-pn, the layer crate's game-free piece, given the rules of mate). This is the fuse of the
# kind by proof number: how many times the moves of a position may be made in one asking before it says "not decided". 0: the kind by order alone.
# WHY NOT BY ORDER ALONE: a mate ten moves off by quiet moves is no tree of a low order; by proof number the one traced took 2276 positions.
# The kind by proof number is in the Rust reader only; the Python reader is the kind by order.
MATE_PROOF_POSITIONS = 20_000

# INVENTED. The most moves of its own the attacker may make in a line of a proof by proof number, for mate and for material. A mate or a gain further
# off is "not decided". WHY A LIMIT AT ALL: with none the search went thousands of moves down lines that only shuffle (traced on a queen, rook and
# knight against a bare king) and did not come back. The mate of the rook given up on b1 is ten own moves.
PROOF_OWN_MOVES = 16
# THE ATTACKER'S OWN MOVES IN THE PROOF ARE A DOOR (2026-12-21; SYSTEM_SPEC 9, "THE PLAN DIRECTS THE READING"; `rust/threats_reader/src/mate.rs: Own`,
# asked through `cs_threats.forced_plan`). `all`: every legal move, the kind kept and the one asked. `zone`: only the moves that follow the plan on
# the squares of the other king; `plan`: on the targets of the side's wishes. WHY NOT `zone` or `plan` (`explain/trace_plan_read.py`, one run): they
# prove what `all` proves and no more, and make as many positions doing it; the positions of a proof go to the defender's replies, which no kind
# narrows, and the method already reads first where those are fewest. And a mate with moves that wait or a king that walks from afar (the mate ten
# moves off of `tests/test_mate_proof.py`) is proven by `all` alone: such moves follow no plan by the rule.
PROOF_OWN_KINDS = ("all", "zone", "plan")
PROOF_OWN = "all"

# THE FIRST NUMBERS OF AN UNREAD NODE in the mate question, a door with kinds (SYSTEM_SPEC 9, "THE FIRST NUMBERS OF AN UNREAD NODE ARE A DOOR"):
# `default` (1 and 1, the method's own, the kind kept), `mobility` (the published one, by the count of moves), `conditions` (the unmet conditions of
# mate: the squares the other king can go to; a sub-goal ordering what is read), `region` (the squares that king can still reach). Set by a printed
# table (`explain/first_numbers.py`): `conditions` proved the most mates within the fuse at about the seconds of `default`. WHY NOT `default`: several
# times the positions. WHY NOT `mobility`: fewest positions, several times the seconds.
MATE_FIRST_NUMBERS = "conditions"

# INVENTED. MATERIAL IS A DOOR WITH TWO KINDS TOO (SYSTEM_SPEC 9, "MATERIAL BY PROOF NUMBER, COUNTED ONLY WHERE THE POSITION IS SETTLED"): by order (the
# trees of lambda search: `MATERIAL_BY_ORDER`), and by proof number (the same search as for mate, proven where the balance since the root, less the most
# the other side can take at once, stands at a settled position). `MATERIAL_PROOF_POSITIONS` is the fuse of the kind by proof number for each stake
# asked (0: not asked). Where both are asked the higher stake is given. Which is asked was set by a printed table (`explain/kinds_table.py`).
MATERIAL_PROOF_POSITIONS = 20_000
MATERIAL_BY_ORDER = True

# WHICH KIND OF THE READER ANSWERS (SYSTEM_SPEC 9, "THE THREAT READER IN RUST, THE PYTHON KEPT AS THE ORACLE"): `rust` (the crate `rust/threats_reader`,
# the module `cs_threats`), or `python`, the kind kept: it says what is right and a test holds the two equal. WHY NOT `python` alone: about 150 times
# the seconds. Every number above is still owned here and passed to the Rust.
READER = "rust"

# WHAT A MOVE OBTAINS IN THE ACCOUNT OF THE SAFE MOVES, a door with two kinds (SYSTEM_SPEC 9, "A MOVE AND ITS ANSWER ARE COUNTED IN ONE ACCOUNT"):
# `taken` (asked): what the move takes, whole, set against what the other side then obtains since the position after it; a taking back is counted
# once, on the other side's part. `exchange`, the kind kept: what the exchange on the place leaves the mover ahead by (`stake_of`). WHY NOT (2026-12-19,
# traced on 37 of 245 positions where the player on claims lost a class, `explain/missed.py`): the taking back was counted in the move's own stake and
# again in the other side's, so an even trade was read as the loss of the unit traded and the best move was not held equal.
SAFE_OWN_KINDS = ("taken", "exchange")
SAFE_OWN = "taken"

# THE FLOORS ASKED OF "THE MOST A SIDE CAN OBTAIN", a door with two kinds (SYSTEM_SPEC 9, the same bullet): `whole` (asked): mate, then every whole
# amount from a queen's worth down to a pawn. `units`, the kind kept: mate and the worths of the units alone (9, 5, 3, 1). WHY NOT (2026-12-19, traced
# once the trade was counted once): a gain of 2 pawns was said as 1 and of 4 as 3, so a taking answered by a taking back worth one pawn less than a
# unit read as a gain (Bxf5 Rxf5 with a pawn to take elsewhere: 3 against "1"). The cost of `whole`: more floors asked where nothing is found.
FLOORS_KINDS = ("whole", "units")
FLOORS_KIND = "whole"

# ------------------------------------------------------------------------------------------------------------ the measure of progress as a goal
# THE FALL OF A MEASURE IS A QUESTION WITH TWO KINDS (SYSTEM_SPEC 9, "A MEASURE OF PROGRESS BELONGS TO A CLASS"): "depth" (the layer's search deepened
# ply by ply, plan 79.17, the kind kept) and "proof" (the layer's proof-number search given the same question). Which is asked was set by a printed
# table (`explain/measure_chain.py`).
MEASURE_FALL_KIND = "proof"
# INVENTED. The most positions one question of a fall may open before it says "not decided".
MEASURE_FALL_POSITIONS = 20_000
# INVENTED. The most plies a chain of falls is played before it is given up.
MEASURE_CHAIN_PLIES = 200
