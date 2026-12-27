# The chess knowledge written as rule text: every word and the file that defines it

Made by the program; do not edit by hand. Rebuild: python -m catspace.incubator.analyst.experiments.explain.knowledge index

## rules/concepts/chess.gdl

- diagonal_of: square (?f ?r) lies on the diagonal ?d. The 26 diagonals of length >= 2 are the constants of the sort `diagonal`, named by their
- piece_kind: the six kinds (a table, so that "no unit of kind k" can be asked)
- ahead: rank ?r2 is further forward than ?r1 for ?side (white: higher, black: lower)
- adjacent_file: the files next to each other; (near_file ?f1 ?f2) the same file or an adjacent one
- near_file: the same file or an adjacent one
- pawn_file: a helper
- defended: a unit of ?s on (?f ?r) is attacked by another unit of ?s (the shelf's `defended`: same meaning; any kind, the king included)
- hanging: a unit of ?s on (?f ?r), not its king, is attacked by the opponent and is not defended (as relations.py `hanging`)
- pinned: a unit of ?s on (?f ?r), not its king, is ABSOLUTELY pinned: on a line from its own king, nothing between, and behind it on that
- fork_target: a helper
- fork: the unit of ?s on (?f ?r) attacks two or more opponent units, each the opponent's KING or HANGING. Narrower than relations.py's
- open_file: no pawn of either side on the file
- half_open_file: no pawn of ?s on the file and at least one pawn of the opponent on it
- blocked_pawn: a helper
- passed_pawn: a pawn of ?s with no opponent pawn on its own or an adjacent file on a rank ahead of it (structure.py pawn_facts)
- isolated_pawn: a pawn of ?s with no pawn of ?s on an adjacent file (structure.py)
- doubled_pawn: a pawn of ?s with another pawn of ?s on its file (every pawn of the doubled pair; structure.py's doubled_pawns is the file as one fact)
- absent: ?s has no unit of kind ?k ("there are no bishops on the board" for both sides: absent white bishop, absent black bishop)
- bishop_pair: ?s has a bishop on a dark square and a bishop on a light one (structure.py)
- neighbour_pawn: a helper

## rules/concepts/chess_units.gdl

- distance: the eight constants
- file_gap: the files ?f1 and ?f2 are ?d apart (64 facts); (rank_gap ?r1 ?r2 ?d) the same for ranks (64 facts)
- rank_gap: the same for ranks (64 facts)
- dist_max: ?d is the larger of ?d1 and ?d2 (64 facts): with the two gaps it is the king-step (Chebyshev) distance of two squares
- closer: ?d1 is strictly smaller than ?d2 (28 facts): a lemma says "the distance shrank" as closer new old
- reach: ?d1 is smaller than or equal to ?d2 (36 facts)
- apart: a unit of ?s1 stands on (?f1 ?r1), a DIFFERENT unit of ?s2 stands on (?f2 ?r2), the king-step distance of the two squares is ?d.
- occupied_by: a helper
- flight: the king of ?s could step to (?f ?r) by the geometry: one king step from the king, no unit of ?s on it, and no `attack` by the opponent on it
- opposition: the two kings stand on the same file or the same rank with exactly one square between them
- diagonal_opposition: the two kings stand on the same diagonal with exactly one square between them
- to_promote: the pawn of ?s on (?f ?r) is ?d forward steps from its last rank (a white pawn on rank 7: d1); the double step is ignored
- king_ahead: the pawn of ?s on (?f ?r) has the king of ?s on a rank ahead of it (for ?s) on its file or an adjacent one
- in_square: the king of the opponent of ?s is inside the square of the pawn of ?s on (?f ?r): its king-step distance to the pawn's promotion square

## rules/derived/chess_concepts.gdl

- wing_file: the files a king stands on "on a wing": a to c, f to h
- rim_file: the a and h files
- knight_file: the b and g files (where a fianchettoed bishop stands)
- centre_square: d4, e4, d5, e5
- queens_off: neither side has a queen
- queen_of: a queen of ?s
- lesser_hit: a unit of ?s, not its king, borne on by a unit of the other side of less worth that is not a king
- loose: a piece of ?s (not a pawn, not the king) that nothing of ?s guards, attacked or not
- may_castle: ?s still has a right to castle
- has_castled: the king of ?s stands on its first rank on a wing and ?s has no right to castle left
- king_central: the king of ?s stands on the d or e file
- undeveloped: a knight or bishop of ?s still on its first rank
- back_rank_gap: a place next to the king of ?s on the rank ahead of it that holds no unit of ?s
- back_rank_open: a helper
- heavy: a helper
- weak_back_rank: the king of ?s is on its first rank, the other side has a rook or a queen, and there is no back_rank_gap
- guarded_passed: a passed pawn of ?s guarded by a pawn of ?s
- queen_pawn_isolated: an isolated pawn of ?s on the d file
- pawn_guarded: a pawn of ?s that a pawn of ?s guards
- pawn_stopped: a pawn of ?s with a unit on the square ahead
- rook_open: a rook of ?s on a file with no pawn
- rook_half_open: a rook of ?s on a half-open file of ?s
- rook_seventh: a rook of ?s on the seventh rank counted from its side (the rank the other side's pawns start on)
- knight_rim: a knight of ?s on the a or h file
- central_pawn: a pawn of ?s on d4, e4, d5 or e5
- centre_open: there is no pawn on the d or e file
- fianchetto: a bishop of ?s on the b or g file of its second rank
- wide_file: a helper
- queen_wing_file: a helper
- king_wing_file: a helper
- far_rank: a helper
- one_ahead: a helper
- passed_beside: a passed pawn of ?s with another passed pawn of ?s on a file beside (the concept counts the FILES)
- pawn_takes: a pawn of ?s on (f1 r1) bears on a pawn of the other side on (f2 r2)
- centre_takes: a white pawn bears on a black pawn, either of them on the c to f files
- centre_hit: the unit of ?s on (f1 r1) bears on the centre square (f r): one row a bearing, as the concept sums them
- rooks_doubled: two rooks of ?s on one file with nothing between
- rooks_linked: two rooks of ?s that guard each other
- two_bishops: a helper
- lone_bishop: a helper
- bishops_opposite: each side has exactly one bishop and they stand on squares of different colours
- kings_opposite_wings: one king on the a to c files and the other on the f to h files
- rook_behind: a passed pawn of ?s on (f r) with a rook of ?s on (f r2) behind it
- king_file_bare: the king's file or one beside it, with no pawn of ?s on it
- king_shield: a pawn of ?s on the king's file or one beside, one or two ranks ahead of the king
- storming: a pawn of the OTHER side on the king's file of ?s or one beside, past the middle of the board (on its fifth rank or further)

## rules/derived/chess_ties.gdl

- axis_of: the direction ?d runs along the axis ?l (the four axes: vertical, horizontal, rising, falling)
- ray_on: (f2 r2) lies from (f1 r1) in the direction ?d, any distance, whatever stands between
- on_axis: the two squares lie on one line of the axis ?l
- outweighs: a helper
- guard_besides: a unit of ?s other than the one on (f r) attacks the unit of ?s on (fb rb)
- tie: the unit of ?s on (f r), not its king, is TIED on the axis ?l: behind it (nothing between) the unit of ?s on (fb rb),
- tied_off: the unit on (f r) attacks (f2 r2) by geometry and is tied on an axis that square is not on: it cannot take there
- bears: it attacks (f2 r2) and is not tied off it
- backed: some unit of ?s bears on (f r)
- false_cover: ?s attacks (f r) by geometry and no unit of ?s bears on it: the square only looks covered
- en_prise: the unit of ?s on (f r), not its king: the other side bears on it and ?s does not
- cover_besides: a unit of ?s other than the one on (f r) bears on (fb rb), and the one on (f r) does
- sole_cover: the unit on (f r) is the ONE unit of ?s that bears on the unit of ?s on (fb rb), not its king, which the other side bears on
- two_duties: the unit on (f r) is the sole cover of two units: taking one draws it from the other

## rules/derived/chess_knowledge.gdl

- lead: four of the eight directions, one of each axis, so that a pair on a line is one row and not two
- through: THE X-RAY: the slider of ?s on (f r) would bear on (f2 r2) were the one unit on (fm rm) lifted
- skewer: the unit of ?s on (f r) is borne on by the slider of the other side on (fa ra), and behind it on that line
- battery: two units of ?s that both slide along the axis ?l stand on one line of it with nothing between
- discovery: A DISCOVERED ATTACK IS THERE TO BE PLAYED: the unit of ?s on (f r) is the one unit between the slider of ?s
- discovery_check: the same, the unit behind being the other side's king
- double_check: two units of the other side attack the king of ?s
- target: the unit of ?s on (f r) bears on a unit of the other side on (f2 r2) that is its king, outweighs it, or is en prise
- double_attack: the unit of ?s on (f r) has two targets. Wider than `fork` of rules/concepts/chess.gdl, which had no worths
- guard_hit: REMOVING THE GUARD IS THERE: the unit of ?s on (f r) is the sole cover of (fb rb) and the other side bears on it
- officer: a helper
- haven: the piece of ?s on (f r) attacks (f2 r2), may land there, and the other side does not attack that square now
- has_haven: a helper
- shut_in: a knight, bishop, rook or queen of ?s with no haven
- trapped: a piece that is shut in and is hanging or borne on by a unit of less worth. Read on the position as it stands:
- king_gap: a helper
- smothered: every square next to the king of ?s holds a unit of ?s
- pawn_at: a helper
- pawn_backing: a helper
- backward_pawn: a pawn of ?s with no pawn of ?s on a file beside standing level with it or behind it, whose next square a pawn
- left_pawn: a helper
- right_pawn: a helper
- island_start: a file with a pawn of ?s and none of ?s on the file to its left: one row a pawn island
- queen_half_file: a helper
- king_half_file: a helper
- queen_half_pawn: (king_half_pawn ?s ?f ?r) a pawn of ?s on the a to d files, on the e to h files. THE MAJORITY on a half is the rows of the
- king_half_pawn: a pawn of ?s on the a to d files, on the e to h files. THE MAJORITY on a half is the rows of the
- other_pawn: a helper
- half_mate: a helper
- outside_passed: a passed pawn of ?s, there being another pawn and every other pawn of both sides on the other half. No one
- stopped_dark: a helper
- stopped_light: a helper
- two_stopped_dark: a helper
- two_stopped_light: a helper
- bad_bishop: a bishop of ?s with two or more pawns of ?s on the c to f files that stand on its colour with a unit ahead
- drivable: a helper
- outpost: a knight or bishop of ?s in the other side's half, guarded by a pawn, that no pawn of the other side can ever bear on
- hole_rank: a helper
- pawn_may_cover: a helper
- hole: a square on the c to f files on the third or fourth rank of ?s that no pawn of ?s can ever bear on
- pawn_hit: a helper
- mobile: a piece of ?s on (f r) bears on (f2 r2), which holds no unit of ?s and which no pawn of the other side bears on:
- centre_file: a helper
- centre_pawn_free: a helper
- centre_pawn: a helper
- centre_blocked: there is a pawn on the d or e file, and every one has a unit ahead of it and bears on no unit of the other side
- space_rank: a helper
- space_square: a square on the c to f files on the second to fourth rank of ?s with no pawn of ?s on it and no pawn of the other
- king_ring: the square of the king of ?s or one next to it
- king_attacker: a piece of the OTHER side on (f r) that bears on the king ring of ?s
- king_defender: a piece of ?s on (f r) that bears on its own king's ring
- centre_dist: a helper
- centre_nearer: a helper
- king_centre: the fewest king steps from the king of ?s to d4, e4, d5 or e5
- holds_opposition: the kings face each other with one square between and it is the OTHER side's move
- dist_succ: a helper
- pawn_steps: a helper
- king_steps: a helper
- uncatchable: a passed pawn of ?s the other king cannot catch by the rule of the square, the move and the double step counted
- bishop_dark: a helper
- bishop_light: a helper
- wrong_bishop: a pawn of ?s on the a or h file whose promotion square is of a colour no bishop of ?s stands on, ?s having a bishop
- free_to: a helper
- two_free: a helper
- has_free: a helper
- stuck: a piece of ?s that bears on no square free of the units of ?s
- one_square: a piece of ?s that bears on exactly one such square
- third_rank: a helper
- fourth_rank: a helper
- phalanx: two pawns of ?s side by side: on the files ?f1 and the next, ?f2, on one rank
- hanging_pawns: a phalanx with no pawn of ?s on the file to either side of it and no pawn of the other side on its two files
- guards_pawn: a helper
- chain_base: a pawn of ?s that guards a pawn of ?s and is guarded by none
- chain_head: a pawn of ?s that a pawn of ?s guards and that guards none
- blockaded: a passed pawn of ?s with a unit of the other side on the square ahead of it
- maroczy_bind: pawns of ?s on the c and e files on its fourth rank, no pawn of ?s on the d file, no pawn of the other side on the c file
- stonewall: pawns of ?s on the d and f files on its fourth rank and on the e file on its third
- carlsbad: ?s is the side with the half-open c file: its d pawn on its fourth rank, an e pawn, no c pawn; the other side's
- hedgehog: pawns of ?s on the a, b, d and e files on its third rank and no pawn of ?s on the c file

## rules/derived/chess_frame.gdl

- swept_by: the unit of the other side on (af ar) slides along a line onto the king of ?s, and (f r) is the next place on that line
- swept: some unit sweeps (f r)
- room: THE KING OF ?s IS FREE TO STEP TO (f r): a flight (one king step, no unit of ?s there, no attack of the other side on
- shut_own: a place one king step from the king of ?s where a unit of ?s stands: "its own unit stands there"
- shut_by: a place one king step from the king of ?s, no unit of ?s on it, that the unit of the other side on (af ar) attacks or
- room_off_rank: a room of the king of ?s on another rank than the king's
- has_room_off_rank: a helper
- rank_bound: THE KING OF ?s HAS NO ROOM OFF ITS RANK: every free place it has, if any, lies on the rank it stands on. A check along

## rules/derived/chess_advice.gdl

- seeks: the saying ?a asks, of the relation ?word read for `own` side or for `theirs`:
- advised: the saying ?a speaks to ?s at this position
- has_rook: a helper
- has_knight: a helper
- some_open_file: a helper
- late: a helper
