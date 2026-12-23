"""SYSTEM_SPEC 9, "DERIVED FACTS", the bones, stage B: the ways of chess behind the door `Way` (`rust/threats_reader/src/ask.rs`, the doors
`cs_threats.ask` and `cs_threats.ask_game`), tested as a piece. Made-up small positions, each asserted with python-chess first so that the position
is what its comment says; the referee `takings` against a search of captures written here independently with python-chess (a pruned search on
every position, itself held to a plain brute force wherever that finishes); one table kept along a seeded random game against a fresh table at
every ply. No outside program, no files. Counts are printed as `OBS ask:` lines. (Test 1 of the plan, `swap` against `reader::exchange_gain`, is
in Rust: `cargo test` in `rust/threats_reader`, `ask::tests`.)
STAGE D, the way `joint` (docs/ANALYST_PLAN.md, the note of 2026-12-22 (night)): the six tests of the note, `(D1)` to `(D6)`: `single` and the
scoped search against a search written here with python-chess, the three positions of stage C, a discovered attack made by hand, no unit of a
loop, one table kept along seeded games against a fresh one.

Takes: the module `cs_threats` built from `rust/threats_reader` (`maturin develop --release --offline`). Gives: the tests below.
"""
import random
import statistics

import chess
import pytest

cs_threats = pytest.importorskip("cs_threats")

WHITE, BLACK = True, False
WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

# a white knight on e3 tied to its king on e1 by the rook on e8; the bishop on d5 stands where the knight jumps
PINNED = "4r2k/8/8/3b4/8/4N3/8/4K3 w - - 0 1"
# the knight on d4 takes the pawn on e6; once it has left, the bishop on b6 bears on the rook on f2, which only the king guards
CHARGED = "7k/8/1b2p3/8/3N4/8/5R2/6K1 w - - 0 1"
# the rook on f2 is shielded by two knights, d4 (from the bishop on b6) and f4 (from the rook on f8); each knight can take a pawn (c6, g6)
SHARED = "5r1k/8/1bp3p1/8/3N1N2/8/5R2/6K1 w - - 0 1"
# the rook on a1 (attacked by the knight on b3) can go to a2; the knight on h1 (attacked by the bishop on a8) can only go to f2, where the pawn on
# g3 takes it; the king on d1 stands between the rook and the knight, so neither guards the other
FORK_ONE_SAVED = "b2k4/8/8/8/8/1n4p1/8/R2K3N w - - 0 1"
# the same, the rook shut in by its own knight on a2 and bishop on b1
FORK_NONE_SAVED = "b2k4/8/8/8/8/1n4p1/N7/RB1K3N w - - 0 1"
# the knight on f3 takes the pawn on e5; it also guards the bishop on g5, which the knight on e4 attacks: the charge of f3 asks the exchange on g5,
# whose own line has the knight of f3 taking back, so it asks the charge of f3 again: a loop of two
LOOPED = "k7/8/8/4p1B1/4n3/5N2/8/7K w - - 0 1"


def ask(fen, kind, args=(), white=True, supposing=(), ways=("local",)):
    return cs_threats.ask(fen, kind, list(args), white, list(supposing), list(ways))


def entry(r, name):
    found = [e for e in r["entries"] if e["name"] == name]
    assert found, f"{name} is not held: {[e['name'] for e in r['entries']]}"
    return found[0]


def test_a_unit_tied_to_its_king_takes_for_swap_and_is_no_part_for_local():
    b = chess.Board(PINNED)
    assert b.is_pinned(WHITE, chess.E3) and b.piece_at(chess.D5) == chess.Piece(chess.BISHOP, BLACK)
    assert chess.Move.from_uci("e3d5") in b.pseudo_legal_moves and chess.Move.from_uci("e3d5") not in b.legal_moves
    assert not b.attackers(BLACK, chess.D5)
    swap = ask(PINNED, "exchange", ["d5"], ways=["swap"])
    local = ask(PINNED, "exchange", ["d5"], ways=["local"])
    assert (swap["least"], swap["most"], swap["how"], swap["by"]) == (3, 3, "estimate", "swap")
    assert swap["why_not"] == ["no charge", "parts by geometry"]
    assert (local["least"], local["most"], local["by"]) == (0, 0, "local")
    assert "no part the rules allow" in local["why_not"]
    print(f"OBS ask: (2) the tied knight: swap {swap['least']}, local {local['least']} ({local['why_not']})")


def test_a_taking_that_leaves_a_greater_unit_to_be_taken_elsewhere_is_charged_and_the_entries_show_what_waited_on_what():
    b = chess.Board(CHARGED)
    assert chess.Move.from_uci("d4e6") in b.legal_moves and not b.attackers(BLACK, chess.E6)
    assert not b.attackers(BLACK, chess.F2)                           # the knight on d4 shields the rook
    b2 = b.copy(); b2.remove_piece_at(chess.D4)
    assert b2.attackers(BLACK, chess.F2) == chess.SquareSet([chess.B6]) and b2.attackers(WHITE, chess.F2) == chess.SquareSet([chess.G1])
    swap = ask(CHARGED, "exchange", ["e6"], ways=["swap"])
    local = ask(CHARGED, "exchange", ["e6"], ways=["local"])
    assert swap["least"] == swap["most"] == 1
    # after the knight takes, Black stops and cashes: the bishop takes the rook (5), the king the bishop (3); 1 - 2 < 0, so White does not take
    assert local["least"] == local["most"] == 0 and local["stands"]
    assert entry(local, "exchange(e6)@0")["depends_on"] == ["charge(d4)@1"]
    charge = entry(local, "charge(d4)@1")
    assert (charge["least"], charge["most"]) == (2, 2)
    assert charge["depends_on"] == ["exchange(f2)@1", "exchange(f2)@1|if(gone:d4)"]
    assert (entry(local, "exchange(f2)@1")["least"], entry(local, "exchange(f2)@1|if(gone:d4)")["least"]) == (0, 2)
    assert entry(local, "exchange(f2)@1")["how"] == "forced"         # nothing of Black bears on f2 while the knight stands on d4
    assert "no charge under a supposition" in entry(local, "exchange(f2)@1|if(gone:d4)")["why_not"]
    print(f"OBS ask: (3) the charge: swap {swap['least']}, local {local['least']}; charge(d4)@1 = {charge['least']}; {local['counts']['entries']} entries, {local['counts']['rounds']} rounds {[n for n, _ in local['rounds']]}")


def test_one_answer_serves_two_charges_that_ask_the_same_exchange_and_its_way_reads_it_once():
    b = chess.Board(SHARED)
    assert not b.attackers(BLACK, chess.F2)
    for shield, by in [(chess.D4, chess.B6), (chess.F4, chess.F8)]:
        b2 = b.copy(); b2.remove_piece_at(shield)
        assert by in b2.attackers(BLACK, chess.F2), (shield, by)
    assert {m.uci() for m in b.legal_moves if b.is_capture(m)} >= {"d4c6", "f4g6"}
    r = ask(SHARED, "gain", [], ways=["local"])
    reads = [n for n, _ in r["rounds"] if n == "exchange(f2)@1"]
    assert reads == ["exchange(f2)@1"], r["rounds"]
    assert "exchange(f2)@1" in entry(r, "charge(f4)@1")["depends_on"]
    # the charge of d4 is on a loop (the rook of f2 guards f4, the bishop of b6 attacks d4): its unit asked the shared exchange for it
    unit = [e for e in r["entries"] if "charge(d4)@1" in e["members"]]
    asker_of_d4 = unit[0]["depends_on"] if unit else entry(r, "charge(d4)@1")["depends_on"]
    assert "exchange(f2)@1" in asker_of_d4
    assert r["counts"]["meetings"] >= 1
    print(f"OBS ask: (4) one answer for two askers: exchange(f2)@1 read {len(reads)} time(s); meetings in the table {r['counts']['meetings']}; gain {r['least']}..{r['most']}; {r['counts']['entries']} entries, {r['counts']['rounds']} rounds, loops made one unit {r['counts']['units']}")


def test_the_fork_loses_the_lesser_unit_when_one_can_be_saved_and_the_greater_when_neither_can():
    for fen in (FORK_ONE_SAVED, FORK_NONE_SAVED):
        b = chess.Board(fen)
        assert b.turn == WHITE and not b.is_check()
        assert chess.B3 in b.attackers(BLACK, chess.A1) and chess.A8 in b.attackers(BLACK, chess.H1)
        assert not b.attackers(WHITE, chess.A1) and not b.attackers(WHITE, chess.H1)
        # the knight on h1 goes only to f2 (g3 is a taking), and the pawn on g3 bears on f2
        assert {m.uci() for m in b.legal_moves if m.from_square == chess.H1 and not b.is_capture(m)} == {"h1f2"} and chess.G3 in b.attackers(BLACK, chess.F2)
    rook_moves = {m.uci() for m in chess.Board(FORK_ONE_SAVED).legal_moves if m.from_square == chess.A1}
    assert "a1a2" in rook_moves and not chess.Board(FORK_ONE_SAVED).attackers(BLACK, chess.A2)
    assert not [m for m in chess.Board(FORK_NONE_SAVED).legal_moves if m.from_square == chess.A1]
    one = ask(FORK_ONE_SAVED, "loss")
    none = ask(FORK_NONE_SAVED, "loss")
    assert (one["least"], one["most"]) == (3, 3), one
    assert (none["least"], none["most"]) == (5, 5), none
    assert (entry(one, "save(a1)@0")["least"], entry(one, "save(h1)@0")["least"]) == (0, 3)
    assert (entry(none, "save(a1)@0")["least"], entry(none, "save(h1)@0")["least"]) == (5, 3)
    print(f"OBS ask: (5) the fork: one unit can be saved, loss {one['least']} (the lesser); neither, loss {none['least']} (the greater)")


# ---------------------------------------------------------------------------------------------------- the referee against a brute force

def _taken(b, m):
    g = 0
    if b.is_en_passant(m):
        g = 1
    elif b.is_capture(m):
        g = WORTH[b.piece_type_at(m.to_square)]
    if m.promotion:
        g += WORTH[m.promotion] - 1
    return g


class _TooBig(Exception):
    pass


# The most positions the plain brute force below may open for one position before that position is passed over by it (counted and printed): plain
# Python with no pruning is slow where many takings hang together. INVENTED, a limit of the test only.
BRUTE_POSITIONS = 1500
INF = 1 << 40


def _brute_gain(b, memo):
    """The material the side to move wins by takings and promotions, free to stop where it is not in check; in check every legal move and no
    stop; no legal move: 0. A plain negamax over every move it allows, the positions met again read from `memo` (its key "opened" counts)."""
    key = " ".join(b.fen().split()[:4])
    if key in memo:
        return memo[key]
    memo["opened"] = memo.get("opened", 0) + 1
    if memo["opened"] > BRUTE_POSITIONS:
        raise _TooBig
    moves = list(b.legal_moves)
    if b.is_check():
        best = None if moves else 0
        considered = moves
    else:
        best = 0
        considered = [m for m in moves if b.is_capture(m) or m.promotion]
    for m in considered:
        g = _taken(b, m)
        b.push(m)
        v = g - _brute_gain(b, memo)
        b.pop()
        best = v if best is None else max(best, v)
    memo[key] = best
    return best


def _brute_loss(b, memo):
    moves = list(b.legal_moves)
    if not moves:
        return 0
    least = None
    for m in moves:
        g = _taken(b, m)
        b.push(m)
        v = _brute_gain(b, memo) - g
        b.pop()
        least = v if least is None else min(least, v)
    return max(0, least)


def _pruned_gain(b, alpha=-INF, beta=INF):
    """The same value as `_brute_gain` by a negamax with alpha-beta pruning (exact with the full window), for the positions too large for the
    plain one; held equal to the plain one wherever both finish."""
    moves = list(b.legal_moves)
    if b.is_check():
        if not moves:
            return 0
        best, considered = -INF, moves
    else:
        best = 0
        if best >= beta:
            return best
        alpha = max(alpha, best)
        considered = [m for m in moves if b.is_capture(m) or m.promotion]
    for g, m in sorted(((_taken(b, m), m) for m in considered), key=lambda x: -x[0]):
        b.push(m)
        v = g - _pruned_gain(b, g - beta, g - alpha)
        b.pop()
        if v > best:
            best = v
            if v > alpha:
                alpha = v
                if alpha >= beta:
                    break
    return best


def _pruned_loss(b):
    least = INF
    for m in list(b.legal_moves):
        g = _taken(b, m)
        b.push(m)
        theirs = _pruned_gain(b, g, least + g)       # only whether it is above 0, and below the least so far, matters
        b.pop()
        least = min(least, theirs - g)
        if least <= 0:
            return 0
    return 0 if least == INF else least


def _random_positions(seed, games, plies):
    rng = random.Random(seed)
    out = []
    for _ in range(games):
        b = chess.Board()
        for _ in range(plies):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
            out.append(b.fen())
    return out


def test_the_referee_takings_equals_a_search_of_captures_written_independently_with_python_chess():
    # 400 positions along 10 seeded random games of 40 plies: every one against the pruned search, and the pruned search against the plain brute
    # force wherever that finishes within BRUTE_POSITIONS
    positions = _random_positions(20261222, 10, 40)
    same, brute, fused, checks, nonzero = 0, 0, 0, 0, 0
    for fen in positions:
        b = chess.Board(fen)
        r = ask(fen, "gain", [], b.turn, ways=["takings"])
        if r["how"] == "estimate":
            fused += 1
            continue
        assert r["how"] == "forced" and r["by"] == "takings"
        want = _pruned_gain(b)
        assert r["least"] == r["most"] == want, fen
        try:
            assert _brute_gain(b, {}) == want, fen
            brute += 1
        except _TooBig:
            pass
        same += 1
        checks += b.is_check()
        nonzero += want != 0
    assert same >= 300 and fused <= len(positions) // 20 and brute >= 100
    # the loss: every eighth position, every position where the referee says a loss, and the made-up positions above
    losses = {fen: ask(fen, "loss", [], chess.Board(fen).turn, ways=["takings"]) for fen in positions}
    asked = positions[::8] + [f for f in positions if losses[f]["least"] > 0] + [FORK_ONE_SAVED, FORK_NONE_SAVED, CHARGED, LOOPED, PINNED, SHARED]
    loss_same, loss_brute, loss_nonzero = 0, 0, 0
    for fen in dict.fromkeys(asked):
        b = chess.Board(fen)
        r = losses.get(fen) or ask(fen, "loss", [], b.turn, ways=["takings"])
        if r["how"] == "estimate":
            continue
        want = _pruned_loss(b)
        assert r["least"] == r["most"] == want, fen
        try:
            assert _brute_loss(b, {}) == want, fen
            loss_brute += 1
        except _TooBig:
            pass
        loss_same += 1
        loss_nonzero += want != 0
    assert loss_same >= 50 and loss_nonzero >= 3
    print(f"OBS ask: (6) takings: gain equal to the pruned search on {same} of {len(positions)} positions ({checks} in check, {nonzero} not 0), {fused} met the fuse; the pruned search equal to the plain brute force on the {brute} of them it finished within {BRUTE_POSITIONS} positions; loss equal on {loss_same} of {len(dict.fromkeys(asked))} ({loss_nonzero} not 0), the brute force finished {loss_brute}")


def test_the_side_named_is_the_side_to_move_for_the_referee_and_any_side_for_local():
    fen = chess.Board().fen()
    other = ask(fen, "gain", [], False, ways=["takings"])
    assert other["how"] == "not_asked" and not other["stands"]
    local = ask(fen, "gain", [], False, ways=["local", "takings"])
    assert (local["least"], local["most"], local["by"]) == (0, 0, "local")


# ---------------------------------------------------------------------------------------------------- one table along a game

def test_one_table_kept_along_a_game_gives_at_every_ply_the_answers_of_a_fresh_table():
    rng = random.Random(1222)
    b = chess.Board()
    moves = []
    for _ in range(60):
        legal = list(b.legal_moves)
        if not legal:
            break
        m = rng.choice(legal)
        moves.append(m.uci())
        b.push(m)
    assert len(moves) == 60
    kinds = ["gain", "loss"]
    kept = cs_threats.ask_game(chess.STARTING_FEN, moves, kinds, ["local"])
    assert len(kept) == 61
    fresh_rows = []
    wrong = []
    b = chess.Board()
    for ply, row in enumerate(kept):
        if ply:
            b.push(chess.Move.from_uci(moves[ply - 1]))
        assert row["fen"] == b.fen() and row["ply"] == ply
        fresh_rows.append(cs_threats.ask_game(b.fen(), [], kinds, ["local"])[0])
        for k in kinds:
            alone = ask(b.fen(), k, [], b.turn, ways=["local"])
            got = row["answers"][k]
            if (got["least"], got["most"], got["how"]) != (alone["least"], alone["most"], alone["how"]) or not got["stands"]:
                wrong.append((ply, k, got, alone))
            assert (fresh_rows[-1]["answers"][k]["least"], fresh_rows[-1]["answers"][k]["most"]) == (alone["least"], alone["most"])
    fields = ["entries", "marked", "rounds", "rereadings", "changed", "cut", "units", "left", "microseconds"]

    def means(rows):
        return " ".join(f"{f} {statistics.mean(r[f] for r in rows):.1f}" for f in fields)

    print(f"OBS ask: (7) one table kept along a seeded random game of {len(moves)} plies, gain and loss of the side to move by local, means a ply: {means(kept[1:])}")
    print(f"OBS ask: (7) a fresh table at every ply, means a ply: {means(fresh_rows[1:])}")
    print(f"OBS ask: (7) plies where the kept table's answer differs from a fresh ask: {len(wrong)} {[(p, k) for p, k, _, _ in wrong]}")
    assert not wrong, wrong[:3]


def test_a_loop_of_charges_is_answered_whole_without_the_charges_of_its_members_and_counted():
    b = chess.Board(LOOPED)
    assert chess.Move.from_uci("f3e5") in b.legal_moves and not b.attackers(BLACK, chess.E5)
    assert b.attackers(WHITE, chess.G5) == chess.SquareSet([chess.F3]) and b.attackers(BLACK, chess.G5) == chess.SquareSet([chess.E4])
    r = ask(LOOPED, "exchange", ["e5"])
    # a unit marked by an answer it depends on is taken apart and met again (`cs_rep::asking::Units::Dissolved`): one loop, made at least once
    assert r["counts"]["units"] >= 1 and r["counts"]["abandoned"] >= 1
    unit = [e for e in r["entries"] if e["how"] == "unit"]
    assert len(unit) == 1 and unit[0]["members"] == ["charge(f3)@1", "exchange(g5)@1"]
    assert unit[0]["depends_on"] == ["exchange(g5)@1|if(gone:f3)"]
    for m in unit[0]["members"]:
        assert "a loop of charges" in entry(r, m)["why_not"] and entry(r, m)["depends_on"] == [unit[0]["name"]]
    # inside the loop the exchange on g5 is read without the charge (the knight on e4 takes, the knight of f3 takes back: 0) and the charge of f3
    # from it: 3 once the knight has left, 0 while it stands
    assert (entry(r, "exchange(g5)@1")["least"], entry(r, "charge(f3)@1")["least"]) == (0, 3)
    assert r["least"] == r["most"] == 0 and r["stands"]
    print(f"OBS ask: (8) a loop of two (charge(f3)@1, exchange(g5)@1) answered whole: units {r['counts']['units']}, readings abandoned at a loop {r['counts']['abandoned']}; exchange(e5)@0 by local {r['least']}, by swap {ask(LOOPED, 'exchange', ['e5'], ways=['swap'])['least']}")


def test_the_referee_alone_along_a_game_is_read_again_at_every_turn():
    """Found in stage C (2026-12-22): a way whose `asks` refused a side by the position it held was not asked again when the turn came back, so
    the kept table gave the first answer for the whole game. A way's `asks` is by the name alone; the side is refused in `ask` after the wide read."""
    import random
    import chess
    rng, b, moves = random.Random(5), chess.Board(), []
    while len(moves) < 60 and not b.is_game_over():
        caps = [m for m in b.legal_moves if b.is_capture(m)]
        m = rng.choice(caps if caps and rng.random() < 0.5 else list(b.legal_moves))
        moves.append(m.uci())
        b.push(m)
    kept = cs_threats.ask_game(chess.STARTING_FEN, moves, ["gain", "loss"], ["takings"])
    differ, not_0 = [], 0
    for p in kept:
        white = chess.Board(p["fen"]).turn
        for k in ("gain", "loss"):
            fresh = cs_threats.ask(p["fen"], k, [], white, [], ["takings"])
            a = p["answers"][k]
            not_0 += fresh["least"] != 0
            if (a["least"], a["most"], a["how"], a["stands"]) != (fresh["least"], fresh["most"], fresh["how"], True):
                differ.append((p["ply"], k, a["least"], fresh["least"]))
    print(f"OBS ask: (9) the referee alone, one table kept along a seeded game of {len(moves)} plies: its answer differs from a fresh referee's on "
          f"{len(differ)} of {2 * len(kept)} questions ({not_0} of them not 0) {differ[:5]}")
    assert not differ and not_0 > 10


# ---------------------------------------------------------------------------------------------------- stage D: the way joint

# the rook of f4 takes the pawn of f7, which guarded e6; the rook guarded c4, which the rook of c2 attacks
GUARD_TAKEN = "8/5p2/4p3/4K1k1/2P2R2/6P1/2r5/8 w - - 0 1"
# the rook of d4 takes the pawn of g4 with check; it guarded c4, which the rook of c2 attacks
CHECK_KEEPS = "8/5p2/4p1k1/4K3/2PR2p1/6P1/2r5/8 w - - 0 1"
# the knight of d3 takes the pawn of e5 (guarded by d6); leaving, it opens the bishop of b1 onto the rook of h7, which nothing guards
DISCOVERED = "k7/7r/3p4/4p3/8/3N4/8/KB6 w - - 0 1"

# The most positions the search written here may open for one question before the question is passed over by it (counted and printed): plain
# Python. INVENTED, a limit of the test only.
SCOPED_POSITIONS = 4000


def _taking_positions(seed, games, plies):
    """The positions along seeded games where a taking is chosen at about every other ply where there is one (more exchanges than random moves)."""
    rng, out = random.Random(seed), []
    for _ in range(games):
        b = chess.Board()
        for _ in range(plies):
            if b.is_game_over():
                break
            caps = [m for m in b.legal_moves if b.is_capture(m)]
            b.push(rng.choice(caps if caps and rng.random() < 0.5 else list(b.legal_moves)))
            out.append(b.fen())
    return out


def _named(fen, white, supposing=()):
    """THE POSITION AS NAMED, written here with python-chess apart from the Rust: the suppositions laid over the board (a place gone, or one a unit is
    taken from, is empty; a place a unit is taken to holds that unit where its place of origin holds one; every other place as it stands), the turn
    to the side named, no en passant and no castling right. None where it is not a legal position: no king, too many kings, a pawn on the last rank,
    the side not to move in check (an impossible check and too much material are let pass, as the Rust lets them)."""
    b = chess.Board(fen)
    gone = [chess.parse_square(s.split(":")[1]) for s in supposing if s.startswith("gone:")]
    at = [(chess.parse_square(s.split(":")[1]), chess.parse_square(s.split(":")[2])) for s in supposing if s.startswith("at:")]
    n = chess.Board(None)
    for sq in chess.SQUARES:
        if sq in gone or any(f == sq for f, _ in at):
            continue
        p = next((b.piece_at(f) for f, t in at if t == sq and b.piece_at(f) is not None), None) or b.piece_at(sq)
        if p is not None:
            n.set_piece_at(sq, p)
    n.turn, n.ep_square, n.castling_rights = white, None, chess.BB_EMPTY
    bad = (chess.STATUS_EMPTY | chess.STATUS_NO_WHITE_KING | chess.STATUS_NO_BLACK_KING | chess.STATUS_TOO_MANY_KINGS
           | chess.STATUS_PAWNS_ON_BACKRANK | chess.STATUS_OPPOSITE_CHECK)
    return None if n.status() & bad else n


def _scoped(b, p, scope):
    """THE SCOPED SEARCH written here apart from the Rust: the side to move takes on p by a legal move or declines (0); then either side takes
    legally on a place of the scope (a taking or a promotion landing there) or stops; a side in check may not stop and answers by any legal move,
    what it takes counted, and after such an answer that is no taking inside the scope the line goes on with every taking; no legal move: 0. A plain negamax, positions met again read from a memo; `_TooBig` past SCOPED_POSITIONS positions or on a cycle."""
    b = b.copy()   # a search given up half way (`_TooBig`) must not leave its moves on the caller's board
    memo, on, opened = {}, set(), [0]

    def plays(m, sc):
        return (b.is_capture(m) or bool(m.promotion)) and (sc is None or m.to_square in sc)

    def inner(sc):
        key = (b._transposition_key(), sc is None)
        if key in memo:
            return memo[key]
        if key in on:
            raise _TooBig
        opened[0] += 1
        if opened[0] > SCOPED_POSITIONS:
            raise _TooBig
        on.add(key)
        moves, check = list(b.legal_moves), b.is_check()
        if check:
            considered, best = moves, (None if moves else 0)
        else:
            considered, best = [m for m in moves if plays(m, sc)], 0
        for m in considered:
            g = _taken(b, m)
            # a move the scope did not foresee (an answer to a check that is no taking inside it): the rest of the line with every taking
            after = None if check and not plays(m, sc) else sc
            b.push(m)
            v = g - inner(after)
            b.pop()
            best = v if best is None else max(best, v)
        on.discard(key)
        memo[key] = best
        return best

    best = 0
    for m in [m for m in b.legal_moves if b.is_capture(m) and m.to_square == p]:
        g = _taken(b, m)
        b.push(m)
        best = max(best, g - inner(frozenset(scope)))
        b.pop()
    return best


def _scope_of(r):
    found = [w for w in r["why_not"] if w.startswith("scope ")]
    return [chess.parse_square(x) for x in found[0][len("scope "):].split(",")] if found else None


def test_D1_single_equals_a_scoped_search_written_independently_with_python_chess_for_both_sides_with_and_without_a_supposition():
    rng = random.Random(1223)
    positions = _taking_positions(20261223, 6, 40)
    counts = {"asked": 0, "same": 0, "not 0": 0, "refused": 0, "fused": 0, "too big": 0, "supposed": 0}
    for fen in positions:
        b = chess.Board(fen)
        occupied = [sq for sq in chess.SQUARES if b.piece_at(sq)]
        for white in (True, False):
            sups = [[], [f"gone:{chess.square_name(rng.choice(occupied))}"],
                    [f"at:{chess.square_name(rng.choice(occupied))}:{chess.square_name(rng.choice(chess.SQUARES))}"]]
            for sup in sups:
                n = _named(fen, white, sup)
                theirs = [sq for sq in chess.SQUARES if n is not None and n.piece_at(sq) and n.piece_at(sq).color != white
                          and n.piece_type_at(sq) != chess.KING and n.attackers(white, sq)]
                places = rng.sample(theirs, min(2, len(theirs))) if n is not None else [rng.choice(occupied)]
                for p in places:
                    r = ask(fen, "single", [chess.square_name(p)], white, sup, ways=["joint"])
                    counts["asked"] += 1
                    counts["supposed"] += bool(sup)
                    if n is None:
                        assert r["how"] == "not_asked" and "not a legal position as named" in r["why_not"], (fen, white, sup, r)
                        counts["refused"] += 1
                        continue
                    assert r["how"] != "not_asked", (fen, white, sup, r)
                    if r["how"] == "estimate":
                        assert "fuse" in r["why_not"]
                        counts["fused"] += 1
                        continue
                    try:
                        want = _scoped(n, p, {p})
                    except _TooBig:
                        counts["too big"] += 1
                        continue
                    assert r["least"] == r["most"] == want, (fen, white, sup, chess.square_name(p), r["least"], want)
                    assert r["by"] == "joint" and r["spent"] >= 1
                    counts["same"] += 1
                    counts["not 0"] += want != 0
    assert counts["same"] >= 400 and counts["not 0"] >= 50 and counts["refused"] >= 5
    print(f"OBS ask: (D1) single by joint against the scoped search written here, on {len(positions)} positions, both sides, with and without a "
          f"supposition: {counts}")


def test_D2_the_scoped_search_of_an_exchange_equals_the_search_written_here_given_the_same_scope():
    positions = _taking_positions(20261224, 6, 40)
    counts = {"exchanges": 0, "same": 0, "scope wider than its place": 0, "not 0": 0, "fused": 0, "too big": 0, "refused": 0}
    widths = []
    for fen in positions:
        for white in (True, False):
            n = _named(fen, white)
            if n is None:
                r = ask(fen, "exchange", ["a1"], white, ways=["joint"])
                assert r["how"] == "not_asked" and "not a legal position as named" in r["why_not"]
                counts["refused"] += 1
                continue
            for p in [sq for sq in chess.SQUARES if n.piece_at(sq) and n.piece_at(sq).color != white and n.piece_type_at(sq) != chess.KING
                      and n.attackers(white, sq)]:
                r = ask(fen, "exchange", [chess.square_name(p)], white, ways=["joint"])
                counts["exchanges"] += 1
                assert r["by"] == "joint" and r["counts"]["units"] == 0, r
                if "fuse" in r["why_not"]:
                    counts["fused"] += 1
                    continue
                scope = _scope_of(r)
                assert scope is not None and p in scope, r
                widths.append(len(scope))
                try:
                    want = _scoped(n, p, set(scope))
                except _TooBig:
                    counts["too big"] += 1
                    continue
                assert r["least"] == r["most"] == want, (fen, white, chess.square_name(p), [chess.square_name(x) for x in scope], r["least"], want)
                counts["same"] += 1
                counts["scope wider than its place"] += len(scope) > 1
                counts["not 0"] += want != 0
    assert counts["same"] >= 300 and counts["scope wider than its place"] >= 50
    print(f"OBS ask: (D2) exchange by joint against the search written here over the scope it names: {counts}; places in a scope: mean "
          f"{statistics.mean(widths):.2f}, most {max(widths)}")


def test_D3_the_three_positions_read_in_stage_c():
    a = chess.Board(GUARD_TAKEN)
    assert chess.Move.from_uci("f4f7") in a.legal_moves and chess.F7 in a.attackers(BLACK, chess.E6) and chess.F4 in a.attackers(WHITE, chess.C4)
    assert chess.C2 in a.attackers(BLACK, chess.C4) and not a.attackers(BLACK, chess.F7)
    b = chess.Board(CHECK_KEEPS)
    m = chess.Move.from_uci("d4g4")
    assert m in b.legal_moves and b.gives_check(m) and chess.D4 in b.attackers(WHITE, chess.C4) and chess.C2 in b.attackers(BLACK, chess.C4)
    t = chess.Board(PINNED)
    assert not [m for m in t.legal_moves if t.is_capture(m)]
    ra = ask(GUARD_TAKEN, "exchange", ["f7"], ways=["joint"])
    rb = ask(CHECK_KEEPS, "exchange", ["g4"], ways=["joint"])
    rt = ask(PINNED, "exchange", ["d5"], ways=["joint"])
    sa, sb = _scope_of(ra), _scope_of(rb)
    assert (ra["least"], ra["most"]) == (1, 1) and {chess.C4, chess.E6} <= set(sa), ra
    assert (rb["least"], rb["most"]) == (1, 1), rb
    assert (rt["least"], rt["most"]) == (0, 0), rt
    # beside them, what local said (stage C: the charge cashed where the check keeps the turn) and the referee
    loc = [ask(f, "exchange", [p])["least"] for f, p in ((GUARD_TAKEN, "f7"), (CHECK_KEEPS, "g4"), (PINNED, "d5"))]
    ref = [ask(f, "gain", [], True, ways=["takings"])["least"] for f in (GUARD_TAKEN, CHECK_KEEPS, PINNED)]
    print(f"OBS ask: (D3) exchange f7 by joint {ra['least']} (scope {[chess.square_name(x) for x in sa]}, {ra['counts']['rounds']} rounds, "
          f"{ra['counts']['entries']} entries, spent {ra['spent']}); exchange g4 {rb['least']} (scope {[chess.square_name(x) for x in sb]}); the tied "
          f"knight {rt['least']}; local said {loc}; the referee's gain {ref}")


def test_D4_a_discovered_attack_the_owners_own_charge_brings_the_place_into_the_scope():
    b = chess.Board(DISCOVERED)
    assert chess.Move.from_uci("d3e5") in b.legal_moves and chess.D6 in b.attackers(BLACK, chess.E5)
    assert chess.B1 not in b.attackers(WHITE, chess.H7) and not b.attackers(BLACK, chess.H7)
    b2 = b.copy()
    b2.remove_piece_at(chess.D3)
    assert chess.B1 in b2.attackers(WHITE, chess.H7)
    r = ask(DISCOVERED, "exchange", ["e5"], ways=["joint"])
    scope = _scope_of(r)
    charge = entry(r, "charge(d3)@0")
    one = ask(DISCOVERED, "single", ["e5"], ways=["joint"])
    # Nxe5 alone: dxe5 and White has lost 2, so it declines (0); with h7 in the scope Black stops, since dxe5 opens Bxh7 (1)
    assert (one["least"], r["least"], r["most"]) == (0, 1, 1), (one, r)
    assert chess.H7 in scope and (charge["least"], charge["most"]) == (5, 5), (scope, charge)
    assert n_of(r, "single(h7)@0|if(gone:d3)") and entry(r, "single(h7)@0|if(gone:d3)")["least"] == 5
    print(f"OBS ask: (D4) the discovered attack: single(e5)@0 {one['least']}, exchange(e5)@0 {r['least']}, charge(d3)@0 (the owner's own) "
          f"{charge['least']}, scope {[chess.square_name(x) for x in scope]}")


def n_of(r, name):
    return any(e["name"] == name for e in r["entries"])


def test_D5_joint_makes_no_unit_of_a_loop_on_random_positions_and_along_a_game():
    positions = _taking_positions(77, 4, 40)
    units, asked = 0, 0
    for fen in positions:
        for k in ("gain", "loss"):
            r = ask(fen, k, [], chess.Board(fen).turn, ways=["joint"])
            units += r["counts"]["units"] + r["counts"]["abandoned"]
            asked += 1
    rng, b, moves = random.Random(78), chess.Board(), []
    while len(moves) < 60 and not b.is_game_over():
        caps = [m for m in b.legal_moves if b.is_capture(m)]
        m = rng.choice(caps if caps and rng.random() < 0.5 else list(b.legal_moves))
        moves.append(m.uci())
        b.push(m)
    rows = cs_threats.ask_game(chess.STARTING_FEN, moves, ["gain", "loss"], ["joint"])
    along = sum(p["units"] for p in rows)
    print(f"OBS ask: (D5) units of a loop made by joint: {units} over {asked} questions on {len(positions)} positions; {along} along a game of "
          f"{len(moves)} plies")
    assert units == 0 and along == 0


def test_D6_one_table_kept_along_seeded_games_answers_as_a_fresh_table_at_every_ply():
    kinds, fields = ["gain", "loss"], ["entries", "marked", "rounds", "rereadings", "spent"]
    kept_rows, fresh_rows, differ, not_standing, plies = [], [], [], 0, 0
    for seed in (6, 7, 8):
        rng, b, moves = random.Random(seed), chess.Board(), []
        while len(moves) < 60 and not b.is_game_over():
            caps = [m for m in b.legal_moves if b.is_capture(m)]
            m = rng.choice(caps if caps and rng.random() < 0.5 else list(b.legal_moves))
            moves.append(m.uci())
            b.push(m)
        kept = cs_threats.ask_game(chess.STARTING_FEN, moves, kinds, ["joint"])
        assert len(kept) == len(moves) + 1
        plies += len(moves)
        for p in kept:
            fresh = cs_threats.ask_game(p["fen"], [], kinds, ["joint"])[0]
            if p["ply"]:
                kept_rows.append(p)
                fresh_rows.append(fresh)
            for k in kinds:
                a, f = p["answers"][k], fresh["answers"][k]
                not_standing += not a["stands"]
                if (a["least"], a["most"], a["how"], a["stands"]) != (f["least"], f["most"], f["how"], f["stands"]):
                    differ.append((seed, p["ply"], k, a, f))

    def means(rows):
        return " ".join(f"{f} {statistics.mean(r[f] for r in rows):.1f}" for f in fields)

    print(f"OBS ask: (D6) one table kept along 3 seeded games ({plies} plies), gain and loss of the side to move by joint, means a ply: {means(kept_rows)}")
    print(f"OBS ask: (D6) a fresh table at every ply, means a ply: {means(fresh_rows)}")
    print(f"OBS ask: (D6) questions where the kept table's answer differs from a fresh table's: {len(differ)} of {2 * (plies + 3)}; not standing in "
          f"both (loss in check, refused) {not_standing}")
    assert not differ, differ[:3]
