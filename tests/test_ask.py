"""SYSTEM_SPEC 9, "DERIVED FACTS", the bones, stage B: the ways of chess behind the door `Way` (`rust/threats_reader/src/ask.rs`, the doors
`cs_threats.ask` and `cs_threats.ask_game`), tested as a piece. Made-up small positions, each asserted with python-chess first so that the position
is what its comment says; the referee `takings` against a search of captures written here independently with python-chess (a pruned search on
every position, itself held to a plain brute force wherever that finishes); one table kept along a seeded random game against a fresh table at
every ply. No outside program, no files. Counts are printed as `OBS ask:` lines. (Test 1 of the plan, `swap` against `reader::exchange_gain`, is
in Rust: `cargo test` in `rust/threats_reader`, `ask::tests`.)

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
