"""Branch `explain`: the threat reader in Rust (`rust/threats_reader`, module `cs_threats`) against its oracle, the Python reader
(`catspace/incubator/analyst/experiments/threats/threat_reader.py`, `requirements.py`). The Rust is a faster kind of the same piece: the answers must
not change. No outside program, no files.

What is held side by side, on the fixed positions below (three of the branch and positions of seeded random playouts from the start, embedded):
  every legal move: `exchange_gain` and `stake_of`, exactly;
  both sides: `king_squares` and the counts of `no_move`, exactly;
  the side to move: `forced_no_move` (found or not), and `most_at_stake` (the stake and the order), at a small fuse given to BOTH kinds; a position is
  passed over only where either kind met the fuse on a floor it asked.
The Rust reads the moves in python-chess's order, so the lines, the words of why a line stops and the positions made agree as well; that is held too.
"""
import chess
import pytest

cs_threats = pytest.importorskip("cs_threats")

from catspace.incubator.analyst.experiments.threats import limits as L  # noqa: E402
from catspace.incubator.analyst.experiments.threats import requirements as Q  # noqa: E402
from catspace.incubator.analyst.experiments.threats import threat_reader as R  # noqa: E402
from catspace.incubator.analyst.experiments.threats.kinds import DrawByWhatIsMissing  # noqa: E402

R._rust()   # the limits and the floors of the limits file are set in the Rust before any test asks it directly

QUEEN_SACRIFICE = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1"
AFTER_NF2 = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P3N2/K7 b - - 1 1"
BISHOPS = "8/8/B6B/8/7K/p7/1pk5/bR6 b - - 0 1"

# Seeded random playouts from the start position (python-chess, random.Random(20261218) and random.Random(1812), uniform over the legal moves, a
# random length), chosen to spread over the number of units and over what the reader finds (nothing, material at order 0, 1, 2, mate at 0, 1, 2),
# and to hold the rare cases: a capture in passing, the side to move in check, a promotion, castling. Embedded, not generated at test time.
PLAYOUTS = [
    "8/5b2/8/8/8/4k2K/8/3r4 b - - 23 129",
    "8/8/3P4/8/8/8/2R5/4k1Kr w - - 27 127",
    "8/8/nB4K1/3k3P/8/8/8/8 w - - 40 125",
    "6r1/8/8/2p5/2P3k1/8/K7/7q b - - 11 106",
    "8/7k/8/4b1n1/1Kp5/3p4/8/8 b - - 23 128",
    "8/1k4N1/5p2/1P3P2/6K1/8/8/3r4 b - - 0 67",
    "8/4K3/8/8/6Bk/8/8/R7 w - - 11 124",
    "2b5/2P5/2P5/p5k1/2b5/7N/7K/8 b - - 8 124",
    "8/8/3k4/8/p6P/P2B4/K7/1Rq5 w - - 8 81",
    "4B3/1n5k/8/2p2n2/5B2/7K/2Q5/8 w - - 3 91",
    "8/7k/4p3/4Pp1p/5P2/6K1/8/7r b - - 19 121",
    "1N1r4/1b6/1p2p1p1/1Pp5/8/K7/3k4/8 b - - 2 76",
    "1n6/2r3n1/4P3/2p5/1n6/R1rb4/3k4/K7 w - - 8 88",
    "2n5/1n6/4kr2/pP2p2p/R3rpPP/5K2/8/8 w - - 7 48",
    "7r/7r/pp2Pb1p/P3P2k/7p/6p1/1q2NK2/8 w - - 0 80",
    "8/8/3P3k/6Np/p1r2p1n/PQ1B1Pp1/4K1P1/3N2RR w - - 0 77",
    "5k1r/2Q1r2p/2Np4/1p6/p3P1P1/P2P2RB/1P1N1P2/3RK3 w - - 1 37",
    "5k2/2r1b3/1Rp1pp1n/2R5/1P1pP1PN/1P1P4/1B1N2B1/4K3 b - - 4 38",
    "1r3q2/2k3r1/n6b/p1P3P1/3pP1PK/3B1Q2/1NPP4/R3R3 b - - 2 44",
    "1r1k4/2p2p1r/Bp2QP1n/p3p2p/1B1PN2p/b5P1/Pn2P3/RN2K2R w KQ - 0 24",
    "rnb5/3Qrk2/pp2p2n/b1p4p/2PBPP1P/1P1P1K1N/P5B1/RN5R b - - 0 28",
    "r1bk1bnr/3np3/1P1N1p1p/p1pp2p1/8/1P1PP2P/2P2KP1/R2Q1BNR b - - 2 17",
    "1rbk1b1r/pp1pp1pp/B4q1n/1Pp5/4pP2/P3K3/N1PP2PP/R1BQ2NR w - - 5 11",
    "rnbqk1nr/p2pp3/2p4b/1p4pp/1P2Pp2/2P3N1/P2P1PPP/R1BQKBNR b KQkq e3 0 9",     # a capture in passing
    "4k2b/3r4/1pr2P2/2P5/1q4b1/3K1N1p/4n2P/2B4R w - - 2 50",                    # the side to move in check
    "2r5/6P1/5k2/2r4p/7P/7K/6b1/1n6 w - - 1 104",                              # in check, a promotion
    "1nb5/rpP1k2p/p1prp1p1/5p2/7P/1RP1P1PN/3P1K1R/1NBQ1B2 w - - 7 20",          # a promotion
    "rnbq1b1r/p1pkppp1/5n1p/1p1P4/2B3P1/7N/PPPP1P1P/RNBQK2R w KQ - 0 6",         # castling
    "r1bqk2r/pppnppbp/3p1n2/4P1p1/P7/2NP1N1P/1PP1BPP1/1RBQK2R b Kkq - 0 9",     # castling
]
POSITIONS = [QUEEN_SACRIFICE, AFTER_NF2, BISHOPS] + PLAYOUTS

# The fuse both kinds are given here (the Python's default would make the oracle slow): a position whose trees are larger is passed over.
FUSE = 12_000


@pytest.fixture(autouse=True)
def the_python_reader_is_the_oracle(monkeypatch):
    """The reader's functions answer by the Rust kind unless told otherwise (`limits.READER`); here they must answer by the Python kind."""
    monkeypatch.setattr(L, "READER", "python")


def _ucis(line):
    return [m.uci() for m in line]


def _fused(why):
    return why.startswith("the fuse of")


def _oracle_floors(b, attacker, mp):
    """`R.most_at_stake` with every floor it asks recorded (its own answer drops whether a floor met the fuse)"""
    asked = []
    inner = R.lowest_order

    def recording(board, side, floor=1, *args, **kwargs):
        r = inner(board, side, floor, *args, **kwargs)
        asked.append((floor, r[0], _ucis(r[1]), r[2], r[3]))
        return r

    mp.setattr(R, "lowest_order", recording)
    try:
        stake, order, line, why = R.most_at_stake(b, attacker)
    finally:
        mp.setattr(R, "lowest_order", inner)
    return (stake, order, _ucis(line), why), asked


def _rust_floors(fen, attacker):
    asked = []
    for floor in R.floors():
        n, line, why, made = cs_threats.lowest_order(fen, attacker, floor, fuse=FUSE)
        asked.append((floor, n, line, why, made))
        if n is not None:
            break
    return cs_threats.most_at_stake(fen, attacker, fuse=FUSE), asked


@pytest.fixture(scope="module")
def table():
    """Every answer of both kinds on every position, read once."""
    rows = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(L, "FUSE_POSITIONS", FUSE)
        mp.setattr(L, "READER", "python")
        for fen in POSITIONS:
            b = chess.Board(fen)
            row = {"fen": fen, "moves": [], "sides": {}}
            for m in list(b.legal_moves):
                row["moves"].append((m.uci(), (R.exchange_gain(b, m), R.stake_of(b, m)),
                                     (cs_threats.exchange_gain(fen, m.uci()), cs_threats.stake_of(fen, m.uci()))))
            for side in (chess.WHITE, chess.BLACK):
                nm = Q.no_move(b, side)
                row["sides"][side] = ((R.king_squares(b, side), None if nm is None else (len(nm.king_squares), len(nm.pawns), len(nm.others), nm.in_check, nm.missing)),
                                      (cs_threats.king_squares(fen, side), cs_threats.no_move(fen, side)))
            draw = DrawByWhatIsMissing()
            found = Q.forced_no_move(b.copy(), b.turn, draw._mates)
            rust = cs_threats.forced_no_move(fen, b.turn, fuse=FUSE)
            # not decided (a mate inside met the fuse) is its own answer in both kinds, never "no draw"
            row["no_move"] = (("not decided" if draw.fused else None) if found is None else (_ucis(found[0]), found[1]),
                              "not decided" if rust is not None and rust[1].startswith("not decided") else rust)
            row["stake"] = (_oracle_floors(b.copy(), b.turn, mp), _rust_floors(fen, b.turn))
            rows.append(row)
    return rows


def test_the_moves_come_in_python_chess_order():
    for fen in POSITIONS:
        assert cs_threats.legal_moves(fen) == [m.uci() for m in chess.Board(fen).legal_moves], fen


def test_exchange_and_stake_agree_on_every_move(table):
    n = 0
    for row in table:
        for uci, py, rs in row["moves"]:
            assert py == rs, (row["fen"], uci, py, rs)
            n += 2
    print(f"OBS threats rust: exchange_gain and stake_of agree on {n} comparisons ({n // 2} moves, {len(table)} positions)")


def test_king_squares_and_no_move_agree_for_both_sides(table):
    n = 0
    for row in table:
        for side, (py, rs) in row["sides"].items():
            assert py == rs, (row["fen"], side, py, rs)
            n += 2
    print(f"OBS threats rust: king_squares and no_move agree on {n} comparisons")


def test_forced_no_move_agrees(table):
    found = 0
    for row in table:
        py, rs = row["no_move"]
        assert (py is None) == (rs is None) and (py == "not decided") == (rs == "not decided"), (row["fen"], py, rs)
        if py is not None and py != "not decided":
            found += 1
            assert py[1] == rs[1] and py[0] == rs[0], (row["fen"], py, rs)
    assert found >= 1   # the draw by having no move is found on the branch's position after Nf2
    print(f"OBS threats rust: forced_no_move agrees on {len(table)} positions, found on {found}")


def test_most_at_stake_agrees_where_neither_met_the_fuse(table):
    compared, passed = 0, []
    for row in table:
        ((py, py_asked), (rs, rs_asked)) = row["stake"]
        if any(_fused(a[3]) for a in py_asked) or any(_fused(a[3]) for a in rs_asked):
            passed.append(row["fen"])
            continue
        compared += 1
        assert (py[0], py[1]) == (rs[0], rs[1]), (row["fen"], py, rs)
        # the Rust's own `most_at_stake` is the walk over the floors it asked
        last = rs_asked[-1]
        assert (rs[0], rs[1], rs[2], rs[3]) == ((last[0], last[1], last[2], last[3]) if last[1] is not None else (0, None, [], "nothing up to the highest order"))
    assert compared >= len(table) * 2 // 3, passed
    print(f"OBS threats rust: most_at_stake agrees on {compared} positions; {len(passed)} passed over for the fuse of {FUSE}: {passed}")


def test_lines_whys_and_positions_made_agree_floor_by_floor(table):
    """the move order is python-chess's, so each floor asked gives the same line, the same words and the same count of positions made"""
    n = 0
    for row in table:
        ((_, py_asked), (_, rs_asked)) = row["stake"]
        assert len(py_asked) == len(rs_asked), (row["fen"], py_asked, rs_asked)
        for p, r in zip(py_asked, rs_asked):
            assert p == tuple(r), (row["fen"], p, r)
            n += 1
    print(f"OBS threats rust: {n} floors asked agree in order, line, why and positions made")


def test_safe_moves_and_the_draw_goal_agree_on_small_positions():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(L, "FUSE_POSITIONS", FUSE)
        mp.setattr(L, "READER", "python")
        mp.setattr(L, "SAFE_OWN", "exchange")   # the account the Rust itself counts
        for fen in ("6r1/8/8/2p5/2P3k1/8/K7/7q b - - 11 106", "8/8/nB4K1/3k3P/8/8/8/8 w - - 40 125", BISHOPS):
            b = chess.Board(fen)
            py = R.safe_moves(b.copy())
            rs = cs_threats.safe_moves(fen, fuse=FUSE)
            assert [x[0] for x in py] == [b.san(chess.Move.from_uci(x[0])) for x in rs], fen
            for p, r in zip(py, rs):
                assert (p[1], p[2], p[3], p[5]) == (r[1], r[2], r[3], r[5]), (fen, p, r)
                if r[4] is None:
                    assert p[4].startswith("the game ends")
                else:
                    c = b.copy()
                    c.push(chess.Move.from_uci(r[0]))
                    assert p[4] == R.san_line(c, [chess.Move.from_uci(u) for u in r[4]]), (fen, p, r)
            assert cs_threats.safe_moves(fen, fuse=FUSE, parallel=False) == rs
        # the goal `draw` by search (the kind kept, `kinds.DrawBySearch`) and `draws` itself
        for fen in (AFTER_NF2, "k7/8/PK6/8/8/8/8/8 w - - 0 1"):
            b = chess.Board(fen)
            p = R.lowest_order(b.copy(), b.turn, goal="draw", highest=L.DRAW_ORDER)
            r = cs_threats.lowest_order(fen, b.turn, goal="draw", highest=L.DRAW_ORDER, fuse=FUSE)
            assert (p[0], _ucis(p[1]), p[2], p[3]) == tuple(r), (fen, p, r)
            for m in list(b.legal_moves):
                assert R.draws(b, m) == cs_threats.draws(fen, m.uci(), fuse=FUSE), (fen, m.uci())


def test_the_answers_of_the_branch_tests_through_the_rust():
    # the oracle's answers on the branch's positions, as `tests/test_threats_branch.py` holds them, asked of the Rust
    assert cs_threats.king_squares(QUEEN_SACRIFICE, chess.BLACK) == 0
    assert cs_threats.no_move(QUEEN_SACRIFICE, chess.BLACK) == (0, 0, 1, False, 1)                # the rook h8 alone can move
    assert cs_threats.no_move("k7/P7/1K6/8/8/8/8/8 b - - 0 1", chess.BLACK)[4] == 0                  # the draw is there
    assert cs_threats.draws("k7/8/PK6/8/8/8/8/8 w - - 0 1", "a6a7") is not None                     # pushing there obtains only a draw
    # the mate on h1 stands against White (Black handed the move): `ByOrder.standing` reads it as the line Rxh1#
    passed = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N b - - 1 1"
    stake, order, line, why = cs_threats.most_at_stake(passed, chess.BLACK)
    assert stake == R.MATE and line == ["h8h1"] and why.startswith("the goal is obtained")
    # the two kinds of the draw goal on the position after Nf2 both begin with the rook given up on h1; neither finds it with the turn handed over
    assert cs_threats.lowest_order(AFTER_NF2, chess.BLACK, goal="draw", highest=L.DRAW_ORDER)[1][0] == "h8h1"
    assert cs_threats.forced_no_move(AFTER_NF2, chess.BLACK)[0][0] == "h8h1"
    assert cs_threats.lowest_order(passed, chess.BLACK, goal="draw", highest=L.DRAW_ORDER)[0] is None
    assert cs_threats.forced_no_move(passed, chess.BLACK) is None
    # material judged since the root of a line (traced 2026-12-18): by the move alone the knight given on e4 read as "material, 1 pawn"
    fen = "2kr1b1r/ppp2p1p/2n1pn2/2P5/3P2p1/4BN1q/PP1NBP2/R2Q1RK1 w - - 0 13"
    assert cs_threats.most_at_stake(fen, chess.WHITE)[2][:1] != ["d2e4"]
    old = cs_threats.most_at_stake(fen, chess.WHITE, since_root=False)
    assert old[0] >= 1 and old[2][0] == "d2e4"


def test_the_defects_found_by_the_port_stay_fixed_in_both_kinds(monkeypatch):
    # 1. a king does not take back onto a guarded square: the queen takes f7 with check, the bishop guards it, a pawn is won
    fen = "4k3/5p2/8/7Q/2B5/8/8/4K3 w - - 0 1"
    b = chess.Board(fen)
    assert R.exchange_gain(b, b.parse_san("Qxf7+")) == 1 == cs_threats.exchange_gain(fen, "h5f7")
    # 3. the other side's own moves cannot be read while the mover is in check
    fen = "4k3/8/8/8/8/8/3p4/3QK3 w - - 0 1"
    assert Q.no_move(chess.Board(fen), chess.BLACK) is None and cs_threats.no_move(fen, False) is None
    # 5. a pawn taking back on the last rank becomes a queen: the knight takes on d8, the rook takes back, the pawn takes and queens
    fen = "3r1rk1/4P3/8/5N2/8/8/8/6K1 w - - 0 1"
    b = chess.Board(fen)
    m = b.parse_san("exd8=Q")
    assert R.exchange_gain(b, m) == cs_threats.exchange_gain(fen, m.uci())
    # 2. a fuse met with nothing found is said, in both kinds, and the kind by order then cannot say
    from catspace.incubator.analyst.experiments.threats import threat as T
    from catspace.incubator.analyst.experiments.threats.kinds import ByOrder
    from catspace.incubator.analyst.experiments.threats.stores import Knowledge
    monkeypatch.setattr(L, "FUSE_POSITIONS", 5)
    quiet = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    assert R.most_at_stake(chess.Board(quiet), chess.WHITE)[3] == R.NOT_DECIDED
    assert cs_threats.most_at_stake(quiet, True, fuse=5)[3] == R.NOT_DECIDED
    board = chess.Board(quiet)
    board.push(chess.Move.null())
    assert ByOrder().standing(T.Context(board, 0, Knowledge(), None), chess.BLACK) is None
    # 4. the why names the order that was asked
    assert "up to order 1" in cs_threats.lowest_order("4k3/8/8/8/8/8/8/4K2R w - - 0 1", True, floor=1000, highest=1)[2]


def test_an_even_trade_is_no_loss_in_the_account_of_the_safe_moves_and_the_kind_kept_says_it_is():
    fen = "r1bqkb1r/pp1npppp/8/3p4/4P3/2B2P2/PPP3PP/R2QKBNR b KQkq - 0 7"   # dxe4 fxe4: a pawn for a pawn
    for reader in ("rust", "python"):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(L, "READER", reader)
            row = {r[0]: r for r in R.safe_moves(chess.Board(fen))}["dxe4"]
            assert (row[1], row[2], row[5]) == (1, 1, True), (reader, row)
            mp.setattr(L, "SAFE_OWN", "exchange")
            row = {r[0]: r for r in R.safe_moves(chess.Board(fen))}["dxe4"]
            assert (row[1], row[2], row[5]) == (0, 1, False), (reader, row)
