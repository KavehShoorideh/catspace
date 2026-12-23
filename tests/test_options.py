"""THE WAY `options` AND THE FORCED LINE FROM PYTHON (SYSTEM_SPEC 9, 'DERIVED FACTS', (15) to (17); docs/ANALYST_PLAN.md, the note of 2026-12-23).

What it is: the doors of `cs_threats` for what a side can do (`ask` with the way "options": the kinds borne, check, option, moves, options) and for
the forced line with the walk under a frame (`forced_line`), held against python-chess on the rook puzzle and a few positions. The whole of the
judging is in the Rust tests of `rust/threats_reader/src/options.rs` and `walk.rs`; here the doors.
Takes: nothing. Gives: assertions. Who calls: pytest.
"""
from __future__ import annotations

import chess
import cs_threats

AFTER_THE_KING_TAKES = "8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 2"
STUCK = "8/8/7B/8/7K/1B6/pp6/bk6 b - - 0 5"


def _ask(fen, kind, args, white):
    return cs_threats.ask(fen, kind, args, white, [], ["options"])


def test_the_count_of_options_is_the_count_of_legal_moves_and_check_is_check():
    for fen in (chess.STARTING_FEN, AFTER_THE_KING_TAKES, "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3",
                "4k3/8/8/8/8/8/4q3/4K3 w - - 0 1"):
        b = chess.Board(fen)
        moves = {(m.from_square, m.to_square) for m in b.legal_moves if not b.is_castling(m) and not b.is_en_passant(m)}
        a = _ask(fen, "options", [], b.turn)
        assert (a["least"], a["most"], a["how"], a["stands"]) == (len(moves), len(moves), "forced", True), fen
        assert _ask(fen, "check", [], b.turn)["least"] == int(b.is_check()), fen


def test_a_move_refused_says_why_and_no_move_without_check_is_seen():
    a = _ask(STUCK, "options", [], False)
    assert a["least"] == 0 and _ask(STUCK, "check", [], False)["least"] == 0
    why = {e["name"]: e["why_not"] for e in a["entries"]}
    assert why["option(b1,c1)@1"] == ["the place is borne on"]
    assert why["option(a1,b2)@1"] == ["its own unit stands there"]
    assert why["option(b2,b1)@1"] == ["the place is not free"]


def test_the_rook_puzzle_is_won_by_the_forced_line_and_the_walk_and_the_line_is_legal_and_forced():
    r = cs_threats.forced_line(AFTER_THE_KING_TAKES)
    assert r["won"] and r["verified"] and not r["fused"]
    assert (r["walk_from"], r["blow"], r["unmet"], r["scope"]) == (6, "b3c2", ["c2"], ["h4"])
    b = chess.Board(AFTER_THE_KING_TAKES)
    for k, u in enumerate(r["moves"]):
        m = chess.Move.from_uci(u)
        assert m in b.legal_moves
        if k % 2 == 1:
            assert b.legal_moves.count() == 1, "every reply is the only legal move"
        b.push(m)
    assert b.is_checkmate() and len(r["moves"]) == 19
    # the loop: at the third position of the walk and after, no step of the black king is read by a way again
    walk = [a for a in r["along"] if a["ply"] > r["walk_from"]]
    for a in walk[2:-1]:
        assert not [n for n in a["read"] if n.startswith("option(b1,") or n.startswith("option(c1,")], a


def test_a_position_with_no_forced_line_says_so():
    r = cs_threats.forced_line(chess.STARTING_FEN, 200)
    assert not r["won"] and r["moves"] == []
