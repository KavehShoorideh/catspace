"""THE WEAK SPOTS BY ORDER (roadmap R25; SYSTEM_SPEC 9, 'DERIVED FACTS', (82)): `catspace/engine/weak_spots.py`.
Held here: order 0 is the lambda search's own rows of order 0; an order above it is that many free moves of the attacker with the other
side passing, then such a row, and the list equals that rule written again without the set of positions seen; the stake is the
exchange on the place and not what a free move took; every place a move hits is listed, also behind a free move that itself wins;
a place is not listed again at a higher order for as much; a line whose free move takes is marked; the unit is the one standing there
when the hit lands; the side in check has no pass; a cut list says the order it read whole; a row asked whether it can be met says when at the latest and by which replies (taking the unit that came is one), a fork that loses something is not met, a row of the side to move lands now. Who runs it: pytest. No outside program."""
import chess
import pytest

from catspace.engine import lambda_search as LS
from catspace.engine import weak_spots as W

RUY = "r2qrbk1/1b3p2/p2p1np1/1pnPp2p/P1p1P3/2P1BNNP/1PBQ1PP1/R3R1K1 w - - 0 20"   # a closed middle game, nothing to take at once
BATTERY = "5rk1/4bppp/8/8/8/1B6/5PPP/3Q2K1 w - - 0 1"                             # the bishop steps back, the queen before it, mate on h7
LOOSE = "3k2nr/1b2qpQp/3pp3/2p5/1p6/6P1/r4P1P/2R2RK1 w - - 0 24"                   # a rook to take at once, and more behind it


def _by(got):
    return {(r["target"], r["order"]): r for r in got["rows"]}


def _again(fen, white, order):
    """The rule of the head written again: every sequence of free moves, no set of positions seen."""
    root, best = chess.Board(fen), {}
    if root.turn != white:
        root.push(chess.Move.null())

    def go(b, j):
        for r in LS.threats(b.fen(), white, 0, 1)["rows"]:
            if r["stake"] > 0:
                best[(r["move"][2:4], j)] = max(best.get((r["move"][2:4], j), 0), r["stake"])
        if j < order:
            for m in list(b.legal_moves):
                c = b.copy()
                c.push(m)
                if not c.is_check() and not c.is_game_over():
                    c.push(chess.Move.null())
                    go(c, j + 1)
    go(root, 0)
    return {k: v for k, v in best.items() if not any(best.get((k[0], o), 0) >= v for o in range(k[1]))}


def test_order_0_is_the_lambda_search_and_the_list_equals_the_rule_written_again():
    assert W.read(RUY, True, order=0)["rows"] == []      # a quiet position: nothing is won by one move
    rows = [r for r in LS.threats(LOOSE, True, 0, 1)["rows"] if r["stake"] > 0]
    assert rows and {(r["target"], r["stake"]) for r in W.read(LOOSE, True, order=0)["rows"]} == {(r["move"][2:4], r["stake"]) for r in rows}
    for fen in (RUY, BATTERY, LOOSE):
        for white in (True, False):
            assert {k: r["stake"] for k, r in _by(W.read(fen, white, order=2)).items()} == _again(fen, white, 2)


def test_a_row_takes_one_more_own_move_an_order_and_its_line_plays_with_the_other_side_passing():
    mate = _by(W.read(BATTERY, True, order=2))[("h7", 2)]
    assert mate["mate"] and mate["line"][0] == "b3c2" and mate["line"][2][2:] == "h7" and mate["quiet"] and mate["unit"] == "p"   # the queen by d3 or h5: either
    for r in W.read(RUY, False, order=3)["rows"]:
        b = chess.Board(RUY)
        b.push(chess.Move.null())
        for i, u in enumerate(r["line"]):
            assert chess.Move.from_uci(u) in b.legal_moves
            b.push_uci(u)
            if i < r["order"]:
                assert not b.is_check()
                b.push(chess.Move.null())
        assert len(r["line"]) == r["order"] + 1 and r["line"][-1][2:4] == r["target"]


def test_the_stake_is_the_exchange_on_the_place_and_not_what_a_free_move_took():
    got = _by(W.read(RUY, True, order=2))
    assert got[("d8", 2)]["stake"] == 6 and got[("d8", 2)]["quiet"] and got[("d8", 2)]["unit"] == "q"   # a knight takes the queen and is taken: 9 less 3
    assert got[("c5", 1)]["stake"] == 2 and ("c5", 2) not in got     # the same place for no more a move later names nothing new
    assert not any(t == "h5" for t, _ in got)                        # a pawn held against a knight: nothing won there within two passes
    assert got[("b7", 2)]["line"][0] == "a4b5" and not got[("b7", 2)]["quiet"]   # the way there takes a pawn: marked


def test_every_place_a_move_hits_is_listed_also_behind_a_free_move_that_itself_wins():
    black = _by(W.read(RUY, False, order=1))
    assert black[("d2", 1)]["line"] == ["c5b3", "b3d2"] and black[("a1", 1)]["line"] == ["c5b3", "b3a1"]   # one knight move, two places
    white = _by(W.read(LOOSE, True, order=1))
    assert white[("h8", 0)]["stake"] == 5 and white[("g8", 1)]["line"] == ["g7h8", "h8g8"] and not white[("g8", 1)]["quiet"]
    both = _by(W.read(LOOSE, False, order=2))
    assert both[("g2", 2)]["mate"] and both[("h1", 2)]["mate"]       # two mates behind one queen move: both places


def test_the_unit_is_the_one_standing_there_when_the_hit_lands():
    passing = _by(W.read("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", True, order=0))
    assert passing[("d6", 0)]["unit"] == "p" and passing[("d6", 0)]["stake"] == 1
    queened = _by(W.read("1rR5/1P6/7k/8/8/8/8/6K1 w - - 0 1", True, order=2))
    assert queened[("b8", 0)]["unit"] == "r" and queened[("b8", 2)]["unit"] is None and not queened[("b8", 2)]["quiet"]


def test_the_side_in_check_has_no_pass_and_a_cut_list_says_the_order_read_whole():
    got = W.read("4k3/8/8/8/8/8/4r3/4K2R w K - 0 1", False, order=2)
    assert got["no_pass"] and got["rows"] == [] and got["done"] == -1
    whole, cut = W.read(RUY, True, order=2), W.read(RUY, True, order=3, positions=100)
    assert not whole["fused"] and whole["done"] == 2 and cut["fused"] and cut["done"] == 1
    assert {k for k in _by(cut) if k[1] <= 1} == {k for k in _by(whole) if k[1] <= 1}
    with pytest.raises(ValueError):
        W.read(RUY, True, order=-1)


def test_both_sides_and_the_table_of_a_side():
    got = W.look(BATTERY, order=2)
    assert got["side"] == "white" and got["ours"]["attacker"] == "white" and got["theirs"]["attacker"] == "black"
    lines = W.table(got["ours"])
    assert lines[0].startswith("what white can hit") and any("h7 p" in l and "2: mate [b3c2 " in l for l in lines)
    assert "CUT at the limit: whole to order 1" in W.table(W.read(RUY, True, order=3, positions=100))[0]


def _asked(fen, white, order=2):
    return {(r["target"], r["order"]): r for r in W.answers(fen, white, order)["rows"]}


def test_a_row_met_at_the_last_moment_is_no_threat_yet_and_taking_the_unit_that_came_meets_it():
    black = _asked(RUY, False)
    fork = black[("a1", 1)]                       # the knight comes to b3 and hits the rook and the queen: the bishop takes it
    assert fork["answer"] == "met when it lands" and fork["latest"] == 1 and fork["by"] == ["c2b3"] and fork["moments"] == [0, 1]
    queen = black[("d2", 1)]
    assert queen["answer"] == "met when it lands" and "c2b3" in queen["by"] and "d2e2" in queen["by"]
    assert all(r["answer"] == "met when it lands" for r in _asked(RUY, True).values())    # a quiet position: nothing of white's stands either


def test_a_row_only_an_earlier_reply_meets_ties_down_and_one_nothing_meets_is_a_threat():
    white = _asked(LOOSE, True)
    assert white[("h8", 0)]["answer"] == "lands now" and white[("h8", 0)]["moments"] == []
    early = white[("f7", 2)]                      # the rook comes by c4 to f4: only the bishop to a6 at once, hitting the rook's way, meets it
    assert early["answer"] == "must be met early" and early["latest"] == 1 and early["by"] == ["b7a6"]
    lost = white[("h7", 1)]                       # the queen has taken the rook and hits the knight and the pawn: one of them falls
    assert lost["answer"] == "not met" and lost["latest"] is None and lost["by"] == []


def test_a_mate_that_stands_against_the_side_to_move_is_met_by_the_replies_that_stop_it():
    scholar = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3"
    mate = _asked(scholar, True)[("f7", 0)]
    assert mate["mate"] and mate["answer"] == "met when it lands" and mate["moments"] == [0]
    assert "f6h5" in mate["by"] and "d8e7" in mate["by"] and "a7a6" not in mate["by"]    # taking the queen, guarding the pawn; not a move elsewhere
    assert W.said(mate).startswith("  f7 p order 0 mate [h5f7]: MET WHEN IT LANDS")


def test_a_rook_that_castles_is_asked_where_it_stands_and_a_reply_that_ends_the_game_meets_everything():
    castles = "r1bqk2r/pp1pppbp/2n2np1/2p5/2B1P3/2P2N2/PP1P1PPP/RNBQ1RK1 w kq - 3 6"
    rook = _asked(castles, True)[("h8", 2)]      # the knight by g5 and f7: castling only moves the rook to where the knight still hits it
    assert rook["answer"] == "must be met early" and sorted(rook["by"]) == ["c6e5", "d7d5"]
    b = chess.Board(castles)
    b.push(chess.Move.null())
    assert W._stands(b, chess.Move.from_uci("e8g8"), chess.H8) == chess.F8 and W._stands(b, chess.Move.from_uci("e8g8"), chess.A8) == chess.A8
    assert W._stands(b, chess.Move.from_uci("h8g8"), chess.H8) == chess.G8
    ends = "6k1/5ppp/8/8/8/8/r4PPP/4R1K1 w - - 0 1"     # the rook comes to b2 and takes on f2; the rook on e1 mates on e8 first
    row = {"target": "f2", "order": 1, "stake": 1, "mate": False, "unit": "P", "quiet": True, "line": ["a2b2", "b2f2"]}
    got = W.meet(ends, False, row)
    assert got["latest"] == 1 and "e1e8" in got["by"]     # a game ended has no list to read: it is met


def test_a_mate_left_standing_counts_against_a_row_that_is_not_a_mate():
    scholar = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3"
    knight = _asked(scholar, True)[("f6", 2)]     # the pawn comes by g4 and g5 to take the knight, the mate on f7 standing all the while
    assert knight["answer"] == "met when it lands" and not knight["mate"]
    assert "f6h5" in knight["by"] and "f6g8" not in knight["by"]    # the knight takes the queen; stepping back saves it and leaves the mate


FORK = "r3r1k1/5ppp/8/1N6/8/6P1/5PKP/8 w - - 0 1"                                  # the knight to c7 hits both rooks at once, and no check saves one
CHECKED = "r3q1k1/5ppp/8/1N6/8/6P1/5P1P/6K1 w - - 0 1"                             # the same hop hits queen and rook, and a check with either saves both
MATE_AND_PAWN = "r4r1k/1p4pp/2p1qp2/1p2p2Q/4P3/P2P3R/1P3PPP/R5K1 b - - 1 22"       # a mate on h7 stands and is met; two pawn moves on, a pawn is hit beside it


def _group(got, free):
    return next(g for g in got["groups"] if g["free"] == free)


def test_the_hits_that_land_together_are_one_group_and_a_fork_one_reply_meets_is_no_threat():
    got = W.groups(RUY, False, 2)
    g = _group(got, ["c5b3"])
    assert {h["target"] for h in g["hits"]} == {"d2", "a1"} and g["order"] == 1
    assert (g["answer"], g["loss"], g["count"], g["by"], g["more"]) == ("met when it lands", 0, None, ["c2b3"], False)
    fens = [x["fen"] for x in got["groups"]]
    assert len(fens) == len(set(fens))                                   # a group is a position: no position is two groups
    assert sum(len(x["rows"]) for x in got["groups"]) == len(got["rows"])   # and every row of the list is in one


def test_a_double_threat_is_two_hits_each_with_its_reply_and_no_reply_with_both():
    g = _group(W.groups(FORK, True, 1), ["b5c7"])
    assert {h["target"] for h in g["hits"]} == {"a8", "e8"}
    assert (g["count"], g["loss"], g["answer"], g["more"]) == (2, 2, "not met", True)   # a rook for the knight, whichever rook steps away
    m = W.groups(MATE_AND_PAWN, True, 2)
    assert m["base"] == 0                                                # the mate that stands has its replies: nothing is lost to it alone
    g = _group(m, ["d3d4", "f2f4"])
    assert {h["target"]: h["mate"] for h in g["hits"]} == {"h7": True, "e5": False}
    assert (g["count"], g["loss"], g["mate"], g["answer"]) == (2, 1, False, "not met")   # the mate is stopped and the pawn goes: the loss says a pawn


def test_a_group_of_the_side_to_move_lands_now_and_a_group_asked_alone_says_the_same():
    got = W.groups(LOOSE, True, 1)
    now = next(g for g in got["groups"] if g["answer"] == "lands now")
    assert now["free"] == [] and now["fen"] is None and now["loss"] == max(h["stake"] for h in now["hits"]) and got["base"] is None
    for fen, white in ((RUY, False), (MATE_AND_PAWN, True), (FORK, True)):
        for g in W.groups(fen, white, 2)["groups"]:
            if g["fen"] is None:
                continue
            alone = W.together(chess.Board(g["fen"]), white)             # a list the row's question left in the cache, read further, must not change a group
            assert (alone["loss"], alone["by"], alone["count"], alone["hits"]) == (g["loss"], g["by"], g["count"], g["hits"])


def test_the_fewest_hits_no_one_reply_clears_counts_one_two_three_and_the_whole():
    f = frozenset
    assert W._fewest([f({0, 1})], 2) is None and W._fewest([], 2) is None and W._fewest([f()], 0) is None
    assert W._fewest([f({0}), f({0, 2})], 3) == 1                        # hit 1 has no reply
    assert W._fewest([f({0}), f({1})], 2) == 2                           # each has its reply, none has both: a double threat
    assert W._fewest([f({0, 1}), f({1, 2}), f({0, 2})], 3) == 3          # every two have a reply, the three have none: a triple threat
    four = [f(c) for c in __import__("itertools").combinations(range(5), 4)]
    assert W._fewest(four, 5) == 5                                       # above COUNT the whole group is tried as one
    assert "A DOUBLE THREAT" in W.said_group(_group(W.groups(FORK, True, 1), ["b5c7"]))


def test_a_reply_that_gives_check_is_followed_and_not_believed_by_the_empty_list_after_it():
    g = _group(W.groups(CHECKED, True, 1), ["b5c7"])
    assert {h["target"] for h in g["hits"]} == {"a8", "e8"}
    assert (g["answer"], g["loss"], sorted(g["by"])) == ("met when it lands", 0, ["a8a1", "e8e1"])   # the checked king steps out, and the other unit then leaves too
    rows = {r["target"]: r for r in W.answers(CHECKED, True, 1)["rows"]}
    assert rows["a8"]["answer"] == "met when it lands" and sorted(rows["a8"]["by"]) == ["a8a1", "e8e1"]   # the row's question follows them too
    assert "e8e1" not in rows["e8"]["by"] and "e8d7" in rows["e8"]["by"]  # where a quiet reply is enough, the checks are not followed and not named
    cut = W.together(chess.Board(_group(W.groups(CHECKED, True, 1), ["b5c7"])["fen"]), True, checks=0)
    assert cut["fused"] and cut["loss"] > 0                              # the checks not followed: said, and not counted as a defence


TRADE = "r2r2k1/3q1ppp/1N6/P7/8/6P1/2Q2P1P/6K1 b - - 0 1"                          # the queen hit can give check on d1 guarded by her rook: a trade
EARLY = "rnbq1rk1/pp4pp/2pb1n2/3p1p2/3P4/2N1P1P1/PP2NPBP/R1BQ1RK1 b - - 4 9"       # two pawn moves on, a pawn hits bishop and knight
BLOCK = "r1bq1rk1/3n1pp1/1p1b1n1p/pB1pp3/8/PN1PBN1P/1PP2PP1/R2Q1RK1 w - - 0 13"    # a rook and a pawn hit; a bishop put in the way of the rook's hit is lost there
RACED = "r1b2rk1/2q1b1pp/2pnp3/p2pNP2/1p1Pn1P1/3BN2P/PPPBQ3/2K2R1R b - - 0 18"     # a knight hits the queen and two rooks; the rooks are no rows of the reader (the race)


def test_a_check_that_offers_a_guarded_trade_is_a_trade_and_not_a_queen_lost():
    t = W.together(chess.Board(TRADE), True, nested=True)               # every check followed, as inside a check
    assert t["loss"] == 0 and "d7d1" in t["by"]                          # the queen is taken on d1 and taken back: what the way out took is carried signed
    b = chess.Board(TRADE)
    b.push_uci("d7d1")
    out = {"fused": False}
    assert W._out_of_check(b, True, W.POSITIONS, {}, W.CHECKS, out) <= 0  # no way out of the check leaves the other side behind


def test_a_group_met_only_earlier_says_when_and_a_unit_put_in_the_way_is_no_clean_reply():
    g = _group(W.groups(EARLY, True, 2), ["e3e4", "e4e5"])
    assert (g["answer"], g["count"], g["loss"], g["latest"], g["below"]) == ("must be met early", 2, 2, 1, 2) and "d6e7" in g["early"]
    assert "MUST BE MET EARLY" in W.said_group(g) and "A DOUBLE THREAT" in W.said_group(g)
    g = _group(W.groups(BLOCK, True, 2), ["b5c6", "c2c4"])
    assert {h["target"] for h in g["hits"]} == {"a8", "d5"}
    assert (g["count"], g["loss"]) == (2, 1)                             # c8b7 covers the rook and is lost there: were it clean, it would clear both and the count be none


def test_a_hit_the_reader_leaves_out_for_the_race_is_still_a_hit_of_the_group():
    g = _group(W.groups(RACED, False, 2), ["c8a6", "e4g3"])
    assert {h["target"]: h["raced"] for h in g["hits"]} == {"e2": False, "f1": True, "h1": True}
    assert (g["count"], g["loss"]) == (2, 1) and "f1:2r" in W.said_group(g)   # the queen steps away and a rook is hit: a fork, not one hit


def test_what_stands_already_is_the_base_and_the_groups_are_printed(capsys):
    after = _group(W.groups(FORK, True, 1), ["b5c7"])["fen"]             # the fork stands, the rooks' side to move
    got = W.groups(after, True, 1)
    now = _group(got, [])
    assert (got["base"], now["loss"], now["more"]) == (2, 2, True)
    assert all(not g["more"] for g in got["groups"] if g["order"] > 0 and g["loss"] <= 2)   # a later group that loses no more names nothing new
    assert W.main([after, "--groups", "--order", "1"]) == 0
    assert "A DOUBLE THREAT" in capsys.readouterr().out
