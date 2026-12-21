"""`explain/leads_to.py`: what changes by a move, the future of a move, and the comparison inside one position."""
import random

import chess

from catspace.incubator.analyst.experiments.explain import leads_to as T
from catspace.incubator.analyst.experiments.explain import limits as L

KEY = {k: i for i, (k, _) in enumerate(T.NAMES)}


def test_a_rook_going_to_the_open_file_is_a_rise_for_the_mover():
    b = chess.Board("6k1/ppp2ppp/8/8/8/8/PPP2PPP/R5K1 w - - 0 1")
    at, later, material, read = T.future(b, chess.Move.from_uci("a1d1"), [])
    assert (KEY["rook_open_file.mover"], 1) in at
    assert later == [] and material == 0 and read == 0


def test_the_future_reads_on_while_the_line_takes():
    b = chess.Board("6k1/8/8/3p4/4P3/8/8/6K1 w - - 0 1")
    line = [chess.Move.from_uci(u) for u in ("g8f8", "e4d5")]
    _, _, material, read = T.future(b, chess.Move.from_uci("g1f1"), line)
    assert read == 2 and material == 1


def test_the_side_of_a_fact_is_the_side_that_moves_whoever_is_to_move():
    b = chess.Board("6k1/ppp2ppp/8/8/8/8/PPP2PPP/3R2K1 b - - 0 1")
    assert T.vector(b, chess.WHITE)[KEY["rook_open_file.mover"]] == 1
    assert T.vector(b, chess.BLACK)[KEY["rook_open_file.other"]] == 1


def _row(game, with_change):
    """four moves; the first two make fact 0 rise where `with_change`; they are the good moves"""
    return {"game": game, "best": 0.6, "moves": [
        {"expected": 0.6 if k < 2 else 0.4, "at": [(0, 1)] if (k < 2 and with_change) else [], "later": [(1, -1)] if k < 2 else [], "material": 0}
        for k in range(4)]}


def test_the_comparison_is_inside_a_position_and_a_position_with_one_kind_of_move_is_not_counted():
    rows = [_row(g, True) for g in range(4)] + [_row(g, False) for g in range(4)]
    t = T.table(rows)
    w, n, p = t.rates()
    assert p[0] == 4
    assert abs(w[0, 0] - 0.6) < 1e-9 and abs(n[0, 0] - 0.4) < 1e-9
    assert w[0, 1] == 1.0 and n[0, 1] == 0.0
    col = len(T.FIXED) + T.F + 1   # fact 1 falls later
    assert w[0, col] == 1.0 and n[0, col] == 0.0


def test_dealing_the_changes_at_random_keeps_their_number():
    rows = [_row(g, True) for g in range(40)]
    t, d = T.table(rows), T.table(rows, random.Random(L.SEED))
    assert t.moves.sum() == d.moves.sum()
    w, n, _ = d.rates()
    assert abs(w[0, 0] - n[0, 0]) < 0.2


def test_both_kinds_of_the_chooser_learn_a_claim_and_choose_by_it():
    from catspace.incubator.analyst.experiments.explain import claims_choose as K
    rows = [_row(g, True) for g in range(80)]
    for kind in L.CHOOSER_KINDS:
        w = K.fit(rows, kind)
        assert w[0] > 0
        a = K.asked(rows, lambda r: K.top(K.scores(r, w)))
        assert a["near"] == 1.0
    assert abs(K.asked(rows, K._uniform)["near"] - 0.5) < 1e-9


def test_the_ladder_gives_a_change_its_own_part_and_finds_facts_that_are_one_event():
    import numpy as np

    from catspace.incubator.analyst.experiments.explain import ladder as D
    rng = np.random.default_rng(3)
    n, per = 200, 6
    x = np.zeros((n * per, 2 * D.F))
    x[:, 0] = rng.integers(0, 2, n * per)      # fact 0 rises: the cause
    x[:, 1] = x[:, 0]                          # fact 1 rises with it by every move: one event
    x[:, 2] = rng.integers(0, 2, n * per)      # fact 2 rises: no part in the target
    y = np.zeros((n * per, D.FIXED + 2 * D.F))
    y[:, D.WON] = x[:, 0]
    f = D.Frame(x, y, np.repeat(np.arange(n), per), np.arange(n) % 2, np.ones((n, D.F)))
    w = D.parts(f, 0)
    assert w[0, D.WON] + w[1, D.WON] > 0.9 and abs(w[2, D.WON]) < 0.05
    assert {0, 1} in D.events(f)


def test_a_way_to_a_goal_is_read_for_the_side_to_move_and_a_move_can_deny_it():
    from catspace.incubator.analyst.experiments.explain import goal_reach as G
    b = chess.Board("6k1/ppp2ppp/8/8/8/8/PPP2PPP/R5K1 w - - 0 1")
    assert G.ways(b)[KEY["rook_open_file.mover"]] == 1          # White has a way to a rook on an open file
    read = {r["move"]: r for r in G.stands(b)}
    assert set(read["a1d1"]) == {"move", "at", "threat", "allows", "denies"}
    assert (KEY["rook_open_file.mover"], 1) in read["a1d1"]["at"]
    f = G.feat(("now", "threat"))
    assert f(read["a1d1"]).shape == (4 * G.F,) and f(read["a1d1"])[KEY["rook_open_file.mover"]] == 1


def test_a_lost_class_is_put_in_one_group_by_the_readers_word_and_the_outside_lines():
    from catspace.incubator.analyst.experiments.explain import missed as M

    def side(own, theirs, material, mate=None):
        return {"reader": {"own": own, "theirs": theirs}, "outside": {"material": material, "mate": mate, "taking": 1}}
    assert M.group({"best_held_equal": False, "chosen": side(0, 0, 0), "best": side(0, 1, 0)}) == ("shut out", "a loss said of the best move")
    assert M.group({"best_held_equal": True, "chosen": side(0, 0, -3), "best": side(0, 0, 0)})[0] == "loss unseen"
    assert M.group({"best_held_equal": True, "chosen": side(0, 0, 0), "best": side(0, 0, 2)})[0] == "gain unseen"
    assert M.group({"best_held_equal": True, "chosen": side(0, 0, -1), "best": side(0, 0, -1)}) == ("quiet", "")


def test_the_race_for_a_pawn_counts_who_bears_on_it_and_who_guards_it_and_follows_its_fate():
    from catspace.incubator.analyst.experiments.explain import pawn_race as P
    b = chess.Board("6k1/5p2/8/8/8/8/5PB1/R5K1 w - - 0 1")
    r = P.race(b, chess.F7)
    assert r["guard"] == [(0, chess.KING)]         # the king guards it now
    moves = [t for t, _ in r["attack"]]
    assert 0 not in moves and min(moves) >= 1 and len(moves) >= 2   # the rook and the bishop come to bear on it
    assert P.margin(r, 0) == -1 and P.margin(r, 3) >= 1
    assert P.exchange(r, 0) == 0 and P.exchange(r, 3) == 1          # two bear on it, the king alone guards: the pawn falls
    assert P.exchange({"attack": [(0, chess.QUEEN)], "guard": [(0, chess.PAWN)]}, 0) == 0   # a queen does not take a guarded pawn
    assert P.exchange({"attack": [(0, chess.QUEEN)], "guard": []}, 0) == 1
    assert P.fate(b, ["g2d5", "g8g7", "d5f7"], chess.F7) == (True, True)
    assert P.fate(b, ["g2d5", "f7f6", "d5e4"], chess.F7) == (False, False)


def test_a_move_that_brings_a_second_unit_to_bear_on_a_pawn_makes_a_wish_rise():
    from catspace.incubator.analyst.experiments.explain import wish_reach as W
    b = chess.Board("6k1/5p2/8/3B4/8/8/5P2/R5K1 w - - 0 1")   # the bishop bears on f7, the king guards it, the rook is one move away
    assert W.wishes(b, chess.WHITE)[0] == 0 and W.wishes(b, chess.WHITE)[1] == 1
    got = W.marks(b, chess.Move.from_uci("a1a7"))
    assert all(0 <= i < W.N for i in got) and 0 in got                       # the pawn falls by the exchange now: the mover's wish at horizon 0 rises
    assert W.feat(("claims", "race"))({"at": [], "race": got}).shape == (2 * W.K.T.F + W.N,)


def test_the_tactic_of_the_mover_is_asked_first_and_counted_in_one_account():
    from catspace.incubator.analyst.experiments.explain import claim_player as P
    b = chess.Board("r3k2r/1p2p3/pqn1R1p1/3p4/5PQ1/7P/PbPN2K1/R1B5 w kq - 0 19")
    move, stake, order, line, theirs = P.tactic(b, 0)
    assert move == chess.Move.from_uci("a1b1") and stake - theirs > 0 and line[0] == move   # the rook pins the bishop to the queen behind it
    assert P.tactic(b, stake) is None                                                        # not above the best of the safe moves: not given
    assert P.tactic(chess.Board(), 0) is None                                                # no tree at the start of a game
    kept, L.PLAYER_TACTIC = L.PLAYER_TACTIC, "none"
    try:
        assert P.tactic(b, 0) is None
    finally:
        L.PLAYER_TACTIC = kept


def test_a_wish_is_named_with_its_target_who_bears_on_it_and_who_comes_too_late():
    from catspace.incubator.analyst.experiments.explain import wish_cases as C
    b = chess.Board("6k1/5p2/8/3B4/8/8/5P2/R5K1 w - - 0 1")   # the bishop bears on f7, the king guards it, the rook is one move away
    w = {x["target"]: x for x in C.named(b, chess.WHITE)}[chess.F7]
    assert w["within"] == 1 and (0, chess.BISHOP) in w["bear"] and (1, chess.ROOK) in w["bear"] and w["guard"] == [(0, chess.KING)]
    assert "f7" in C.told(w) and "the rook in 1" in C.told(w)
    got = C.does(b, chess.Move.from_uci("a1a7"))
    assert ("a wish nearer", C.told(C.named(b.copy().__class__("6k1/R4p2/8/3B4/8/8/5P2/6K1 b - - 1 1"), chess.WHITE)[0]) + " (was within 1)") in got
    assert all(word in C.SERVES + C.HARMS for word, _ in got)


def test_the_plan_of_a_side_is_its_nearest_wish_and_a_move_is_read_by_the_race_of_the_two_plans():
    from catspace.incubator.analyst.experiments.explain import plan as PL
    b = chess.Board("6k1/5p2/8/3B4/8/8/5P2/R5K1 w - - 0 1")   # White: the pawn on f7 falls within 1 (the rook comes); Black has no plan
    mine, theirs = PL.plan(b, chess.WHITE), PL.plan(b, chess.BLACK)
    assert mine["target"] == chess.F7 and mine["within"] == 1 and theirs is None
    assert PL.first(mine, theirs) == "mine first" and PL.first(None, mine) == "theirs first" and PL.first(None, None) == "no plan"
    got = PL.does(b, chess.Move.from_uci("a1a7"))
    assert got["state"] == "mine first" and got["marks"] == [0] and got["words"][0][0] == "advances" and "f7" in got["words"][0][1]
    assert PL.does(b, chess.Move.from_uci("d5g2"))["marks"] == []                       # the bishop can come back within the same move: nothing changes
    assert PL.kept_by_rule([[0], [1], []]) == [True, False, False] and PL.kept_by_rule([[1], []]) == [True, True]
    assert PL.kept_by_rule([[4 + 2], [4 + 0]]) == [True, False]                          # where theirs is first, the move that meets stays
    q = chess.Board("6k1/8/8/8/8/2n5/8/R5K1 w - - 0 1")                                  # a knight as the target
    assert PL.plan(q, chess.WHITE)["kind"] == chess.KNIGHT


def test_the_quiet_choice_of_the_player_is_a_door_and_every_kind_chooses_a_legal_move_with_its_reasons():
    import numpy as np

    from catspace.incubator.analyst.experiments.explain import claim_player as P
    from catspace.incubator.analyst.experiments.explain import goal_reach as G
    from catspace.incubator.analyst.experiments.explain import plan as PL
    from catspace.incubator.analyst.experiments.explain import plan_wide as W
    b = chess.Board("6k1/5p2/8/3B4/8/8/5P2/R5K1 w - - 0 1")
    kept = L.PLAYER_QUIET
    try:
        for kind in L.PLAYER_QUIET_KINDS:
            L.PLAYER_QUIET = kind
            w = np.zeros(2 * G.F + (PL.N if kind == "plan_learned" else W.n(W.asked()) if kind == "plan_wide" else 0))
            if kind == "plan_learned":
                w[2 * G.F + 0] = 1.0                                   # where mine first: the move advances the mover's plan
            c = P.Player(w, ("now",)).choose(b)
            assert c.move in b.legal_moves
            if kind == "plan_learned" and c.forced is None and c.equal > 1:
                assert PL.does(b, c.move)["marks"] == [0] and c.reasons and "advances" in c.reasons[0][0]
    finally:
        L.PLAYER_QUIET = kept


def test_the_plan_wider_has_more_kinds_of_wish_is_held_across_moves_and_is_shown_by_the_move_just_made():
    from catspace.incubator.analyst.experiments.explain import plan as PL
    from catspace.incubator.analyst.experiments.explain import plan_wide as W
    b = chess.Board()
    for san in "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5".split():
        b.push_san(san)
    old = W.Kind()                                                                       # the kind before, read by the new piece: the same marks
    before = W.read(b, old)
    assert all(W.does(b, m, old, before)["marks"] == PL.does(b, m)["marks"] for m in b.legal_moves)
    assert W.n(old) == PL.N and W.states(old) == PL.STATES
    # THE KINDS OF WISH: a square beside the king, a unit that cannot run
    king = [w for w in W.named(b, chess.WHITE) if w["wish"] == "king"]
    assert [(w["target"], w["within"]) for w in king] == [(chess.F7, 0)] and "beside their king" in W.told(king[0])
    shut = W.named(chess.Board("6k1/8/8/8/8/8/1K6/n7 w - - 0 1"), chess.WHITE)           # the knight in the corner has no safe square
    assert {w["wish"] for w in shut} == {"unit", "shut"}
    runs = W.named(chess.Board("6k1/8/8/8/8/8/8/n2K4 w - - 0 1"), chess.WHITE)           # here it steps to b3
    assert {w["wish"] for w in runs} == {"unit"}
    # SHOWN: White's last move (Ng5) made the wish on f7 nearer: its plan is said with certainty; with no stack of moves nothing is shown
    all3 = W.Kind(W.WISHES, "held", "shown")
    r = W.read(b, all3)
    assert r["shown"] and r["state"] == "theirs first, shown" and r["theirs"]["unit"]["target"] == chess.F7
    assert not W.read(chess.Board(b.fen()), all3)["shown"]
    # a move is read for what it does to THAT plan: the knight landing on f7 carries White's plan out
    b.push_san("h6")
    r = W.read(b, all3)
    assert r["shown"] and r["theirs"]["unit"]["target"] == chess.G5                      # the pawn's move made the wish on the knight
    assert r["mine"]["unit"]["target"] == chess.F7                                       # HELD: White's plan of two plies before still stands
    got = W.does(b, b.parse_san("Nxf7"), all3, r)
    assert any(mark == "advances" and "carried out" in said for mark, said in got["words"])
    assert all(0 <= i < W.n(all3) for i in got["marks"]) and "kind `unit`" in W.said(got["marks"][0], all3)
    # THE LOOP AS A RULE: their plan first and shown, only the moves that meet it stay; otherwise the moves that advance the mover's
    assert W.kept_by_rule([[2], [0], []], "theirs first, shown", all3) == [True, False, False]
    assert W.kept_by_rule([[2], [0], []], "theirs first, guessed", all3) == [False, True, False]
    assert W.kept_by_rule([[1], []], "mine first", all3) == [True, True]
    assert W.board(chess.STARTING_FEN, ["e2e4", "e7e5"]).move_stack[-1].uci() == "e7e5"
