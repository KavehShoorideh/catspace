"""The plan proposer and the execution proposer of the loop by questions (SYSTEM_SPEC 9, 'DERIVED FACTS', (57), stage AT;
`catspace/engine/plans.py`, `catspace/engine/by_questions.py`): the plan orders only moves the tactics leave standing, a move is kept
only where the plan outlasts the reply our own tactics reading gives the other side, a planner may be given from outside, and
with no planner the move is the move of the tactics. THE KIND `advice` (roadmap R5; (63)): its goals are the sayings that speak, a
move serves or hurts a saying by the count of its word, a saying a move makes speak is counted, and after the reply only what the
move moved is read again. THE KIND `steps` (roadmap R6 step 3; (79)): the ways `advance`, `nearer` and `attack` are read as a number that
says how far along the goal is, a move serves the goal by moving that number its way, the six ways are read by one rule, and what
`advice` reads is read the same."""
import chess
import pytest

from catspace.engine import engine
from catspace.engine import plans as PLN
from catspace.engine.by_questions import AGAIN, FURTHER, STANDING, Questions

OPEN = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
FORK = "r4rk1/pb3pp1/np1q1n1p/2pPN3/8/3P2B1/PP2BPPP/R2QK2R b KQ - 0 13"
CENTRE = (chess.D4, chess.E4, chess.D5, chess.E5)


class Centre(PLN.Planner):
    """A planner given from outside: the plan is units on the four middle squares."""
    name, far = "centre", 0

    def margin(self, board, side):
        return sum((board.color_at(s) == side) - (board.color_at(s) == (not side)) for s in CENTRE)

    def read(self, board):
        return {"state": "given", "mine": ["the middle"], "theirs": ["the middle"], "margin": self.margin(board, board.turn), "text": "the middle squares"}

    def does(self, board, move, before):
        x = board.copy()
        x.push(move)
        return {"margin": self.margin(x, board.turn), "words": [("advances", "a unit comes to the middle")]}


def stages(rec, slot):
    return [s for s in rec["stages"] if s["data"].get("slot") == slot]


def choice(rec):
    return next(s["data"] for s in rec["stages"] if s["name"] == "the choice")


def test_the_doors_are_named_and_a_wrong_name_is_refused():
    assert PLN.PLANNERS == ("none", "wishes", "advice", "held", "shown", "steps") and STANDING == ("as_promising", "not_shown_worse")
    assert PLN.planner("none") is None and isinstance(PLN.planner(Centre()), Centre)
    with pytest.raises(ValueError):
        PLN.planner("dreams")
    with pytest.raises(ValueError):
        Questions(OPEN, standing="any")


def test_with_no_planner_no_plan_is_named_and_the_move_is_the_tactics_move():
    rec = engine("by_questions", planner="none").analyse(OPEN)
    assert not stages(rec, "plan") and not stages(rec, "execute") and choice(rec)["plan"] is None


def test_a_planner_given_from_outside_orders_the_standing_moves_and_the_reply_is_read_by_our_tactics():
    rec = engine("by_questions", planner=Centre(), standing="not_shown_worse").analyse(OPEN)
    plan, tried = stages(rec, "plan"), [s["data"] for s in stages(rec, "execute") if "move" in s["data"]]
    assert len(plan) == 1 and plan[0]["data"]["kind"] == "centre" and plan[0]["data"]["standing"] >= 2
    assert tried and all(t["kind"] == "what_if" for t in tried)
    kept = [t for t in tried if t["kept"]]
    picked = choice(rec)["plan"]
    if kept:   # the first move kept is the move played, and its margin after their reply is above the margin before
        assert picked["move"] == kept[0]["move"] == rec["move"]["uci"] and kept[0]["margin"][2] > kept[0]["margin"][0] and kept[0]["reply"]
    else:
        assert picked is None
    # the plan adds no worth: what the move keeps is no less than what the tactics move keeps
    alone = choice(engine("by_questions", planner="none").analyse(OPEN))
    assert choice(rec)["net"] >= alone["net"]


def test_the_kind_wishes_names_a_plan_of_each_side_and_says_what_the_move_does():
    rec = engine("by_questions", planner="wishes", standing="not_shown_worse").analyse(OPEN)
    plan = stages(rec, "plan")[0]
    assert stages(engine("by_questions").analyse(OPEN), "plan")[0]["data"]["kind"] == "advice"   # the default names the planner advice (D9, 2026-12-29)
    assert plan["data"]["kind"] == "wishes" and plan["data"]["mine"] and plan["data"]["theirs"] and "our plan:" in plan["text"]
    order = next(s["data"] for s in stages(rec, "execute") if "order" in s["data"])
    assert all(o["margin"] > order["margin"] for o in order["order"])


def test_where_the_tactics_separate_one_move_the_plan_does_not_pick_another():
    rec = engine("by_questions").analyse(FORK)
    assert rec["move"]["san"] == "Nxd5" and choice(rec)["plan"] is None


def test_under_as_promising_a_move_that_threatens_less_than_the_move_in_hand_does_not_stand():
    a = stages(engine("by_questions", standing="as_promising").analyse(OPEN), "plan")[0]["data"]["standing"]
    b = stages(engine("by_questions", standing="not_shown_worse").analyse(OPEN), "plan")[0]["data"]["standing"]
    assert a <= b


START = chess.STARTING_FEN


def test_the_kind_advice_names_the_sayings_that_speak_and_counts_what_a_move_does_to_each():
    P, b = PLN.planner("advice"), chess.Board()
    before = P.read(b)
    assert before["margin"] == 0 and "develop" in before["mine"] and "develop" in before["theirs"]
    assert "knight_off_the_rim" not in before["mine"]          # no knight is on the rim: the saying does not speak yet
    assert all(g[1] in PLN.READ for g in before["held"]["goals"])
    good, rim = P.does(b, chess.Move.from_uci("g1f3"), before), P.does(b, chess.Move.from_uci("g1h3"), before)
    assert ("develop", "served, undeveloped 4 to 3") in good["words"] and good["margin"] == 1
    # the same development to the rim makes a saying begin to speak: it is hurt, by the one rule
    assert ("knight off the rim", "hurt, knight_rim 0 to 1") in rim["words"] and rim["margin"] == good["margin"] - 1
    assert P._moved("more", 1, 2) == 1 and P._moved("more", 2, 1) == -1 and P._moved("fewer", 2, 1) == 1 and P._moved("fewer", 1, 2) == -1
    assert P._moved("hold", 2, 1) == -1 and P._moved("hold", 2, 3) == 0 and P._moved("hold", 2, 2) == 0
    assert len(P.every()) == 41 and {r[1] for r in P.every()} == set(PLN.READ)


def test_after_their_reply_the_kind_advice_reads_again_only_what_the_move_moved():
    P, b = PLN.planner("advice"), chess.Board()
    before = P.read(b)
    nf3 = chess.Move.from_uci("g1f3")
    # their own development is theirs whichever move we make: it does not undo ours
    assert P.after_reply(b, nf3, chess.Move.from_uci("g8f6"), before) == P.does(b, nf3, before)["margin"] == 1
    assert P.after_reply(b, nf3, None, before) == 1
    # a kind that does not say otherwise reads the margin of the position reached, as before
    C, e4 = Centre(), chess.Move.from_uci("e2e4")
    x = b.copy(); x.push(e4); x.push(chess.Move.from_uci("e7e5"))
    assert C.after_reply(b, e4, chess.Move.from_uci("e7e5"), C.read(b)) == C.margin(x, chess.WHITE) == 0


def test_the_kind_advice_in_the_loop_orders_only_standing_moves_and_says_the_sayings():
    rec = engine("by_questions", planner="advice", further="two_moves").analyse(START)   # nothing asked further: the plan is named once
    plan = stages(rec, "plan")
    assert len(plan) == 1 and plan[0]["data"]["kind"] == "advice" and "develop" in plan[0]["data"]["mine"]
    tried = [s["data"] for s in stages(rec, "execute") if "move" in s["data"]]
    assert tried and choice(rec)["plan"] is not None and rec["move"]["uci"] == next(t["move"] for t in tried if t["kept"])


BACK = ["g1f3", "g8f6", "f3g1", "f6g8"]   # both knights out and home: the first position stands again, and Nf3 would bring back the one after it


def test_a_move_that_brings_a_position_back_is_a_fact_and_its_promise_is_not_counted():
    """Roadmap R16; SYSTEM_SPEC 9, (65): the door `AGAIN`."""
    assert AGAIN == ("promise_spent", "blind")
    with pytest.raises(ValueError):
        Questions(START, again="never")
    q, blind = Questions(START, planner="none"), Questions(START, planner="none", again="blind")
    for u in BACK:
        q.apply(u), blind.apply(u)
    assert q.came_back() == {"g1f3"} and blind.came_back() == set()
    assert Questions(START).came_back() == set()                      # with no past nothing has stood before
    turn = q.read(None)
    bd = q.bounds(q._topics)
    assert all(lo is None or hi == lo for u, (lo, hi) in bd.items() if u in q._back)   # what it promises is not counted
    assert turn.move.uci() != "g1f3"                                  # other moves keep as much: one that reaches a new position is before it
    # the reading made for another position of the game reads the past there too
    assert Questions.at(q.board.copy(), "bstar", q.memory, "read", again="promise_spent").came_back() == {"g1f3"}


def test_the_engine_takes_the_kind_of_a_position_come_back_as_an_option():
    rec = engine(planner="none", again="blind").analyse(START, moves=BACK)
    new = engine(planner="none").analyse(START, moves=BACK)
    assert rec["move"]["uci"] in [m.uci() for m in chess.Board().legal_moves] and new["move"]["uci"] != "g1f3"


def test_a_reply_that_takes_back_what_the_move_did_for_a_saying_lowers_the_margin_after_it():
    """Added after the review of 2026-12-27: the test before passed with their reply ignored."""
    P, b = PLN.planner("advice"), chess.Board()
    b.push_uci("a2a3"), b.push_uci("d7d5")
    before, e4 = P.read(b), chess.Move.from_uci("e2e4")
    assert ("take the centre", "served, central_pawn 0 to 1") in P.does(b, e4, before)["words"] and P.does(b, e4, before)["margin"] == 1
    assert P.after_reply(b, e4, chess.Move.from_uci("d5e4"), before) == 0      # the pawn is taken: the saying is served no more
    assert P.after_reply(b, e4, chess.Move.from_uci("g8f6"), before) == 1      # a reply that leaves it: the plan outlasts it


SHALLOW = "r1bq1rk1/p1ppnpbp/2p3p1/5P2/2B1P3/8/PPP3PP/RNBQ1RK1 b - - 0 9"   # ...d6 loses the bishop's pawn cover to f6 two moves on (a position of the baseline, seed 1)


def test_the_move_in_hand_is_asked_one_move_further_and_a_move_that_falls_sends_the_reading_back():
    """Roadmap R7; SYSTEM_SPEC 9, (67): the door `FURTHER`."""
    assert FURTHER == ("hand_three", "two_moves", "both_three")
    with pytest.raises(ValueError):
        Questions(SHALLOW, further="ten")
    old = engine(further="two_moves").analyse(SHALLOW)
    assert old["move"]["uci"] == "d7d6" and not [s for s in old["stages"] if s["data"].get("question") == "returns_further"]
    new = engine().analyse(SHALLOW)
    asked = [s for s in new["stages"] if s["data"].get("question") == "returns_further"]
    assert [s["data"]["topic"]["about"]["move"] for s in asked][0] == "d7d6" and asked[0]["data"]["outcome"]["width_removed"] == 2
    assert "it stands" in asked[-1]["text"] and asked[-1]["data"]["topic"]["about"]["move"] == new["move"]["uci"] != "d7d6"
    assert len({s["data"]["topic"]["about"]["move"] for s in asked}) == len(asked)        # a move is asked further once
    from catspace.engine.by_questions import after_move
    import chess as C
    assert after_move(C.Board(SHALLOW), "d7d6", 1)["forced"] == 0 and after_move(C.Board(SHALLOW), "d7d6", 1, 3)["forced"] == 2


def test_the_kind_held_says_since_when_a_goal_is_held_and_why_one_is_held_no_more_and_chooses_as_advice():
    """ROADMAP R6 step 1: the plan held is read from the game's record; a goal gone is said reached, or ended by our move or theirs."""
    H, A, b = PLN.planner("held"), PLN.planner("advice"), chess.Board()
    why = {}
    for san in "e4 e5 Nf3 Nc6 Bc4 Bc5 O-O Nf6".split():
        b.push_san(san)
        if b.turn == chess.WHITE:
            rec = H.record(b)
            why.update({g["saying"]: (g["why"], len(b.move_stack)) for g in rec["gone"]})
    assert why["castle"] == ("reached", 8)                                   # white castled at its fourth move
    develop = next(g for g in rec["plan"] if g["saying"] == "develop")
    assert develop["turns"] == 4 and develop["since"] == 0 and develop["moved"] == 1 and develop["now"] < develop["base"]
    hb, ab = H.read(b), A.read(b)                                            # the choice is that of `advice`: the same margin for every move
    assert "the plan held:" in hb["text"] and hb["mine"] == ab["mine"]
    assert all(H.does(b, m, hb)["margin"] == A.does(b, m, ab)["margin"] for m in b.legal_moves)
    c = chess.Board()
    for san in "e4 e5 Ke2 Nf6".split():
        c.push_san(san)
    assert ("castle", "what it rested on ended with our own move") in {(g["saying"], g["why"]) for g in H.record(c)["gone"]}
    d = chess.Board()
    for san in "e4 e5 Ke2 Nf6 Nf3 Nxe4 d3 Nc5 Be3 d6 Bxc5".split():        # white gives its bishop for the knight that had won a pawn
        d.push_san(san)
    assert ("trade_pieces_when_ahead", "what it rested on ended with their move") in {(g["saying"], g["why"]) for g in H.record(d)["gone"]}   # black's lead
    d.push_san("dxc5")
    assert ("keep_the_bishop_pair", "what it rested on ended with their move") in {(g["saying"], g["why"]) for g in H.record(d)["gone"]}   # white's pair: the bishop stood on c5 after white's move and black took it


def test_the_kind_shown_counts_and_names_only_the_sayings_it_is_given_as_shown():
    """ROADMAP R9, first candidate: the margin counts a saying served only where serving it was shown, a saying hurt only where hurting was."""
    A, b = PLN.planner("advice"), chess.Board()
    S = PLN.Shown({"served": ["develop"], "hurt": []})
    before, mine = S.read(b), A.read(b)["mine"]
    assert before["mine"] == ["develop"] and "develop" in mine and len(mine) > 1   # the plan named is of the shown sayings only
    nf3, e4 = chess.Move.from_uci("g1f3"), chess.Move.from_uci("e2e4")
    assert S.does(b, nf3, before)["margin"] == 1 and [w[0] for w in S.does(b, nf3, before)["words"]] == ["develop"]
    assert S.does(b, e4, before)["margin"] == 0 and A.does(b, e4, A.read(b))["margin"] > 0   # a saying not shown counts nothing here
    N = PLN.Shown({"served": [], "hurt": ["develop"]})   # shown only as hurt: serving it counts nothing
    assert N.does(b, nf3, N.read(b))["margin"] == 0
    assert isinstance(PLN.planner(S), PLN.Shown) and "record" in before



RUN = "8/8/8/8/n1p4P/5kP1/2K5/8 w - - 0 54"   # white's passed pawns may run; the king is two steps from the centre


def test_the_kind_steps_reads_a_goal_of_several_moves_by_the_number_that_says_how_far_along_it_is():
    p, b = PLN.planner("steps"), chess.Board(RUN)
    assert p.name == "steps" and p.ways == PLN.READ + PLN.NOT_READ and PLN.Advice.ways == PLN.READ
    before = p.read(b)
    assert {"push_the_passed_pawn", "king_to_the_centre"} <= set(before["mine"])
    does = {b.san(m): dict(p.does(b, m, before)["words"]) for m in b.legal_moves}
    assert does["h5"]["push the passed pawn"] == "served, passed_pawn (ranks forward) 5 to 6"       # the pawns on g3 and h4: 2 and 3 ranks forward
    assert does["Kd1"]["king to the centre"] == "hurt, king_centre (the distance) 2 to 3"
    assert p.does(b, chess.Move.from_uci("h4h5"), before)["margin"] == 1
    # THE SEQUENCE: two moves on, the goal is held since the first of them and its number says how far the run has come
    for u in ("h4h5", "f3e3", "h5h6", "e3e4"):
        b.push_uci(u)
    g = {x["saying"]: x for x in p.read(b)["record"]["plan"]}["push_the_passed_pawn"]
    assert (g["turns"], g["base"], g["now"], g["moved"]) == (2, 5, 7, 1)   # 5 ranks forward where the run began (g3 and h4), 7 now (g3 and h6)
    # the same rule for a side that goes down the board, and the places of a row are read off the word's own signature
    assert p.forward("white", "4") == 3 and p.forward("black", "4") == 4
    assert p.places("hanging_pawns", ("black", "c", "d", "5")) == [("c", "5"), ("d", "5")] and p.places("guard_hit", ("black", "e", "6", "d", "5")) == [("e", "6"), ("d", "5")]
    assert all(PLN.Advice._moved(w, 3, 4) == t and PLN.Advice._moved(w, 4, 3) == -t for w, t in PLN.TOWARD.items())
    assert PLN.Advice._moved("hold", 3, 4) == 0 and PLN.Advice._moved("hold", 4, 3) == -1


def test_what_the_kind_advice_reads_the_kind_steps_reads_the_same():
    a, s, b = PLN.planner("advice"), PLN.planner("steps"), chess.Board(OPEN)
    ba, bs = a.read(b), s.read(b)
    assert set(ba["mine"]) <= set(bs["mine"])
    old = {x[0] for x in a.every()}
    for m in b.legal_moves:
        x = b.copy()
        x.push(m)
        assert [e for e in s._each(x) if e[0] in old] == a._each(x), b.san(m)


def test_the_kind_steps_in_the_loop_says_the_step_it_takes():
    rec = engine(planner="steps").take(RUN).read()
    assert next(x for x in rec["stages"] if x["data"].get("slot") == "plan")["data"]["kind"] == "steps"
