"""THE SLOTS OF THE LOOP TAKE A KIND FROM OUTSIDE (roadmap R22; SYSTEM_SPEC 9, 'DERIVED FACTS', (69), (70); `catspace/engine/slots.py`).
Each test gives a made-up kind into one slot through the engine's own options and sees the loop call it and follow what it says; the
kinds of today give the same reading by their name and as an object. Who runs it: pytest."""
import chess
import pytest

from catspace.engine import SLOTS, engine
from catspace.engine import by_questions as BQ
from catspace.engine import inventory as INV
from catspace.engine import plans as PLN
from catspace.engine import slots as SL
from catspace.engine.by_questions import Questions

START = chess.STARTING_FEN
SHALLOW = "r1bq1rk1/p1ppnpbp/2p3p1/5P2/2B1P3/8/PPP3PP/RNBQ1RK1 b - - 0 9"   # the move read within two of their moves falls within three (R7)


def stages(turn, slot):
    return [e for e in turn.events if e["event"] == "stage" and e["data"].get("slot") == slot]


def test_every_given_slot_names_a_contract_and_the_kinds_of_the_loop():
    assert INV.slots_behind() == []
    given = {n: s for n, s in SLOTS.items() if s["given"]}
    assert set(given) == {"propose", "how_far", "keeps", "again", "plan", "standing", "replies"}
    assert {s["option"] for s in given.values()} == {"proposer", "further", "taking", "again", "planner", "standing", "replies"}
    for n, kinds in BQ.KINDS.items():
        assert issubclass(SL.CONTRACTS[n], SL.Slot) and all(issubclass(k, SL.CONTRACTS[n]) and k.name == name for name, k in kinds.items()), n


def test_the_check_fails_where_a_contract_has_no_written_slot(monkeypatch):
    class Other(SL.Slot):
        pass
    monkeypatch.setitem(SL.CONTRACTS, "other", Other)
    assert any("Other" in line for line in INV.slots_behind()) and INV.main(["check"]) == 1


def test_a_name_that_is_no_kind_and_an_object_of_another_slot_are_refused():
    with pytest.raises(ValueError):
        Questions(START, further="ten")
    with pytest.raises(ValueError):
        Questions(START, further=BQ.Blind())   # a piece of the slot `again` given where a piece of `how_far` is asked


def test_a_proposer_from_outside_decides_what_is_asked():
    class Silent(SL.Proposer):
        name, calls = "silent", 0

        def words(self, reader, topics, look):
            self.calls += 1
            return {t.id: ("no", "this kind asks nothing") for t in topics}
    mine = Silent()
    turn = Questions(START, proposer=mine, planner="none").read(None)
    assert mine.calls == 1 and not stages(turn, "ask")                       # nothing was asked, as the kind said
    assert stages(turn, "propose")[0]["data"]["kind"] == "silent"            # and the record carries its name
    assert turn.move == next(iter(chess.Board(START).legal_moves))           # no move was read, so the first legal move


def test_how_far_from_outside_is_asked_of_every_move_and_of_the_move_the_reading_stands_on():
    class Far(SL.HowFar):
        name = "far"

        def __init__(self, further):
            self.first, self.asked, self._further = [], [], further

        def moves(self, reader, move):
            self.first.append(move)
            return 2

        def further(self, reader, move):
            self.asked.append((move, reader.known(move).get("forced")))
            return self._further
    three, none = Far(3), Far(None)
    by_name = {k: Questions(SHALLOW, planner="none", further=k).read(None) for k in ("hand_three", "two_moves")}
    got = {"hand_three": Questions(SHALLOW, planner="none", further=three).read(None), "two_moves": Questions(SHALLOW, planner="none", further=none).read(None)}
    for k in by_name:   # the same numbers from outside give the reading the kind of that name gives
        assert got[k].move == by_name[k].move and len(stages(got[k], "ask")) == len(stages(by_name[k], "ask")), k
    assert by_name["hand_three"].move != by_name["two_moves"].move           # and here the two differ: the slot decides the move
    assert three.first and max(three.first.count(u) for u in set(three.first)) <= 2   # asked at each reading of a move: what they obtain at once, what they force
    assert len(none.asked) == 1 and len(three.asked) >= 2                    # told None the loop asks no more; told 3, the next move in hand too
    assert all(forced is not None for _, forced in three.asked)              # what the kind may read of the reader was there


def test_again_from_outside_says_which_promises_are_spent():
    class Never(SL.Again):
        name, calls = "never", 0

        def spent(self, board):
            self.calls += 1
            return {"g1f3"}
    mine = Never()
    q = Questions(START, planner="none", again=mine)
    q.read(None)
    assert mine.calls == 1 and q.came_back() == {"g1f3"} and q.again == "never"


def test_standing_and_a_planner_from_outside_are_called_by_the_plan():
    class OnlyTheHand(SL.Standing):
        name, calls = "only_the_hand", 0

        def stand(self, order, bounds, hand, spent):
            self.calls += 1
            assert hand in order and bounds[hand][0] is not None
            return [hand]

    class Counted(PLN.Planner):
        name, far, reads = "counted", 9, 0

        def read(self, board):
            self.reads += 1
            return {"state": "level", "mine": [], "theirs": [], "margin": 0, "text": "no plan is named by this kind"}

        def margin(self, board, side):
            return 0

        def does(self, board, move, before):
            return {"margin": 0, "words": []}
    stand, plan = OnlyTheHand(), Counted()
    turn = Questions(START, planner=plan, standing=stand).read(None)
    assert stand.calls == 1 and plan.reads == 0                              # one move stands, so the planner is not asked
    assert stages(turn, "plan")[0]["data"]["named"] is False
    plan2 = Counted()
    turn = Questions(START, planner=plan2).read(None)                         # the standing of today leaves more than one move: the planner is asked
    assert plan2.reads == 1 and stages(turn, "plan")[0]["data"]["kind"] == "counted"


def test_the_order_of_their_replies_from_outside():
    class Backwards(SL.Replies):
        name = "backwards"

        def order(self, board):
            return [m.uci() for m in board.legal_moves][::-1]
    q = Questions(START, planner="none", replies=Backwards())
    q.ponder(stop=lambda: True)
    assert q.pondered["order"] == [m.uci() for m in chess.Board(START).legal_moves][::-1] and q.pondered["read"] == []
    assert BQ.order_replies(chess.Board(START)) == Questions(START).slot_replies.order(chess.Board(START))


def test_the_engine_takes_a_piece_through_its_options():
    class Blindly(SL.Again):
        name, calls = "blindly", 0

        def spent(self, board):
            self.calls += 1
            return set()
    mine = Blindly()
    engine(again=mine, planner="none").analyse(START)
    assert mine.calls >= 1


def test_what_a_move_keeps_counts_each_thing_once_and_the_kind_before_is_kept():
    """THE SLOT `keeps` (roadmap R7 step 2; SYSTEM_SPEC (80)): rook takes queen, pawn takes rook, is 9 less 5 kept; what a move was
    shown to force is in its lower bound, so a mate found is played; the kind `stake` reads as it did."""
    queen = "r3r1k1/3p1ppp/5n2/p3p3/1q2b3/4B3/P1B2PPP/1R1QR1K1 w - - 0 20"
    new, old = Questions(queen, planner="none").read(None), Questions(queen, planner="none", taking="stake").read(None)
    assert new.move.uci() == "b1b4" and old.move.uci() != "b1b4"
    r = Questions(queen, planner="none")
    after = {"lost": 5, "taken_back": 5, "forced": 4}
    assert [BQ.TAKING_KINDS[k]().keeps(r, "b1b4", after) for k in ("taken", "taken_max", "taken_sum")] == [4, 4, 0]
    # their taking is counted by the exchange on its place, not by the reader's stake of it, which is already less what we take
    # elsewhere after (found by the second review): the knight takes with check, the pawn takes back, and the rook takes a pawn: one
    race = Questions("4r3/Np4pp/6k1/8/6n1/4N1P1/nr3P1P/5K2 b - - 2 25", planner="none")
    got = BQ.after_move(race.board, "g4e3", 1)
    assert (got["lost"], got["taken_back"]) == (1, 2) and BQ.TakenPure().keeps(race, "g4e3", got) == 1 and BQ.Taken().keeps(race, "g4e3", got) == 2
    # a threat's promise (the upper bound before it is asked): what the move keeps and the stake of the threat, added, for every kind
    assert BQ.Taken().promised(r, "b1b4", 4, 12) == BQ.Stake().promised(r, "b1b4", 4, 12) == 16 and BQ.Taken().promised(r, "a2a3", -5, 3) == -2
    # once a move was asked whether a reply meets it: the larger of what it keeps and what it was shown to force, never their sum;
    # the kinds before keep the lower bound as it was and add the two in the upper
    assert (BQ.Taken().shown(1, 5), BQ.Taken().shown(6, 5), BQ.Taken().shown(2, 0), BQ.Taken().shown(-3, 0)) == ((5, 5), (6, 6), (2, 2), (-3, -3))
    assert BQ.TakenMax().shown(1, 5) == BQ.Stake().shown(1, 5) == (1, 6) and BQ.Taken().shown(-3, BQ.LS.MATE) == (BQ.LS.MATE, BQ.LS.MATE) and BQ.TAKING[0] == "taken"
    twice = "8/pb3k1p/4p1r1/5p2/2P5/1PBqQP2/P4KPP/7R b - - 2 29"   # the rook takes on g2 with check, then the queen falls: 5 in all, not 6
    b = Questions(twice, planner="none")
    b.read(None)
    assert all(lo is None or lo <= 5 for lo, hi in b.bounds(b._topics).values())
    mate = "6k1/4bp2/bn2p2Q/p2pP1N1/2pP4/2P4P/5PPK/2q5 w - - 0 33"   # the queen's check forces mate; the knight may take a pawn
    assert Questions(mate, planner="none").read(None).move.uci() == "h6h7" and Questions(mate, planner="none", taking="taken_max").read(None).move.uci() == "g5f7"
    # what a side gets, read off a choice by a judge: the kind says whether what it keeps holds what it forces already
    assert (BQ.Taken().gains(2, 5), BQ.TakenPure().gains(2, 5), BQ.TakenMax().gains(2, 5), BQ.TakenSum().gains(2, 5), BQ.Stake().gains(2, 5), BQ.Taken().gains(-3, 0)) == (5, 5, 7, 7, 7, 0)
    with pytest.raises(ValueError):
        Questions(queen, taking="twice")


def test_what_our_own_forcing_moves_force_is_read_as_far_as_the_slot_how_far_says():
    """THE KIND `both_three` (roadmap R7 step 3; SYSTEM_SPEC (81)): a check that mates within three of our own moves is found; read to
    two it is not, and the reading takes a pawn. The number asked is the slot's (`HowFar.ours`), so a piece from outside decides it too."""
    mate3 = "6k1/5ppp/p3bq2/1p1pQ3/2r5/P1P2B1P/2P2PP1/4R1K1 w - - 5 27"
    assert Questions(mate3, planner="none").read(None).move.uci() == "e5b8" and BQ.FURTHER[0] == "both_three"   # the default (D15)
    assert Questions(mate3, planner="none", further="hand_three").read(None).move.uci() != "e5b8"
    assert (BQ.HandThree().ours(None), BQ.TwoMoves().ours(None), BQ.BothThree().ours(None), BQ.BothThree().further(None, "e5b8")) == (2, 2, 3, 3)

    class Deeper(BQ.HandThree):
        name = "deeper"

        def ours(self, reader):
            return 3

    assert Questions(mate3, planner="none", further=Deeper()).read(None).move.uci() == "e5b8"
