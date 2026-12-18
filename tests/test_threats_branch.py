"""Branch `threats` (SYSTEM_SPEC 9, "WHAT A THREAT IS"): the door of a threat, what is written once over any kind, the two stores, the kind by order.
No outside program is used here."""
import chess

from catspace.incubator.analyst.experiments.threats import threat as T
from catspace.incubator.analyst.experiments.threats.engine import Analysis, Engine
from catspace.incubator.analyst.experiments.threats.kinds import ByOrder
from catspace.incubator.analyst.experiments.threats.stores import Knowledge

QUEEN_SACRIFICE = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1"


class Made:
    """A made-up kind: a threat stands against a side exactly when that side's king is on its first rank; it cannot say when anyone is in check."""
    name = "made up"
    card = "made up for the test"

    def standing(self, ctx, against):
        if ctx.board.is_check():
            return None
        rank = chess.square_rank(ctx.board.king(against))
        if rank != (0 if against else 7):
            return []
        return [T.Threat(against, T.Fall(2), ("x",), T.Stop.CANNOT_SAY, None, None, self.name)]


def ctx_of(fen):
    return T.Context(chess.Board(fen), 0, Knowledge(), None)


def test_the_kind_by_order_sees_the_mate_and_says_the_fact():
    found = ByOrder().standing(ctx_of(QUEEN_SACRIFICE), chess.WHITE)
    assert len(found) == 1 and found[0].line == ("Rxh1#",) and found[0].stops is T.Stop.GOAL
    assert found[0].because.startswith("mate") and found[0].fall.after is T.Class.LOST
    assert found[0].answers is not None and "Qa4" not in found[0].answers and "Nf2" in found[0].answers


def test_safe_moves_and_zugzwang_are_written_once_over_any_kind():
    # the white king on e1 has a threat standing; a move off the first rank is safe, one along it is not
    ctx = ctx_of("4k3/p7/8/8/8/8/7P/4K3 w - - 0 1")
    rows = T.safe_moves(Made(), ctx)
    kings = [r for r in rows if r.move.startswith("K")]
    assert {r.move for r in kings if r.safe} == {"Kd2", "Ke2", "Kf2"} and {r.move for r in kings if r.safe is False} == {"Kd1", "Kf1"}
    assert all(r.safe is False for r in rows if not r.move.startswith("K"))   # a pawn move leaves the king where the threat stands
    assert T.zugzwang(Made(), ctx, rows) == "has a safe move"
    assert T.hardness(T.Threat(True, T.Fall(1), (), T.Stop.GOAL, ("a", "b"), None, "k"), 8) == 0.75
    assert T.hardness(T.Threat(True, T.Fall(1), (), T.Stop.GOAL, None, None, "k"), 8) is None


def test_cannot_say_is_never_read_as_nothing():
    ctx = ctx_of("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")  # White is in check
    assert Made().standing(ctx, chess.WHITE) is None
    a = Analysis(Engine(Knowledge(), [Made()]), "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
    assert (0, "made up", chess.WHITE) in a.cannot_say and a.threats(0) == []


def test_the_analysis_is_the_one_writer_and_the_history_follows_the_line():
    a = Analysis(Engine(Knowledge(), [ByOrder()]), QUEEN_SACRIFICE, ["Qf8+", "Rxf8"])
    assert len(a.store.positions) == 3 and a.store.played == ["Qf8+", "Rxf8"]
    said = {(r.ply, r.threat.against, s) for r, s in a.store.history()}
    assert (0, chess.WHITE, "answered") in said          # the mate on h1 is answered by the check
    assert (1, chess.WHITE, "carried out") in said       # the queen is taken


def test_the_knowledge_store_is_asked_questions():
    k = Knowledge()
    assert k.class_of(1.0) is T.Class.WINNING and k.class_of(0.5) is T.Class.EQUAL and k.class_of(0.0) is T.Class.LOST
    assert k.fall_of(1000).after is T.Class.LOST and k.fall_of(9).size() >= k.fall_of(1).size() > k.fall_of(0).size()


# ------------------------------------------------------------------------------------------------ THE FIXED POSITIONS of the branch (no outside program)

def by_order_safe(fen):
    ctx = ctx_of(fen)
    return {r.move for r in T.safe_moves(ByOrder(), ctx) if r.safe}


def test_queen_sacrifice_the_knight_moves_are_not_safe_for_the_draw_by_no_move():
    # after Nf2 or Ng3 the rook is given up on h1 with check: taking it leaves Black without a move, and the other reply is mated
    safe = by_order_safe(QUEEN_SACRIFICE)
    assert "Nf2" not in safe and "Ng3" not in safe
    assert "Qxb3" not in safe and "Qe7" not in safe          # a pawn taken while a knight falls; a quiet move that allows the mate


def test_a_taking_that_allows_mate_obtains_nothing():
    # after the sacrifice and Nf2: the rook taking the knight is answered by the pawn's mate, so nothing stands against White by material
    found = ByOrder().standing(ctx_of("1k3r2/pPpP2p1/P1P3P1/8/8/1p6/1P3N2/K7 b - - 0 2"), chess.WHITE)
    assert not [t for t in found if t.because.startswith("material")]


def test_a_boxed_side_is_not_given_a_pass():
    # king and pawn against king: Black to move must give way; the pass would hold. The reader's zugzwang word is asked directly.
    from catspace.incubator.analyst.experiments.threats import threat_reader as R
    b = chess.Board("k7/P7/1K6/8/8/8/8/8 b - - 0 1")
    assert b.is_stalemate()                                   # the textbook draw: no move, no check
    assert R.draws(chess.Board("k7/8/PK6/8/8/8/8/8 w - - 0 1"), chess.Move.from_uci("a6a7")) is not None   # so White pushing there obtains only a draw
    assert R.king_squares(chess.Board(QUEEN_SACRIFICE), chess.BLACK) == 0


# ------------------------------------------------------------------------------------------------ WHAT A CHANGE OF STATE IS MADE OF (`requirements.py`)

def test_the_draw_is_read_by_what_is_missing():
    from catspace.incubator.analyst.experiments.threats import requirements as Q
    black = Q.no_move(chess.Board(QUEEN_SACRIFICE), chess.BLACK)
    assert black.king_squares == () and black.pawns == () and black.others == ("rook h8",) and black.missing == 1
    assert Q.no_move(chess.Board("k7/P7/1K6/8/8/8/8/8 b - - 0 1"), chess.BLACK).missing == 0   # the draw is there
    # mate by its conditions agrees with the rules: 0 answers to a check is mate at once
    assert Q.mate(chess.Board(QUEEN_SACRIFICE), chess.BLACK).checks[0] == ("Rxh1#", 0)
    assert Q.mate(chess.Board(QUEEN_SACRIFICE), chess.WHITE).missing == 1


def test_the_two_kinds_of_the_draw_goal_agree_on_the_fixed_position():
    from catspace.incubator.analyst.experiments.threats.kinds import DrawBySearch, DrawByWhatIsMissing
    after_nf2 = chess.Board("1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P3N2/K7 b - - 1 1")
    lines = [d.forced(after_nf2.copy(), chess.BLACK)[0][0] for d in (DrawBySearch(), DrawByWhatIsMissing())]
    assert lines[0] == lines[1] == chess.Move.from_uci("h8h1")
    start = chess.Board(QUEEN_SACRIFICE)
    start.push(chess.Move.null())
    assert DrawBySearch().forced(start.copy(), chess.BLACK) is None and DrawByWhatIsMissing().forced(start.copy(), chess.BLACK) is None


def test_a_fact_said_to_stay_has_not_changed():
    import random
    from catspace.incubator.analyst.experiments.threats import requirements as Q
    rng, stood = random.Random(3), 0
    for _ in range(10):
        b = chess.Board()
        for _ in range(50):
            moves = list(b.legal_moves)
            if not moves:
                break
            m = rng.choice(moves)
            c = b.copy(stack=False)
            c.push(m)
            for s in (chess.WHITE, chess.BLACK):
                for read, fields in ((Q.no_move, ("king_squares", "pawns", "others", "in_check")), (Q.mate, ("king_squares", "checks"))):
                    fact = read(b, s)
                    if fact is not None and Q.stands_after(fact, b, m) and not c.is_game_over():
                        stood += 1
                        new = read(c, s)
                        assert all(getattr(new, f) == getattr(fact, f) for f in fields), (b.fen(), m, s)
            b.push(m)
    assert stood > 0


def test_the_analysis_holds_the_facts_of_each_ply():
    a = Analysis(Engine(Knowledge(), []), QUEEN_SACRIFICE, ["Qf8+", "Rxf8"])
    assert len(a.store.facts) == 3 and a.store.facts[0][("no move", chess.BLACK)].missing == 1
    assert a.store.carried + a.store.read_again == 12
    assert a.store.facts[1][("mate", chess.WHITE)] is None   # Black is in check there: the turn cannot be handed to White


def test_material_is_judged_since_the_root_of_a_line():
    # traced 2026-12-18: White gives a knight on e4 and then takes a pawn; by the move alone that read as "material, 1 pawn" at order 1
    from catspace.incubator.analyst.experiments.threats import threat_reader as R
    b = chess.Board("2kr1b1r/ppp2p1p/2n1pn2/2P5/3P2p1/4BN1q/PP1NBP2/R2Q1RK1 w - - 0 13")
    stake, _, line, _ = R.most_at_stake(b.copy(), chess.WHITE)
    assert not (line and b.san(line[0]) == "Ne4")
    old = R.most_at_stake(b.copy(), chess.WHITE, since_root=False)
    assert old[0] >= 1 and b.san(old[2][0]) == "Ne4"          # the kind kept still says what it said
