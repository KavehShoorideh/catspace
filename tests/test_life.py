"""`catspace/engine/explain/life.py`: an episode of a fact, how long it stood, and over how many replies it stands."""
import chess

from catspace.engine.explain import life as T

KEY = {f: i for i, f in enumerate(T.FACTS)}


def _moves(*ucis):
    return [chess.Move.from_uci(u) for u in ucis]


def _of(eps, key, owner, way):
    return [e for e in eps if e["fact"] == KEY[(key, owner)] and e["way"] == way]


def test_a_unit_left_to_be_taken_and_taken_at_once_stood_through_no_move():
    # 1.e4 d5 2.exd5 Qxd5 3.Nc3: the knight, a unit of less worth, hits the queen; 3...Qd8 takes her away
    eps = T.episodes(_moves("e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5d8"), first=0)
    lesser = _of(eps, "attacked_by_lesser", chess.BLACK, 1)
    assert lesser and all(e["by_owner"] is False for e in lesser if e["went"] == 1)      # 3.Nc3 hits the queen: begun by the other side
    hit = [e for e in lesser if e["went"] == 1][0]
    assert hit["ended"] and hit["stood"] == 0 and hit["ended_by_owner"] is True          # the queen steps away at once
    assert 0 < hit["wide"] < 1 and hit["holds"] is False                                 # some replies leave her there, not all


def test_a_fact_left_standing_at_the_end_of_the_game_is_counted_as_far_as_the_game_went():
    eps = T.episodes(_moves("e2e4", "e7e5", "g1f3", "b8c6"), first=0)
    left = [e for e in eps if not e["ended"]]
    assert left and all(e["stood"] == e["went"] and e["ended_by_owner"] is None for e in left)


def test_the_table_takes_the_share_standing_among_the_games_that_went_on_that_far():
    eps = [{"fact": 0, "way": 1, "by_owner": None, "stood": 3, "ended": True, "ended_by_owner": None, "went": 9, "wide": 1.0, "wide_safe": None, "holds": True},
           {"fact": 0, "way": 1, "by_owner": None, "stood": 1, "ended": False, "ended_by_owner": None, "went": 1, "wide": 0.5, "wide_safe": 0.5, "holds": False}]
    r = T.table(eps)[(T.FACTS[0][0], 1, "board")]
    assert r["n"] == 2 and r["went"][1] == 2 and r["stands"][1] == 2
    assert r["went"][2] == 1 and r["stands"][2] == 1 and r["went"][4] == 1 and r["stands"][4] == 0
    assert r["wide"] == [1.5, 2] and r["wide_safe"] == [0.5, 1] and r["holds"] == 1
