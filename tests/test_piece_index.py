"""The piece index (catspace/incubator/analyst/piece_index.py; AGENTS.md rule 13): the written index is what `build` would write, every path of the
hand-kept map exists, and a search by another word for a thing finds it through the map."""
from catspace.incubator.analyst import piece_index as P


def test_the_written_index_and_the_map_agree_with_the_files():
    assert P.check() == []


def test_a_search_by_another_word_finds_the_piece_through_the_map():
    found = P.search(["compiler"])
    assert found and found[0][1] == "MAP" and "gdl_to_rust.py" in found[0][2]
    assert any("piece_index.py" in where for _, where, _ in P.search(["piece", "index", "exists"]))
