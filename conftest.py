"""THE TESTS IN TWO NAMED SETS, AND A LIMIT ON EVERY TEST (2026-12-29, roadmap R23, Kaveh's word D12; SYSTEM_SPEC 9, 'DERIVED FACTS', (78)).

What it is: the pytest hook that marks every collected test `engine` or `older`, so that the tests of the engine of today can be run to
their end by one command, apart from the tests of the engines before it:

    .venv/bin/python -m pytest -q -m engine      the engine of today (`catspace/engine`) and the indexes it is found by
    .venv/bin/python -m pytest -q -m older       everything else (the analyst of the autumn, the layer crates' Python tests, the summer's stack)

WHICH SET A TEST IS IN is read off its file, not kept as a list: a test file is of the set `engine` where it imports `catspace.engine`
(`IMPORTS`), or is one of `ALSO` (the tests of the indexes: they import nothing of the engine and hold what every item starts from).
Everything else is `older`. Takes: the collected items. Gives: one marker on each. Who calls: pytest, at collection.
THE LIMIT of a test is `timeout` in `pyproject.toml` (the plug-in `pytest-timeout`, a declared dev dependency): a test that runs past
it fails and says so; a test that needs longer names its own limit with `@pytest.mark.timeout(seconds)` and its reason.
INVENTED, named: `ALSO`.
"""
import re

import pytest

IMPORTS = re.compile(r"^\s*(?:from|import)\s+catspace\.engine\b", re.M)
ALSO = ("test_piece_index.py",)   # INVENTED (the head)
_SET: dict = {}


def which(path: str) -> str:
    """The set of the test file at `path`: `engine` or `older` (the head)."""
    if path not in _SET:
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except OSError:
            text = ""
        _SET[path] = "engine" if path.endswith(ALSO) or IMPORTS.search(text) else "older"
    return _SET[path]


def pytest_collection_modifyitems(config, items):
    for item in items:
        item.add_marker(getattr(pytest.mark, which(str(item.fspath))))
