import numpy as np

from temporal import parse, select


def test_plain_query_is_unchanged():
    assert parse("Find a person getting up from the chair behind the table.")[1] is None


def test_wordings():
    assert parse("Show a dog after the car and van are gone.")[1:] == ("the car and van", "after", "last")
    assert parse("Show the truck by the gate, before the runner appears.")[1:] == ("the runner", "before", "first")
    assert parse("After sitting down, show the man standing.") == ("show the man standing", "sitting down", "after", "last")
    assert parse("Show a man walking after a woman has arrived there.")[1:] == ("a woman", "after", "first")


def test_select_respects_order_within_one_video():
    ids = np.array(["A"] * 4 + ["B"] * 4)
    times = np.array([0, 1, 2, 3] * 2, dtype=float)
    target = np.array([.9, .1, .5, .2, .3, .3, .3, .3])
    anchor = np.array([.1, .8, .1, .1, .1, .1, .1, .1])
    assert select(target, anchor, ids, times, "after", "first") == 2
    assert select(target, anchor, ids, times, "before", "first") == 0


def test_select_returns_none_if_order_impossible():
    assert select(np.ones(2), np.array([1.0, 0.0]), np.array(["A", "A"]),
                  np.array([0.0, 1.0]), "before", "first") is None
