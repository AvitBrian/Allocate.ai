from __future__ import annotations

import numpy as np

from scripts import play


def answer_with(monkeypatch, answers):
    """Feed `answers` to the script's prompts, one per call to input()."""
    replies = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(replies))


def test_enter_keeps_the_default_row_and_starting_school(monkeypatch):
    # Enter on the first row gives a row of zeros, and on the starting school gives "1 1"
    answer_with(monkeypatch, ["", "4 0", ""])
    grid, start = play.ask_grid(2)
    np.testing.assert_array_equal(grid, [[0, 0], [4, 0]])
    assert start == (0, 0)


def test_own_grid_still_rejects_bad_numbers(monkeypatch, capsys):
    answer_with(monkeypatch, ["1", "-1 0", "1 x", "1 1", "0 0", "3 1", "1 2"])
    grid, start = play.ask_grid(2)
    np.testing.assert_array_equal(grid, [[1, 1], [0, 0]])
    assert start == (0, 1)
    assert capsys.readouterr().out.count("That isn't a valid answer, try again.") == 4


def test_enter_keeps_a_number_default(monkeypatch):
    answer_with(monkeypatch, [""])
    assert play.ask("Schools per side", 5) == 5
