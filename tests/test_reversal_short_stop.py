import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import reversal_short_stop as SS  # noqa: E402


def bars(opens, highs):
    return np.array(opens, float), np.array(highs, float)


def test_stop_hit_covers_at_the_stop_level():
    o, h = bars([100, 100, 100, 100, 100], [101, 101, 103, 101, 101])
    assert SS.cover(o, h, 0, 4, 102.5) == (102.5, True)


def test_gap_above_the_stop_covers_at_the_open():
    o, h = bars([100, 100, 105, 100, 100], [101, 101, 106, 101, 101])
    assert SS.cover(o, h, 0, 4, 102.5) == (105.0, True)


def test_no_touch_covers_at_the_exit_bar_open():
    o, h = bars([100, 100, 99, 98, 97], [101, 101, 101, 101, 101])
    assert SS.cover(o, h, 0, 4, 102.5) == (97.0, False)
