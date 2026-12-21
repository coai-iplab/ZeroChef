"""Window labels: which key-step falls on which feature window.

An error here shifts every label without failing anything, so the geometry is pinned down."""
import numpy as np
import pytest

from zerochef.data.egoprocel import window_labels, window_time

WIN = dict(num_frames=4, stride=1, frame_sample=16, fps=24.0)     # one window every 2/3 s


def test_windows_advance_by_a_constant_step():
    t = [window_time(w, **WIN) for w in range(6)]
    assert np.allclose(np.diff(t), 16 / 24)


def test_end_is_half_a_span_after_the_centre():
    # span of a window = (4 - 1) * 16/24 = 2 s: centre at 1 s from its start, end at 2 s
    for w in (0, 7, 100):
        assert window_time(w, **WIN, label_at="end") - window_time(w, **WIN, label_at="center") \
            == pytest.approx(1.0)


def test_default_is_the_causal_end():
    assert window_time(5, **WIN) == window_time(5, **WIN, label_at="end")
    segs = [(3.0, 6.0, 2), (9.0, 12.0, 5)]
    assert np.array_equal(window_labels(segs, 20, **WIN), window_labels(segs, 20, **WIN, label_at="end"))


def test_unknown_label_at_raises():
    with pytest.raises(ValueError):
        window_time(0, **WIN, label_at="middle")


def test_windows_outside_every_segment_are_background():
    segs = [(10.0, 12.0, 3)]
    y = window_labels(segs, 30, **WIN)
    assert y[0] == 0 and y[-1] == 0
    inside = [w for w in range(30) if 10.0 <= window_time(w, **WIN) <= 12.0]
    assert list(np.nonzero(y)[0]) == inside


def test_the_shortest_overlapping_segment_wins():
    segs = [(0.0, 100.0, 1), (5.0, 6.0, 2)]
    w_in = next(w for w in range(200) if 5.0 <= window_time(w, **WIN) <= 6.0)
    y = window_labels(segs, 200, **WIN)
    assert y[w_in] == 2 and y[0] == 1


def test_end_labels_a_segment_from_an_earlier_window():
    segs = [(5.0, 8.0, 3)]
    centre = window_labels(segs, 20, **WIN, label_at="center")
    end = window_labels(segs, 20, **WIN, label_at="end")
    assert np.argmax(end == 3) < np.argmax(centre == 3)


def test_labels_are_int64_in_range():
    y = window_labels([(1.0, 2.0, 5), (3.0, 4.0, 2)], 50, **WIN)
    assert y.dtype == np.int64 and y.min() >= 0 and y.max() <= 5
