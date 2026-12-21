"""Segmentation metrics: the cases where a reimplementation goes wrong."""
import numpy as np
import pytest

from zerochef.evaluation.metrics import (METRIC_KEYS, all_metrics, edit_score, f1_at_k,
                                         frame_accuracy, get_segments)


def test_a_perfect_prediction_scores_100():
    y = [0, 1, 1, 2, 2, 2, 0]
    m = all_metrics(y, y)
    for k in METRIC_KEYS:
        assert m[k] == pytest.approx(100.0), k
    assert m["seg_ratio"] == pytest.approx(1.0)


def test_background_is_not_a_segment():
    assert get_segments([0, 0, 0, 0]) == []
    assert [c for c, *_ in get_segments([0, 1, 1, 0, 2, 0])] == [1, 2]


def test_always_background_scores_zero_on_segments_but_not_on_accuracy():
    gt = [0, 1, 1, 2, 2, 0]
    pred = [0] * len(gt)
    assert edit_score(pred, gt) == pytest.approx(0.0)
    assert f1_at_k(pred, gt, 0.5) == pytest.approx(0.0)
    assert frame_accuracy(pred, gt) > 0


def test_single_functions_are_fractions_and_all_metrics_percentages():
    gt = pred = [1, 1, 2, 2]
    assert frame_accuracy(pred, gt) == pytest.approx(1.0)
    assert all_metrics(pred, gt)["frame_acc"] == pytest.approx(100.0)


def test_edit_penalises_over_segmentation_and_accuracy_does_not():
    gt = [1, 1, 1, 1, 1, 1]
    broken = [1, 1, 2, 1, 1, 1]
    assert frame_accuracy(broken, gt) > 0.8
    assert edit_score(broken, gt) < frame_accuracy(broken, gt)


def test_f1_decreases_with_the_threshold():
    gt = [1, 1, 1, 1, 2, 2, 2, 2]
    pred = [1, 1, 1, 2, 2, 2, 2, 2]
    v = [f1_at_k(pred, gt, k) for k in (0.10, 0.25, 0.50)]
    assert v[0] >= v[1] >= v[2]


def test_seg_ratio_counts_runs_including_background():
    gt = [0, 0, 1, 1, 1, 0]                 # 3 runs
    pred = [0, 1, 0, 1, 1, 0]               # 5 runs
    assert all_metrics(pred, gt)["seg_ratio"] == pytest.approx(5 / 3)


def test_lists_and_arrays_agree():
    gt, pred = [0, 1, 1, 2, 0], [0, 1, 2, 2, 0]
    assert all_metrics(pred, gt) == all_metrics(np.array(pred), np.array(gt))
