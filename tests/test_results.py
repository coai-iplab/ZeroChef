"""Aggregation of the per-video records."""
import pytest

from zerochef.results import Result, aggregate


def _rec(fold, video, edit, subset="EGTEA", vocab="full", filter="mode_causal", text="original"):
    return dict(fold=fold, video=video, recipe="r", subset=subset, vocab=vocab, filter=filter,
                text=text, frame_acc=edit, edit=edit, **{"f1@10": edit, "f1@25": edit,
                                                        "f1@50": edit}, seg_ratio=1.0)


def test_mean_over_videos_then_over_folds():
    # fold 1: two videos (10, 30) -> 20; fold 2: one video (80) -> 80; mean 50, not 40
    recs = [_rec(1, "a", 10), _rec(1, "b", 30), _rec(2, "c", 80)]
    assert aggregate(recs)["edit"] == pytest.approx(50.0)


def test_without_folds_the_mean_is_over_videos():
    recs = [_rec(None, "a", 10), _rec(None, "b", 30), _rec(None, "c", 80)]
    assert aggregate(recs)["edit"] == pytest.approx(40.0)


def test_summary_selects_and_groups(tmp_path):
    r = Result(records=[_rec(1, "a", 10), _rec(1, "a", 90, vocab="restricted"),
                        _rec(1, "b", 30, subset="CMU"), _rec(1, "b", 70, subset="CMU", vocab="restricted"),
                        _rec(1, "a", 0, filter="none")])
    assert r.summary()["edit"] == pytest.approx(80.0)                 # restricted by default
    assert r.summary(vocab="full")["edit"] == pytest.approx(20.0)
    assert r.summary(by="subset")["CMU"]["edit"] == pytest.approx(70.0)
    assert r.summary(filter="none", vocab="full")["edit"] == pytest.approx(0.0)
    r.save(tmp_path / "r.json")
    assert Result.load(tmp_path / "r.json") == r
