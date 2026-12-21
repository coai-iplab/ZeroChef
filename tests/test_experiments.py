"""The ``zc`` interface end to end, on the synthetic data (two epochs per fold, CPU)."""
import pytest

import zerochef as zc
from zerochef.experiments import _apply, _tag
from zerochef.training.config import TrainConfig

from conftest import FAST


def test_tags_name_what_differs_from_the_paper():
    assert _tag("miniroad", "text", 0) == "miniroad-text-s0"
    assert _tag("mamba", "text", 1, overrides={"hidden": 320}) == "mamba-text-h320-s1"
    assert _tag("xlstm", "text", 2, overrides={"hidden": 512}) == "xlstm-text-s2"
    assert _tag("miniroad", "linear", 0, fraction=0.1) == "miniroad-linear-f0.1-s0"
    assert _tag("miniroad", "text", 0, augment=True) == "miniroad-text-aug-s0"
    assert _tag("miniroad", "text", 0, overrides={"epochs": 5}).startswith("miniroad-text-o")


def test_overrides_go_to_their_section():
    cfg = _apply(TrainConfig(), {"epochs": 7, "hidden": 64, "kernel": 9})
    assert (cfg.training.epochs, cfg.model.hidden, cfg.inference.kernel) == (7, 64, 9)
    with pytest.raises(TypeError):
        _apply(TrainConfig(), {"epoch": 7})


def test_paths_of_the_vocabularies(tmp_path):
    p = zc.Paths(text=tmp_path)
    assert p.text_file("EGTEA Gaze+") == tmp_path / "egtea.npz"
    assert p.text_file("union", "rephrased2") == tmp_path / "union_rephrased2.npz"


def test_check_data(synthetic):
    info = zc.check_data(verbose=False)
    assert info["meccano"]["annotated"] == info["meccano"]["with_features"] + 1


def test_specialist(synthetic):
    r = zc.specialist("egtea", **FAST)
    assert {x["filter"] for x in r.records} == {"none", "mode_causal"}
    assert set(r.texts) == {"original", "rephrased1", "rephrased2", "rephrased3"}
    assert len({x["video"] for x in r.records}) == 8                # every video tested once
    assert 0 <= r.summary()["edit"] <= 100
    assert zc.specialist("egtea", **FAST) == r                      # loaded, not trained again


def test_closed_vocabulary_and_protas(synthetic):
    r = zc.specialist("meccano", "protas", "linear", **FAST)
    assert r.texts == ["original"]
    assert r.summary()["frame_acc"] >= 0


def test_generalist_reports_the_restricted_vocabulary(synthetic):
    r = zc.generalist(rephrasings=False, **FAST)
    assert {x["vocab"] for x in r.records} == {"full", "restricted"}
    assert set(r.summary(by="subset")) == {s.union_key for s in zc.data.SUBSETS.values()}


def test_lodo_then_finetune(synthetic):
    z = zc.lodo("pc_assembly", **FAST)
    assert all(x["fold"] is None and x["subset"] == "pc_assembly" for x in z.records)
    assert len({x["video"] for x in z.records}) == 6
    assert zc.lodo_checkpoint("pc_assembly", epochs=2, num_workers=0).exists()
    f = zc.finetune("pc_assembly", 0.5, **FAST)
    assert f["config"]["init_from"].endswith(".pt")
    assert all(x["subset"] == "pc_assembly" for x in f.records)


def test_fractions_and_augmentation(synthetic):
    r = zc.specialist("pc_disassembly", fraction=0.5, augment=True, **FAST)
    assert all(fold["n_target_pool"] < 5 for fold in r["folds"])
    g = zc.generalist(fraction=0.5, fraction_subset="epic_tent", rephrasings=False, **FAST)
    assert g["config"]["fraction_subset"] == "epic_tent"


def test_cosine_match(synthetic):
    r = zc.cosine_match("epic_tent")
    assert len({x["video"] for x in r.records}) == 6
    assert r.summary(filter="none")["frame_acc"] > 50          # features carry the class signal


def test_a_paper_table(synthetic):
    t = zc.paper.table2(seeds=(0,), models=("miniroad",), **FAST)
    assert "Open voc." in str(t) and "Cosine-match" in str(t)
    jobs = zc.paper.jobs("table2", "table4", seeds=(0,), **FAST)
    assert len({j.path for j in jobs}) == len(jobs)
