"""The registry of the six subsets, and the vocabulary of each subset inside the union."""
import pytest

from zerochef.data.egoprocel import (SUBSETS, get_subset, load_union, subset_of_recipe,
                                     subset_vocab_columns)


def test_the_six_subsets_of_the_paper():
    assert list(SUBSETS) == ["egtea", "cmu", "meccano", "pc_assembly", "pc_disassembly", "epic_tent"]
    assert sum(s.n_videos for s in SUBSETS.values()) == 323


def test_names_resolve_to_the_same_subset():
    for s in SUBSETS.values():
        assert get_subset(s.key) is s and get_subset(s.union_key) is s and get_subset(s.name) is s
    assert get_subset("EGTEA") is get_subset("egtea")
    with pytest.raises(KeyError):
        get_subset("ego4d")


def test_keys_are_unique():
    assert len({s.union_key for s in SUBSETS.values()}) == len(SUBSETS)


def test_only_the_cooking_subsets_have_recipes():
    assert {k for k, s in SUBSETS.items() if not s.flat} == {"egtea", "cmu"}


def test_only_pc_annotations_are_rescaled():
    assert {k for k, s in SUBSETS.items() if s.rescale != 1.0} == {"pc_assembly", "pc_disassembly"}


def test_every_subset_samples_a_feature_every_two_thirds_of_a_second():
    for s in SUBSETS.values():
        assert s.frame_sample / s.fps == pytest.approx(2 / 3, rel=2e-3), s.key


def test_subset_of_recipe():
    assert subset_of_recipe("EGTEA/Pizza") == "EGTEA"
    assert subset_of_recipe("MECCANO") == "MECCANO"


def test_restricted_vocabularies_can_express_the_ground_truth(synthetic):
    d = load_union(synthetic / "annotations")
    cols = subset_vocab_columns(d["classes"], synthetic / "annotations")
    assert set(cols) == {s.union_key for s in SUBSETS.values()}
    for c in cols.values():
        assert c[0] == 0                                   # background in every subset
    for v, segs in d["videos"].items():
        allowed = set(cols[subset_of_recipe(d["recipe"][v])])
        assert {c for _, _, c in segs} <= allowed, v
    assert set().union(*map(set, cols.values())) == set(range(len(d["classes"])))


def test_holdout_removes_the_key_steps_of_one_subset(synthetic):
    full = load_union(synthetic / "annotations")
    lodo = load_union(synthetic / "annotations", exclude="meccano")
    assert not any(r == "MECCANO" for r in lodo["recipe"].values())
    assert len(lodo["classes"]) < len(full["classes"])
