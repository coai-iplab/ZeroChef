"""Prompts of the key-steps and their rephrasings."""
from zerochef.data.egoprocel import SUBSETS
from zerochef.prompts import (BACKGROUND_PHRASE, REPHRASINGS, TEMPLATE_SETS, TRAINING_PHRASINGS,
                              build_step_prompts, step_to_phrase)


def test_gerunds():
    assert step_to_phrase("3. Beat the eggs") == "beating the eggs"
    assert step_to_phrase("Take out the patty and put it on the burger") == \
        "taking out the patty and putting it on the burger"
    assert step_to_phrase("Align and screw the red bar") == "aligning and screwing the red bar"
    assert step_to_phrase("Add milk and salt") == "adding milk and salt"         # salt is a noun
    assert step_to_phrase("tie top") == "tying the top"                           # EPIC-Tents rewrite
    assert step_to_phrase("pickup/open stakebag") == "picking up and opening the stake bag"
    assert step_to_phrase("background") == BACKGROUND_PHRASE == "doing nothing"


def test_every_subset_has_its_templates():
    assert set(TEMPLATE_SETS) == set(SUBSETS)
    for key, templates in TEMPLATE_SETS.items():
        kitchen = any("kitchen" in t for t in templates)
        assert kitchen == (key in ("egtea", "cmu")), key


def test_one_prompt_per_template():
    prompts = build_step_prompts("1. Break eggs", TEMPLATE_SETS["egtea"])
    assert prompts[0] == "a first-person view of someone breaking eggs"
    assert len(prompts) == 3


def test_rephrasings_cover_the_126_key_steps():
    assert set(REPHRASINGS) == set(TRAINING_PHRASINGS)
    assert len(REPHRASINGS) == 126
    assert all(len(v) == 3 for v in REPHRASINGS.values())
    assert all(len(v) == 4 for v in TRAINING_PHRASINGS.values())


def test_training_phrasings_differ_from_the_test_rephrasings():
    for c in REPHRASINGS:
        assert not set(REPHRASINGS[c]) & set(TRAINING_PHRASINGS[c]), c
