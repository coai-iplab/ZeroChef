"""From EgoProceL key-step descriptions to text prompts.

A key-step description ("3. Beat the eggs") becomes a gerund phrase ("beating the eggs"), which
is inserted in first-person templates. Cooking subsets (EGTEA Gaze+, CMU-MMAC) use three
templates, the others two (no "in a kitchen"). The background is the phrase "doing nothing".
"""
from __future__ import annotations

import re

T_POV = "a first-person view of someone {phrase}"
T_KITCHEN = "egocentric footage of hands {phrase} in a kitchen"
T_CLOSEUP = "a close-up video of a person {phrase}"

TEMPLATES_KITCHEN: list[str] = [T_POV, T_KITCHEN, T_CLOSEUP]
TEMPLATES_GENERIC: list[str] = [T_POV, T_CLOSEUP]

#: Templates of each subset.
TEMPLATE_SETS: dict[str, list[str]] = {
    "egtea": TEMPLATES_KITCHEN, "cmu": TEMPLATES_KITCHEN,
    "meccano": TEMPLATES_GENERIC, "pc_assembly": TEMPLATES_GENERIC,
    "pc_disassembly": TEMPLATES_GENERIC, "epic_tent": TEMPLATES_GENERIC,
}

#: Phrase of the background class.
BACKGROUND_PHRASE = "doing nothing"


def _gerund_fallback(verb: str) -> str:
    """Regular gerund: drop a final e, or double a final consonant after a short vowel."""
    v = verb.lower()
    if v.endswith("e") and not v.endswith("ee"):
        return v[:-1] + "ing"
    if re.fullmatch(r"[a-z]*[^aeiou][aeiou][bcdfgklmnprt]", v):
        return v + v[-1] + "ing"
    return v + "ing"


# Descriptions already carry their determiners ("the eggs", "a pan"), so only the first verb is
# turned into a gerund and the rest is kept verbatim.
STEP_VERB_GERUND: dict[str, str] = {
    "add": "adding", "beat": "beating", "boil": "boiling",
    "break": "breaking", "chop": "chopping", "cover": "covering",
    "cut": "cutting", "drain": "draining", "fill": "filling",
    "fry": "frying", "garnish": "garnishing", "heat": "heating",
    "microwave": "microwaving", "mix": "mixing", "place": "placing",
    "pour": "pouring", "pre-heat": "pre-heating", "put": "putting",
    "spread": "spreading", "stir": "stirring", "take": "taking",
    "top": "topping", "transfer": "transferring", "wash": "washing",
    "assemble": "assembling", "open": "opening", "pick": "picking",
    "tie": "tying",
}

# Action verbs of the corpus. After "and", a verb starts a second action ("align and screw" ->
# "aligning and screwing"), while a noun is a second object ("add milk and salt" stays as is).
ACTION_VERBS: frozenset[str] = frozenset({
    "add", "align", "apply", "beat", "boil", "break", "chop", "cook", "cover", "cut", "drain",
    "fill", "fit", "fix", "flip", "fry", "garnish", "grate", "heat", "insert", "keep", "microwave",
    "mix", "pass", "peel", "place", "plug", "pour", "pre-heat", "press", "put", "remove", "rotate",
    "screw", "spray", "spread", "stir", "take", "top", "transfer", "unplug", "wash",
    "assemble", "open", "pick", "tie",
})

# EPIC-Tents descriptions have no determiners, use compounds ("stakebag", "guyline") and slashes
# for double actions; they are rewritten once in plain English.
STEP_LABEL_REWRITE: dict[str, str] = {
    "assemble support": "assemble the support pole",
    "insert stake": "insert the stake",
    "insert support": "insert the support pole",
    "insert support tab": "insert the support tab",
    "pickup/open stakebag": "pick up and open the stake bag",
    "pickup/open supportbag": "pick up and open the support bag",
    "pickup/open tentbag": "pick up and open the tent bag",
    "pickup/place ventcover": "pick up and place the vent cover",
    "place guyline": "place the guy line",
    "spread tent": "spread the tent",
    "tie top": "tie the top",
}

_STEP_NUM = re.compile(r"^\s*\d+\s*\.\s*")


def _gerund(verb: str) -> str:
    return STEP_VERB_GERUND.get(verb) or _gerund_fallback(verb)


def step_to_phrase(label: str) -> str:
    """Key-step description to a gerund phrase.

    >>> step_to_phrase("3. Beat the eggs")
    'beating the eggs'
    >>> step_to_phrase("Align and screw the red bar")
    'aligning and screwing the red bar'
    >>> step_to_phrase("Add milk and salt")
    'adding milk and salt'
    >>> step_to_phrase("background")
    'doing nothing'
    """
    s = _STEP_NUM.sub("", label).strip().strip(",").strip()
    s = re.sub(r"\s+", " ", s)
    s = STEP_LABEL_REWRITE.get(s.lower(), s)
    if not s:
        return ""
    if s.lower() in {"background", "bg", "none", "no action"}:
        return BACKGROUND_PHRASE

    toks = s.split()
    ger = _gerund(toks[0].lower())
    rest = toks[1:]
    for i, t in enumerate(rest[:-1]):
        if t.lower() == "and":
            nxt = rest[i + 1]
            if nxt.lower().strip("“”\"'") in ACTION_VERBS:
                rest[i + 1] = _gerund(nxt.lower())
    return f"{ger} {' '.join(rest)}".strip()


def build_step_prompts(label: str, templates: list[str]) -> list[str]:
    """Key-step description to one prompt per template."""
    phrase = step_to_phrase(label)
    return [t.format(phrase=phrase) for t in templates]


def phrase_prompts(phrase: str, templates: list[str]) -> list[str]:
    """A phrase that is already a gerund (a rephrasing) to one prompt per template."""
    return [t.format(phrase=phrase) for t in templates]
