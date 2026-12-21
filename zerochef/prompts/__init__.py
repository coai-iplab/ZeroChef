"""Text prompts of the key-steps and their rephrasings."""
from .builder import (BACKGROUND_PHRASE, TEMPLATE_SETS, build_step_prompts, phrase_prompts,
                      step_to_phrase)
from .rephrasings import REPHRASINGS, TRAINING_PHRASINGS

__all__ = ["BACKGROUND_PHRASE", "TEMPLATE_SETS", "build_step_prompts", "phrase_prompts",
           "step_to_phrase", "REPHRASINGS", "TRAINING_PHRASINGS"]
