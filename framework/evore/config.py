"""Training and inference settings for evore."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Config:
    dataset: str = "gutbrainie"
    seed: int = 13

    # Extractor
    k_cases: int = 4                    # memory cases shown per text (0: memory off)
    use_memory: bool = True

    # Training
    valid_fraction: float = 0.25        # share of the pool's documents held out to decide what is kept
    batch_size: int = 8                 # training texts per step
    epochs: int = 2                     # passes over the update texts
    hint_rounds: int = 1                # times the Extractor may answer again after a hint (0: no retry)
    review: bool = True                 # the Verifier comments on every error (one call per text with errors)
    min_delta: float = 0.003            # a rewrite is kept only if the validation score rises by more than this
    max_instruction_chars: int = 12000
    max_errors_shown: int = 40          # errors of a batch shown to the Reflector
    max_cases_per_step: int = 6         # cases the Reflector may store per step
    max_changes_per_step: int = 3       # statements the Reflector may add, reword, merge or delete per step
    keep_empty: bool = False            # also update on extraction texts with no annotated relations
    workers: int = 12

    @classmethod
    def for_dataset(cls, dataset: str) -> "Config":
        """The same schedule is used by the Python and shell entry points."""
        batch_size, epochs = {
            "gutbrainie": (16, 1),
            "dimbre": (8, 2),
            "midred": (16, 1),
            "midred_pairs": (16, 1),
            "microbiorel": (8, 2),
            "recode": (16, 2),
            "biored": (16, 1),
        }[dataset]
        return cls(dataset=dataset, batch_size=batch_size, epochs=epochs)

    def to_dict(self) -> dict:
        return {**asdict(self), "select_on": "valid", "error_view": "proportional"}
