from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSplits:
    train_seeds: tuple[int, ...]
    validation_seeds: tuple[int, ...]
    test_seeds: tuple[int, ...]
    train_instructions: tuple[str, ...]
    test_instructions: tuple[str, ...]


def make_splits(seeds, instructions, held_out_language: str) -> DatasetSplits:
    """Create deterministic seed-disjoint 80/10/10 splits and a language holdout."""
    unique = tuple(sorted({int(seed) for seed in seeds}))
    if len(unique) < 10:
        raise ValueError("At least ten unique seeds are required")
    train_end = int(len(unique) * 0.8)
    validation_end = int(len(unique) * 0.9)
    wording = tuple(dict.fromkeys(instructions))
    if held_out_language not in wording:
        raise ValueError("Held-out language must be present in instructions")
    return DatasetSplits(
        unique[:train_end],
        unique[train_end:validation_end],
        unique[validation_end:],
        tuple(item for item in wording if item != held_out_language),
        (held_out_language,),
    )
