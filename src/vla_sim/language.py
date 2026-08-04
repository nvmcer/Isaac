from __future__ import annotations

import re

from .models import TaskSpec


class LanguageError(ValueError):
    """Raised when free text cannot be mapped to one unambiguous scene task."""


_OBJECTS = {
    "red_cube": ("红色方块", "红方块", "红色积木", "red block", "red cube"),
    "green_cube": ("绿色方块", "绿方块", "绿色积木", "green block", "green cube"),
}
_TARGETS = {
    "blue_box": ("蓝色盒子", "蓝盒子", "蓝色容器", "blue box", "blue bin"),
    "yellow_box": ("黄色盒子", "黄盒子", "黄色容器", "yellow box", "yellow bin"),
}


def _match(text: str, vocabulary: dict[str, tuple[str, ...]]) -> list[str]:
    normalized = re.sub(r"\s+", " ", text.casefold()).strip()
    return [
        entity
        for entity, aliases in vocabulary.items()
        if any(alias in normalized for alias in aliases)
    ]


def parse_instruction(instruction: str) -> TaskSpec:
    """Convert supported Chinese or English text to a validated task."""
    objects = _match(instruction, _OBJECTS)
    targets = _match(instruction, _TARGETS)
    if len(objects) != 1 or len(targets) != 1:
        raise LanguageError(
            "Instruction must name exactly one supported object (red/green cube) "
            "and one supported target (blue/yellow box)."
        )
    return TaskSpec(objects[0], targets[0], instruction)


def supported_instructions() -> dict[str, tuple[str, ...]]:
    """Return canonical paraphrases used by data generation and validation."""
    result: dict[str, tuple[str, ...]] = {}
    for object_id, object_names in _OBJECTS.items():
        for target_id, target_names in _TARGETS.items():
            result[f"{object_id}_to_{target_id}"] = (
                f"抓起{object_names[0]}，放入{target_names[0]}里",
                f"把{object_names[1]}放到{target_names[1]}",
                f"pick up the {object_names[-1]} and place it in the {target_names[-1]}",
            )
    return result
