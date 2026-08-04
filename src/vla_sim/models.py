from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TaskSpec:
    """Validated scene task passed from language parsing to execution."""

    object_id: str
    target_id: str
    instruction: str

    @property
    def task_id(self) -> str:
        return f"{self.object_id}_to_{self.target_id}"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)
