from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Action:
    tool: str
    args: tuple[str | None, ...]


class LoopStopped(ValueError):
    def __init__(self, reason: Literal["step_limit", "repeated_action"]):
        super().__init__(reason)
        self.reason = reason


class ExecutionLoop:
    def __init__(self, max_steps: int, completed: tuple[Action, ...] = ()):
        self.max_steps = max_steps
        self.history = completed

    def reserve(self, *actions: Action) -> None:
        # Validate the whole batch before starting parallel work.
        history = self.history + actions
        if len(history) > self.max_steps:
            raise LoopStopped("step_limit")
        for index in range(max(1, len(self.history)), len(history)):
            if history[index] == history[index - 1]:
                raise LoopStopped("repeated_action")
        self.history = history
