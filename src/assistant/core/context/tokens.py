from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from assistant.core.contracts import Message

CHARS_PER_TOKEN = 3.0
MESSAGE_OVERHEAD_TOKENS = 4


def raw_text_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN)


def estimate_tokens(messages: Sequence[Message]) -> int:
    chars = 0
    for message in messages:
        chars += len(message.content)
        for call in message.tool_calls:
            chars += len(call.name) + len(str(call.arguments))
    return int(chars / CHARS_PER_TOKEN) + MESSAGE_OVERHEAD_TOKENS * len(messages)


@dataclass
class _Calibration:
    actual: float = 0.0
    raw: float = 0.0
    samples: int = 0


class TokenCounter:
    def __init__(
        self,
        decay: float = 0.8,
        min_factor: float = 0.3,
        max_factor: float = 4.0,
    ) -> None:
        self._decay = decay
        self._min_factor = min_factor
        self._max_factor = max_factor
        self._calibrations: dict[str, _Calibration] = {}

    def raw(self, messages: Sequence[Message], overhead: int = 0) -> int:
        return estimate_tokens(messages) + overhead

    def factor(self, model: str) -> float:
        calibration = self._calibrations.get(model)
        if calibration is None or calibration.raw <= 0:
            return 1.0
        ratio = calibration.actual / calibration.raw
        return min(max(ratio, self._min_factor), self._max_factor)

    def samples(self, model: str) -> int:
        calibration = self._calibrations.get(model)
        return 0 if calibration is None else calibration.samples

    def estimate(self, messages: Sequence[Message], model: str = "", overhead: int = 0) -> int:
        return int(self.raw(messages, overhead) * self.factor(model))

    def calibrate(self, model: str, raw: int, actual: int) -> None:
        if raw <= 0 or actual <= 0:
            return
        calibration = self._calibrations.setdefault(model, _Calibration())
        calibration.actual = calibration.actual * self._decay + actual
        calibration.raw = calibration.raw * self._decay + raw
        calibration.samples += 1
