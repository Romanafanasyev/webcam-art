from __future__ import annotations

from dataclasses import dataclass
from typing import List

from effects.base import Effect


@dataclass(frozen=True)
class EffectSegment:
    """
    Один сегмент таймлайна: эффект + длительность (в секундах).
    """
    effect: Effect
    duration_sec: float


class EffectTimeline:
    """
    Таймлайн эффектов: по прошедшему времени возвращает нужный Effect.
    """

    def __init__(self, segments: List[EffectSegment]) -> None:
        if not segments:
            raise ValueError("EffectTimeline: список сегментов не должен быть пустым")

        self._segments = segments
        self._boundaries: list[float] = []

        total = 0.0
        for seg in segments:
            if seg.duration_sec <= 0:
                raise ValueError("EffectTimeline: длительность сегмента должна быть > 0")
            total += seg.duration_sec
            self._boundaries.append(total)

        self._total_duration = total

    @property
    def total_duration(self) -> float:
        """Общая длительность таймлайна, сек."""
        return self._total_duration

    def get_effect(self, elapsed_sec: float) -> Effect:
        """
        Возвращает эффект для заданного прошедшего времени.

        :param elapsed_sec: Время с начала, в секундах.
        :return: Текущий Effect.
        """
        if elapsed_sec <= 0:
            return self._segments[0].effect

        if elapsed_sec >= self._total_duration:
            # после конца таймлайна оставляем последний эффект
            return self._segments[-1].effect

        for boundary, seg in zip(self._boundaries, self._segments):
            if elapsed_sec < boundary:
                return seg.effect

        return self._segments[-1].effect
