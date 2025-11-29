from __future__ import annotations

from typing import Optional
import numpy as np

from segmentation.base import Segmenter
from effects.base import Effect
from core.timeline import EffectTimeline


class FrameProcessor:
    """
    Отвечает за обработку одного кадра:
    - вызывает сегментатор;
    - сглаживает alpha по времени;
    - отдаёт кадр в текущий Effect.
    """

    def __init__(
            self,
            segmenter: Segmenter,
            effect: Effect | None = None,
            temporal_smooth: float = 0.7,
            fps: float | None = None,
            timeline: EffectTimeline | None = None,
    ) -> None:
        """
        :param segmenter: Реализация Segmenter (например, ModNetSegmenter).
        :param effect: Эффект по умолчанию, если таймлайн не используется.
        :param temporal_smooth: Коэффициент сглаживания alpha по времени.
        :param fps: FPS потока/записи. Нужен для работы таймлайна.
        :param timeline: Опциональный таймлайн эффектов, зависящий от времени.
        """
        if timeline is None and effect is None:
            raise ValueError("FrameProcessor: нужно передать либо effect, либо timeline.")

        self._segmenter = segmenter
        self._effect = effect
        self._temporal_smooth = temporal_smooth
        self._temporal_alpha: Optional[np.ndarray] = None

        self._fps = fps
        self._timeline = timeline
        self._frame_index: int = 0

    def set_effect(self, effect: Effect) -> None:
        """
        Меняет текущий эффект.

        Это пригодится, когда у тебя появится "таймлайн" эффектов по времени.
        """
        self._effect = effect

    def set_timeline(self, timeline: EffectTimeline, fps: float | None = None) -> None:
        """
        Устанавливает таймлайн эффектов. Опционально обновляет fps.
        """
        self._timeline = timeline
        if fps is not None:
            self._fps = fps
        self._frame_index = 0

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Обрабатывает один кадр:
        - сегментация;
        - сглаживание alpha по времени;
        - выбор эффекта (по таймлайну или дефолтный);
        - применение эффекта.
        """
        alpha_raw = self._segmenter.segment(frame_bgr)

        if self._temporal_alpha is None:
            self._temporal_alpha = alpha_raw
        else:
            self._temporal_alpha = (
                    self._temporal_smooth * alpha_raw
                    + (1.0 - self._temporal_smooth) * self._temporal_alpha
            )

        # лёгкое "сжатие" для уменьшения дымки по краям
        alpha = np.clip((self._temporal_alpha - 0.05) / 0.95, 0.0, 1.0)

        # выбор эффекта
        effect = self._effect
        if self._timeline is not None and self._fps:
            elapsed_sec = self._frame_index / self._fps
            effect = self._timeline.get_effect(elapsed_sec)

        if effect is None:
            raise RuntimeError("FrameProcessor: эффект не задан.")

        output = effect.apply(frame_bgr, alpha)

        self._frame_index += 1
        return output
