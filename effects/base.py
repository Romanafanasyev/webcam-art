from abc import ABC, abstractmethod
import numpy as np


class Effect(ABC):
    """
    Базовый интерфейс визуального эффекта.
    На вход получает исходный кадр и alpha-маску.
    """

    @abstractmethod
    def apply(self, frame_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """
        Применяет эффект к кадру.

        :param frame_bgr: Исходный кадр BGR, [H, W, 3], uint8.
        :param alpha: Маска человека, [H, W], float32 в [0.0, 1.0].
        :return: Кадр после применения эффекта, [H, W, 3], uint8.
        """
        raise NotImplementedError
