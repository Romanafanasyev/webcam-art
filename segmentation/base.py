from abc import ABC, abstractmethod
from typing import Protocol
import numpy as np


class Segmenter(ABC):
    """Базовый интерфейс сегментатора человека на кадре."""

    @abstractmethod
    def segment(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Возвращает alpha-маску человека.

        :param frame_bgr: Кадр в формате BGR, shape [H, W, 3], uint8.
        :return: Маска alpha, float32, shape [H, W], значения в [0.0, 1.0].
        """
        raise NotImplementedError
