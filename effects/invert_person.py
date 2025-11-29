import numpy as np

from .base import Effect


class InvertPersonEffect(Effect):
    """
    Оставляет только человека, инвертируя его цвета.
    Фон остаётся чёрным.
    """

    def apply(self, frame_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        alpha_3 = np.repeat(alpha[:, :, None], 3, axis=2)
        frame_f = frame_bgr.astype(np.float32)

        person = frame_f * alpha_3
        inverted = 255.0 - person

        result = np.clip(inverted, 0, 255).astype(np.uint8)
        return result
