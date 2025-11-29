import numpy as np

from .base import Effect


class PersonOnBlackEffect(Effect):
    """
    Оставляет человека, фон делает чёрным.
    Пока что – базовый эффект по умолчанию.
    """

    def apply(self, frame_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        alpha_3 = np.repeat(alpha[:, :, None], 3, axis=2)
        frame_f = frame_bgr.astype(np.float32)

        foreground = frame_f * alpha_3
        result = np.clip(foreground, 0, 255).astype(np.uint8)
        return result
