import numpy as np

from .base import Effect


class OriginalFrameEffect(Effect):
    """
    Возвращает оригинальный кадр без изменений.
    Alpha игнорируется.
    """

    def apply(self, frame_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        return frame_bgr
