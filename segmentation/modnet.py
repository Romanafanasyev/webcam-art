from __future__ import annotations

from typing import Tuple
import cv2
import numpy as np
import onnxruntime as ort

from .base import Segmenter


def _choose_providers() -> list[str]:
    """
    Выбор провайдеров onnxruntime.

    Сначала пытаемся использовать DirectML (AMD / DX12),
    при отсутствии — остаёмся на CPU.
    """
    available = ort.get_available_providers()
    if "DmlExecutionProvider" in available:
        print("Using DmlExecutionProvider (DirectML)")
        return ["DmlExecutionProvider", "CPUExecutionProvider"]

    print("Using CPUExecutionProvider")
    return ["CPUExecutionProvider"]


class ModNetSegmenter(Segmenter):
    """
    Сегментатор на базе MODNet (ONNX).
    Отдаёт мягкую alpha-маску человека.
    """

    def __init__(self, model_path: str, input_size: int = 512) -> None:
        """
        :param model_path: Путь к .onnx модели MODNet.
        :param input_size: Размер квадрата, в который ресайзится вход.
        """
        self._model_path = model_path
        self._input_size = input_size

        self._session = ort.InferenceSession(
            self._model_path,
            providers=_choose_providers(),
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        """Подготовка кадра под MODNet: resize, нормализация, BCHW."""
        h, w = frame_bgr.shape[:2]

        resized = cv2.resize(
            frame_bgr,
            (self._input_size, self._input_size),
            interpolation=cv2.INTER_AREA,
        )

        img = resized.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5  # в [-1, 1]

        img = np.transpose(img, (2, 0, 1))  # [H, W, C] -> [C, H, W]
        img = np.expand_dims(img, axis=0)   # [1, C, H, W]

        return img, (w, h)

    def _postprocess(self, alpha: np.ndarray, orig_size: tuple[int, int]) -> np.ndarray:
        """Приводим выход модели к [H, W] исходного кадра, значений [0, 1]."""
        alpha = np.squeeze(alpha).astype(np.float32)  # [H, W]

        orig_w, orig_h = orig_size
        alpha = cv2.resize(
            alpha,
            (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR,
        )

        return np.clip(alpha, 0.0, 1.0)

    def segment(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Считает alpha-маску для кадра.

        :param frame_bgr: Кадр BGR, [H, W, 3], uint8.
        :return: Alpha-маска float32 [H, W] в [0.0, 1.0].
        """
        input_tensor, orig_size = self._preprocess(frame_bgr)

        outputs = self._session.run(
            [self._output_name],
            {self._input_name: input_tensor},
        )
        alpha = outputs[0]

        return self._postprocess(alpha, orig_size)
