from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .base import Effect


class NeonGhostEffect(Effect):
    """
    Неоновый силуэт: светящийся контур + цифровой «шум» внутри,
    без использования исходной текстуры кадра.
    """

    def __init__(
        self,
        edge_threshold: float = 0.45,
        contour_thickness: int = 3,
        neon_color_bgr: tuple[int, int, int] = (255, 60, 255),
        body_brightness: float = 0.6,
        line_spacing: int = 4,
        noise_strength: float = 0.25,
    ) -> None:
        """
        :param edge_threshold: Порог по alpha для бинарной маски силуэта.
        :param contour_thickness: Примерная толщина контура в пикселях.
        :param neon_color_bgr: Цвет неона в формате BGR.
        :param body_brightness: Базовая яркость внутреннего паттерна.
        :param line_spacing: Расстояние между «scanline»-линиями по вертикали.
        :param noise_strength: Интенсивность шума внутри силуэта.
        """
        self._edge_threshold = edge_threshold
        self._contour_thickness = contour_thickness
        self._neon_color = np.array(neon_color_bgr, dtype=np.float32)
        self._body_brightness = body_brightness
        self._line_spacing = max(1, line_spacing)
        self._noise_strength = noise_strength

        self._frame_index: int = 0

    def apply(self, frame_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]

        silhouette = self._build_silhouette_mask(alpha)
        edge_mask = self._build_edge_mask(silhouette)
        glow = self._build_glow(edge_mask, (h, w))
        body = self._build_body_pattern(silhouette, (h, w))

        result_f = glow + body
        result_f = np.clip(result_f, 0.0, 255.0)
        result = result_f.astype(np.uint8)

        self._frame_index += 1
        return result

    def _build_silhouette_mask(self, alpha: np.ndarray) -> np.ndarray:
        mask = (alpha > self._edge_threshold).astype(np.uint8)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        return mask

    def _build_edge_mask(self, silhouette: np.ndarray) -> np.ndarray:
        if self._contour_thickness <= 0:
            return np.zeros_like(silhouette, dtype=np.uint8)

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self._contour_thickness, self._contour_thickness),
        )
        dilated = cv2.dilate(silhouette, kernel, iterations=1)
        eroded = cv2.erode(silhouette, kernel, iterations=1)
        edge = cv2.subtract(dilated, eroded)
        return edge

    def _build_glow(self, edge_mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        h, w = size
        edge_f = edge_mask.astype(np.float32)

        if edge_f.max() > 0:
            edge_f = edge_f / edge_f.max()

        blur_small = cv2.GaussianBlur(edge_f, (3, 3), 0)
        blur_mid = cv2.GaussianBlur(edge_f, (9, 9), 0)
        blur_big = cv2.GaussianBlur(edge_f, (21, 21), 0)

        glow = 1.5 * blur_small + 1.0 * blur_mid + 0.6 * blur_big
        glow = np.clip(glow, 0.0, 1.0)

        glow_rgb = glow[:, :, None] * self._neon_color[None, None, :]
        return glow_rgb

    def _build_body_pattern(
        self,
        silhouette: np.ndarray,
        size: tuple[int, int],
    ) -> np.ndarray:
        h, w = size
        body = np.zeros((h, w, 3), dtype=np.float32)

        if silhouette.max() == 0:
            return body

        self._draw_scanlines(body, silhouette)
        self._apply_noise(body, silhouette)

        silhouette_f = silhouette.astype(np.float32)
        silhouette_soft = cv2.GaussianBlur(silhouette_f, (7, 7), 0)
        silhouette_soft = np.clip(silhouette_soft, 0.0, 1.0)

        silhouette_3 = silhouette_soft[:, :, None]
        body *= silhouette_3

        return body

    def _draw_scanlines(self, body: np.ndarray, silhouette: np.ndarray) -> None:
        h, w, _ = body.shape
        offset = (self._frame_index * 2) % (self._line_spacing * 4)

        for y in range(0, h, self._line_spacing):
            line_y = (y + offset) % (self._line_spacing * 4)
            t = line_y / float(self._line_spacing * 4)
            intensity = self._body_brightness * (0.4 + 0.6 * (1.0 - abs(0.5 - t) * 2.0))

            row_mask = silhouette[y:y + 1, :]
            if row_mask.max() == 0:
                continue

            row_color = np.array([intensity * 255.0] * 3, dtype=np.float32)
            body[y:y + 1, :] = np.maximum(body[y:y + 1, :], row_color)

    def _apply_noise(self, body: np.ndarray, silhouette: np.ndarray) -> None:
        if self._noise_strength <= 0.0:
            return

        h, w, _ = body.shape
        noise = np.random.rand(h, w, 1).astype(np.float32)

        noise_scaled = (noise - 0.5) * 2.0 * (self._noise_strength * 255.0)
        noise_rgb = np.repeat(noise_scaled, 3, axis=2)

        silhouette_f = silhouette.astype(np.float32)
        silhouette_3 = silhouette_f[:, :, None]

        body += noise_rgb * silhouette_3
