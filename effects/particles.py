from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from .base import Effect


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    b: float
    g: float
    r: float
    radius: int
    life: float
    max_life: float
    kind: str  # "body" | "ambient" | "burst"


class ParticlesEffect(Effect):
    """
    Силуэт из частиц + частицы вокруг, реагирующие на движение.
    Оригинальное изображение не используется.
    """

    def __init__(
        self,
        num_body_particles: int = 900,
        num_ambient_particles: int = 400,
        max_burst_particles: int = 800,
        silhouette_threshold: float = 0.45,
        motion_force_threshold: float = 0.06,
        motion_spawn_threshold: float = 0.15,
        max_new_bursts_per_frame: int = 60,
        drag: float = 0.04,
        body_attract: float = 0.4,
        motion_push: float = 7.0,
        burst_speed: float = 10.0,
        ambient_speed: float = 0.4,
    ) -> None:
        self._num_body_particles = num_body_particles
        self._num_ambient_particles = num_ambient_particles
        self._max_burst_particles = max_burst_particles

        self._silhouette_threshold = silhouette_threshold
        self._motion_force_threshold = motion_force_threshold
        self._motion_spawn_threshold = motion_spawn_threshold
        self._max_new_bursts_per_frame = max_new_bursts_per_frame

        self._drag = drag
        self._body_attract = body_attract
        self._motion_push = motion_push
        self._burst_speed = burst_speed
        self._ambient_speed = ambient_speed

        self._body_particles: List[Particle] = []
        self._ambient_particles: List[Particle] = []
        self._burst_particles: List[Particle] = []

        self._prev_alpha: Optional[np.ndarray] = None
        self._frame_index: int = 0

        self._rng = np.random.default_rng()

    def apply(self, frame_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]

        silhouette = self._build_silhouette(alpha)
        motion = self._compute_motion(alpha, silhouette)
        center = self._compute_center(silhouette, w, h)

        if self._prev_alpha is None:
            self._prev_alpha = alpha.copy()
            self._init_particles(h, w, silhouette)

        ys_sil, xs_sil = np.nonzero(silhouette)
        self._update_particles(
            h=h,
            w=w,
            silhouette=silhouette,
            motion=motion,
            center=center,
        )
        self._spawn_burst_particles(
            h=h,
            w=w,
            motion=motion,
            silhouette=silhouette,
            center=center,
            ys_sil=ys_sil,
            xs_sil=xs_sil,
        )
        self._ensure_body_count(h, w, silhouette, ys_sil, xs_sil)
        self._ensure_ambient_count(h, w)

        canvas = np.zeros((h, w, 3), dtype=np.float32)
        self._render_particles(canvas)

        self._prev_alpha = alpha.copy()
        self._frame_index += 1

        canvas = np.clip(canvas, 0.0, 255.0)
        return canvas.astype(np.uint8)

    def _build_silhouette(self, alpha: np.ndarray) -> np.ndarray:
        mask = (alpha > self._silhouette_threshold).astype(np.uint8)
        if mask.max() == 0:
            return mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        return mask

    def _compute_motion(self, alpha: np.ndarray, silhouette: np.ndarray) -> np.ndarray:
        if self._prev_alpha is None:
            return np.zeros_like(alpha, dtype=np.float32)

        motion = np.abs(alpha - self._prev_alpha).astype(np.float32)
        motion *= silhouette.astype(np.float32)

        if motion.max() > 0:
            motion = motion / motion.max()

        motion = cv2.GaussianBlur(motion, (7, 7), 0)
        motion = np.clip(motion, 0.0, 1.0)
        return motion

    def _compute_center(
        self,
        silhouette: np.ndarray,
        w: int,
        h: int,
    ) -> tuple[float, float]:
        ys, xs = np.nonzero(silhouette)
        if len(xs) == 0:
            return w / 2.0, h / 2.0

        cx = float(xs.mean())
        cy = float(ys.mean())
        return cx, cy

    def _init_particles(self, h: int, w: int, silhouette: np.ndarray) -> None:
        ys, xs = np.nonzero(silhouette)

        if len(xs) > 0:
            count = min(self._num_body_particles, len(xs))
            for _ in range(count):
                idx = int(self._rng.integers(0, len(xs)))
                x = float(xs[idx]) + self._rng.uniform(-0.5, 0.5)
                y = float(ys[idx]) + self._rng.uniform(-0.5, 0.5)
                p = Particle(
                    x=x,
                    y=y,
                    vx=0.0,
                    vy=0.0,
                    b=220.0,
                    g=220.0,
                    r=255.0,
                    radius=2,
                    life=self._rng.integers(80, 140),
                    max_life=0.0,
                    kind="body",
                )
                self._body_particles.append(p)

        for _ in range(self._num_ambient_particles):
            x = float(self._rng.uniform(0, w))
            y = float(self._rng.uniform(0, h))
            brightness = self._rng.uniform(40.0, 110.0)
            p = Particle(
                x=x,
                y=y,
                vx=self._rng.uniform(-self._ambient_speed, self._ambient_speed),
                vy=self._rng.uniform(-self._ambient_speed, self._ambient_speed),
                b=brightness,
                g=brightness,
                r=brightness * 1.2,
                radius=1,
                life=self._rng.integers(150, 250),
                max_life=0.0,
                kind="ambient",
            )
            self._ambient_particles.append(p)

    def _update_particles(
        self,
        h: int,
        w: int,
        silhouette: np.ndarray,
        motion: np.ndarray,
        center: tuple[float, float],
    ) -> None:
        cx, cy = center

        self._body_particles = self._update_particle_list(
            particles=self._body_particles,
            h=h,
            w=w,
            silhouette=silhouette,
            motion=motion,
            center=center,
            is_body=True,
            is_ambient=False,
            is_burst=False,
        )
        self._ambient_particles = self._update_particle_list(
            particles=self._ambient_particles,
            h=h,
            w=w,
            silhouette=silhouette,
            motion=motion,
            center=center,
            is_body=False,
            is_ambient=True,
            is_burst=False,
        )
        self._burst_particles = self._update_particle_list(
            particles=self._burst_particles,
            h=h,
            w=w,
            silhouette=silhouette,
            motion=motion,
            center=center,
            is_body=False,
            is_ambient=False,
            is_burst=True,
        )

    def _update_particle_list(
        self,
        particles: List[Particle],
        h: int,
        w: int,
        silhouette: np.ndarray,
        motion: np.ndarray,
        center: tuple[float, float],
        is_body: bool,
        is_ambient: bool,
        is_burst: bool,
    ) -> List[Particle]:
        cx, cy = center
        result: List[Particle] = []

        for p in particles:
            ax = 0.0
            ay = 0.0

            if is_ambient:
                ax += self._rng.uniform(-0.02, 0.02)
                ay += self._rng.uniform(-0.02, 0.02)

            if is_body and silhouette.max() > 0:
                dx = cx - p.x
                dy = cy - p.y
                dist = (dx * dx + dy * dy) ** 0.5
                if dist > 1.0:
                    fx = dx / dist
                    fy = dy / dist
                    ax += fx * self._body_attract
                    ay += fy * self._body_attract

            iy = int(round(p.y))
            ix = int(round(p.x))
            if 0 <= iy < h and 0 <= ix < w and silhouette.max() > 0:
                m = float(motion[iy, ix])
                if m > self._motion_force_threshold:
                    dx = p.x - cx
                    dy = p.y - cy
                    dist = (dx * dx + dy * dy) ** 0.5
                    if dist < 1e-3:
                        dx = self._rng.uniform(-1.0, 1.0)
                        dy = self._rng.uniform(-1.0, 1.0)
                        dist = (dx * dx + dy * dy) ** 0.5 or 1.0
                    fx = dx / dist
                    fy = dy / dist
                    factor = self._motion_push * m
                    if is_burst:
                        factor *= 1.4
                    ax += fx * factor
                    ay += fy * factor

            p.vx *= (1.0 - self._drag)
            p.vy *= (1.0 - self._drag)

            p.vx += ax
            p.vy += ay

            p.x += p.vx
            p.y += p.vy

            p.life -= 1.0

            if is_burst:
                p.life -= 1.5

            if p.x < -5 or p.x > w + 5 or p.y < -5 or p.y > h + 5:
                continue
            if p.life <= 0.0:
                continue

            result.append(p)

        return result

    def _spawn_burst_particles(
        self,
        h: int,
        w: int,
        motion: np.ndarray,
        silhouette: np.ndarray,
        center: tuple[float, float],
        ys_sil: np.ndarray,
        xs_sil: np.ndarray,
    ) -> None:
        if silhouette.max() == 0:
            return
        if self._burst_particles and len(self._burst_particles) >= self._max_burst_particles:
            return

        candidates_y, candidates_x = np.where(motion > self._motion_spawn_threshold)
        if len(candidates_x) == 0:
            return

        num_new = min(self._max_new_bursts_per_frame, len(candidates_x))
        indices = self._rng.choice(len(candidates_x), size=num_new, replace=False)

        cx, cy = center

        for idx in indices:
            x0 = float(candidates_x[idx])
            y0 = float(candidates_y[idx])
            m = float(motion[int(y0), int(x0)])

            if m <= self._motion_spawn_threshold:
                continue

            dx = x0 - cx
            dy = y0 - cy
            dist = (dx * dx + dy * dy) ** 0.5
            if dist < 1e-3:
                dx = self._rng.uniform(-1.0, 1.0)
                dy = self._rng.uniform(-1.0, 1.0)
                dist = (dx * dx + dy * dy) ** 0.5 or 1.0

            fx = dx / dist
            fy = dy / dist

            speed = self._burst_speed * (0.5 + m)
            vx = fx * speed + self._rng.uniform(-1.0, 1.0)
            vy = fy * speed + self._rng.uniform(-1.0, 1.0)

            brightness = 200.0 + 55.0 * m
            p = Particle(
                x=x0 + self._rng.uniform(-0.5, 0.5),
                y=y0 + self._rng.uniform(-0.5, 0.5),
                vx=vx,
                vy=vy,
                b=brightness,
                g=brightness * 0.8,
                r=255.0,
                radius=2,
                life=self._rng.integers(18, 28),
                max_life=0.0,
                kind="burst",
            )
            self._burst_particles.append(p)

            if len(self._burst_particles) >= self._max_burst_particles:
                break

    def _ensure_body_count(
        self,
        h: int,
        w: int,
        silhouette: np.ndarray,
        ys_sil: np.ndarray,
        xs_sil: np.ndarray,
    ) -> None:
        if silhouette.max() == 0:
            self._body_particles.clear()
            return

        current = len(self._body_particles)
        if current >= self._num_body_particles:
            return

        if len(xs_sil) == 0:
            return

        needed = self._num_body_particles - current
        for _ in range(needed):
            idx = int(self._rng.integers(0, len(xs_sil)))
            x = float(xs_sil[idx]) + self._rng.uniform(-0.5, 0.5)
            y = float(ys_sil[idx]) + self._rng.uniform(-0.5, 0.5)
            p = Particle(
                x=x,
                y=y,
                vx=self._rng.uniform(-0.5, 0.5),
                vy=self._rng.uniform(-0.5, 0.5),
                b=220.0,
                g=220.0,
                r=255.0,
                radius=2,
                life=self._rng.integers(80, 140),
                max_life=0.0,
                kind="body",
            )
            self._body_particles.append(p)

    def _ensure_ambient_count(self, h: int, w: int) -> None:
        current = len(self._ambient_particles)
        if current >= self._num_ambient_particles:
            return

        needed = self._num_ambient_particles - current
        for _ in range(needed):
            x = float(self._rng.uniform(0, w))
            y = float(self._rng.uniform(0, h))
            brightness = self._rng.uniform(40.0, 110.0)
            p = Particle(
                x=x,
                y=y,
                vx=self._rng.uniform(-self._ambient_speed, self._ambient_speed),
                vy=self._rng.uniform(-self._ambient_speed, self._ambient_speed),
                b=brightness,
                g=brightness,
                r=brightness * 1.2,
                radius=1,
                life=self._rng.integers(150, 250),
                max_life=0.0,
                kind="ambient",
            )
            self._ambient_particles.append(p)

    def _render_particles(self, canvas: np.ndarray) -> None:
        h, w, _ = canvas.shape

        for p in self._ambient_particles:
            ix = int(round(p.x))
            iy = int(round(p.y))
            if 0 <= ix < w and 0 <= iy < h:
                cv2.circle(canvas, (ix, iy), p.radius, (p.b, p.g, p.r), -1)

        for p in self._body_particles:
            ix = int(round(p.x))
            iy = int(round(p.y))
            if 0 <= ix < w and 0 <= iy < h:
                cv2.circle(canvas, (ix, iy), p.radius, (p.b, p.g, p.r), -1)

        for p in self._burst_particles:
            ix = int(round(p.x))
            iy = int(round(p.y))
            if 0 <= ix < w and 0 <= iy < h:
                cv2.circle(canvas, (ix, iy), p.radius + 1, (p.b, p.g, p.r), -1)
