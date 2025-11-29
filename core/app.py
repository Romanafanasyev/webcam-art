from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, List

import cv2
import numpy as np

from core.pipeline import FrameProcessor
from core.video_output import make_video_output_path


class WebcamApp:
    """
    Реал-тайм приложение:
    - читает кадры с камеры;
    - отдаёт их в FrameProcessor;
    - показывает результат;
    - опционально записывает видео с реальным FPS.
    """

    def __init__(
        self,
        processor: FrameProcessor,
        camera_index: int = 0,
        window_name: str = "webcam-art",
        record: bool = False,
        output_path: str | Path | None = None,
        fps: float = 30.0,
        auto_fps: bool = True,
        min_frames_for_fps: int = 15,
    ) -> None:
        """
        :param processor: Объект обработки кадра (сегментатор + эффекты).
        :param camera_index: Индекс камеры (DroidCam, встроенная и т.п.).
        :param window_name: Имя окна OpenCV.
        :param record: Флаг записи видео.
        :param output_path: Явный путь к выходному файлу. Если None и record=True,
            путь будет сгенерирован автоматически в папке VIDEO_OUTPUT_DIR.
        :param fps: Желаемый FPS для видео (если auto_fps=False) или стартовое значение.
        :param auto_fps: Если True — FPS для записи будет рассчитан по реальному времени.
        :param min_frames_for_fps: Минимальное количество кадров для оценки FPS.
        """
        self._processor = processor
        self._camera_index = camera_index
        self._window_name = window_name

        self._record = record
        self._output_path: Optional[Path] = (
            Path(output_path) if output_path is not None else None
        )
        self._fps: float = fps

        self._auto_fps = auto_fps
        self._min_frames_for_fps = max(1, min_frames_for_fps)

    def run(self) -> None:
        """Главный цикл приложения."""
        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            print("Не удалось открыть камеру")
            return

        writer: Optional[cv2.VideoWriter] = None
        writer_path: Optional[Path] = None

        frames_buffer: List[np.ndarray] = []
        frame_count = 0
        start_time = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Кадр не прочитан")
                    break

                output = self._processor.process(frame)
                frame_count += 1

                if self._record:
                    if writer is None:
                        # Пока не знаем реальный FPS — буферизуем
                        frames_buffer.append(output.copy())

                        elapsed = time.perf_counter() - start_time

                        # Условие, при котором мы готовы оценить FPS и открыть writer
                        if (not self._auto_fps) or (
                            frame_count >= self._min_frames_for_fps and elapsed > 0.0
                        ):
                            if self._auto_fps and elapsed > 0.0:
                                measured_fps = frame_count / elapsed
                                # Простейшая защита от ерунды
                                measured_fps = max(1.0, min(60.0, measured_fps))
                                self._fps = measured_fps
                                print(f"[WebcamApp] измеренный FPS ≈ {measured_fps:.2f}")

                            writer_path = self._output_path or make_video_output_path(
                                prefix="session",
                                ext=".mp4",
                            )
                            h, w = output.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(
                                str(writer_path),
                                fourcc,
                                self._fps,
                                (w, h),
                            )
                            print(f"Запись видео: {writer_path} @ {self._fps:.2f} FPS")

                            # Сбрасываем уже накопленные кадры в файл
                            for f in frames_buffer:
                                writer.write(f)
                            frames_buffer.clear()
                    else:
                        writer.write(output)

                cv2.imshow(self._window_name, output)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
        finally:
            cap.release()

            # Случай: запись включена, но writer так и не создали (очень короткая сессия)
            if writer is None and self._record and frames_buffer:
                elapsed = time.perf_counter() - start_time
                if elapsed <= 0.0:
                    elapsed = 1e-3

                measured_fps = frame_count / elapsed
                measured_fps = max(1.0, min(60.0, measured_fps))
                self._fps = measured_fps
                print(f"[WebcamApp] короткая сессия, FPS ≈ {measured_fps:.2f}")

                writer_path = self._output_path or make_video_output_path(
                    prefix="session",
                    ext=".mp4",
                )
                h, w = frames_buffer[0].shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(writer_path),
                    fourcc,
                    self._fps,
                    (w, h),
                )
                print(f"Запись видео: {writer_path} @ {self._fps:.2f} FPS")

                for f in frames_buffer:
                    writer.write(f)

            if writer is not None:
                writer.release()

            cv2.destroyAllWindows()
