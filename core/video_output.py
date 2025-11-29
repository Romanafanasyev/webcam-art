from pathlib import Path
from datetime import datetime

from config import VIDEO_OUTPUT_DIR


def make_video_output_path(
    prefix: str = "session",
    ext: str = ".mp4",
) -> Path:
    """
    Генерирует путь к файлу видео в папке VIDEO_OUTPUT_DIR.

    Формат имени:
    - base: prefix_ДД-ММ-ГГГГ_ЧЧ-ММ-СС
    - если файл существует: добавляем (1), (2), ...

    Примеры:
    session_29-11-2025_01-23-45.mp4
    session_29-11-2025_01-23-45 (1).mp4
    """
    timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    base_name = f"{prefix}_{timestamp}"

    candidate = VIDEO_OUTPUT_DIR / f"{base_name}{ext}"
    if not candidate.exists():
        return candidate

    counter = 1
    while True:
        candidate = VIDEO_OUTPUT_DIR / f"{base_name} ({counter}){ext}"
        if not candidate.exists():
            return candidate
        counter += 1
