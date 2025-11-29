from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent

VIDEO_OUTPUT_DIR: Path = BASE_DIR / "videos"
VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_VIDEO_FPS: float = 30.0
DEFAULT_CAMERA_INDEX: int = 0
DEFAULT_WINDOW_NAME: str = "MODNet webcam-art"

MODNET_MODEL_PATH: Path = BASE_DIR / "models" / "modnet_photographic_portrait_matting.onnx"
MODNET_INPUT_SIZE: int = 512
