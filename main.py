from config import (
    MODNET_MODEL_PATH,
    MODNET_INPUT_SIZE,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_WINDOW_NAME,
    DEFAULT_VIDEO_FPS,
)

from segmentation.modnet import ModNetSegmenter
from effects.person_on_black import PersonOnBlackEffect
from effects.original import OriginalFrameEffect
from effects.invert_person import InvertPersonEffect
from effects.neon_ghost import NeonGhostEffect
from effects.particles import ParticlesEffect

from core.timeline import EffectTimeline, EffectSegment
from core.pipeline import FrameProcessor
from core.app import WebcamApp


def main() -> None:
    """
    Точка входа в приложение.
    """
    # сегментатор
    segmenter = ModNetSegmenter(
        model_path=str(MODNET_MODEL_PATH),
        input_size=MODNET_INPUT_SIZE,
    )

    # эффекты
    original_effect = OriginalFrameEffect()
    cut_effect = PersonOnBlackEffect()
    neon_effect = NeonGhostEffect()
    particles_effect = ParticlesEffect()

    timeline = EffectTimeline([
        EffectSegment(effect=original_effect, duration_sec=3.0),
        EffectSegment(effect=cut_effect, duration_sec=3.0),
        EffectSegment(effect=neon_effect, duration_sec=4.0),
        EffectSegment(effect=cut_effect, duration_sec=2.0),
        EffectSegment(effect=particles_effect, duration_sec=4.0),
    ])

    processor = FrameProcessor(
        segmenter=segmenter,
        effect=None,
        temporal_smooth=0.7,
        fps=DEFAULT_VIDEO_FPS,
        timeline=timeline,
    )

    app = WebcamApp(
        processor=processor,
        camera_index=DEFAULT_CAMERA_INDEX,
        window_name=DEFAULT_WINDOW_NAME,
        record=True,
        output_path=None,
        fps=DEFAULT_VIDEO_FPS,
    )
    app.run()


if __name__ == "__main__":
    main()
