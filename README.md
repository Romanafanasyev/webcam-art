# Webcam Art

![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green.svg)

Realtime webcam art playground based on portrait segmentation and modular visual effects.

## Overview

Webcam Art takes a live camera stream, extracts a human silhouette using a MODNet ONNX model, and feeds it into a small effect pipeline.  
Each effect receives the original frame and an alpha mask, and returns a new stylized frame: clean cutout, neon ghost, particle silhouette, and so on.  
The pipeline is built as a set of small composable components: segmenter, frame processor, effects, timeline, and an application wrapper for capture and recording.

Use cases: digital art experiments, VJ visuals, quick prototyping of realtime effects, or just playing with your webcam.

## Demo

![Demo](./docs/media/demo.gif)

## Features

- Realtime capture from any OpenCV compatible camera (physical or virtual).
- Portrait matting with MODNet (ONNX Runtime, with temporal smoothing).
- Effect system:
  - original frame passthrough
  - person on black background
  - neon ghost silhouette with glow and scanlines
  - particle based silhouette with motion reactive bursts
- Timeline based sequencing of effects inside a single recording.
- Video recording:
  - automatic output directory and timestamp based file names
  - measured FPS so recorded videos match realtime speed

## Install

Requirements:

- Python 3.11+
- Windows, macOS, or Linux
- A webcam or virtual camera (for example DroidCam)

Clone and create a virtual env.

### Windows (PowerShell)

```powershell
git clone https://github.com/Romanafanasyev/webcam-art.git
cd webcam-art
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Windows (cmd.exe)

```cmd
git clone https://github.com/Romanafanasyev/webcam-art.git
cd webcam-art
python -m venv .venv
.\.venv\Scriptsctivate.bat
pip install -r requirements.txt
```

### Linux/macOS (bash/zsh)

```bash
git clone https://github.com/Romanafanasyev/webcam-art.git
cd webcam-art
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## MODNet model

The ONNX model is not stored in this repository on purpose:

- it is a large binary file that does not diff well
- original MODNet weights are distributed under their own license
- the repo is focused on the pipeline and effects, not shipping models

To run the project you need a MODNet portrait matting model exported to ONNX.

Steps:

1. Download or export a MODNet model for photographic portrait matting.
2. Create the `models/` directory in the repo root if it does not exist.
3. Save the file as:

   ```text
   models/modnet_photographic_portrait_matting.onnx
   ```

4. Make sure `MODNET_MODEL_PATH` in `config.py` points to this file.

The path `models/modnet_photographic_portrait_matting.onnx` is listed in `.gitignore`, so git will not try to commit the model file.

## Quickstart

Run with defaults:

```bash
python main.py
```

By default:

- the app opens the camera with `DEFAULT_CAMERA_INDEX` from `config.py`
- frames go through `ModNetSegmenter` and temporal smoothing
- an `EffectTimeline` runs a simple sequence, for example:
  - a few seconds of the original frame
  - a few seconds of a clean cutout
  - a few seconds of a stylized effect (neon or particles)
- output is shown in a window and recorded to `videos/`

Press `ESC` to exit.  
Video files are written to `videos/` with timestamp based names. If a file already exists, a numeric suffix is added.

## Effects

All effects implement a single protocol:

```python
class Effect(Protocol):
    def apply(self, frame_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        ...
```

Current effects:

- `OriginalFrameEffect`  
  Return the original frame.

- `PersonOnBlackEffect`  
  Keep only the person, replace the background with black.

- `NeonGhostEffect`  
  Build a silhouette from alpha, extract its contour, generate a multi scale glow and fill the inside with animated scanlines and soft noise.

- `ParticlesEffect`  
  Maintain a set of particles for body, ambient background and motion bursts.  
  Estimate motion from alpha differences over time and push particles away from moving parts of the body (hands, arms). Render only particles on a black background.

To add a new effect:

1. Create `effects/your_effect.py`.
2. Implement `Effect.apply(frame_bgr, alpha)`.
3. Import it in `main.py` and plug into the `EffectTimeline`.

The core pipeline does not need to change.

## Project layout

```text
webcam-art/
  config.py             central configuration
  main.py               entry point

  core/
    app.py              WebcamApp: camera loop, UI, recording
    pipeline.py         FrameProcessor: segmentation + smoothing + effects
    timeline.py         EffectTimeline and EffectSegment
    video_output.py     helpers for output file paths

  segmentation/
    base.py             Segmenter protocol
    modnet.py           ModNetSegmenter (ONNX Runtime)

  effects/
    base.py             Effect protocol
    original.py
    person_on_black.py
    neon_ghost.py
    particles.py

  models/
    modnet_photographic_portrait_matting.onnx  ignored by git, see "MODNet model"

  videos/
    ... recorded sessions ...
```

## Development

- Core logic is split into small units with explicit dependencies, no hidden globals.
- Effects are self contained and only depend on `(frame_bgr, alpha)`.
- Timeline describes when each effect is active and can be adjusted from `main.py` without touching the pipeline.

Tests, linting and additional tooling are not included yet and can be added as the project grows.

## License

MIT. See LICENSE.
