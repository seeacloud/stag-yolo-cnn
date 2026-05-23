# Stag YOLO CNN

Realtime workbench for recognizing and tracking known STag markers through a low-contrast under-display camera path.

The project starts with a Python/OpenCV research pipeline and a browser-based HUD workbench. The long-term deployment path can export YOLO/CNN models through ONNX for C++/Qt or another native runtime.

## Goals

- Detect STag regions in live camera frames.
- Classify known STag IDs from blurred, low-contrast observations.
- Track moving markers without losing identity.
- Show every pipeline stage live, with per-stage HUD controls.
- Keep the system observable, tunable, and testable.
- Exploit high-end local hardware aggressively for high FPS and robust recognition.

## Target Hardware Posture

The target machine has a high core-count CPU, 64 GB RAM, and an RTX 4060 GPU. The project should favor throughput and recognition quality over minimal resource usage:

- Use multi-threaded CPU stages where useful.
- Use GPU inference for YOLO/CNN.
- Keep camera capture, preprocessing, inference, tracking, and UI rendering decoupled.
- Prefer bounded queues and frame dropping over blocking the camera path.
- Measure per-stage latency and total FPS continuously.

## First Milestone

1. Build a live pipeline viewer.
2. Feed it from a camera or sample frame source.
3. Show stage outputs: raw, grayscale, LCD correction, CLAHE, highpass, ROI, warped ROI, template top-k, CNN, optical flow, Kalman, final track.
4. Make stage parameters adjustable with local `- / +` HUD controls.

## Current Entry Points

- UI mockup: `ui/stag-pipeline-ui-mockup.html`
- Local server script: `tools/serve_ui.ps1`
- Python package root: `src/stag_yolo_cnn`
