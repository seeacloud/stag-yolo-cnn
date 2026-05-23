# Project Brief

## Purpose

Build a high-FPS, observable recognition and tracking workbench for known STag markers viewed through an under-display infrared camera path.

Physical setup:

```text
850nm IR camera + 850nm filter
--- LCD panel
--- STag marker
```

The image is low contrast, often blurred or defocused, and affected by LCD texture, local brightness differences, and screen content. The software must still identify and continuously track moving markers.

## Key Constraints

- STag set is known ahead of time.
- STag generation rules are known.
- Markers do not overlap in the real scene. Overlap is an error signal.
- Marker size in camera view is bounded; default minimum is `100 x 100 px`.
- Marker size min/max should be user-tunable.
- Inverted marker generation failed in current tests; default marker polarity should remain non-inverted.
- Existing marker library lives in `stag_marker/` and currently contains 157 `HD17_XXXXX.png` files at `1000 x 1000`.

## Hardware Posture

Target machine:

- Multi-core CPU
- 64 GB RAM
- RTX 4060 GPU

Design for high FPS and quality, not minimal resource usage.

Runtime should use:

```text
camera capture thread
CPU preprocessing worker pool
GPU inference queue
tracking/fusion thread
UI render thread
```

## Core Technical Direction

Use a hybrid pipeline:

```text
classical vision enhancement
+ CCV / reacTIVision style local thresholding
+ frame-level parameter bank
+ YOLO ROI detection
+ CNN known-ID classification
+ template / topology matching
+ optical flow tracking
+ Kalman fusion
+ temporal voting
```

Guiding split:

```text
YOLO = where
template / CNN = who
optical flow + Kalman = keep it
```

## Frame-Level Parameter Bank

The same frame may contain multiple markers with different brightness, contrast, blur, angle, and local LCD interference. One global parameter set may reveal one marker and suppress another.

The classical vision stage should process the same frame with multiple presets:

```text
Frame F
-> Preset A -> candidates_A
-> Preset B -> candidates_B
-> Preset C -> candidates_C
-> Candidate Merger -> merged candidates
```

This is whole-frame preset sweeping, not per-marker tuning. Each evidence record should keep its `preset_id`; merged detections should keep `supporting_presets` and `best_preset`.

## Training Philosophy

Treat model training as a teaching loop:

```text
teacher = labeled dataset
student = YOLO / CNN model
grader = evaluation script
coach = error analyzer and recommendation system
```

Do not rely only on training loss. Each run should output metrics, visual errors, missed detections, false positives, low-confidence detections, bucket reports, and recommendations.

Initial YOLO task:

```text
class = stag
```

YOLO should find ROI only. STag ID recognition belongs to template matching and CNN classification.

## UI Requirements

The UI is a realtime workbench, not a passive debug log.

Requirements:

- Stage grid shows live output for every pipeline step.
- Camera and stage viewports use 16:9 aspect ratio.
- Desktop grid currently uses four columns.
- Each stage has its own enable/bypass toggle.
- Each stage has an enlarge button for detailed inspection.
- Parameter controls live as minimal HUD overlays inside the relevant stage.
- HUD should be subtle: no background block, no border, no visual dominance.
- Parameter changes must immediately affect downstream outputs.

Current mockup:

```text
ui/stag-pipeline-ui-mockup.html
```

Local server script:

```text
tools/serve_ui.ps1
```

## Important Documents

- `docs/technical-roadmap.md`
- `docs/architecture.md`
- `docs/runtime-pipeline.md`
- `docs/ux-notes.md`
- `docs/superpowers/plans/2026-05-22-stag-recognition-roadmap-implementation.md`

## Suggested Next Work

1. Commit the current project baseline.
2. Implement the first typed modules from the implementation plan:
   - `ccv_threshold.py`
   - `geometry_gates.py`
   - `parameter_bank.py`
   - `template_matcher.py`
   - `tracking.py`
   - `dataset_manifest.py`
   - `evaluation.py`
3. Add a CCV Threshold stage to the UI mockup.
4. Build a template index from `stag_marker/`.
5. Start offline image experiments before live camera integration.

## Suggested Skills

- `superpowers:executing-plans` for implementing the saved plan.
- `superpowers:test-driven-development` for module implementation.
- `diagnose` or `superpowers:systematic-debugging` for image pipeline failures.
- `frontend-design` for UI workbench refinements.

