# Runtime Pipeline

## Thread Model

The target runtime should be a parallel pipeline, not a single sequential loop.

```text
CameraCapture
  writes latest raw frame

PreprocessWorkers
  grayscale, flatfield, CLAHE, highpass, CCV preset bank, candidate crops

GpuInference
  YOLO ROI detection and CNN ID classification

RealtimeTracker
  KLT optical flow, template tracking, Kalman fusion, temporal ID voting

UiRenderer
  stage grid, HUD controls, overlays, metrics
```

## Cadence

Not every stage needs to run at the same rate.

- Capture: maximum stable camera FPS.
- Preprocess: every frame.
- KLT optical flow: every frame.
- Kalman fusion: every frame.
- Template matching: every frame for active tracks or every few frames if expensive.
- CCV/reacTIVision preset bank: every frame if CPU budget allows; otherwise run the most useful presets every frame and lower-priority presets at a reduced cadence.
- YOLO full-frame detection: periodic or when confidence drops.
- CNN classification: when ROI quality is sufficient, ID confidence is low, or re-identification is needed.
- UI rendering: independent refresh rate, consuming the newest available stage outputs.

## Queue Policy

Use bounded queues:

- Freshness is more important than processing every old frame.
- If a stage lags, drop stale frames.
- Preserve the latest frame, latest track state, and latest high-confidence identity evidence.

## GPU Policy

The RTX 4060 should be used for:

- YOLO inference.
- CNN classification.
- Optional batched candidate ROI classification.
- Optional GPU image preprocessing if CPU becomes the bottleneck.

The CPU should continue running tracking and preprocessing in parallel while GPU inference is in flight.

## Parameter Bank Policy

The parameter bank should evaluate multiple classical-vision presets on the same frame. This increases recall when different markers respond to different threshold or contrast settings.

Policy:

- Presets run independently.
- Each preset emits candidates with its `preset_id`.
- Candidate merging happens before expensive ID classification when possible.
- Presets can be prioritized by recent usefulness.
- Presets that rarely contribute can be run less frequently.
- The UI should show per-preset candidate counts and merged candidate counts.

## Metrics

Expose these live in the UI:

- Camera FPS
- UI FPS
- End-to-end latency
- Per-stage latency
- Queue depth
- Dropped frames
- YOLO inference time
- CNN inference time
- Tracker age and lost count
- ID score margin and entropy

## Training Reports

Offline training and evaluation should write structured reports for each run:

```text
reports/
  yolo/
    <run_id>/
      score.json
      metrics.md
      errors.csv
      missed/
      false_positive/
      low_confidence/
      box_error/
      recommendations.md
  cnn/
    <run_id>/
      score.json
      confusion_matrix.csv
      topk_errors/
      recommendations.md
```

The runtime workbench should eventually be able to load these reports to inspect what the model learned and where it fails.
