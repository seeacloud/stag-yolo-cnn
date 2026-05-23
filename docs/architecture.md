# Architecture

## Pipeline Shape

```text
CameraFrame
-> Grayscale
-> LCDBackgroundCorrection
-> ContrastEnhancement
-> CcvParameterBank
-> CandidateMerge
-> HighpassSharpen
-> YoloRoiDetection
-> RoiNormalizeWarp
-> TemplateMatcher
-> CnnClassifier
-> OpticalFlowTracker
-> KalmanFusion
-> TemporalVoting
-> FinalTrackOutput
```

## Performance Stance

The target computer is powerful: multi-core CPU, 64 GB RAM, and RTX 4060. The runtime should be designed to use that capacity rather than optimize for low-power deployment.

Primary performance goals:

- High camera FPS.
- Low end-to-end latency.
- Stable tracking under blur and low contrast.
- Rich realtime visualization of all pipeline stages.

Recommended runtime design:

```text
Capture thread
-> CPU preprocessing worker pool
-> GPU inference queue for YOLO/CNN
-> tracking/fusion thread
-> UI render thread
```

Guidelines:

- Camera capture must never wait for UI rendering.
- YOLO and CNN inference should run on GPU through CUDA/TensorRT/ONNX Runtime GPU when available.
- CPU preprocessing stages should use OpenCV optimized code and parallel workers.
- Expensive full-frame detection can run asynchronously while local tracking runs every frame.
- Use bounded queues; if a queue backs up, drop old frames and keep the freshest frame.
- Store stage outputs as shared frame references where possible to avoid unnecessary copies.
- Track per-stage timing, queue depth, dropped frames, GPU inference time, and UI FPS.

Each node must expose:

- Input image
- Output image
- Overlay primitives
- Parameters
- Metrics
- Failure reason

The UI renders node outputs directly. Parameters are adjusted in each node's HUD, not hidden in a separate global settings page.

## Recognition Strategy

The known STag set changes the problem from generic decoding to constrained classification:

```text
observed blurred ROI vs known generated STag template set
```

The first recognition path should combine:

- Template top-k matching for explainability
- CNN classification for degraded visual conditions
- Temporal score accumulation for stability

## Tracking Strategy

Tracking is separate from recognition:

- YOLO/CNN confirm identity when confident.
- KLT optical flow follows local motion frame-to-frame.
- Kalman fusion predicts, smooths, and bridges short detection failures.
- ID switching requires hysteresis and multiple-frame agreement.
- STag markers are not expected to overlap. Overlap between detections or tracks should be treated as an error signal.
- Marker size gates should be explicit and user-tunable. The default minimum visible size is `100 x 100 px`.

With the target hardware, tracking should run every frame, while heavier recognition stages can run in parallel at their own cadence. The tracker should consume the newest confident recognition result without blocking frame-to-frame motion estimation.

## Candidate Geometry Gates

Detection candidates should be filtered before expensive classification:

- Reject boxes smaller than the configured minimum marker size.
- Reject boxes larger than the configured maximum marker size.
- Reject or merge overlapping detections because true markers do not overlap.
- Prefer candidates whose size and position match the active track prediction.
- Surface overlap events in the UI as explicit warnings.

## Frame-Level Parameter Bank

The same frame can contain multiple STag markers with different local brightness, contrast, blur, and LCD interference. A single global threshold or enhancement setting may reveal one marker while suppressing another.

The classical vision candidate generator should therefore run a bank of presets over the same frame:

```text
same frame
-> preset_0 candidates
-> preset_1 candidates
-> preset_2 candidates
-> candidate merger
```

This is not per-marker tuning. Presets operate on the whole frame. The merger then combines candidates across presets.

Candidate evidence should include:

- `frame_id`
- `preset_id`
- `box`
- `score`
- `quality`
- optional `id_scores`

Merged candidates should include:

- best box
- supporting preset ids
- best preset id
- fused score
- fused id scores
- geometry gate result

Because real markers do not overlap, overlapping candidates from different presets usually represent the same marker and should be merged. Overlapping merged markers should be treated as an error condition.

## Training and Evaluation Loop

Model training should be treated as a teaching loop:

```text
Dataset = teacher with answer key
Model = student
Evaluator = grader
ErrorAnalyzer = coach
```

YOLO should first learn a single `stag` class. Its job is ROI recall, not ID recognition. ID recognition belongs to template matching and CNN classification.

Every training run should produce:

- metrics
- visual predictions
- missed detections
- false positives
- low-confidence detections
- size/blur/brightness bucket reports
- recommendations for the next dataset or training change

When scores are low, prefer targeted data and augmentation improvements over random hyperparameter search.
