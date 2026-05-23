# Stag Recognition Roadmap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a high-FPS observable workbench for recognizing and tracking known STag markers through an under-display infrared camera path.

**Architecture:** Use a hybrid pipeline combining CCV/reacTIVision-style classical vision, YOLO ROI detection, CNN known-ID classification, template/topology matching, optical-flow tracking, Kalman fusion, and temporal voting. Every stage must expose realtime images, overlays, parameters, metrics, and failure reasons to the UI.

**Tech Stack:** Python/OpenCV for early research, browser HTML mockup for UI design, YOLO/CNN training in Python, ONNX/TensorRT or ONNX Runtime GPU for later RTX 4060 inference, multithreaded runtime design.

---

### Task 1: Add CCV Threshold Stage Specification

**Files:**
- Modify: `docs/architecture.md`
- Modify: `docs/runtime-pipeline.md`
- Create: `src/stag_yolo_cnn/ccv_threshold.py`
- Test: `tests/test_ccv_threshold.py`

- [ ] **Step 1: Define the stage API**

Create `src/stag_yolo_cnn/ccv_threshold.py`:

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CcvThresholdParams:
    threshold: int = 3
    tile_size: int = 15
    min_blob_size: int = 22
    max_blob_size: int = 807
    inverse: bool = False
    morph_open: int = 0
    morph_close: int = 0
```

- [ ] **Step 2: Add a minimal test**

Create `tests/test_ccv_threshold.py`:

```python
from stag_yolo_cnn.ccv_threshold import CcvThresholdParams


def test_default_ccv_threshold_params_match_initial_ui_values():
    params = CcvThresholdParams()

    assert params.threshold == 3
    assert params.tile_size == 15
    assert params.min_blob_size == 22
    assert params.max_blob_size == 807
    assert params.inverse is False
```

- [ ] **Step 3: Run the test**

Run:

```bash
$env:PYTHONPATH="E:\codexbase\stag-yolo-cnn\src"; python -m pytest tests/test_ccv_threshold.py -v
```

Expected:

```text
1 passed
```

### Task 2: Add Template Matching Specification

**Files:**
- Create: `src/stag_yolo_cnn/template_matcher.py`
- Test: `tests/test_template_matcher.py`

- [ ] **Step 1: Define top-k result types**

Create `src/stag_yolo_cnn/template_matcher.py`:

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TemplateScore:
    marker_id: str
    score: float


@dataclass(frozen=True)
class TemplateMatchResult:
    scores: tuple[TemplateScore, ...]

    @property
    def best(self) -> TemplateScore | None:
        return self.scores[0] if self.scores else None

    @property
    def margin(self) -> float:
        if len(self.scores) < 2:
            return 0.0
        return self.scores[0].score - self.scores[1].score
```

- [ ] **Step 2: Add ranking test**

Create `tests/test_template_matcher.py`:

```python
from stag_yolo_cnn.template_matcher import TemplateMatchResult, TemplateScore


def test_template_match_result_reports_best_and_margin():
    result = TemplateMatchResult(
        scores=(
            TemplateScore(marker_id="027", score=0.82),
            TemplateScore(marker_id="031", score=0.74),
        )
    )

    assert result.best == TemplateScore(marker_id="027", score=0.82)
    assert round(result.margin, 2) == 0.08
```

- [ ] **Step 3: Run the test**

Run:

```bash
$env:PYTHONPATH="E:\codexbase\stag-yolo-cnn\src"; python -m pytest tests/test_template_matcher.py -v
```

Expected:

```text
1 passed
```

### Task 3: Add Tracker State Specification

**Files:**
- Create: `src/stag_yolo_cnn/tracking.py`
- Test: `tests/test_tracking.py`

- [ ] **Step 1: Define track state enum and transition helper**

Create `src/stag_yolo_cnn/tracking.py`:

```python
from __future__ import annotations

from enum import Enum


class TrackState(str, Enum):
    UNCONFIRMED = "unconfirmed"
    CONFIRMED = "confirmed"
    TRACKING = "tracking"
    LOST_SHORT = "lost_short"
    LOST_FINAL = "lost_final"


def next_state(current: TrackState, seen: bool, missed_frames: int, max_short_lost: int) -> TrackState:
    if seen and current == TrackState.UNCONFIRMED:
        return TrackState.CONFIRMED
    if seen:
        return TrackState.TRACKING
    if missed_frames <= max_short_lost:
        return TrackState.LOST_SHORT
    return TrackState.LOST_FINAL
```

- [ ] **Step 2: Add transition tests**

Create `tests/test_tracking.py`:

```python
from stag_yolo_cnn.tracking import TrackState, next_state


def test_seen_unconfirmed_track_becomes_confirmed():
    assert next_state(TrackState.UNCONFIRMED, seen=True, missed_frames=0, max_short_lost=10) == TrackState.CONFIRMED


def test_missing_track_stays_short_lost_until_limit():
    assert next_state(TrackState.TRACKING, seen=False, missed_frames=5, max_short_lost=10) == TrackState.LOST_SHORT


def test_missing_track_becomes_final_lost_after_limit():
    assert next_state(TrackState.TRACKING, seen=False, missed_frames=11, max_short_lost=10) == TrackState.LOST_FINAL
```

- [ ] **Step 3: Run the test**

Run:

```bash
$env:PYTHONPATH="E:\codexbase\stag-yolo-cnn\src"; python -m pytest tests/test_tracking.py -v
```

Expected:

```text
3 passed
```

### Task 3.5: Add Candidate Geometry Gates

**Files:**
- Create: `src/stag_yolo_cnn/geometry_gates.py`
- Test: `tests/test_geometry_gates.py`

- [ ] **Step 1: Define candidate gate configuration**

Create `src/stag_yolo_cnn/geometry_gates.py`:

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    width: float
    height: float

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True)
class CandidateGateConfig:
    min_width: float = 100.0
    min_height: float = 100.0
    max_width: float = 10000.0
    max_height: float = 10000.0
    max_allowed_iou: float = 0.0


def passes_size_gate(box: Box, config: CandidateGateConfig) -> bool:
    return (
        config.min_width <= box.width <= config.max_width
        and config.min_height <= box.height <= config.max_height
    )


def iou(a: Box, b: Box) -> float:
    left = max(a.x, b.x)
    top = max(a.y, b.y)
    right = min(a.x + a.width, b.x + b.width)
    bottom = min(a.y + a.height, b.y + b.height)
    overlap_width = max(0.0, right - left)
    overlap_height = max(0.0, bottom - top)
    overlap = overlap_width * overlap_height
    union = a.area + b.area - overlap
    if union <= 0.0:
        return 0.0
    return overlap / union
```

- [ ] **Step 2: Add geometry gate tests**

Create `tests/test_geometry_gates.py`:

```python
from stag_yolo_cnn.geometry_gates import Box, CandidateGateConfig, iou, passes_size_gate


def test_rejects_box_smaller_than_default_marker_size():
    config = CandidateGateConfig()

    assert passes_size_gate(Box(x=0, y=0, width=99, height=100), config) is False
    assert passes_size_gate(Box(x=0, y=0, width=100, height=99), config) is False


def test_accepts_box_at_default_minimum_marker_size():
    config = CandidateGateConfig()

    assert passes_size_gate(Box(x=0, y=0, width=100, height=100), config) is True


def test_iou_reports_overlap_for_invalid_overlapping_markers():
    a = Box(x=0, y=0, width=100, height=100)
    b = Box(x=50, y=50, width=100, height=100)

    assert round(iou(a, b), 2) == 0.14
```

- [ ] **Step 3: Run geometry gate tests**

Run:

```bash
$env:PYTHONPATH="E:\codexbase\stag-yolo-cnn\src"; python -m pytest tests/test_geometry_gates.py -v
```

Expected:

```text
3 passed
```

### Task 3.6: Add Frame-Level Parameter Bank Types

**Files:**
- Create: `src/stag_yolo_cnn/parameter_bank.py`
- Test: `tests/test_parameter_bank.py`

- [ ] **Step 1: Define preset and candidate evidence types**

Create `src/stag_yolo_cnn/parameter_bank.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field

from stag_yolo_cnn.geometry_gates import Box


@dataclass(frozen=True)
class ParameterPreset:
    preset_id: str
    threshold: int
    tile_size: int
    inverse: bool = False


@dataclass(frozen=True)
class CandidateEvidence:
    frame_id: int
    preset_id: str
    box: Box
    score: float
    quality: float
    id_scores: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class MergedCandidate:
    frame_id: int
    box: Box
    supporting_presets: tuple[str, ...]
    best_preset_id: str
    fused_score: float
    id_scores: dict[str, float]
```

- [ ] **Step 2: Add evidence type tests**

Create `tests/test_parameter_bank.py`:

```python
from stag_yolo_cnn.geometry_gates import Box
from stag_yolo_cnn.parameter_bank import CandidateEvidence, MergedCandidate, ParameterPreset


def test_parameter_preset_identifies_a_whole_frame_processing_setting():
    preset = ParameterPreset(preset_id="ccv_thr3_tile15", threshold=3, tile_size=15)

    assert preset.preset_id == "ccv_thr3_tile15"
    assert preset.threshold == 3
    assert preset.tile_size == 15


def test_candidate_evidence_records_which_preset_found_it():
    evidence = CandidateEvidence(
        frame_id=42,
        preset_id="ccv_thr3_tile15",
        box=Box(x=10, y=20, width=120, height=120),
        score=0.8,
        quality=0.7,
        id_scores={"027": 0.82},
    )

    assert evidence.frame_id == 42
    assert evidence.preset_id == "ccv_thr3_tile15"
    assert evidence.id_scores["027"] == 0.82


def test_merged_candidate_keeps_supporting_presets_and_best_preset():
    merged = MergedCandidate(
        frame_id=42,
        box=Box(x=10, y=20, width=122, height=121),
        supporting_presets=("ccv_thr3_tile15", "ccv_thr8_tile15"),
        best_preset_id="ccv_thr3_tile15",
        fused_score=0.86,
        id_scores={"027": 0.86, "031": 0.72},
    )

    assert merged.supporting_presets == ("ccv_thr3_tile15", "ccv_thr8_tile15")
    assert merged.best_preset_id == "ccv_thr3_tile15"
    assert merged.id_scores["027"] == 0.86
```

- [ ] **Step 3: Run parameter bank tests**

Run:

```bash
$env:PYTHONPATH="E:\codexbase\stag-yolo-cnn\src"; python -m pytest tests/test_parameter_bank.py -v
```

Expected:

```text
3 passed
```

### Task 3.7: Add Candidate Merger Behavior

**Files:**
- Modify: `src/stag_yolo_cnn/parameter_bank.py`
- Test: `tests/test_parameter_bank.py`

- [ ] **Step 1: Add a simple merger function**

Append to `src/stag_yolo_cnn/parameter_bank.py`:

```python
from stag_yolo_cnn.geometry_gates import iou


def merge_overlapping_evidence(evidence: list[CandidateEvidence], min_iou_to_merge: float = 0.2) -> list[MergedCandidate]:
    merged: list[MergedCandidate] = []
    used: set[int] = set()

    for index, item in enumerate(evidence):
        if index in used:
            continue

        group = [item]
        used.add(index)

        for other_index, other in enumerate(evidence):
            if other_index in used:
                continue
            if iou(item.box, other.box) >= min_iou_to_merge:
                group.append(other)
                used.add(other_index)

        best = max(group, key=lambda candidate: candidate.score)
        fused_id_scores: dict[str, float] = {}
        for candidate in group:
            for marker_id, score in candidate.id_scores.items():
                fused_id_scores[marker_id] = max(fused_id_scores.get(marker_id, 0.0), score)

        merged.append(
            MergedCandidate(
                frame_id=best.frame_id,
                box=best.box,
                supporting_presets=tuple(candidate.preset_id for candidate in group),
                best_preset_id=best.preset_id,
                fused_score=max(candidate.score for candidate in group),
                id_scores=fused_id_scores,
            )
        )

    return merged
```

- [ ] **Step 2: Add merger tests**

Append to `tests/test_parameter_bank.py`:

```python
from stag_yolo_cnn.parameter_bank import merge_overlapping_evidence


def test_merger_combines_overlapping_evidence_from_different_presets():
    evidence = [
        CandidateEvidence(
            frame_id=1,
            preset_id="preset_a",
            box=Box(x=0, y=0, width=120, height=120),
            score=0.7,
            quality=0.6,
            id_scores={"027": 0.7},
        ),
        CandidateEvidence(
            frame_id=1,
            preset_id="preset_b",
            box=Box(x=10, y=10, width=120, height=120),
            score=0.9,
            quality=0.8,
            id_scores={"027": 0.9},
        ),
    ]

    merged = merge_overlapping_evidence(evidence, min_iou_to_merge=0.2)

    assert len(merged) == 1
    assert merged[0].best_preset_id == "preset_b"
    assert merged[0].supporting_presets == ("preset_a", "preset_b")
    assert merged[0].id_scores["027"] == 0.9


def test_merger_keeps_non_overlapping_evidence_separate():
    evidence = [
        CandidateEvidence(
            frame_id=1,
            preset_id="preset_a",
            box=Box(x=0, y=0, width=120, height=120),
            score=0.7,
            quality=0.6,
        ),
        CandidateEvidence(
            frame_id=1,
            preset_id="preset_b",
            box=Box(x=300, y=300, width=120, height=120),
            score=0.8,
            quality=0.7,
        ),
    ]

    merged = merge_overlapping_evidence(evidence, min_iou_to_merge=0.2)

    assert len(merged) == 2
```

- [ ] **Step 3: Run parameter bank tests**

Run:

```bash
$env:PYTHONPATH="E:\codexbase\stag-yolo-cnn\src"; python -m pytest tests/test_parameter_bank.py -v
```

Expected:

```text
5 passed
```

### Task 4: Extend UI Mockup with CCV Stage

**Files:**
- Modify: `ui/stag-pipeline-ui-mockup.html`

- [ ] **Step 1: Add a `CCV Threshold` stage after `LCD Background Fix`**

Add a new stage with 16:9 viewport, enable toggle, enlarge button, and HUD parameters:

```html
<section class="stage">
  <div class="stage-head">
    <span class="stage-title"><button class="stage-toggle" data-stage-toggle>✓</button><b>CCV Threshold</b></span>
    <span class="stage-actions"><span>tile 15</span><button class="enlarge" data-enlarge title="Enlarge">⛶</button></span>
  </div>
  <div class="viewport ccv">
    <div class="box"></div>
    <div class="hud">
      <div class="hud-row"><span class="hud-name">threshold</span><button data-param="ccvThreshold" data-delta="-1">−</button><span class="hud-value" id="ccvThresholdValue">3</span><button data-param="ccvThreshold" data-delta="1">+</button></div>
      <div class="hud-row"><span class="hud-name">tileSize</span><button data-param="ccvTile" data-delta="-1">−</button><span class="hud-value" id="ccvTileValue">15</span><button data-param="ccvTile" data-delta="1">+</button></div>
    </div>
  </div>
  <div class="stage-foot"><span>binary topology</span><span>candidate view</span></div>
</section>
```

- [ ] **Step 2: Add CSS for `.viewport.ccv`**

Add:

```css
.viewport.ccv {
  background:
    radial-gradient(circle at 55% 48%, #fff 0 7%, #000 8% 18%, #fff 19% 25%, #000 26% 34%, transparent 35%),
    repeating-linear-gradient(90deg, #fff 0 28px, #000 28px 40px, #fff 40px 62px);
  filter: contrast(2.2);
}
```

- [ ] **Step 3: Add state values and render updates**

Add to `state`:

```javascript
ccvThreshold: 3,
ccvTile: 15,
```

Add to `render()`:

```javascript
state.ccvThreshold = clamp(Math.round(state.ccvThreshold), 0, 64);
state.ccvTile = clamp(Math.round(state.ccvTile), 2, 64);
document.getElementById("ccvThresholdValue").textContent = state.ccvThreshold;
document.getElementById("ccvTileValue").textContent = state.ccvTile;
```

- [ ] **Step 4: Verify the page**

Run:

```powershell
Invoke-WebRequest -Uri "http://127.0.0.1:8766/ui/stag-pipeline-ui-mockup.html" -UseBasicParsing
```

Expected:

```text
StatusCode: 200
```

### Task 5: Commit Initial Roadmap Work

**Files:**
- Add all files created so far.

- [ ] **Step 1: Check status**

Run:

```bash
git status --short
```

Expected: files listed as untracked or modified.

- [ ] **Step 2: Commit**

Run:

```bash
git add .gitignore README.md docs src tests tools ui
git commit -m "docs: define stag recognition roadmap"
```

Expected: initial commit created.

### Task 6: Add Dataset Split Manifest Types

**Files:**
- Create: `src/stag_yolo_cnn/dataset_manifest.py`
- Test: `tests/test_dataset_manifest.py`

- [ ] **Step 1: Define dataset split and sample metadata**

Create `src/stag_yolo_cnn/dataset_manifest.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class DatasetSplit(str, Enum):
    TRAIN = "train"
    VAL = "val"
    STRESS = "stress"
    VIDEO = "video"


@dataclass(frozen=True)
class ImageSample:
    image_path: str
    split: DatasetSplit
    scene_id: str
    tags: tuple[str, ...] = field(default_factory=tuple)
```

- [ ] **Step 2: Add dataset manifest tests**

Create `tests/test_dataset_manifest.py`:

```python
from stag_yolo_cnn.dataset_manifest import DatasetSplit, ImageSample


def test_image_sample_records_split_and_scene_group():
    sample = ImageSample(
        image_path="data/images/frame_001.png",
        split=DatasetSplit.STRESS,
        scene_id="video_2026_05_23_low_contrast",
        tags=("low_contrast", "small_marker"),
    )

    assert sample.split == DatasetSplit.STRESS
    assert sample.scene_id == "video_2026_05_23_low_contrast"
    assert "small_marker" in sample.tags
```

- [ ] **Step 3: Run dataset manifest tests**

Run:

```bash
$env:PYTHONPATH="E:\codexbase\stag-yolo-cnn\src"; python -m pytest tests/test_dataset_manifest.py -v
```

Expected:

```text
1 passed
```

### Task 7: Add YOLO Evaluation Report Types

**Files:**
- Create: `src/stag_yolo_cnn/evaluation.py`
- Test: `tests/test_evaluation.py`

- [ ] **Step 1: Define detection metrics and recommendation model**

Create `src/stag_yolo_cnn/evaluation.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DetectionMetrics:
    precision: float
    recall: float
    map50: float
    map50_95: float
    false_positives_per_frame: float
    false_negatives_per_frame: float


@dataclass(frozen=True)
class BucketMetric:
    name: str
    recall: float
    sample_count: int


@dataclass(frozen=True)
class EvaluationReport:
    run_id: str
    metrics: DetectionMetrics
    buckets: tuple[BucketMetric, ...] = field(default_factory=tuple)
    recommendations: tuple[str, ...] = field(default_factory=tuple)
```

- [ ] **Step 2: Add evaluation report tests**

Create `tests/test_evaluation.py`:

```python
from stag_yolo_cnn.evaluation import BucketMetric, DetectionMetrics, EvaluationReport


def test_evaluation_report_keeps_metrics_buckets_and_recommendations():
    report = EvaluationReport(
        run_id="yolo_001",
        metrics=DetectionMetrics(
            precision=0.91,
            recall=0.87,
            map50=0.9,
            map50_95=0.62,
            false_positives_per_frame=1.2,
            false_negatives_per_frame=0.8,
        ),
        buckets=(BucketMetric(name="100-130px", recall=0.71, sample_count=120),),
        recommendations=("Add more 100-130px marker samples.",),
    )

    assert report.run_id == "yolo_001"
    assert report.metrics.recall == 0.87
    assert report.buckets[0].name == "100-130px"
    assert report.recommendations == ("Add more 100-130px marker samples.",)
```

- [ ] **Step 3: Run evaluation tests**

Run:

```bash
$env:PYTHONPATH="E:\codexbase\stag-yolo-cnn\src"; python -m pytest tests/test_evaluation.py -v
```

Expected:

```text
1 passed
```

### Task 8: Add Rule-Based Training Recommendations

**Files:**
- Modify: `src/stag_yolo_cnn/evaluation.py`
- Test: `tests/test_evaluation.py`

- [ ] **Step 1: Add recommendation helper**

Append to `src/stag_yolo_cnn/evaluation.py`:

```python
def recommend_next_steps(report: EvaluationReport) -> tuple[str, ...]:
    recommendations: list[str] = []

    if report.metrics.recall < 0.95:
        recommendations.append("Increase recall before tuning precision; inspect missed detections.")

    for bucket in report.buckets:
        if bucket.name == "100-130px" and bucket.recall < 0.90:
            recommendations.append("Add more 100-130px marker samples and compare a larger YOLO input size.")
        if bucket.name == "low_contrast" and bucket.recall < 0.85:
            recommendations.append("Add low-contrast samples and brightness/gamma/contrast augmentation.")
        if bucket.name == "motion_blur" and bucket.recall < 0.85:
            recommendations.append("Add real and synthetic motion-blur samples.")

    return tuple(recommendations)
```

- [ ] **Step 2: Add recommendation tests**

Append to `tests/test_evaluation.py`:

```python
from stag_yolo_cnn.evaluation import recommend_next_steps


def test_recommendations_prioritize_small_marker_and_low_contrast_failures():
    report = EvaluationReport(
        run_id="yolo_002",
        metrics=DetectionMetrics(
            precision=0.93,
            recall=0.82,
            map50=0.88,
            map50_95=0.6,
            false_positives_per_frame=1.0,
            false_negatives_per_frame=1.5,
        ),
        buckets=(
            BucketMetric(name="100-130px", recall=0.71, sample_count=80),
            BucketMetric(name="low_contrast", recall=0.64, sample_count=60),
        ),
    )

    recommendations = recommend_next_steps(report)

    assert "Increase recall before tuning precision; inspect missed detections." in recommendations
    assert "Add more 100-130px marker samples and compare a larger YOLO input size." in recommendations
    assert "Add low-contrast samples and brightness/gamma/contrast augmentation." in recommendations
```

- [ ] **Step 3: Run evaluation tests**

Run:

```bash
$env:PYTHONPATH="E:\codexbase\stag-yolo-cnn\src"; python -m pytest tests/test_evaluation.py -v
```

Expected:

```text
2 passed
```
