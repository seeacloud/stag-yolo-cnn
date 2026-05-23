# UX Notes

The UI is a realtime pipeline workbench.

Primary interaction:

- Operators look at a stage output.
- They adjust that same stage's parameters in an overlay HUD.
- Downstream stages update immediately.

Important views:

- Stage grid
- Per-stage HUD controls
- Top-k ID ranking
- Warped ROI
- Optical-flow inlier/outlier overlay
- Kalman prediction vs observation vs fused output
- Final track decision and rejection reason

The interface should favor fast mouse operation. Numeric parameters use `- / +` steppers, with optional keyboard modifiers later for fine/coarse adjustment.

