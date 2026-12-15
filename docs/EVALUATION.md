# NeuroNav evaluation plan

Status: proposed experiments; no results are reported here.

## Dataset and reproducibility

Record dataset provenance, usage permissions, channel layout, sampling rate and recording identifiers. Keep entire sessions (or participants when available) separate across train, validation and test sets. Fit normalization and tune parameters on training/validation data only. Reset stateful filters and trackers between recordings.

## Experiments

| Experiment | Baseline | Comparison | Metrics |
| --- | --- | --- | --- |
| Hotspot localization | Raw maximum-power channel | Filtered peak; peak + Kalman | Mean/median grid distance, detection recall, false positives |
| Tracking stability | Independent peaks | Kalman tracking; integrated GMM if implemented | Frame-to-frame jitter, localization error, recovery after missing signals |
| Velocity decoding | Constant or simple linear prediction | Existing regularized decoder | MAE, RMSE, held-out correlation |
| Streaming | Offline processing | Recorded-data replay via WebSocket | p50/p95 processing latency, frames per second, dropped frames |

Define ground-truth matching tolerance and negative windows before evaluating. Report per-recording results, sample counts, hardware, dependency versions, random seeds and failure cases. Report synthetic/demo data separately from real recordings.

## Implementation checklist

- [ ] Replace forced baseline statistics with training-only calibration.
- [ ] Restore parameter optimization and evaluate on a separate validation set.
- [ ] Confirm that experimental trackers are actually integrated before comparing them.
- [ ] Align the frontend WebSocket endpoint and message schema with the backend.
- [ ] Run existing test modules and document commands and results.
- [ ] Save benchmark outputs and reproduce them from a clean checkout.

This is a research prototype, not a clinical validation protocol.
