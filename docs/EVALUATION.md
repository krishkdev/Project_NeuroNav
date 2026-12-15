# NeuroNav evaluation plan

Status: proposed experiments. Synthetic-fixture results only are in requirements/results/evaluation_synthetic.json and the README; no recorded-data results exist.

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

- [x] Replace forced baseline statistics with training-only calibration.
- [x] Calibrate the detector baseline on settled, labelled rest windows (first-2 s fallback without them).
- [ ] Stop the detector reporting a peak on rest windows (needs an absolute activation threshold).
- [x] Restore parameter optimization and evaluate on a separate validation set (small grid over threshold and smoothing).
- [ ] Confirm that experimental trackers are actually integrated before comparing them.
- [x] Align the frontend WebSocket endpoint and message schema with the backend (contracts/stream_contract.json).
- [x] Run existing test modules and document commands and results.
- [ ] Save benchmark outputs and reproduce them from a clean checkout (done for synthetic fixtures; recorded data pending).

This is a research prototype, not a clinical validation protocol.
