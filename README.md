# NeuroNav — Neural Signal Navigation

A hackathon research prototype for localizing neural activation hotspots and visualizing navigation guidance from multichannel electrophysiology recordings. It combines digital signal processing, statistical tracking and a browser-based compass interface.

**Status:** research prototype, not a clinically validated or medical navigation device.

## Technical highlights

- Configured for 1,024 channels on a 32 × 32 grid, sampled at 500 Hz.
- Stateful filtering in the 75–145 Hz high-gamma band, signal cleaning, rolling normalization and temporal smoothing.
- Peak-based hotspot localization with optional Kalman tracking; an experimental reinforcement-learning guidance component.
- Separate velocity-decoder training and temporal Gaussian mixture model experiments.
- FastAPI backend with REST and WebSocket interfaces; Next.js visualization with compass, heatmap and signal components.

## Architecture

```mermaid
flowchart TD
    A[Parquet neural recordings] --> B[Data cleaning]
    B --> C[Stateful high-gamma filtering]
    C --> D[Rolling power normalization and smoothing]
    D --> E[Peak localization]
    E --> F[Kalman tracking]
    F --> G[Experimental navigation guidance]
    G --> H[FastAPI / WebSocket]
    H -. Integration pending .-> I[Next.js visualization]
```

## Run locally

### Backend

Use Python 3.11 and create a virtual environment.

```bash
cd requirements
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py --host 127.0.0.1
```

API documentation: http://localhost:8000/docs. The backend advertises the WebSocket endpoint at `/ws/stream`.

### Data

The recordings are not bundled. Obtain data you are authorized to use and place it in the expected layout:

```text
requirements/data/
  medium/
    track2_data.parquet
    ground_truth.parquet
```

Additional difficulty directories follow the same layout. Ground truth is optional for loading, but required for supervised training and localization evaluation. See [configuration](requirements/app/config.py) and [data loader](requirements/app/utils/data_loader.py) for the expected sampling rate and file conventions.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000. The browser sends a start action to ws://localhost:8000/ws/stream. Set NEXT_PUBLIC_STREAM_URL or NEXT_PUBLIC_DIFFICULTY before starting Next.js to override the endpoint or medium dataset. The heatmap shows a Parquet replay. File format alone cannot establish whether the underlying signals were recorded or generated, so every `stream_started` and `frame` message carries a `source` field that is `recorded` or `synthetic` only when the dataset directory contains `provenance.json` with `{"source": "recorded"}` or `{"source": "synthetic"}`, and `unspecified` otherwise. The UI shows this label in the header and status panel. The X/Y indicators are guidance offsets, not decoded velocities. Set NEXT_PUBLIC_SIMULATE=true for explicitly labeled generated signals. Connection failures stop replay.

## Repository map

| Path | Purpose |
| --- | --- |
| [requirements/app/core/](requirements/app/core/) | Filters, cleaning, hotspot detection, tracking and model experiments |
| [requirements/app/api/](requirements/app/api/) | REST and WebSocket interfaces |
| [requirements/tests/](requirements/tests/) | Processor and API test modules |
| [frontend/](frontend/) | Next.js visualization and demonstration |

## Evaluation and limitations

The configured channel count and sampling rate describe the input configuration, not measured throughput. No validated localization accuracy or clinical performance is claimed.

From requirements/ install requirements.txt and pytest, pytest-asyncio and httpx. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q`. The local run passed 65 tests with 9 skipped (the skips need a dataset under requirements/data/). The standalone WebSocket probe requires a running server. Regression tests target the vectorized processor, actual tuning maps, causal filter state and isolation of filter state between sessions. Region object detection and the retired per-sample API are outside this coverage.

The WebSocket message format is defined once in [contracts/stream_contract.json](contracts/stream_contract.json). `requirements/tests/test_stream_contract.py` replays a stubbed dataset and validates every emitted message against it, and `npm test` in frontend/ checks that the frontend validator in `lib/streamContract.ts` matches the same file. In frontend/, `npm run typecheck`, `npm run lint` and `npm run build` are also available.

### Offline evaluation (synthetic data only)

Run `OPENBLAS_NUM_THREADS=1 python evaluate.py` from requirements/. It writes [requirements/results/evaluation_synthetic.json](requirements/results/evaluation_synthetic.json); two runs produced byte-identical files. The trainer uses a chronological 80/20 train/test split, estimates baseline power from settled rest windows of the calibration span (every sample at rest and the previous window at rest too, because the high-gamma filter rings for about one window after activity; at least two required), falls back to the first 2 s of training data when there are fewer, and records which in `baseline_source`. It then tunes threshold and smoothing on the final fifth of training and fits the velocity decoder on all training windows. The test uses 33-sample windows, labels at each window's first sample and a strict five-cell radius.

The fixtures are generated noise plus a 100 Hz sinusoid on a 5x5 patch whose location encodes the movement direction. They are not neural recordings, and these numbers say nothing about performance on real data. Five seeds (42-46), 16 held-out windows each:

| Fixture | Dwell (windows) | Pipeline hits | Raw max-power hit rate | Random-guess hit rate | Velocity RMSE vx / vy | Mean-predictor RMSE vx / vy |
| --- | --- | --- | --- | --- | --- | --- |
| alternating | 1 | 10/80 (12.5%) | 100% | 6.7% | 0.235 / 0.000 | 1.000 / 0.000 |
| alternating | 5 | 54/80 (67.5%) | 100% | 6.7% | 0.319 / 0.000 | 1.017 / 0.000 |
| four_direction | 1 | 72/80 (90.0%) | 100% | 6.7% | 0.238 / 0.245 | 0.707 / 0.707 |
| four_direction | 5 | 73/80 (91.2%) | 100% | 6.7% | 0.243 / 0.264 | 0.640 / 0.791 |
| alternating_rest | 1 | 37/40 (92.5%) | 100% | 6.7% | 0.252 / 0.000 | 0.707 / 0.000 |
| alternating_rest | 5 | 50/50 (100%) | 100% | 6.7% | 0.118 / 0.000 | 0.791 / 0.000 |
| four_direction_rest | 1 | 40/40 (100%) | 100% | 6.7% | 0.207 / 0.196 | 0.500 / 0.500 |
| four_direction_rest | 5 | 50/50 (100%) | 100% | 6.7% | 0.023 / 0.103 | 0.000 / 0.791 |

The `*_rest` fixtures put a rest block (no patch active, zero velocity) before every movement. Only rows with dwell 5 have settled rest windows, so only they use the rest baseline (20 windows); every other row falls back to the first 2 s. On the dwell-5 `four_direction_rest` fixture the held-out windows contain only vy movements, so its vx RMSE values are trivially 0.

Same rest fixtures and seeds, old first-2 s baseline vs rest baseline (hotspot hits, false positives per window):

| Fixture | Dwell | First 2 s | Rest baseline |
| --- | --- | --- | --- |
| alternating_rest | 5 | 39/50 (78.0%), 0.512 | 50/50 (100%), 0.375 |
| four_direction_rest | 5 | 47/50 (94.0%), 0.412 | 50/50 (100%), 0.375 |

The filtered, baseline-normalised peak detector does worse than taking the unfiltered maximum-power channel on every fixture. On the alternating fixture it is close to chance. Diagnosis on seed 42: the 2 s calibration segment contains task activity, so per-channel z-scoring gives the active patch a z of about +1 and the inactive one about -1, while noise-only channels, whose baseline standard deviation is tiny, reach single-channel z values of 4-7. Temporal smoothing then mixes in the previous window's opposite sign, and after spatial smoothing noise peaks often exceed the target patch. With labelled, settled rest available, a rest baseline brings the detector level with the raw max-power reference on these fixtures (table above); the original `alternating` and `four_direction` fixtures contain no rest, so they still use the first-2 s fallback and are unchanged. The detector also reports a peak on every rest window, because its threshold is relative to the current map (0.375-0.5 false positives per window on the rest fixtures); an absolute activation threshold would be needed to stay quiet at rest. The velocity decoder has lower RMSE than predicting the mean training velocity on every fixture. Use `python evaluate.py --dataset <name>` with an authorized dataset that has sample-aligned labels for a separate offline experiment. The replay processor uses rolling normalization and does not apply the offline decoder. No recorded-data score or clinical validation is available.

See [evaluation plan](docs/EVALUATION.md) for the experiments needed to establish reproducible performance.

## License

See [LICENSE](LICENSE).
