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

From requirements/ install requirements.txt and pytest, pytest-asyncio and httpx. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q`. The local run passed 53 tests with 9 skipped.

The WebSocket message format is defined once in [contracts/stream_contract.json](contracts/stream_contract.json). `requirements/tests/test_stream_contract.py` replays a stubbed dataset and validates every emitted message against it, and `npm test` in frontend/ checks that the frontend validator in `lib/streamContract.ts` matches the same file. In frontend/, `npm run typecheck`, `npm run lint` and `npm run build` are also available. The standalone WebSocket probe requires a running server. Regression tests now target the vectorized processor, actual tuning maps and causal filter state. Region object detection and the retired per-sample API are outside this coverage.

Run `OPENBLAS_NUM_THREADS=1 python evaluate.py` for a seed-42 synthetic smoke test. Two runs produced identical metrics. The trainer uses chronological 80/20 train/test splits, estimates baseline power on the initial training segment and tunes threshold and smoothing on the final fifth of training. The decoder fits all training windows. The test uses 33-sample windows, first-sample labels and a strict five-cell radius.

| Synthetic held-out result | Value |
| --- | --- |
| Hits | 3 of 16 windows (18.75%) |
| Mean detected peak distance | 16.34 grid cells |
| Horizontal velocity RMSE | 0.2693 fixture units |
| Vertical velocity RMSE | 0 (constant zero target, uninformative) |

This deliberately simple alternating horizontal fixture exposes poor localization. Use `python evaluate.py --dataset medium` with authorized, sample-aligned labels for a separate offline experiment. The replay processor uses rolling normalization and does not apply the offline decoder. No recorded-data score or clinical validation is available.

See [evaluation plan](docs/EVALUATION.md) for the experiments needed to establish reproducible performance.

## License

See [LICENSE](LICENSE).
