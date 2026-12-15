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

Open http://localhost:3000. The current frontend hook intentionally connects to a demo-mode placeholder endpoint and falls back to simulated signals. The visualization is therefore a demo, not evidence of an integrated live neural stream.

## Repository map

| Path | Purpose |
| --- | --- |
| [requirements/app/core/](requirements/app/core/) | Filters, cleaning, hotspot detection, tracking and model experiments |
| [requirements/app/api/](requirements/app/api/) | REST and WebSocket interfaces |
| [requirements/tests/](requirements/tests/) | Processor and API test modules |
| [frontend/](frontend/) | Next.js visualization and demonstration |

## Evaluation and limitations

The configured channel count and sampling rate describe the input configuration, not measured throughput. No validated localization accuracy or clinical performance is claimed.

Known prototype limitations include forced baseline statistics and skipped parameter optimization in the trainer, experimental GMM tracking not connected to the default processing path, and the frontend demo fallback. Test modules exist; passing results have not been established here.

See [evaluation plan](docs/EVALUATION.md) for the experiments needed to establish reproducible performance.

## License

See [LICENSE](LICENSE).
