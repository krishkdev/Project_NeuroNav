"""Reproducible offline evaluation of hotspot localization and velocity decoding.

Uses ModelTrainer's chronological protocol: first 80% of samples for training
(baseline from labelled rest windows in its first 80%, or its first 2 s when
there are fewer than two; threshold/smoothing tuned on its last fifth,
decoder fit on all of it), last 20% held out for testing. Model artifacts are
written to a temporary directory, never to models/.

Synthetic fixtures are generated here from fixed seeds. They are NOT neural
recordings and results on them say nothing about performance on real data.

    python evaluate.py                       # synthetic suite -> results/evaluation_synthetic.json
    python evaluate.py --dataset medium      # a Parquet dataset under data/ (needs sample-aligned labels)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.config import settings
from app.core.model_trainer import ModelTrainer
from app.utils.data_loader import DataLoader

WINDOW = 33          # ModelTrainer default window (samples)
RADIUS = 5.0         # hit if detected peak is strictly closer than this (grid cells)
CENTERS = {          # hotspot centre for each movement direction
    "vx_pos": (16, 24), "vx_neg": (16, 8), "vy_pos": (24, 16), "vy_neg": (8, 16),
}
DIRECTIONS = {"vx_pos": (1., 0.), "vx_neg": (-1., 0.), "vy_pos": (0., 1.), "vy_neg": (0., -1.)}


def synthetic(seed=42, windows=80, dwell=1, fixture="alternating"):
    """Gaussian noise (sd 0.1) on 1024 channels plus a 100 Hz, amplitude-1 sine on
    a 5x5 patch whose location encodes the movement direction. The direction
    changes every `dwell` windows: alternating cycles vx_neg/vx_pos; four_direction
    cycles vx_pos, vx_neg, vy_pos, vy_neg. The *_rest variants put a rest block
    (no patch active, vx = vy = 0) before every movement, like an inter-trial
    interval. seed=42, dwell=1, alternating is the fixture from the original
    evaluate.py."""
    order = {"alternating": ["vx_neg", "vx_pos"],
             "four_direction": ["vx_pos", "vx_neg", "vy_pos", "vy_neg"],
             "alternating_rest": ["rest", "vx_neg", "rest", "vx_pos"],
             "four_direction_rest": ["rest", "vx_pos", "rest", "vx_neg", "rest", "vy_pos", "rest", "vy_neg"],
             }[fixture]
    rng = np.random.default_rng(seed)
    n = windows * WINDOW
    data = rng.normal(0, .1, (n, 1024))
    labels_per_window = [order[(w // dwell) % len(order)] for w in range(windows)]
    direction = np.repeat(labels_per_window, WINDOW)
    wave = np.sin(2 * np.pi * 100 * np.arange(n) / settings.SAMPLING_RATE)
    for name in dict.fromkeys(order):
        if name == "rest":
            continue
        r0, c0 = CENTERS[name]
        active = direction == name
        for r in range(r0 - 2, r0 + 3):
            for c in range(c0 - 2, c0 + 3):
                data[:, 32 * r + c] += wave * active
    still = (0., 0.)
    vx = np.array([DIRECTIONS.get(d, still)[0] for d in direction])
    vy = np.array([DIRECTIONS.get(d, still)[1] for d in direction])
    cols = {"vx": vx, "vy": vy}
    for name, (r, c) in CENTERS.items():
        cols[f"{name}_center_row"], cols[f"{name}_center_col"] = r, c
    return data, pd.DataFrame(cols)


def reference_localization(test, labels, trainer):
    """Two references on the same held-out windows: the unfiltered maximum-power
    channel (no baseline, no smoothing) and uniform random guessing."""
    hits = targets = 0
    chance = []
    rows, cols = np.mgrid[0:32, 0:32]
    for i in range(0, len(test) - WINDOW + 1, WINDOW):
        target = trainer.extract_ground_truth_pos(labels.iloc[i])
        if target is None:
            continue
        targets += 1
        r, c = np.unravel_index(np.argmax(np.mean(test[i:i + WINDOW] ** 2, axis=0)), (32, 32))
        hits += np.hypot(r - target[0], c - target[1]) < RADIUS
        chance.append(np.mean(np.hypot(rows - target[0], cols - target[1]) < RADIUS))
    return {"raw_max_power_hit_rate": hits / max(1, targets),
            "uniform_random_hit_rate": float(np.mean(chance)) if chance else None}


def run(data, labels):
    trainer = ModelTrainer(window_size=WINDOW)
    with TemporaryDirectory() as tmp, patch.object(settings, "MODEL_DIR", Path(tmp)), \
            patch("app.core.model_trainer.DataLoader.load_data", return_value=(data, labels)):
        trainer.train("evaluation")
    split = int(len(data) * trainer.train_ratio)
    metrics = dict(trainer.metrics)
    metrics.update(reference_localization(data[split:], labels.iloc[split:], trainer))
    return metrics


def git_revision():
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True).stdout.strip())
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def summarize(runs):
    keys = ["hit_rate", "raw_max_power_hit_rate", "uniform_random_hit_rate", "false_positives_per_window"]
    out = {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
           for k in keys}
    for k in ["velocity_rmse", "velocity_rmse_train_mean_baseline"]:
        out[k] = {"mean_vx_vy": np.mean([r[k] for r in runs], axis=0).tolist()}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="synthetic")
    parser.add_argument("--fixtures", default="alternating,four_direction,alternating_rest,four_direction_rest")
    parser.add_argument("--dwells", default="1,5", help="windows per direction")
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--windows", type=int, default=80)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")  # trainer prints emoji; cp1252 consoles crash otherwise

    protocol = {
        "split": "chronological: first 80% train (baseline = rest windows of its first 80%, else first 2 s; tuning = last fifth), last 20% test",
        "window_samples": WINDOW, "sampling_rate_hz": settings.SAMPLING_RATE,
        "hit_definition": f"detected peak strictly within {RADIUS} grid cells of labelled centre at window's first sample",
    }
    if args.dataset == "synthetic":
        report = {"data": "SYNTHETIC fixture generated by evaluate.py; not neural recordings",
                  "protocol": protocol, "configurations": []}
        for fixture in args.fixtures.split(","):
            for dwell in map(int, args.dwells.split(",")):
                runs = []
                for seed in map(int, args.seeds.split(",")):
                    metrics = run(*synthetic(seed, args.windows, dwell, fixture))
                    runs.append(dict(seed=seed, **metrics))
                report["configurations"].append(dict(fixture=fixture, dwell_windows=dwell,
                                                     windows=args.windows, summary=summarize(runs), runs=runs))
        out = args.out or Path("results/evaluation_synthetic.json")
    else:
        data, labels = DataLoader.load_data(args.dataset, use_cache=False)
        report = {"data": f"dataset '{args.dataset}', declared source: {DataLoader.get_provenance(args.dataset)}",
                  "protocol": protocol, "runs": [run(data, labels)]}
        out = args.out or Path(f"results/evaluation_{args.dataset}.json")
    report["git_revision"] = git_revision()
    report["versions"] = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
