"""Evaluate chronological splits without overwriting installed model artifacts."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.config import settings
from app.core.model_trainer import ModelTrainer


def synthetic():
    # Alternating horizontal motion encoded at two grid locations.
    rng = np.random.default_rng(42)
    windows = 80
    n = windows * 33
    data = rng.normal(0, .1, (n, 1024))
    vx = np.repeat(np.where(np.arange(windows) % 2, 1., -1.), 33)
    wave = np.sin(2 * np.pi * 100 * np.arange(n) / settings.SAMPLING_RATE)
    for col, direction in [(8, -1), (24, 1)]:
        for r in range(14, 19):
            for c in range(col-2, col+3):
                data[:, 32*r+c] += wave * (vx == direction)
    labels = pd.DataFrame(dict(vx=vx, vy=0., vx_pos_center_row=16, vx_pos_center_col=24,
                               vx_neg_center_row=16, vx_neg_center_col=8))
    return data, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="synthetic")
    args = parser.parse_args()
    print("Dataset:", args.dataset)
    with TemporaryDirectory() as tmp, patch.object(settings, "MODEL_DIR", Path(tmp)):
        trainer = ModelTrainer()
        if args.dataset == "synthetic":
            with patch("app.core.model_trainer.DataLoader.load_data", return_value=synthetic()):
                trainer.train(args.dataset)
        else:
            trainer.train(args.dataset)
