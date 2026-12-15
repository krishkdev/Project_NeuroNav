"""Detector baseline must come from labelled rest, not from task activity."""
import numpy as np
import pandas as pd
import pytest

from app.core.model_trainer import ModelTrainer
from evaluate import CENTERS, WINDOW, synthetic


def _patch_channels(name):
    r0, c0 = CENTERS[name]
    return [32 * r + c for r in range(r0 - 2, r0 + 3) for c in range(c0 - 2, c0 + 3)]


def test_rest_mask_skips_movement_filter_ringing_and_warmup():
    trainer = ModelTrainer(window_size=4)
    vx = np.zeros(24)
    vx[9] = 1.0                      # one moving sample in window 2
    vx[12:16] = -1.0                 # window 3 fully moving
    labels = pd.DataFrame({"vx": vx, "vy": np.zeros(24)})
    # 0: warm-up; 1: rest; 2, 3: movement; 4: rest but filter still ringing; 5: rest
    assert trainer.rest_windows(labels, 6).tolist() == [False, True, False, False, False, True]


def test_baseline_uses_rest_windows_not_task_activity():
    data, labels = synthetic(seed=42, windows=80, dwell=5, fixture="alternating_rest")
    trainer = ModelTrainer(window_size=WINDOW)
    mean, std = trainer.compute_baseline_statistics(data, labels=labels)
    assert trainer.baseline_source.startswith("rest")
    active = _patch_channels("vx_pos") + _patch_channels("vx_neg")
    noise = np.setdiff1d(np.arange(1024), active)
    # Calibrating on activity inflates the active patch's mean power far above
    # noise-only channels; a rest baseline keeps them comparable.
    assert mean[active].mean() < 2 * mean[noise].mean()
    assert np.all(std > 0)


def test_falls_back_to_first_seconds_without_rest():
    data, labels = synthetic(seed=42, windows=80, dwell=1, fixture="alternating")
    trainer = ModelTrainer(window_size=WINDOW)
    with_labels = trainer.compute_baseline_statistics(data, labels=labels)
    assert trainer.baseline_source.startswith("first 2 s (fallback")
    without = trainer.compute_baseline_statistics(data)
    assert trainer.baseline_source == "first 2 s"
    np.testing.assert_array_equal(with_labels[0], without[0])
    np.testing.assert_array_equal(with_labels[1], without[1])


def test_too_little_data_still_raises():
    trainer = ModelTrainer(window_size=WINDOW)
    with pytest.raises(ValueError):
        trainer.compute_baseline_statistics(np.zeros((WINDOW, 1024)))
