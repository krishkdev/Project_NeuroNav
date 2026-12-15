"""
Model training and calibration.
Chronological calibration and held-out evaluation.
"""
import numpy as np
from scipy import optimize, stats  # <--- Added 'stats' here
from scipy.ndimage import gaussian_filter
from typing import Tuple, List, Any, Optional
from dataclasses import dataclass
import json
import pickle
from pathlib import Path

from ..config import settings
from ..utils.data_loader import DataLoader
from ..utils.channel_utils import reshape_to_grid
from .data_cleaner import DataCleaner
from .filters import FilterBank
from .velocity_tuning import OnlineVelocityEstimator

# --- Data Classes ---

@dataclass
class TrainedModel:
    """Stores tuned parameters for hotspot detection."""
    baseline_mean: np.ndarray
    baseline_std: np.ndarray
    activation_threshold: float = 1.5
    cluster_distance: float = 5.0
    smoothing_alpha: float = 0.3
    min_cluster_size: int = 4
    trained_on: str = ""
    validation_accuracy: float = 0.0
    baseline_source: str = ""
    
    def save(self, path: Path):
        data = {
            'baseline_mean': self.baseline_mean.tolist(),
            'baseline_std': self.baseline_std.tolist(),
            'activation_threshold': self.activation_threshold,
            'cluster_distance': self.cluster_distance,
            'smoothing_alpha': self.smoothing_alpha,
            'min_cluster_size': self.min_cluster_size,
            'trained_on': self.trained_on,
            'validation_accuracy': self.validation_accuracy,
            'baseline_source': self.baseline_source
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: Path) -> 'TrainedModel':
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(
            baseline_mean=np.array(data['baseline_mean']),
            baseline_std=np.array(data['baseline_std']),
            activation_threshold=data.get('activation_threshold', 1.5),
            cluster_distance=data.get('cluster_distance', 5.0),
            smoothing_alpha=data.get('smoothing_alpha', 0.3),
            min_cluster_size=data.get('min_cluster_size', 4),
            trained_on=data.get('trained_on', ''),
            validation_accuracy=data.get('validation_accuracy', 0.0),
            baseline_source=data.get('baseline_source', '')
        )

@dataclass
class TrainingMetrics:
    """Metrics regarding model performance."""
    position_error_mean: float
    position_error_std: float
    detection_rate: float
    false_positive_rate: float

# --- Main Trainer Class ---

class ModelTrainer:
    def __init__(self, train_ratio=0.8, window_size=33):
        self.train_ratio = train_ratio
        self.window_size = window_size 
        self.cleaner = DataCleaner()
        self.filter_bank = FilterBank()
        
    def load_and_split_data(self, difficulty="hard"):
        data, ground_truth = DataLoader.load_data(difficulty, use_cache=False)
        if ground_truth is None or len(ground_truth) != len(data):
            raise ValueError("Expected one label row per sample")
        split_idx = int(len(data) * self.train_ratio)
        return data[:split_idx], data[split_idx:], ground_truth.iloc[:split_idx], ground_truth.iloc[split_idx:]

    REST_SPEED = 0.1  # same cut-off extract_ground_truth_pos uses for "no target"
    MIN_REST_WINDOWS = 2

    def rest_windows(self, labels, n_windows):
        """Mask of windows usable for a rest baseline: every sample at rest
        (|vx|, |vy| <= REST_SPEED) and the previous window at rest too, because
        the high-gamma filter keeps ringing for about one window after activity
        ends. Window 0 is excluded as filter warm-up."""
        v = labels[["vx", "vy"]].to_numpy()[:n_windows * self.window_size]
        rest = (np.abs(v) <= self.REST_SPEED).all(axis=1)
        rest = rest.reshape(n_windows, self.window_size).all(axis=1)
        settled = np.zeros_like(rest)
        settled[1:] = rest[1:] & rest[:-1]
        return settled

    def compute_baseline_statistics(self, data: np.ndarray, seconds=2.0,
                                    labels=None) -> Tuple[np.ndarray, np.ndarray]:
        """Per-channel high-gamma power mean/std used to z-score activation.

        With labels, the statistics come from rest windows only: calibrating on
        task activity shrinks the active channels' z-scores and lets noise-only
        channels dominate. Power is computed over the whole span so filter state
        matches evaluation, then rest windows are selected. Without labels, or
        with fewer than MIN_REST_WINDOWS rest windows, falls back to the first
        `seconds` of data. The choice is recorded in self.baseline_source."""
        if labels is not None:
            powers = np.asarray(list(self.window_power(data)))
            if len(powers):
                rest = self.rest_windows(labels, len(powers))
                if rest.sum() >= self.MIN_REST_WINDOWS:
                    self.baseline_source = f"rest ({int(rest.sum())} windows)"
                    return powers[rest].mean(axis=0), np.maximum(powers[rest].std(axis=0), 1e-6)
        powers = np.asarray(list(self.window_power(data[:int(seconds * settings.SAMPLING_RATE)])))
        if len(powers) < 2:
            raise ValueError("Need at least two full baseline windows")
        self.baseline_source = f"first {seconds:g} s (fallback: no labelled rest)" if labels is not None \
            else f"first {seconds:g} s"
        return powers.mean(axis=0), np.maximum(powers.std(axis=0), 1e-6)

    def window_power(self, data):
        self.filter_bank.reset()
        for i in range(0, len(data) - self.window_size + 1, self.window_size):
            clean, _ = self.cleaner.clean(data[i:i + self.window_size])
            yield self.filter_bank.process_chunk(clean, band="highgamma")

    def velocity_data(self, data, labels, mean, std):
        features = np.asarray([(p - mean) / std for p in self.window_power(data)])
        targets = labels.iloc[::self.window_size][["vx", "vy"]].to_numpy()[:len(features)]
        if not len(features) or len(targets) != len(features) or not np.isfinite(targets).all():
            raise ValueError("Need finite aligned velocities")
        return features, targets

    def train_velocity_decoder(self, data, ground_truth, baseline_mean, baseline_std):
        X, y = self.velocity_data(data, ground_truth, baseline_mean, baseline_std)
        y_vx, y_vy = y.T
        self.train_velocity_mean = y.mean(axis=0)
        estimator = OnlineVelocityEstimator()
        estimator.train(X, y_vx, y_vy, regularization=10.0)
        
        save_path = settings.MODEL_DIR / "velocity_model.pkl"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'wb') as f:
            pickle.dump(estimator, f)
        print(f"   💾 Mind Reader saved to {save_path}")
        return estimator

    def extract_ground_truth_pos(self, gt_row):
        if gt_row['vx'] > 0.1: return (gt_row['vx_pos_center_row'], gt_row['vx_pos_center_col'])
        if gt_row['vx'] < -0.1: return (gt_row['vx_neg_center_row'], gt_row['vx_neg_center_col'])
        if gt_row['vy'] > 0.1: return (gt_row['vy_pos_center_row'], gt_row['vy_pos_center_col'])
        if gt_row['vy'] < -0.1: return (gt_row['vy_neg_center_row'], gt_row['vy_neg_center_col'])
        return None

    def evaluate_pipeline(self, data, ground_truth, model_params, baseline_mean, baseline_std):
        thresh, dist_tol, smooth_alpha = model_params
        self.filter_bank.reset()
        
        distances = []
        detected_counts = 0
        total_targets = 0
        false_positives = 0
        prev_act = None
        
        for i in range(0, len(data), self.window_size):
            chunk = data[i : i + self.window_size]
            if len(chunk) < self.window_size: break
            
            clean_chunk, _ = self.cleaner.clean(chunk)
            power = self.filter_bank.process_chunk(clean_chunk, band="highgamma")
            activation = (power - baseline_mean) / baseline_std
            activation = reshape_to_grid(activation)
            
            if prev_act is not None:
                activation = smooth_alpha * activation + (1 - smooth_alpha) * prev_act
            prev_act = activation.copy()
            
            smoothed_map = gaussian_filter(activation, sigma=1.5)
            peak_thresh = np.mean(smoothed_map) + thresh * np.std(smoothed_map)
            
            pred_pos = None
            if np.max(smoothed_map) > peak_thresh:
                max_idx = np.argmax(smoothed_map)
                r, c = np.unravel_index(max_idx, smoothed_map.shape)
                pred_pos = (r, c)
            
            target_pos = self.extract_ground_truth_pos(ground_truth.iloc[i])
            if target_pos:
                total_targets += 1
                if pred_pos:
                    d = np.sqrt((pred_pos[0] - target_pos[0])**2 + (pred_pos[1] - target_pos[1])**2)
                    distances.append(d)
                    if d < dist_tol: detected_counts += 1
                    else: false_positives += 1
            elif pred_pos:
                false_positives += 1

        self.last_eval = dict(hits=detected_counts, targets=total_targets,
                              false_positives=false_positives)
        accuracy = detected_counts / max(1, total_targets)
        fp_rate = false_positives / max(1, (len(data) // self.window_size))
        mean_dist = float(np.mean(distances)) if distances else None
        return accuracy, fp_rate, mean_dist

    def train(self, difficulty="hard"):
        train, test, labels, held_out = self.load_and_split_data(difficulty)
        split = int(len(train) * 0.8)
        if min(len(train)-split, len(test)) < self.window_size:
            raise ValueError("Insufficient validation or test data")
        base_mean, base_std = self.compute_baseline_statistics(train[:split], labels=labels.iloc[:split])

        def score(params):
            hit, fp, _ = self.evaluate_pipeline(train[split:], labels.iloc[split:], params,
                                                base_mean, base_std)
            return hit - fp

        candidates = [(threshold, 5.0, alpha) for threshold in (1.2, 1.5, 2.0)
                      for alpha in (0.3, 0.7)]
        best_params = max(candidates, key=score)
        decoder = self.train_velocity_decoder(train, labels, base_mean, base_std)
        X, truth = self.velocity_data(test, held_out, base_mean, base_std)
        predictions = np.asarray([decoder.predict(row) for row in X])
        acc, fp, dist = self.evaluate_pipeline(test, held_out, best_params, base_mean, base_std)
        rmse = lambda pred: np.sqrt(np.mean((pred - truth) ** 2, axis=0)).tolist()
        self.metrics = dict(windows=len(X), hit_rate=acc, false_positives_per_window=fp,
                            mean_distance=dist, velocity_rmse=rmse(predictions),
                            # Reference: always predict the mean training velocity.
                            velocity_rmse_train_mean_baseline=rmse(self.train_velocity_mean),
                            params=list(best_params), baseline_source=self.baseline_source,
                            **self.last_eval)
        print(json.dumps(self.metrics, allow_nan=False))

        return TrainedModel(
            baseline_mean=base_mean,
            baseline_std=base_std,
            activation_threshold=best_params[0],
            cluster_distance=best_params[1],
            smoothing_alpha=best_params[2],
            trained_on=difficulty,
            validation_accuracy=acc,
            baseline_source=self.baseline_source
        )