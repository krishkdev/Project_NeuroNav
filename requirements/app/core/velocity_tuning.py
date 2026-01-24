"""
Velocity Tuning Analysis
Correlates channel activity with cursor velocity.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
from enum import Enum
from ..config import settings
from ..utils.channel_utils import reshape_to_grid

class TuningDirection(Enum):
    VX_POS = "vx_pos"
    VX_NEG = "vx_neg"
    VY_POS = "vy_pos"
    VY_NEG = "vy_neg"

@dataclass
class TunedRegion:
    direction: TuningDirection
    centroid: Tuple[float, float]
    correlation: float
    confidence: float
    size: int
    channel_mask: np.ndarray

@dataclass
class TuningMaps:
    vx_correlation: np.ndarray
    vy_correlation: np.ndarray
    vx_pos_map: np.ndarray
    vx_neg_map: np.ndarray
    vy_pos_map: np.ndarray
    vy_neg_map: np.ndarray
    combined_tuning: np.ndarray
    dominant_direction: np.ndarray

class VelocityTuningAnalyzer:
    def __init__(self, history_length=100, min_correlation=0.3, smoothing_sigma=1.5):
        self.history_len = history_length
        self.min_corr = min_correlation
        self.sigma = smoothing_sigma
        self.act_hist = []
        self.vx_hist = []
        self.vy_hist = []
        
    def reset(self):
        self.act_hist = []
        self.vx_hist = []
        self.vy_hist = []
        
    def add_observation(self, activation, vx, vy):
        if activation.ndim == 2: activation = activation.flatten()
        self.act_hist.append(activation)
        self.vx_hist.append(vx)
        self.vy_hist.append(vy)
        
        if len(self.act_hist) > self.history_len:
            self.act_hist.pop(0)
            self.vx_hist.pop(0)
            self.vy_hist.pop(0)

    def compute_tuning_maps(self) -> TuningMaps:
        if len(self.act_hist) < 20:
            zeros = np.zeros((32,32))
            return TuningMaps(zeros, zeros, zeros, zeros, zeros, zeros, zeros, zeros)
            
        A = np.array(self.act_hist)
        vx = np.array(self.vx_hist)
        vy = np.array(self.vy_hist)
        
        # Vectorized Correlation
        # Normalize columns (z-score) for correlation calculation
        A_norm = (A - A.mean(axis=0)) / (A.std(axis=0) + 1e-10)
        vx_norm = (vx - vx.mean()) / (vx.std() + 1e-10)
        vy_norm = (vy - vy.mean()) / (vy.std() + 1e-10)
        
        # Compute Pearson correlation (mean of product of z-scores)
        vx_corr = np.mean(A_norm * vx_norm[:, np.newaxis], axis=0)
        vy_corr = np.mean(A_norm * vy_norm[:, np.newaxis], axis=0)
        
        vx_map = reshape_to_grid(vx_corr)
        vy_map = reshape_to_grid(vy_corr)
        
        # Spatial Smoothing
        vx_map = gaussian_filter(vx_map, self.sigma)
        vy_map = gaussian_filter(vy_map, self.sigma)
        
        return TuningMaps(
            vx_correlation=vx_map, vy_correlation=vy_map,
            vx_pos_map=np.maximum(vx_map, 0), vx_neg_map=np.maximum(-vx_map, 0),
            vy_pos_map=np.maximum(vy_map, 0), vy_neg_map=np.maximum(-vy_map, 0),
            combined_tuning=np.maximum(np.abs(vx_map), np.abs(vy_map)),
            dominant_direction=np.zeros((32,32)) # Simplification
        )

class OnlineVelocityEstimator:
    """
    Estimates cursor velocity using Ridge Regression.
    Useful when Ground Truth is not available.
    """
    def __init__(self):
        self.is_trained = False
        self.vx_weights: Optional[np.ndarray] = None
        self.vy_weights: Optional[np.ndarray] = None
        self.vx_bias = 0.0
        self.vy_bias = 0.0
        
    def train(self, activations: np.ndarray, vx: np.ndarray, vy: np.ndarray, regularization: float = 0.1):
        """
        Train the estimator using a batch of history.
        w = (X.T @ X + lambda*I)^-1 @ X.T @ y
        """
        n_samples, n_features = activations.shape
        
        # Add bias column
        X = np.column_stack([activations, np.ones(n_samples)])
        
        # Ridge Regression closed-form solution
        XtX = X.T @ X
        reg_matrix = regularization * np.eye(XtX.shape[0])
        reg_matrix[-1, -1] = 0 # Do not regularize bias term
        
        try:
            XtX_inv = np.linalg.inv(XtX + reg_matrix)
            
            # Vx weights
            w_vx = XtX_inv @ (X.T @ vx)
            self.vx_weights = w_vx[:-1]
            self.vx_bias = w_vx[-1]
            
            # Vy weights
            w_vy = XtX_inv @ (X.T @ vy)
            self.vy_weights = w_vy[:-1]
            self.vy_bias = w_vy[-1]
            
            self.is_trained = True
        except np.linalg.LinAlgError:
            print("⚠️ Velocity Estimator failed to train (Singular Matrix)")

    def predict(self, activation: np.ndarray) -> Tuple[float, float]:
        if not self.is_trained: return 0.0, 0.0
        
        if activation.ndim == 2: activation = activation.flatten()
        
        vx = float(np.dot(activation, self.vx_weights) + self.vx_bias)
        vy = float(np.dot(activation, self.vy_weights) + self.vy_bias)
        
        return vx, vy