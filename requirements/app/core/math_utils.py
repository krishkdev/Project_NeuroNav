"""
Mathematical utilities for neural signal analysis
Implements vector fields, spatial covariance, RL navigation, and Region Detection.
"""
import numpy as np
from scipy import linalg
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
from typing import Tuple, List, Optional
from dataclasses import dataclass
from ..config import settings

@dataclass
class VectorField:
    magnitude: np.ndarray
    direction: np.ndarray
    vx: np.ndarray
    vy: np.ndarray

@dataclass  
class SpatialCluster:
    centroid: Tuple[float, float]
    covariance: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    intensity: float
    area: float
    eccentricity: float
    members: np.ndarray

# --- 1. Spatial Analysis Tools ---

class SpatialCovarianceAnalyzer:
    @staticmethod
    def compute_weighted_covariance(activation: np.ndarray, threshold: float = 0.0):
        H, W = activation.shape
        rows, cols = np.mgrid[0:H, 0:W]
        weights = np.maximum(activation - threshold, 0)
        total_weight = weights.sum()
        
        if total_weight < 1e-10:
            return np.array([H/2, W/2]), np.eye(2), 0.0
        
        centroid = np.array([
            (rows * weights).sum() / total_weight,
            (cols * weights).sum() / total_weight
        ])
        
        dr = rows - centroid[0]
        dc = cols - centroid[1]
        
        cov_rr = (weights * dr * dr).sum() / total_weight
        cov_cc = (weights * dc * dc).sum() / total_weight
        cov_rc = (weights * dr * dc).sum() / total_weight
        
        covariance = np.array([[cov_rr, cov_rc], [cov_rc, cov_cc]])
        return centroid, covariance, total_weight
    
    @staticmethod
    def analyze_covariance(covariance: np.ndarray):
        eigenvalues, eigenvectors = linalg.eigh(covariance)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        if eigenvalues[0] > 1e-10:
            ratio = eigenvalues[1] / eigenvalues[0]
            eccentricity = np.sqrt(1 - ratio)
        else:
            eccentricity = 0.0
            
        return eigenvalues, eigenvectors, eccentricity

class GradientFieldAnalyzer:
    @staticmethod
    def compute_navigation_vector(activation: np.ndarray, current_pos: Tuple[float, float]):
        H, W = activation.shape
        rows, cols = np.mgrid[0:H, 0:W]
        
        dr = rows - current_pos[0]
        dc = cols - current_pos[1]
        dist = np.sqrt(dr**2 + dc**2) + 1e-6
        
        # Weight gradients by proximity and intensity
        weights = activation * np.exp(-dist / 10.0)
        total_weight = weights.sum()
        
        if total_weight < 1e-10:
            return 0.0, 0.0, 0.0
            
        # Target is the weighted center of mass of activation
        target_row = (rows * weights).sum() / total_weight
        target_col = (cols * weights).sum() / total_weight
        
        vec_r = target_row - current_pos[0]
        vec_c = target_col - current_pos[1]
        
        magnitude = np.sqrt(vec_r**2 + vec_c**2)
        direction = np.arctan2(vec_r, vec_c)
        
        confidence = min(1.0, total_weight / (H * W * 0.1))
        norm_magnitude = min(1.0, magnitude / (H / 2))
        
        return direction, norm_magnitude, confidence

# --- 2. Reinforcement Learning ---

class RLNavigator:
    """
    Gradient Bandit RL Agent for Surgical Guidance.
    Adapts guidance based on signal improvement (Reward).
    """
    def __init__(self, learning_rate=0.2, momentum=0.7):
        self.lr = learning_rate
        self.momentum = momentum
        self.last_intensity = 0.0
        self.velocity_vector = np.array([0.0, 0.0]) 
        self.confidence = 0.5 
        self.steps = 0
        self.cumulative_reward = 0.0

    def update(self, current_intensity: float, suggested_gradient: Tuple[float, float]) -> dict:
        reward = current_intensity - self.last_intensity
        self.cumulative_reward += reward
        self.steps += 1
        
        grad_vector = np.array(suggested_gradient)
        
        if self.steps > 1:
            if reward > 0:
                # Good move: Increase confidence, align with gradient
                self.confidence = min(1.0, self.confidence + 0.05)
                self.velocity_vector = (self.momentum * self.velocity_vector) + (self.lr * grad_vector)
            elif reward < 0:
                # Bad move: Decrease confidence, damp velocity
                self.confidence = max(0.1, self.confidence - 0.1)
                self.velocity_vector *= 0.5
        else:
            self.velocity_vector = grad_vector

        self.last_intensity = current_intensity
        
        # Blend RL vector with Raw Gradient
        final_vector = 0.6 * self.velocity_vector + 0.4 * grad_vector
        magnitude = np.linalg.norm(final_vector)
        direction = np.arctan2(final_vector[0], final_vector[1])
        
        return {
            "direction": float(direction),
            "magnitude": float(min(1.0, magnitude)),
            "confidence": float(self.confidence),
            "last_reward": float(reward),
            "steps": self.steps
        }

# --- 3. Clustering & Detection (Use this to fix ImportError) ---

class MultiRegionDetector:
    """
    Detects multiple distinct regions using clustering.
    
    """
    def __init__(self, min_cluster_size=4, max_clusters=4, distance_threshold=5.0):
        self.min_cluster_size = min_cluster_size
        self.max_clusters = max_clusters
        self.distance_threshold = distance_threshold
        self.cov_analyzer = SpatialCovarianceAnalyzer()

    def detect_regions(self, activation: np.ndarray, threshold_percentile: float = 75) -> List[SpatialCluster]:
        threshold = np.percentile(activation, threshold_percentile)
        binary = activation > threshold
        points = np.column_stack(np.where(binary))
        
        if len(points) < self.min_cluster_size:
            return []
            
        # Simple Greedy Clustering
        clusters = []
        assigned = np.zeros(len(points), dtype=bool)
        
        # Sort points by intensity
        intensities = activation[points[:,0], points[:,1]]
        sorted_indices = np.argsort(intensities)[::-1]
        points = points[sorted_indices]
        
        for i in range(len(points)):
            if assigned[i]: continue
            
            # Start new cluster
            seed = points[i]
            current_cluster_mask = np.zeros(len(points), dtype=bool)
            current_cluster_mask[i] = True
            
            # Grow
            changed = True
            while changed:
                changed = False
                for j in range(len(points)):
                    if assigned[j] or current_cluster_mask[j]: continue
                    
                    # Distance to ANY point in cluster
                    cluster_pts = points[current_cluster_mask]
                    dists = cdist([points[j]], cluster_pts)
                    if np.min(dists) <= self.distance_threshold:
                        current_cluster_mask[j] = True
                        changed = True
            
            assigned[current_cluster_mask] = True
            
            # Create SpatialCluster object
            cluster_pts = points[current_cluster_mask]
            if len(cluster_pts) >= self.min_cluster_size:
                # Create mask for covariance analysis
                mask_grid = np.zeros_like(activation, dtype=bool)
                mask_grid[cluster_pts[:,0], cluster_pts[:,1]] = True
                
                # Get stats
                clus_act = np.zeros_like(activation)
                clus_act[mask_grid] = activation[mask_grid]
                centroid, cov, weight = self.cov_analyzer.compute_weighted_covariance(clus_act)
                eig, eigv, ecc = self.cov_analyzer.analyze_covariance(cov)
                
                clusters.append(SpatialCluster(
                    centroid=(float(centroid[0]), float(centroid[1])),
                    covariance=cov, eigenvalues=eig, eigenvectors=eigv,
                    intensity=float(weight / len(cluster_pts)),
                    area=float(len(cluster_pts)), eccentricity=float(ecc),
                    members=mask_grid
                ))
                
                if len(clusters) >= self.max_clusters: break
                
        return clusters

def compute_optimal_position(clusters: List[SpatialCluster]) -> Tuple[float, float]:
    """Compute optimal array position (weighted centroid of clusters)."""
    if not clusters:
        return settings.grid_center, settings.grid_center
    
    total_weight = sum(c.intensity * c.area for c in clusters)
    if total_weight < 1e-10:
        return settings.grid_center, settings.grid_center
        
    opt_r = sum(c.centroid[0] * c.intensity * c.area for c in clusters) / total_weight
    opt_c = sum(c.centroid[1] * c.intensity * c.area for c in clusters) / total_weight
    
    return opt_r, opt_c

def compute_mahalanobis_distance(point, centroid, covariance):
    """Compute statistical distance accounting for cluster shape."""
    diff = np.array(point) - np.array(centroid)
    try:
        cov_inv = linalg.inv(covariance + 1e-6 * np.eye(2))
        return np.sqrt(max(0, diff @ cov_inv @ diff))
    except linalg.LinAlgError:
        return np.linalg.norm(diff)