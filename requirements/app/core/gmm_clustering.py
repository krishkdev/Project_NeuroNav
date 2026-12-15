"""
Gaussian Mixture Model Clustering for Neural Hotspot Detection

Provides probabilistic clustering of activation patterns into
distinct functional regions.

Advantages over simple thresholding:
1. Probabilistic assignments (soft clustering)
2. Learns cluster shape (covariance)
3. Handles overlapping regions
4. Provides uncertainty estimates
5. Model selection via BIC/AIC

Mathematical Foundation:
- Each cluster is modeled as a Gaussian: N(μ_k, Σ_k)
- Mixture: p(x) = Σ_k π_k * N(x | μ_k, Σ_k)
- EM algorithm iterates:
  - E-step: Compute responsibilities (soft assignments)
  - M-step: Update parameters (means, covariances, weights)
"""
import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from typing import Tuple, List, Optional, Dict
from dataclasses import dataclass
import warnings

from ..config import settings
from ..utils.channel_utils import reshape_to_grid


@dataclass
class GMMCluster:
    """A cluster detected by GMM"""
    cluster_id: int
    mean: np.ndarray           # (2,) center position [row, col]
    covariance: np.ndarray     # (2, 2) shape matrix
    weight: float              # Mixing weight (0-1)
    responsibility: np.ndarray # (n_points,) soft assignments
    
    @property
    def centroid(self) -> Tuple[float, float]:
        return float(self.mean[0]), float(self.mean[1])
    
    @property
    def eigenvalues(self) -> np.ndarray:
        """Principal variances"""
        return np.linalg.eigvalsh(self.covariance)
    
    @property
    def area(self) -> float:
        """Effective area (proportional to sqrt of determinant)"""
        return np.pi * np.sqrt(np.linalg.det(self.covariance))
    
    @property
    def eccentricity(self) -> float:
        """Shape measure: 0 = circle, 1 = line"""
        eigs = np.sort(self.eigenvalues)
        if eigs[1] < 1e-10:
            return 0.0
        return np.sqrt(1 - eigs[0] / eigs[1])
    
    @property
    def orientation(self) -> float:
        """Principal axis orientation in radians"""
        eigvals, eigvecs = np.linalg.eigh(self.covariance)
        principal = eigvecs[:, np.argmax(eigvals)]
        return np.arctan2(principal[0], principal[1])


@dataclass 
class GMMResult:
    """Complete GMM clustering result"""
    clusters: List[GMMCluster]
    bic: float                  # Bayesian Information Criterion
    aic: float                  # Akaike Information Criterion
    log_likelihood: float
    n_components: int
    converged: bool
    labels: np.ndarray          # Hard assignments for each point
    probabilities: np.ndarray   # (n_points, n_clusters) soft assignments


class AdaptiveGMMClusterer:
    """
    Adaptive Gaussian Mixture Model clustering for activation maps.
    
    Key features:
    1. Automatic component selection using BIC
    2. Weighted fitting based on activation intensity
    3. Regularization for numerical stability
    4. Integration with spatial structure
    """
    
    def __init__(
        self,
        min_components: int = 1,
        max_components: int = 4,
        covariance_type: str = 'full',
        min_activation_percentile: float = 70,
        regularization: float = 1e-3,
        n_init: int = 3,
        max_iter: int = 100
    ):
        self.min_components = min_components
        self.max_components = max_components
        self.covariance_type = covariance_type
        self.min_activation_percentile = min_activation_percentile
        self.regularization = regularization
        self.n_init = n_init
        self.max_iter = max_iter
    
    def _prepare_data(
        self,
        activation: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for GMM fitting.
        
        Returns:
            points: (n_points, 2) coordinates
            weights: (n_points,) activation-based weights
            indices: Original grid indices for each point
        """
        # Threshold activation
        threshold = np.percentile(activation, self.min_activation_percentile)
        mask = activation > threshold
        
        # Get coordinates and weights
        rows, cols = np.where(mask)
        points = np.column_stack([rows, cols]).astype(np.float64)
        weights = activation[mask]
        
        # Normalize weights
        weights = weights / weights.sum()
        
        return points, weights, np.column_stack([rows, cols])
    
    def _fit_gmm(
        self,
        points: np.ndarray,
        weights: np.ndarray,
        n_components: int
    ) -> Tuple[GaussianMixture, float, float]:
        """
        Fit GMM with given number of components.
        
        Returns:
            gmm: Fitted model
            bic: BIC score
            aic: AIC score
        """
        if len(points) < n_components:
            return None, np.inf, np.inf
        
        # Sample points according to weights for weighted fitting
        # (sklearn GMM doesn't support sample weights directly)
        n_samples = min(len(points) * 10, 5000)
        # Compare candidate component counts on the same weighted sample.
        indices = np.random.default_rng(42).choice(
            len(points),
            size=n_samples,
            replace=True,
            p=weights
        )
        weighted_points = points[indices]
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                
                gmm = GaussianMixture(
                    n_components=n_components,
                    covariance_type=self.covariance_type,
                    reg_covar=self.regularization,
                    n_init=self.n_init,
                    max_iter=self.max_iter,
                    random_state=42
                )
                gmm.fit(weighted_points)
                
                bic = gmm.bic(weighted_points)
                aic = gmm.aic(weighted_points)
                
                return gmm, bic, aic
        
        except Exception as e:
            return None, np.inf, np.inf
    
    def fit(
        self,
        activation: np.ndarray,
        n_components: Optional[int] = None
    ) -> GMMResult:
        """
        Fit GMM to activation map.
        
        Args:
            activation: (32, 32) activation map
            n_components: Force specific number of components (or None for auto)
        
        Returns:
            GMMResult with detected clusters
        """
        points, weights, indices = self._prepare_data(activation)
        
        if len(points) < 5:
            # Not enough points
            return GMMResult(
                clusters=[],
                bic=np.inf,
                aic=np.inf,
                log_likelihood=-np.inf,
                n_components=0,
                converged=False,
                labels=np.array([]),
                probabilities=np.array([])
            )
        
        # Find optimal number of components using BIC
        if n_components is None:
            best_gmm = None
            best_bic = np.inf
            best_n = 1
            
            for n in range(self.min_components, self.max_components + 1):
                gmm, bic, aic = self._fit_gmm(points, weights, n)
                if gmm is not None and bic < best_bic:
                    best_bic = bic
                    best_gmm = gmm
                    best_n = n
            
            if best_gmm is None:
                # Fallback to single component
                best_gmm, best_bic, _ = self._fit_gmm(points, weights, 1)
                best_n = 1
        else:
            best_gmm, best_bic, _ = self._fit_gmm(points, weights, n_components)
            best_n = n_components
        
        if best_gmm is None:
            return GMMResult(
                clusters=[],
                bic=np.inf,
                aic=np.inf,
                log_likelihood=-np.inf,
                n_components=0,
                converged=False,
                labels=np.array([]),
                probabilities=np.array([])
            )
        
        # Extract cluster information
        labels = best_gmm.predict(points)
        probabilities = best_gmm.predict_proba(points)
        
        clusters = []
        for k in range(best_n):
            cluster_mask = labels == k
            
            clusters.append(GMMCluster(
                cluster_id=k,
                mean=best_gmm.means_[k],
                covariance=self._get_covariance(best_gmm, k),
                weight=best_gmm.weights_[k],
                responsibility=probabilities[:, k]
            ))
        
        # Sort by weight
        clusters.sort(key=lambda c: c.weight, reverse=True)
        
        return GMMResult(
            clusters=clusters,
            bic=best_bic,
            aic=best_gmm.aic(points) if best_gmm else np.inf,
            log_likelihood=best_gmm.score(points) * len(points) if best_gmm else -np.inf,
            n_components=best_n,
            converged=best_gmm.converged_ if best_gmm else False,
            labels=labels,
            probabilities=probabilities
        )
    
    def _get_covariance(self, gmm: GaussianMixture, k: int) -> np.ndarray:
        """Extract covariance matrix for component k"""
        if self.covariance_type == 'full':
            return gmm.covariances_[k]
        elif self.covariance_type == 'tied':
            return gmm.covariances_
        elif self.covariance_type == 'diag':
            return np.diag(gmm.covariances_[k])
        else:  # spherical
            return gmm.covariances_[k] * np.eye(2)


class TemporalGMMTracker:
    """
    Tracks GMM clusters over time for stable region identification.
    
    Uses temporal smoothing of GMM parameters to identify
    stable functional regions vs transient activity.
    """
    
    def __init__(
        self,
        smoothing_alpha: float = 0.3,
        min_persistence: int = 5
    ):
        self.smoothing_alpha = smoothing_alpha
        self.min_persistence = min_persistence
        
        self.clusterer = AdaptiveGMMClusterer()
        
        # Smoothed cluster parameters
        self.smoothed_means: Optional[np.ndarray] = None
        self.smoothed_covariances: Optional[np.ndarray] = None
        self.smoothed_weights: Optional[np.ndarray] = None
        self.n_components: int = 0
        
        # Persistence tracking
        self.persistence_count: np.ndarray = np.zeros(4)
    
    def reset(self):
        """Reset tracker state"""
        self.smoothed_means = None
        self.smoothed_covariances = None
        self.smoothed_weights = None
        self.n_components = 0
        self.persistence_count = np.zeros(4)
    
    def update(self, activation: np.ndarray) -> List[GMMCluster]:
        """
        Update with new activation and return smoothed clusters.
        """
        # Fit GMM
        result = self.clusterer.fit(activation)
        
        if not result.clusters:
            # Decay persistence
            self.persistence_count = np.maximum(0, self.persistence_count - 1)
            
            if self.smoothed_means is not None:
                # Return previous clusters with decayed confidence
                return self._make_smoothed_clusters()
            return []
        
        # Initialize or update smoothed parameters
        n_new = len(result.clusters)
        
        if self.smoothed_means is None or self.n_components != n_new:
            # Re-initialize
            self.n_components = n_new
            self.smoothed_means = np.array([c.mean for c in result.clusters])
            self.smoothed_covariances = np.array([c.covariance for c in result.clusters])
            self.smoothed_weights = np.array([c.weight for c in result.clusters])
            self.persistence_count[:n_new] = 1
        else:
            # Match new clusters to existing (greedy nearest)
            new_means = np.array([c.mean for c in result.clusters])
            
            for i, new_mean in enumerate(new_means):
                # Find closest existing cluster
                distances = np.linalg.norm(self.smoothed_means - new_mean, axis=1)
                j = np.argmin(distances)
                
                # Update with exponential smoothing
                alpha = self.smoothing_alpha
                self.smoothed_means[j] = alpha * new_mean + (1 - alpha) * self.smoothed_means[j]
                self.smoothed_covariances[j] = (
                    alpha * result.clusters[i].covariance + 
                    (1 - alpha) * self.smoothed_covariances[j]
                )
                self.smoothed_weights[j] = (
                    alpha * result.clusters[i].weight +
                    (1 - alpha) * self.smoothed_weights[j]
                )
                self.persistence_count[j] += 1
        
        return self._make_smoothed_clusters()
    
    def _make_smoothed_clusters(self) -> List[GMMCluster]:
        """Create cluster objects from smoothed parameters"""
        if self.smoothed_means is None:
            return []
        
        clusters = []
        for i in range(self.n_components):
            if self.persistence_count[i] >= self.min_persistence:
                clusters.append(GMMCluster(
                    cluster_id=i,
                    mean=self.smoothed_means[i],
                    covariance=self.smoothed_covariances[i],
                    weight=float(self.smoothed_weights[i]),
                    responsibility=np.array([])  # Not available for smoothed
                ))
        
        return clusters
    
    def get_stable_regions(self) -> List[GMMCluster]:
        """Get only regions that have persisted long enough"""
        return [c for c in self._make_smoothed_clusters() 
                if self.persistence_count[c.cluster_id] >= self.min_persistence]


def compute_cluster_overlap(c1: GMMCluster, c2: GMMCluster) -> float:
    """
    Compute overlap between two Gaussian clusters.
    
    Uses Bhattacharyya coefficient as overlap measure.
    """
    # Mean difference
    diff = c1.mean - c2.mean
    
    # Average covariance
    avg_cov = (c1.covariance + c2.covariance) / 2
    
    # Bhattacharyya distance
    try:
        det1 = np.linalg.det(c1.covariance)
        det2 = np.linalg.det(c2.covariance)
        det_avg = np.linalg.det(avg_cov)
        
        term1 = 0.125 * diff @ np.linalg.inv(avg_cov) @ diff
        term2 = 0.5 * np.log(det_avg / np.sqrt(det1 * det2))
        
        db = term1 + term2
        
        # Bhattacharyya coefficient (overlap measure)
        bc = np.exp(-db)
        return float(bc)
    
    except np.linalg.LinAlgError:
        return 0.0


def visualize_gmm_clusters(
    activation: np.ndarray,
    clusters: List[GMMCluster],
    resolution: int = 100
) -> np.ndarray:
    """
    Create visualization of GMM clusters overlaid on activation.
    
    Returns:
        (resolution, resolution, 3) RGB image
    """
    from matplotlib import cm
    
    # Create coordinate grid
    x = np.linspace(0, 31, resolution)
    y = np.linspace(0, 31, resolution)
    X, Y = np.meshgrid(x, y)
    pos = np.dstack((Y, X))
    
    # Compute cluster densities
    cluster_colors = [
        [1.0, 0.2, 0.2],  # Red
        [0.2, 1.0, 0.2],  # Green
        [0.2, 0.2, 1.0],  # Blue
        [1.0, 1.0, 0.2],  # Yellow
    ]
    
    rgb = np.zeros((resolution, resolution, 3))
    
    for i, cluster in enumerate(clusters[:4]):
        rv = stats.multivariate_normal(cluster.mean, cluster.covariance)
        density = rv.pdf(pos)
        density = density / density.max()  # Normalize
        
        color = cluster_colors[i % len(cluster_colors)]
        for c in range(3):
            rgb[:, :, c] += density * color[c] * cluster.weight
    
    # Normalize
    rgb = np.clip(rgb, 0, 1)
    
    return rgb


# Default instances
gmm_clusterer = AdaptiveGMMClusterer()
temporal_gmm_tracker = TemporalGMMTracker()