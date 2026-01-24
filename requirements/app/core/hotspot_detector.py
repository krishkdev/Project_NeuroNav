"""
Hotspot detection and guidance computation
"""
import numpy as np
from scipy.ndimage import gaussian_filter, label
from typing import List, Tuple
from dataclasses import dataclass

from ..config import settings
from ..models.schemas import Hotspot, Guidance, GuidanceStatus


@dataclass
class DetectionResult:
    """Result of hotspot detection"""
    hotspots: List[Hotspot]
    binary_mask: np.ndarray
    n_regions: int


class HotspotDetector:
    """Detects velocity-tuned neural hotspots"""
    
    def __init__(
        self,
        threshold_std: float = None,
        min_size: int = None,
        smoothing_sigma: float = 1.5,
        max_hotspots: int = 4
    ):
        self.threshold_std = threshold_std or settings.HOTSPOT_THRESHOLD_STD
        self.min_size = min_size or settings.MIN_HOTSPOT_SIZE
        self.smoothing_sigma = smoothing_sigma
        self.max_hotspots = max_hotspots
    
    def preprocess_activation(self, activation: np.ndarray) -> np.ndarray:
        """Apply Gaussian smoothing to activation map"""
        return gaussian_filter(activation, sigma=self.smoothing_sigma)
    
    def detect(self, activation: np.ndarray) -> DetectionResult:
        """
        Detect hotspot regions in activation map
        
        Args:
            activation: (32, 32) array of activation values
        
        Returns:
            DetectionResult with detected hotspots
        """
        # Smooth the activation map
        smoothed = self.preprocess_activation(activation)
        
        # Adaptive threshold
        threshold = np.mean(smoothed) + self.threshold_std * np.std(smoothed)
        binary_mask = smoothed > threshold
        
        # Find connected components
        labeled, n_regions = label(binary_mask)
        
        hotspots = []
        rows, cols = np.mgrid[0:settings.GRID_SIZE, 0:settings.GRID_SIZE]
        
        for region_id in range(1, n_regions + 1):
            region_mask = labeled == region_id
            region_size = np.sum(region_mask)
            
            # Skip tiny regions (likely noise)
            if region_size < self.min_size:
                continue
            
            # Compute intensity-weighted centroid
            region_activation = smoothed * region_mask
            total_activation = region_activation.sum()
            
            if total_activation > 0:
                centroid_row = (rows * region_activation).sum() / total_activation
                centroid_col = (cols * region_activation).sum() / total_activation
                intensity = total_activation / region_size
                
                hotspots.append(Hotspot(
                    row=float(centroid_row),
                    col=float(centroid_col),
                    intensity=float(intensity),
                    size=int(region_size)
                ))
        
        # Sort by intensity and limit
        hotspots.sort(key=lambda h: h.intensity, reverse=True)
        hotspots = hotspots[:self.max_hotspots]
        
        return DetectionResult(
            hotspots=hotspots,
            binary_mask=binary_mask,
            n_regions=n_regions
        )


class GuidanceComputer:
    """Computes navigation guidance for array positioning"""
    
    def __init__(
        self,
        lock_threshold: float = None,
        max_intensity: float = 5.0
    ):
        self.lock_threshold = lock_threshold or settings.LOCK_DISTANCE_THRESHOLD
        self.max_intensity = max_intensity
        self.grid_center = settings.grid_center
    
    def compute(self, hotspots: List[Hotspot]) -> Guidance:
        """
        Compute guidance from detected hotspots
        
        The guidance tells the surgeon which direction to move
        the array to center it over the active regions.
        """
        if not hotspots:
            return Guidance(
                status=GuidanceStatus.SEARCHING,
                direction=None,
                magnitude=0.0,
                confidence=0.0,
                offset_row=0.0,
                offset_col=0.0
            )
        
        # Compute activation-weighted centroid
        total_weight = sum(h.intensity * h.size for h in hotspots)
        
        if total_weight == 0:
            return Guidance(
                status=GuidanceStatus.SEARCHING,
                direction=None,
                magnitude=0.0,
                confidence=0.0,
                offset_row=0.0,
                offset_col=0.0
            )
        
        centroid_row = sum(h.row * h.intensity * h.size for h in hotspots) / total_weight
        centroid_col = sum(h.col * h.intensity * h.size for h in hotspots) / total_weight
        
        # Calculate offset from center
        offset_row = centroid_row - self.grid_center
        offset_col = centroid_col - self.grid_center
        distance = np.sqrt(offset_row**2 + offset_col**2)
        
        # Compute confidence based on signal strength
        confidence = min(1.0, total_weight / (self.max_intensity * len(hotspots)))
        
        # Determine status and direction
        if distance < self.lock_threshold:
            return Guidance(
                status=GuidanceStatus.LOCKED,
                direction=None,
                magnitude=0.0,
                confidence=float(confidence),
                offset_row=float(offset_row),
                offset_col=float(offset_col)
            )
        else:
            # Direction points from center toward centroid
            # This indicates which way the surgeon should move
            direction = np.arctan2(offset_row, offset_col)
            magnitude = min(1.0, distance / 10.0)
            
            return Guidance(
                status=GuidanceStatus.ADJUSTING,
                direction=float(direction),
                magnitude=float(magnitude),
                confidence=float(confidence),
                offset_row=float(offset_row),
                offset_col=float(offset_col)
            )


# Default instances
hotspot_detector = HotspotDetector()
guidance_computer = GuidanceComputer()