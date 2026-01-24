"""
Data cleaning and preprocessing pipeline
Optimized to Handle Dead Channels & High Noise in 'Hard' Dataset.
"""
import numpy as np
from scipy import signal, stats
import warnings
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
from enum import Enum

from ..config import settings
from ..utils.channel_utils import get_neighbors

class ChannelStatus(Enum):
    GOOD = "good"
    DEAD = "dead"           # Flat line (StdDev ~ 0)
    SATURATED = "saturated" # Stuck at max voltage
    NOISY = "noisy"         # High variance
    ARTIFACT = "artifact"   # Weird shape (Kurtosis)

@dataclass
class ChannelQuality:
    channel_id: int
    status: ChannelStatus
    variance: float
    kurtosis: float

@dataclass
class CleaningReport:
    n_channels_bad: int
    bad_channel_ids: List[int]

class DataCleaner:
    def __init__(
        self,
        dead_threshold: float = 1e-9,  # Very low variance = Dead
        noise_threshold_std: float = 10.0, # Huge variance = Artifact
        kurtosis_threshold: float = 15.0 # Spiky shape = Artifact
    ):
        self.dead_threshold = dead_threshold
        self.noise_threshold = noise_threshold_std
        self.kurtosis_threshold = kurtosis_threshold
        self._cache_quality = None

    def assess_channel_quality(self, data: np.ndarray) -> List[ChannelQuality]:
        """
        Robust quality check.
        Uses Median/IQR instead of Mean/Std to ignore outliers.
        """
        n_samples, n_channels = data.shape
        qualities = []
        
        # 1. Calculate Variance (Power)
        variances = np.var(data, axis=0)
        
        # 2. Robust Noise Ceiling (Using Median Absolute Deviation)
        # Filters that are 100x louder than the median channel are artifacts
        median_var = np.nanmedian(variances)
        noise_ceil = median_var * (self.noise_threshold ** 2)
        
        # 3. Calculate Kurtosis (Shape)
        # Use simple check: fast and robust against flatlines
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                kurtosis_vals = stats.kurtosis(data, axis=0, nan_policy='propagate')
            except:
                kurtosis_vals = np.zeros(n_channels)

        for ch in range(n_channels):
            var = variances[ch]
            kurt = kurtosis_vals[ch]
            status = ChannelStatus.GOOD
            
            # 
            # Strict Logic Hierarchy
            if var < self.dead_threshold or np.isnan(var):
                status = ChannelStatus.DEAD # Fixes the "Infinity" bug
            elif var > noise_ceil:
                status = ChannelStatus.NOISY
            elif abs(kurt) > self.kurtosis_threshold:
                status = ChannelStatus.ARTIFACT
                
            qualities.append(ChannelQuality(ch, status, float(var), float(kurt)))
            
        return qualities

    def interpolate_bad_channels(self, data: np.ndarray, bad_channels: List[int]) -> np.ndarray:
        """Replace bad data with average of neighbors."""
        if not bad_channels: return data
        
        cleaned_data = data.copy()
        bad_set = set(bad_channels)
        
        for ch in bad_channels:
            neighbors = get_neighbors(ch)
            # Only use GOOD neighbors
            valid_neighbors = [n for n in neighbors if n not in bad_set]
            
            if valid_neighbors:
                cleaned_data[:, ch] = np.mean(cleaned_data[:, valid_neighbors], axis=1)
            else:
                # If no neighbors, use global median (Last Resort)
                cleaned_data[:, ch] = np.median(cleaned_data, axis=1)
                
        return cleaned_data

    def apply_common_average_reference(self, data: np.ndarray) -> np.ndarray:
        """Subtract global noise (CAR)."""
        # Median is safer than Mean because of artifacts
        ref = np.median(data, axis=1, keepdims=True)
        return data - ref

    def clean(self, data: np.ndarray, return_report: bool = False):
        # 1. Detect Bad Channels
        qualities = self.assess_channel_quality(data)
        bad_chans = [q.channel_id for q in qualities if q.status != ChannelStatus.GOOD]
        
        # 2. Fix Bad Channels
        if bad_chans:
            data = self.interpolate_bad_channels(data, bad_chans)
            
        # 3. Remove Global Noise
        data = self.apply_common_average_reference(data)
        
        report = CleaningReport(len(bad_chans), bad_chans) if return_report else None
        return data, report