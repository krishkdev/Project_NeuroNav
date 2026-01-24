"""
Digital filters for neural signal processing
Optimized for Real-Time Causal Filtering (No Future Peeking)
"""
import numpy as np
from scipy import signal
from typing import Tuple, Dict, Optional
from ..config import settings

class RealtimeFilter:
    """
    Stateful filter wrapper.
    Remembers the filter state (zi) between chunks to ensure
    continuous signal processing without edge artifacts.
    """
    def __init__(self, sos: np.ndarray, n_channels: int = 1024):
        self.sos = sos
        self.n_channels = n_channels
        # Initialize state (zi) with zeros
        # Shape for sosfilt: (n_sections, 2, n_channels)
        self.zi = np.zeros((sos.shape[0], 2, n_channels))
        
    def process(self, chunk: np.ndarray) -> np.ndarray:
        """
        Apply filter to a new chunk of data.
        Updates internal state automatically.
        """
        # Apply filter along time axis (axis 0)
        # Returns: filtered_data, new_state
        filtered, self.zi = signal.sosfilt(self.sos, chunk, axis=0, zi=self.zi)
        return filtered
    
    def reset(self):
        """Reset filter state"""
        self.zi.fill(0.0)

class FilterBank:
    """
    Manages all filters for the application.
    Uses 'sos' (Second-Order Sections) for numerical stability.
    """
    def __init__(self):
        self._init_coefficients()
        self._init_stateful_filters()
    
    def _init_coefficients(self):
        """Compute static filter coefficients"""
        nyq = settings.SAMPLING_RATE / 2
        
        # 1. High-Gamma Bandpass (70-150 Hz) - Main Feature
        # Using 'sos' format instead of 'ba' for stability
        self.sos_highgamma = signal.butter(
            4, 
            [settings.HIGHGAMMA_LOW / nyq, settings.HIGHGAMMA_HIGH / nyq], 
            btype='band', 
            output='sos'
        )
        
        # 2. Notch Filter (60 Hz) - Remove Line Noise
        # Bandstop filter is better than iirnotch for sos
        f0 = settings.LINE_NOISE_FREQ
        Q = 30.0
        self.sos_notch = signal.butter(
            4, 
            [(f0 - f0/Q)/nyq, (f0 + f0/Q)/nyq], 
            btype='bandstop', 
            output='sos'
        )

    def _init_stateful_filters(self):
        """Create stateful instances for live processing"""
        # We create one filter instance per band
        self.notch_filter = RealtimeFilter(self.sos_notch, settings.N_CHANNELS)
        self.gamma_filter = RealtimeFilter(self.sos_highgamma, settings.N_CHANNELS)
        
    def process_chunk(self, chunk: np.ndarray, band: str = "highgamma") -> np.ndarray:
        """
        Process a fresh data chunk through the pipeline.
        Pipeline: Raw Chunk -> Notch Filter -> Bandpass Filter -> Power
        """
        # 1. Remove Line Noise (60Hz)
        chunk_clean = self.notch_filter.process(chunk)
        
        # 2. Apply Target Band Filter
        if band == "highgamma":
            filtered = self.gamma_filter.process(chunk_clean)
        else:
            # Fallback for other bands (implement if needed)
            filtered = chunk_clean
            
        # 3. Compute Power (Log-Transformed)
        # Squaring gives power, Log stabilizes variance
        power = np.log1p(np.mean(filtered**2, axis=0))
        
        return power

    def extract_band_power(self, chunk: np.ndarray, band: str = "highgamma") -> np.ndarray:
        """Alias for process_chunk to maintain compatibility"""
        return self.process_chunk(chunk, band)

    def reset(self):
        """Reset all filters"""
        self.notch_filter.reset()
        self.gamma_filter.reset()

# --- IMPORTANT: Create the global instance ---
filter_bank = FilterBank()