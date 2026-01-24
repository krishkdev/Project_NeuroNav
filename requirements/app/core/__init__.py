"""
Core signal processing modules

This package contains:
- signal_processor: Main processing pipeline
- enhanced_processor: Production processor with advanced features
- filters: Digital filter bank (bandpass, notch)
- data_cleaner: Bad channel detection and interpolation
- hotspot_detector: Basic hotspot detection
- math_utils: Advanced mathematical analysis (covariance, gradients)
- model_trainer: Training and calibration with ground truth
- velocity_tuning: Direction-selective region analysis
- kalman_tracker: Smooth state estimation
- gmm_clustering: Probabilistic clustering
"""
from .signal_processor import SignalProcessor, create_processor
from .enhanced_processor import EnhancedSignalProcessor, create_enhanced_processor
from .filters import FilterBank, filter_bank
from .data_cleaner import DataCleaner, ChannelStatus, CleaningReport
from .hotspot_detector import HotspotDetector, GuidanceComputer
from .math_utils import (
    SpatialCovarianceAnalyzer,
    GradientFieldAnalyzer,
    MultiRegionDetector,
    VectorField,
    SpatialCluster,
    compute_optimal_position,
    compute_mahalanobis_distance
)
from .model_trainer import ModelTrainer, TrainedModel, TrainingMetrics
from .velocity_tuning import (
    VelocityTuningAnalyzer,
    TunedRegion,
    TuningDirection,
    OnlineVelocityEstimator
)
from .kalman_tracker import (
    KalmanFilter2D,
    MultiHotspotTracker,
    SingleHotspotTracker,
    TrackState
)
from .gmm_clustering import (
    AdaptiveGMMClusterer,
    TemporalGMMTracker,
    GMMCluster,
    GMMResult
)

__all__ = [
    # Signal processing
    "SignalProcessor",
    "create_processor",
    "EnhancedSignalProcessor",
    "create_enhanced_processor",
    "FilterBank",
    "filter_bank",
    
    # Data cleaning
    "DataCleaner",
    "ChannelStatus",
    "CleaningReport",
    
    # Detection
    "HotspotDetector",
    "GuidanceComputer",
    
    # Math utilities
    "SpatialCovarianceAnalyzer",
    "GradientFieldAnalyzer",
    "MultiRegionDetector",
    "VectorField",
    "SpatialCluster",
    "compute_optimal_position",
    "compute_mahalanobis_distance",
    
    # Training
    "ModelTrainer",
    "TrainedModel",
    "TrainingMetrics",
    
    # Velocity tuning
    "VelocityTuningAnalyzer",
    "TunedRegion",
    "TuningDirection",
    "OnlineVelocityEstimator",
    
    # Kalman tracking
    "KalmanFilter2D",
    "MultiHotspotTracker",
    "SingleHotspotTracker",
    "TrackState",
    
    # GMM clustering
    "AdaptiveGMMClusterer",
    "TemporalGMMTracker",
    "GMMCluster",
    "GMMResult"
]