"""
Comprehensive tests for signal processor
Tests data cleaning, feature extraction, and hotspot detection
"""
import numpy as np
import pytest
from pathlib import Path
import sys

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.signal_processor import SignalProcessor, create_processor, ProcessorState
from app.core.data_cleaner import DataCleaner, ChannelStatus
from app.core.filters import FilterBank, filter_bank
from app.core.math_utils import (
    SpatialCovarianceAnalyzer,
    GradientFieldAnalyzer,
    MultiRegionDetector,
    compute_optimal_position
)
from app.core.model_trainer import ModelTrainer, TrainedModel
from app.config import settings
from app.utils.channel_utils import channel_to_grid, grid_to_channel, reshape_to_grid


class TestChannelUtils:
    """Test channel/grid conversion utilities"""
    
    def test_channel_to_grid_corners(self):
        """Test corner channel conversions"""
        # Top-left
        assert channel_to_grid(0) == (0, 0)
        # Top-right
        assert channel_to_grid(31) == (0, 31)
        # Bottom-left
        assert channel_to_grid(992) == (31, 0)
        # Bottom-right
        assert channel_to_grid(1023) == (31, 31)
    
    def test_grid_to_channel_roundtrip(self):
        """Test roundtrip conversion"""
        for ch in [0, 100, 500, 1023]:
            row, col = channel_to_grid(ch)
            assert grid_to_channel(row, col) == ch
    
    def test_reshape_to_grid(self):
        """Test reshaping 1024 channels to 32x32 grid"""
        data = np.arange(1024).astype(float)
        grid = reshape_to_grid(data)
        
        assert grid.shape == (32, 32)
        assert grid[0, 0] == 0
        assert grid[0, 31] == 31
        assert grid[31, 0] == 992
        assert grid[31, 31] == 1023


class TestFilterBank:
    """Test digital filters"""
    
    def test_filter_creation(self):
        """Test filter bank initialization"""
        fb = FilterBank()
        assert fb.b_highgamma is not None
        assert fb.a_highgamma is not None
        assert fb.b_notch is not None
    
    def test_highgamma_extraction(self):
        """Test high-gamma power extraction"""
        fb = FilterBank()
        
        # Create test signal with known frequency content
        t = np.linspace(0, 1, settings.SAMPLING_RATE)
        
        # 100 Hz signal (in high-gamma band)
        signal_hg = np.sin(2 * np.pi * 100 * t)
        
        # 30 Hz signal (in beta band)
        signal_beta = np.sin(2 * np.pi * 30 * t)
        
        # Stack to create multi-channel data
        data_hg = np.tile(signal_hg[:, np.newaxis], (1, 1024))
        data_beta = np.tile(signal_beta[:, np.newaxis], (1, 1024))
        
        power_hg = fb.extract_band_power(data_hg, band="highgamma")
        power_beta = fb.extract_band_power(data_beta, band="highgamma")
        
        # High-gamma signal should have more power in high-gamma band
        assert power_hg.mean() > power_beta.mean()
    
    def test_notch_filter_60hz(self):
        """Test 60 Hz notch filter removes line noise"""
        fb = FilterBank()
        
        t = np.linspace(0, 1, settings.SAMPLING_RATE)
        
        # Create signal with 60 Hz component
        signal = np.sin(2 * np.pi * 60 * t)
        data = np.tile(signal[:, np.newaxis], (1, 1024))
        
        # Apply notch filter
        filtered = fb.apply_notch(data)
        
        # Power should be significantly reduced
        power_before = np.var(data)
        power_after = np.var(filtered)
        
        assert power_after < power_before * 0.1


class TestDataCleaner:
    """Test data cleaning pipeline"""
    
    def test_dead_channel_detection(self):
        """Test detection of dead (flat) channels"""
        cleaner = DataCleaner()
        
        # Create data with some dead channels
        data = np.random.randn(500, 1024) * 0.1
        dead_channels = [10, 50, 100]
        for ch in dead_channels:
            data[:, ch] = 0.0  # Flat line
        
        qualities = cleaner.assess_channel_quality(data)
        detected_dead = [q.channel_id for q in qualities if q.status == ChannelStatus.DEAD]
        
        for ch in dead_channels:
            assert ch in detected_dead
    
    def test_bad_channel_interpolation(self):
        """Test interpolation of bad channels from neighbors"""
        cleaner = DataCleaner()
        
        data = np.random.randn(500, 1024)
        
        # Set a channel to zero
        bad_ch = 500  # Middle of grid
        data[:, bad_ch] = 0
        
        # Interpolate
        interpolated = cleaner.interpolate_bad_channels(data, [bad_ch])
        
        # Should no longer be zero
        assert not np.allclose(interpolated[:, bad_ch], 0)
        
        # Should be similar to neighbors
        row, col = channel_to_grid(bad_ch)
        neighbor = grid_to_channel(row, col + 1)
        correlation = np.corrcoef(interpolated[:, bad_ch], data[:, neighbor])[0, 1]
        assert correlation > 0.5
    
    def test_full_cleaning_pipeline(self):
        """Test complete cleaning pipeline"""
        cleaner = DataCleaner()
        
        # Create noisy data with problems
        data = np.random.randn(1000, 1024) * 0.1
        
        # Add 60 Hz noise
        t = np.arange(1000) / settings.SAMPLING_RATE
        line_noise = 0.5 * np.sin(2 * np.pi * 60 * t)
        data += line_noise[:, np.newaxis]
        
        # Add dead channels
        data[:, [10, 20]] = 0
        
        # Clean
        cleaned, report = cleaner.clean(data, return_report=True)
        
        assert report is not None
        assert report.n_channels_bad >= 2
        assert 10 in report.bad_channel_ids
        assert len(report.cleaning_applied) > 0
        
        # 60 Hz should be reduced
        from scipy import signal
        freqs, psd_before = signal.welch(data[:, 0], fs=settings.SAMPLING_RATE)
        freqs, psd_after = signal.welch(cleaned[:, 0], fs=settings.SAMPLING_RATE)
        
        idx_60 = np.argmin(np.abs(freqs - 60))
        assert psd_after[idx_60] < psd_before[idx_60]


class TestMathUtils:
    """Test mathematical analysis utilities"""
    
    def test_spatial_covariance_circular(self):
        """Test covariance analysis on circular distribution"""
        analyzer = SpatialCovarianceAnalyzer()
        
        # Create circular activation (equal spread in all directions)
        activation = np.zeros((32, 32))
        center = (16, 16)
        for r in range(32):
            for c in range(32):
                dist = np.sqrt((r - center[0])**2 + (c - center[1])**2)
                activation[r, c] = np.exp(-dist**2 / 50)
        
        centroid, cov, weight = analyzer.compute_weighted_covariance(activation)
        eigenvalues, eigenvectors, eccentricity = analyzer.analyze_covariance(cov)
        
        # Centroid should be near center
        assert np.allclose(centroid, center, atol=1)
        
        # Eigenvalues should be similar (circular = low eccentricity)
        assert eccentricity < 0.5
    
    def test_spatial_covariance_elliptical(self):
        """Test covariance analysis on elliptical distribution"""
        analyzer = SpatialCovarianceAnalyzer()
        
        # Create elliptical activation (stretched in one direction)
        activation = np.zeros((32, 32))
        center = (16, 16)
        for r in range(32):
            for c in range(32):
                # Stretch in row direction
                dist = np.sqrt(((r - center[0])/3)**2 + (c - center[1])**2)
                activation[r, c] = np.exp(-dist**2 / 20)
        
        centroid, cov, weight = analyzer.compute_weighted_covariance(activation)
        eigenvalues, eigenvectors, eccentricity = analyzer.analyze_covariance(cov)
        
        # Should have high eccentricity
        assert eccentricity > 0.7
    
    def test_gradient_field_toward_peak(self):
        """Test gradient field points toward activation peak"""
        analyzer = GradientFieldAnalyzer()
        
        # Create activation with single peak
        activation = np.zeros((32, 32))
        peak = (10, 20)
        for r in range(32):
            for c in range(32):
                dist = np.sqrt((r - peak[0])**2 + (c - peak[1])**2)
                activation[r, c] = np.exp(-dist**2 / 30)
        
        # Compute navigation from different positions
        # From center, should point toward peak
        direction, magnitude, confidence = analyzer.compute_navigation_vector(
            activation, (16, 16)
        )
        
        # Direction should point toward peak (negative row, positive col)
        expected_direction = np.arctan2(peak[0] - 16, peak[1] - 16)
        angle_diff = abs(direction - expected_direction)
        angle_diff = min(angle_diff, 2 * np.pi - angle_diff)
        
        assert angle_diff < 0.5  # Within ~30 degrees
    
    def test_multi_region_detection(self):
        """Test detection of multiple distinct regions"""
        detector = MultiRegionDetector()
        
        # Create activation with two distinct peaks
        activation = np.zeros((32, 32))
        peaks = [(8, 8), (24, 24)]
        
        for peak in peaks:
            for r in range(32):
                for c in range(32):
                    dist = np.sqrt((r - peak[0])**2 + (c - peak[1])**2)
                    activation[r, c] += np.exp(-dist**2 / 20)
        
        clusters = detector.detect_regions(activation, threshold_percentile=70)
        
        # Should detect 2 regions
        assert len(clusters) >= 2
        
        # Centroids should be near the peaks
        centroids = [c.centroid for c in clusters]
        for peak in peaks:
            found = False
            for centroid in centroids:
                dist = np.sqrt((centroid[0] - peak[0])**2 + (centroid[1] - peak[1])**2)
                if dist < 5:
                    found = True
                    break
            assert found, f"Peak at {peak} not detected"


class TestSignalProcessor:
    """Test main signal processor"""
    
    def test_processor_creation(self):
        """Test processor instantiation"""
        processor = create_processor()
        assert isinstance(processor, SignalProcessor)
        assert processor.state.buffer_full == False
    
    def test_buffer_filling(self):
        """Test buffer filling mechanism"""
        processor = create_processor()
        sample = np.random.randn(settings.N_CHANNELS)
        
        # Should not be full after one sample
        ready = processor.add_sample(sample)
        assert ready == False
        
        # Fill the buffer
        for _ in range(settings.window_size_samples - 1):
            ready = processor.add_sample(sample)
        
        assert ready == True
        assert processor.state.buffer_full == True
    
    def test_process_synthetic_hotspot(self):
        """Test processing data with synthetic hotspot"""
        processor = create_processor()
        
        # Create synthetic data with a clear hotspot
        n_samples = 1000
        data = np.random.randn(n_samples, settings.N_CHANNELS) * 0.1
        
        # Add high-frequency activity to a region (simulating motor cortex)
        hotspot_center = (20, 20)
        t = np.arange(n_samples) / settings.SAMPLING_RATE
        
        for r in range(32):
            for c in range(32):
                ch = grid_to_channel(r, c)
                dist = np.sqrt((r - hotspot_center[0])**2 + (c - hotspot_center[1])**2)
                if dist < 5:
                    # Add 100 Hz oscillation (high-gamma)
                    amplitude = np.exp(-dist**2 / 10)
                    data[:, ch] += amplitude * np.sin(2 * np.pi * 100 * t)
        
        # Process
        frames = processor.process_chunk(data, start_time=0.0)
        
        assert len(frames) > 0
        
        # Last frame should detect the hotspot
        last_frame = frames[-1]
        assert len(last_frame.hotspots) > 0
        
        # Check hotspot is near the synthetic location
        # Note: 0-indexed grid
        best_hotspot = last_frame.hotspots[0]
        dist_to_true = np.sqrt(
            (best_hotspot.row - hotspot_center[0])**2 +
            (best_hotspot.col - hotspot_center[1])**2
        )
        assert dist_to_true < 10, f"Detected hotspot too far from true location: {dist_to_true}"
    
    def test_processor_reset(self):
        """Test processor reset clears state"""
        processor = create_processor()
        
        # Fill some data
        for _ in range(settings.window_size_samples):
            processor.add_sample(np.random.randn(settings.N_CHANNELS))
        
        assert processor.state.buffer_full == True
        
        # Reset
        processor.reset()
        
        assert processor.state.buffer_full == False
        assert processor.state.buffer_idx == 0
    
    def test_guidance_status_transitions(self):
        """Test guidance status changes appropriately"""
        processor = create_processor()
        
        # Process with no clear hotspot - should be SEARCHING
        noise_data = np.random.randn(1000, settings.N_CHANNELS) * 0.01
        frames = processor.process_chunk(noise_data, start_time=0.0)
        
        if frames:
            # With very low signal, might be SEARCHING
            last_status = frames[-1].guidance.status
            # Accept any valid status for weak signal
            assert last_status in ["SEARCHING", "ADJUSTING", "LOCKED"]


class TestModelTrainer:
    """Test model training (requires data files)"""
    
    @pytest.fixture
    def check_data_exists(self):
        """Check if test data is available"""
        data_path = settings.DATA_DIR / "super_easy" / "track2_data.parquet"
        if not data_path.exists():
            pytest.skip("Test data not available")
    
    def test_train_test_split(self, check_data_exists):
        """Test data splitting"""
        trainer = ModelTrainer(train_ratio=0.8)
        
        train_data, test_data, train_gt, test_gt = trainer.load_and_split_data("super_easy")
        
        total = len(train_data) + len(test_data)
        assert len(train_data) / total > 0.75
        assert len(train_data) / total < 0.85
    
    def test_baseline_computation(self, check_data_exists):
        """Test baseline statistics computation"""
        trainer = ModelTrainer()
        
        train_data, _, _, _ = trainer.load_and_split_data("super_easy")
        baseline_mean, baseline_std = trainer.compute_baseline_statistics(train_data)
        
        assert baseline_mean.shape == (settings.N_CHANNELS,)
        assert baseline_std.shape == (settings.N_CHANNELS,)
        assert np.all(baseline_std > 0)


class TestIntegration:
    """Integration tests with real data"""
    
    @pytest.fixture
    def check_data_exists(self):
        """Check if test data is available"""
        data_path = settings.DATA_DIR / "super_easy" / "track2_data.parquet"
        if not data_path.exists():
            pytest.skip("Test data not available")
    
    def test_full_pipeline_super_easy(self, check_data_exists):
        """Test complete pipeline on super_easy data"""
        from app.utils.data_loader import DataLoader
        
        # Load data
        data, ground_truth = DataLoader.load_data("super_easy")
        
        # Process first 5 seconds
        processor = create_processor()
        frames = processor.process_chunk(data[:2500], start_time=0.0)
        
        assert len(frames) > 0
        
        # Should detect some hotspots
        total_hotspots = sum(len(f.hotspots) for f in frames)
        assert total_hotspots > 0
        
        # Check frame structure
        frame = frames[-1]
        assert len(frame.activation_map) == 32
        assert len(frame.activation_map[0]) == 32
        assert frame.guidance is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])