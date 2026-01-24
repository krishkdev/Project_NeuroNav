"""
Tests for advanced signal processing features:
- Velocity Tuning Analysis
- Kalman Filtering
- GMM Clustering
"""
import numpy as np
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.velocity_tuning import (
    VelocityTuningAnalyzer,
    TuningDirection,
    OnlineVelocityEstimator
)
from app.core.kalman_tracker import (
    KalmanFilter2D,
    MultiHotspotTracker,
    SingleHotspotTracker,
    TrackState
)
from app.core.gmm_clustering import (
    AdaptiveGMMClusterer,
    TemporalGMMTracker,
    compute_cluster_overlap
)
from app.core.enhanced_processor import (
    EnhancedSignalProcessor,
    create_enhanced_processor
)
from app.config import settings


class TestVelocityTuning:
    """Test velocity tuning analysis"""
    
    def test_analyzer_initialization(self):
        """Test analyzer creates correctly"""
        analyzer = VelocityTuningAnalyzer()
        assert analyzer.history_length == 100
        assert len(analyzer.activation_history) == 0
    
    def test_add_observations(self):
        """Test adding observations"""
        analyzer = VelocityTuningAnalyzer(history_length=50)
        
        for i in range(60):
            activation = np.random.randn(32, 32)
            vx = np.sin(i * 0.1)
            vy = np.cos(i * 0.1)
            analyzer.add_observation(activation, vx, vy)
        
        # Should maintain history length
        assert len(analyzer.activation_history) == 50
    
    def test_correlation_computation(self):
        """Test correlation map computation"""
        analyzer = VelocityTuningAnalyzer()
        
        # Create synthetic data with known correlation
        # Region at (10, 10) correlates with positive Vx
        for i in range(50):
            activation = np.random.randn(32, 32) * 0.1
            vx = np.sin(i * 0.2)
            vy = np.cos(i * 0.3)
            
            # Add correlated activity at (10, 10)
            activation[8:12, 8:12] += vx * 2  # Strong positive correlation with Vx
            
            analyzer.add_observation(activation, vx, vy)
        
        vx_corr, vy_corr = analyzer.compute_correlation_maps()
        
        # Region around (10, 10) should have high Vx correlation
        assert vx_corr[10, 10] > 0.3
    
    def test_tuned_region_detection(self):
        """Test detection of velocity-tuned regions"""
        analyzer = VelocityTuningAnalyzer()
        
        # Create data with Vx+ region at (8, 8) and Vy+ region at (24, 24)
        for i in range(100):
            activation = np.random.randn(32, 32) * 0.05
            vx = np.sin(i * 0.1)
            vy = np.cos(i * 0.1)
            
            # Vx+ region
            if vx > 0:
                activation[6:10, 6:10] += vx * 3
            
            # Vy+ region  
            if vy > 0:
                activation[22:26, 22:26] += vy * 3
            
            analyzer.add_observation(activation, vx, vy)
        
        regions = analyzer.detect_tuned_regions(min_correlation=0.2)
        
        # Should detect at least 2 regions
        assert len(regions) >= 2
        
        # Check directions are identified
        directions = [r.direction for r in regions]
        assert TuningDirection.VX_POS in directions or TuningDirection.VY_POS in directions
    
    def test_velocity_estimator(self):
        """Test velocity estimation from activation"""
        estimator = OnlineVelocityEstimator()
        
        # Create training data
        n_samples = 200
        activations = np.random.randn(n_samples, 1024)
        vx = np.sin(np.arange(n_samples) * 0.1)
        vy = np.cos(np.arange(n_samples) * 0.1)
        
        # Add correlation
        for i in range(n_samples):
            activations[i, :100] += vx[i] * 2  # First 100 channels correlate with Vx
            activations[i, 500:600] += vy[i] * 2  # Channels 500-600 correlate with Vy
        
        # Train
        estimator.train(activations, vx, vy)
        assert estimator.is_trained
        
        # Test prediction
        test_activation = np.zeros(1024)
        test_activation[:100] = 1.0  # Should predict positive Vx
        
        pred_vx, pred_vy = estimator.predict(test_activation)
        assert pred_vx > 0  # Should be positive


class TestKalmanFilter:
    """Test Kalman filter tracking"""
    
    def test_kalman_initialization(self):
        """Test Kalman filter initialization"""
        kf = KalmanFilter2D()
        state = kf.initialize((15.0, 16.0))
        
        assert state.position == (15.0, 16.0)
        assert state.velocity == (0.0, 0.0)
    
    def test_kalman_predict(self):
        """Test prediction step"""
        kf = KalmanFilter2D(dt=1.0)
        state = kf.initialize((10.0, 10.0), velocity=(1.0, 2.0))
        
        # Predict
        predicted = kf.predict(state)
        
        # Position should move according to velocity
        assert abs(predicted.position[0] - 11.0) < 0.1
        assert abs(predicted.position[1] - 12.0) < 0.1
    
    def test_kalman_update(self):
        """Test measurement update"""
        kf = KalmanFilter2D()
        state = kf.initialize((10.0, 10.0))
        
        # Predict (no movement expected)
        state = kf.predict(state)
        
        # Update with measurement at different position
        state = kf.update(state, (12.0, 11.0))
        
        # Position should move toward measurement
        assert state.position[0] > 10.0
        assert state.position[1] > 10.0
    
    def test_kalman_smoothing(self):
        """Test that Kalman filter smooths noisy measurements"""
        kf = KalmanFilter2D(measurement_noise=5.0)
        state = kf.initialize((15.0, 15.0))
        
        positions = []
        true_pos = 15.0
        
        for i in range(50):
            # Noisy measurement around true position
            measurement = (true_pos + np.random.randn() * 3, 
                          true_pos + np.random.randn() * 3)
            
            state = kf.predict(state)
            state = kf.update(state, measurement)
            positions.append(state.position)
        
        # Filtered positions should be less noisy than measurements
        pos_array = np.array(positions)
        assert np.std(pos_array[:, 0]) < 3.0  # Less than measurement noise
    
    def test_multi_tracker(self):
        """Test multi-target tracking"""
        tracker = MultiHotspotTracker(max_tracks=4)
        
        # Simulate two moving targets
        for i in range(20):
            detections = [
                (10.0 + i * 0.5, 10.0),  # Target 1 moving right
                (20.0, 20.0 - i * 0.3),  # Target 2 moving up
            ]
            
            tracked = tracker.update(detections)
        
        # Should have 2 confirmed tracks
        positions = tracker.get_all_positions()
        assert len(positions) >= 2
    
    def test_single_tracker(self):
        """Test single hotspot tracker"""
        tracker = SingleHotspotTracker()
        
        for i in range(20):
            # Noisy measurements around (15, 15)
            measurement = (15.0 + np.random.randn(), 15.0 + np.random.randn())
            row, col, conf = tracker.update(measurement)
        
        # Should be close to true position
        assert abs(row - 15.0) < 3.0
        assert abs(col - 15.0) < 3.0
        assert conf > 0.5


class TestGMMClustering:
    """Test Gaussian Mixture Model clustering"""
    
    def test_gmm_single_cluster(self):
        """Test GMM with single cluster"""
        clusterer = AdaptiveGMMClusterer(min_components=1, max_components=4)
        
        # Create activation with single peak
        activation = np.zeros((32, 32))
        for r in range(32):
            for c in range(32):
                dist = np.sqrt((r - 16)**2 + (c - 16)**2)
                activation[r, c] = np.exp(-dist**2 / 50)
        
        result = clusterer.fit(activation)
        
        # Should detect 1 cluster
        assert len(result.clusters) >= 1
        
        # Cluster should be near center
        if result.clusters:
            centroid = result.clusters[0].centroid
            assert abs(centroid[0] - 16) < 5
            assert abs(centroid[1] - 16) < 5
    
    def test_gmm_multiple_clusters(self):
        """Test GMM with multiple clusters"""
        clusterer = AdaptiveGMMClusterer(min_components=1, max_components=4)
        
        # Create activation with two peaks
        activation = np.zeros((32, 32))
        peaks = [(8, 8), (24, 24)]
        
        for peak in peaks:
            for r in range(32):
                for c in range(32):
                    dist = np.sqrt((r - peak[0])**2 + (c - peak[1])**2)
                    activation[r, c] += np.exp(-dist**2 / 30)
        
        result = clusterer.fit(activation)
        
        # Should detect 2 clusters
        assert len(result.clusters) >= 2
    
    def test_gmm_cluster_properties(self):
        """Test cluster property computation"""
        clusterer = AdaptiveGMMClusterer()
        
        # Create elliptical activation
        activation = np.zeros((32, 32))
        for r in range(32):
            for c in range(32):
                # Ellipse stretched in column direction
                dist = np.sqrt(((r - 16)/2)**2 + ((c - 16)/4)**2)
                activation[r, c] = np.exp(-dist**2 / 10)
        
        result = clusterer.fit(activation, n_components=1)
        
        if result.clusters:
            cluster = result.clusters[0]
            
            # Should have non-zero area
            assert cluster.area > 0
            
            # Should be eccentric (elliptical)
            assert cluster.eccentricity > 0.3
    
    def test_temporal_gmm_tracker(self):
        """Test temporal tracking of GMM clusters"""
        tracker = TemporalGMMTracker(min_persistence=3)
        
        # Simulate stable cluster
        for i in range(10):
            activation = np.zeros((32, 32))
            # Add some noise to position
            center = (16 + np.random.randn() * 0.5, 16 + np.random.randn() * 0.5)
            for r in range(32):
                for c in range(32):
                    dist = np.sqrt((r - center[0])**2 + (c - center[1])**2)
                    activation[r, c] = np.exp(-dist**2 / 40)
            
            clusters = tracker.update(activation)
        
        # Should have stable cluster after persistence period
        stable = tracker.get_stable_regions()
        assert len(stable) >= 1
    
    def test_cluster_overlap(self):
        """Test cluster overlap computation"""
        from app.core.gmm_clustering import GMMCluster
        
        # Two identical clusters
        c1 = GMMCluster(
            cluster_id=0,
            mean=np.array([16.0, 16.0]),
            covariance=np.eye(2) * 4,
            weight=0.5,
            responsibility=np.array([])
        )
        c2 = GMMCluster(
            cluster_id=1,
            mean=np.array([16.0, 16.0]),
            covariance=np.eye(2) * 4,
            weight=0.5,
            responsibility=np.array([])
        )
        
        overlap = compute_cluster_overlap(c1, c2)
        assert overlap > 0.9  # Nearly identical
        
        # Two distant clusters
        c3 = GMMCluster(
            cluster_id=2,
            mean=np.array([0.0, 0.0]),
            covariance=np.eye(2),
            weight=0.5,
            responsibility=np.array([])
        )
        
        overlap_distant = compute_cluster_overlap(c1, c3)
        assert overlap_distant < 0.1  # Very different


class TestEnhancedProcessor:
    """Test enhanced signal processor"""
    
    def test_processor_creation(self):
        """Test processor instantiation"""
        processor = create_enhanced_processor()
        assert isinstance(processor, EnhancedSignalProcessor)
    
    def test_processor_with_synthetic_data(self):
        """Test processing synthetic data"""
        processor = create_enhanced_processor(
            use_velocity_tuning=True,
            use_kalman_filter=True,
            use_gmm_clustering=True
        )
        
        # Create synthetic data
        n_samples = 1000
        data = np.random.randn(n_samples, settings.N_CHANNELS) * 0.1
        
        # Add hotspot with 100 Hz activity
        t = np.arange(n_samples) / settings.SAMPLING_RATE
        for r in range(10, 20):
            for c in range(10, 20):
                ch = r * 32 + c
                data[:, ch] += np.sin(2 * np.pi * 100 * t)
        
        # Create velocity signal
        velocities = np.column_stack([
            np.sin(t * 2),  # Vx
            np.cos(t * 2)   # Vy
        ])
        
        # Process
        frames = processor.process_chunk(data, start_time=0.0, velocities=velocities)
        
        # Should produce frames
        assert len(frames) > 0
        
        # Last frame should have hotspot detection
        last_frame = frames[-1]
        assert last_frame.activation_map is not None
        assert last_frame.guidance is not None
    
    def test_processor_reset(self):
        """Test processor reset"""
        processor = create_enhanced_processor()
        
        # Process some data
        data = np.random.randn(500, settings.N_CHANNELS)
        processor.process_chunk(data, start_time=0.0)
        
        assert processor.state.buffer_full == True
        
        # Reset
        processor.reset()
        
        assert processor.state.buffer_full == False
        assert processor.state.frame_count == 0


class TestIntegration:
    """Integration tests combining all features"""
    
    @pytest.fixture
    def check_data_exists(self):
        """Check if test data is available"""
        data_path = settings.DATA_DIR / "super_easy" / "track2_data.parquet"
        if not data_path.exists():
            pytest.skip("Test data not available")
    
    def test_full_pipeline_with_real_data(self, check_data_exists):
        """Test complete pipeline on real data"""
        from app.utils.data_loader import DataLoader
        
        # Load data
        data, ground_truth = DataLoader.load_data("super_easy")
        
        # Create processor
        processor = create_enhanced_processor()
        
        # Process first 5 seconds with velocity
        n_samples = min(2500, len(data))
        
        if ground_truth is not None:
            velocities = ground_truth[['vx', 'vy']].values[:n_samples]
        else:
            velocities = None
        
        frames = processor.process_chunk(
            data[:n_samples],
            start_time=0.0,
            velocities=velocities
        )
        
        assert len(frames) > 0
        
        # Check frame has all expected fields
        frame = frames[-1]
        assert hasattr(frame, 'tuned_regions')
        assert hasattr(frame, 'filtered_positions')
        assert hasattr(frame, 'gmm_clusters')
        
        print(f"\nProcessed {len(frames)} frames")
        print(f"Hotspots detected: {len(frame.hotspots)}")
        print(f"Tuned regions: {len(frame.tuned_regions)}")
        print(f"GMM clusters: {len(frame.gmm_clusters)}")
        print(f"Guidance status: {frame.guidance.status}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])