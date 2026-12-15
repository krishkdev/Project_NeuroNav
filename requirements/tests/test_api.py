"""
API and WebSocket tests
Tests REST endpoints and WebSocket streaming
"""
import pytest
import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient
from fastapi.websockets import WebSocket
import httpx

from app.main import app
from app.config import settings


# Test client
client = TestClient(app)


class TestRESTEndpoints:
    """Test REST API endpoints"""
    
    def test_root_endpoint(self):
        """Test root endpoint returns app info"""
        response = client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert "NeuroNav" in data["message"]
        assert "status" in data
        assert data["status"] == "active"
    
    def test_health_check(self):
        """Test health check endpoint"""
        response = client.get("/api/")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "healthy"
        assert "app_name" in data
    
    def test_get_config(self):
        """Test configuration endpoint"""
        response = client.get("/api/config")
        assert response.status_code == 200
        
        data = response.json()
        assert data["sampling_rate"] == settings.SAMPLING_RATE
        assert data["grid_size"] == settings.GRID_SIZE
        assert data["n_channels"] == settings.N_CHANNELS
        assert "highgamma_band" in data
    
    def test_list_difficulties(self):
        """Test difficulties listing"""
        response = client.get("/api/difficulties")
        # May return empty list if no data downloaded
        assert response.status_code == 200
        
        data = response.json()
        assert isinstance(data, list)
    
    def test_data_info_not_found(self):
        """Test data info for non-existent dataset"""
        response = client.get("/api/data/nonexistent/info")
        assert response.status_code == 404
    
    @pytest.fixture
    def check_data_exists(self):
        """Check if test data is available"""
        data_path = settings.DATA_DIR / "super_easy" / "track2_data.parquet"
        if not data_path.exists():
            pytest.skip("Test data not available")
    
    def test_data_info_exists(self, check_data_exists):
        """Test data info for existing dataset"""
        response = client.get("/api/data/super_easy/info")
        assert response.status_code == 200
        
        data = response.json()
        assert data["difficulty"] == "super_easy"
        assert data["n_channels"] == 1024
        assert "duration_seconds" in data
        assert "has_ground_truth" in data
    
    def test_clear_cache(self):
        """Test cache clearing"""
        response = client.post("/api/cache/clear")
        assert response.status_code == 200
        assert response.json()["status"] == "cache cleared"


class TestWebSocket:
    """Test WebSocket endpoints"""
    
    def test_websocket_connect(self):
        """Test WebSocket connection"""
        with client.websocket_connect("/ws/stream") as websocket:
            # Should receive connected message
            data = websocket.receive_json()
            assert data["type"] == "connected"
            assert "config" in data
    
    def test_websocket_invalid_action(self):
        """Test WebSocket handles invalid actions"""
        with client.websocket_connect("/ws/stream") as websocket:
            # Consume connected message
            websocket.receive_json()
            
            # Send invalid action
            websocket.send_json({"action": "invalid_action"})
            
            response = websocket.receive_json()
            assert response["type"] == "error"
    
    def test_websocket_stop_without_start(self):
        """Test stopping without starting is handled"""
        with client.websocket_connect("/ws/stream") as websocket:
            # Consume connected message
            websocket.receive_json()
            
            # Send stop without start
            websocket.send_json({"action": "stop"})
            
            response = websocket.receive_json()
            assert response["type"] == "stream_stopped"
    
    def test_websocket_reset(self):
        """Test processor reset"""
        with client.websocket_connect("/ws/stream") as websocket:
            # Consume connected message
            websocket.receive_json()
            
            # Send reset
            websocket.send_json({"action": "reset"})
            
            # Should get stopped then reset confirmation
            responses = []
            for _ in range(2):
                try:
                    responses.append(websocket.receive_json())
                except Exception:
                    break
            
            types = [r["type"] for r in responses]
            assert "processor_reset" in types or "stream_stopped" in types
    
    @pytest.fixture
    def check_data_exists(self):
        """Check if test data is available"""
        data_path = settings.DATA_DIR / "super_easy" / "track2_data.parquet"
        if not data_path.exists():
            pytest.skip("Test data not available")
    
    def test_websocket_start_stream(self, check_data_exists):
        """Test starting a data stream"""
        with client.websocket_connect("/ws/stream") as websocket:
            # Consume connected message
            websocket.receive_json()
            
            # Start stream
            websocket.send_json({
                "action": "start",
                "difficulty": "super_easy",
                "speed": 10.0  # Fast for testing
            })
            
            # Should receive started confirmation
            response = websocket.receive_json()
            assert response["type"] == "stream_started"
            assert response["difficulty"] == "super_easy"
            
            # Should receive at least one frame
            frame = websocket.receive_json()
            assert frame["type"] == "frame"
            assert "activation_map" in frame
            assert "hotspots" in frame
            assert "guidance" in frame
            
            # Stop stream
            websocket.send_json({"action": "stop"})
    
    def test_websocket_frame_structure(self, check_data_exists):
        """Test frame data structure"""
        with client.websocket_connect("/ws/stream") as websocket:
            # Consume connected message
            websocket.receive_json()
            
            # Start stream
            websocket.send_json({
                "action": "start",
                "difficulty": "super_easy",
                "speed": 10.0
            })
            
            # Skip started message
            websocket.receive_json()
            
            # Get a frame
            frame = websocket.receive_json()
            
            # Verify structure
            assert frame["type"] == "frame"
            assert isinstance(frame["timestamp"], (int, float))
            
            # Activation map should be 32x32
            activation = frame["activation_map"]
            assert len(activation) == 32
            assert len(activation[0]) == 32
            
            # Hotspots should be list
            hotspots = frame["hotspots"]
            assert isinstance(hotspots, list)
            
            # Guidance should have required fields
            guidance = frame["guidance"]
            assert "status" in guidance
            assert "confidence" in guidance
            assert "offset_row" in guidance
            assert "offset_col" in guidance
            
            # Bad channels should be list
            assert isinstance(frame["bad_channels"], list)
            
            # Stop
            websocket.send_json({"action": "stop"})
    
    def test_websocket_pause_resume(self, check_data_exists):
        """Test pause and resume functionality"""
        with client.websocket_connect("/ws/stream") as websocket:
            # Consume connected message
            websocket.receive_json()
            
            # Start stream
            websocket.send_json({
                "action": "start",
                "difficulty": "super_easy",
                "speed": 10.0
            })
            
            # Skip started message and get a frame
            websocket.receive_json()
            websocket.receive_json()
            
            # Pause
            websocket.send_json({"action": "pause"})
            response = websocket.receive_json()
            assert response["type"] == "stream_paused"
            
            # Resume
            websocket.send_json({"action": "resume"})
            response = websocket.receive_json()
            assert response["type"] == "stream_resumed"
            
            # Should continue getting frames
            frame = websocket.receive_json()
            assert frame["type"] == "frame"
            
            # Stop
            websocket.send_json({"action": "stop"})
    
    def test_websocket_ground_truth_included(self, check_data_exists):
        """Test ground truth is included in frames"""
        with client.websocket_connect("/ws/stream") as websocket:
            # Consume connected message
            websocket.receive_json()
            
            # Start stream
            websocket.send_json({
                "action": "start",
                "difficulty": "super_easy",
                "speed": 10.0
            })
            
            # Skip started
            started = websocket.receive_json()
            if started.get("has_ground_truth"):
                # Get a frame
                frame = websocket.receive_json()
                
                # Should have ground truth
                if "ground_truth" in frame and frame["ground_truth"]:
                    gt = frame["ground_truth"]
                    assert "vx" in gt
                    assert "vy" in gt
                    assert "vx_pos" in gt
            
            # Stop
            websocket.send_json({"action": "stop"})


class TestSchemas:
    """Test Pydantic schemas"""
    
    def test_hotspot_schema(self):
        """Test Hotspot schema validation"""
        from app.models.schemas import Hotspot
        
        # Valid hotspot
        h = Hotspot(row=15.5, col=16.0, intensity=0.8, size=10)
        assert h.row == 15.5
        
        # Invalid row (out of range)
        with pytest.raises(Exception):
            Hotspot(row=35.0, col=16.0, intensity=0.8, size=10)
    
    def test_guidance_schema(self):
        """Test Guidance schema"""
        from app.models.schemas import Guidance, GuidanceStatus
        
        # LOCKED status
        g = Guidance(
            status=GuidanceStatus.LOCKED,
            direction=None,
            magnitude=0.0,
            confidence=0.9,
            offset_row=0.5,
            offset_col=-0.3
        )
        assert g.status == GuidanceStatus.LOCKED
        
        # ADJUSTING status
        g = Guidance(
            status=GuidanceStatus.ADJUSTING,
            direction=1.57,
            magnitude=0.7,
            confidence=0.8,
            offset_row=5.0,
            offset_col=3.0
        )
        assert g.direction == 1.57
    
    def test_processed_frame_schema(self):
        """Test ProcessedFrame schema"""
        from app.models.schemas import ProcessedFrame, Hotspot, Guidance, GuidanceStatus
        
        frame = ProcessedFrame(
            timestamp=1.5,
            activation_map=[[0.0] * 32 for _ in range(32)],
            hotspots=[
                Hotspot(row=15.0, col=16.0, intensity=0.9, size=12)
            ],
            guidance=Guidance(
                status=GuidanceStatus.ADJUSTING,
                direction=0.5,
                magnitude=0.3,
                confidence=0.85,
                offset_row=2.0,
                offset_col=1.5
            ),
            bad_channels=[10, 20],
            progress=0.25
        )
        
        assert frame.timestamp == 1.5
        assert len(frame.hotspots) == 1
        assert frame.guidance.status == GuidanceStatus.ADJUSTING


class TestErrorHandling:
    """Test error handling"""
    
    def test_invalid_json_websocket(self):
        """Test handling of invalid JSON in WebSocket"""
        with client.websocket_connect("/ws/stream") as websocket:
            # Consume connected message
            websocket.receive_json()
            
            # Send invalid message (missing action)
            websocket.send_json({})
            
            response = websocket.receive_json()
            assert response["type"] == "error"
    
    def test_nonexistent_difficulty(self):
        """Test handling of non-existent difficulty"""
        with client.websocket_connect("/ws/stream") as websocket:
            # Consume connected message
            websocket.receive_json()
            
            # Try to start with non-existent difficulty
            websocket.send_json({
                "action": "start",
                "difficulty": "impossible"
            })
            
            response = websocket.receive_json()
            assert response["type"] == "error"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])