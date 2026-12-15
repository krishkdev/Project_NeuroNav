"""
WebSocket handlers for real-time neural data streaming
"""
import asyncio
import numpy as np  # <-- THIS WAS MISSING!
from typing import Optional, Dict, Any
from pathlib import Path
from fastapi import WebSocket, WebSocketDisconnect
from enum import Enum

from ..config import settings
from ..utils.data_loader import DataLoader
from ..core.signal_processor import create_processor, SignalProcessor
from ..core.enhanced_processor import create_enhanced_processor, EnhancedSignalProcessor
from ..core.model_trainer import TrainedModel
from ..models.schemas import ProcessedFrame, GroundTruth, GroundTruthRegion


class StreamState(Enum):
    IDLE = "idle"
    STREAMING = "streaming"
    PAUSED = "paused"


class ConnectionManager:
    """Manages WebSocket connections"""
    
    def __init__(self):
        self.active_connections: list[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        return len(self.active_connections)
    
    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        return len(self.active_connections)
    
    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                pass


manager = ConnectionManager()


def load_trained_model() -> Optional[TrainedModel]:
    """Load trained model if available"""
    model_path = settings.MODEL_DIR / "trained_model.json"
    if model_path.exists():
        try:
            return TrainedModel.load(model_path)
        except Exception as e:
            print(f"Warning: Could not load trained model: {e}")
    return None


class StreamSession:
    """Manages a single streaming session"""
    
    def __init__(self, websocket: WebSocket):
        self.websocket = websocket
        # Note: Ensure SignalProcessor is updated to the vectorized version
        self.processor: Optional[SignalProcessor] = None 
        self.state = StreamState.IDLE
        self.current_task: Optional[asyncio.Task] = None
        self.difficulty: str = settings.DEFAULT_DIFFICULTY
        self.speed: float = 1.0
        
        # Try to load trained model (Optional)
        self.trained_model = load_trained_model()
    
    async def send(self, message: dict):
        """Send message to client"""
        try:
            await self.websocket.send_json(message)
        except Exception as e:
            print(f"Send error: {e}")
    
    async def send_error(self, message: str):
        await self.send({"type": "error", "message": message})
    
    async def send_info(self, message: str):
        await self.send({"type": "info", "message": message})
    
    def extract_ground_truth(self, gt_row) -> Optional[dict]:
        """Extract ground truth (Simplified to dict for speed)"""
        try:
            # Returning simple dict is faster than Pydantic objects for streaming
            return {
                "vx": float(gt_row.get("vx", 0)),
                "vy": float(gt_row.get("vy", 0)),
                "target_pos": {
                    "row": float(gt_row.get("vx_pos_center_row", 0)),
                    "col": float(gt_row.get("vx_pos_center_col", 0))
                }
            }
        except Exception:
            return None
    
    async def stream_data(self):
        """Optimized streaming loop with Vectorization (No internal for-loops)"""
        try:
            # 1. Load Data
            print(f"📂 Loading data for difficulty: {self.difficulty}")
            data, ground_truth = DataLoader.load_data(self.difficulty)
            source = DataLoader.get_provenance(self.difficulty)
            n_samples = len(data)
            print(f"✅ Loaded {n_samples} samples")
            
            # Notify Client
            await self.send({
                "type": "stream_started",
                "source": source,
                "difficulty": self.difficulty,
                "n_samples": n_samples,
                "duration_seconds": n_samples / settings.SAMPLING_RATE
            })
            
            # 2. Initialize Processor
            # Make sure SignalProcessor has the 'process_chunk_vectorized' method!
            self.processor = create_processor(trained_model=self.trained_model)
            print("🧠 Using Processor")
            
            # 3. Timing Setup
            # Calculate chunk size based on frame rate (e.g., 2000Hz / 60fps = 33 samples per frame)
            chunk_size = int(settings.SAMPLING_RATE / settings.FRAME_OUTPUT_HZ)
            target_frame_interval = 1.0 / settings.FRAME_OUTPUT_HZ / self.speed
            
            sample_idx = 0
            frame_count = 0
            
            # 4. Main High-Speed Loop
            while self.state in (StreamState.STREAMING, StreamState.PAUSED) and sample_idx < n_samples:
                loop_start_time = asyncio.get_event_loop().time()
                
                # Handle Pause
                while self.state == StreamState.PAUSED:
                    await asyncio.sleep(0.1)
                    if self.state == StreamState.IDLE: return
                
                # A. Grab Chunk (Slice array directly)
                chunk_end = min(sample_idx + chunk_size, n_samples)
                chunk = data[sample_idx:chunk_end]
                timestamp = sample_idx / settings.SAMPLING_RATE
                
                # B. Process Entire Chunk at Once
                # We assume process_chunk_vectorized returns a DICT (not Pydantic model)
                result = self.processor.process_chunk_vectorized(chunk, timestamp)
                
                # C. Send Result
                if result:
                    # Add progress & ground truth
                    result['type'] = 'frame'
                    result['source'] = source
                    result['progress'] = sample_idx / n_samples
                    
                    if ground_truth is not None:
                        # Get GT for the current timestamp
                        gt_idx = min(int(timestamp * settings.SAMPLING_RATE), len(ground_truth) - 1)
                        result['ground_truth'] = self.extract_ground_truth(ground_truth.iloc[gt_idx])
                    
                    await self.send(result)
                    frame_count += 1
                
                # Advance Index
                sample_idx = chunk_end
                
                # D. Drift Correction (Smart Sleep)
                # Calculates exactly how long to sleep to maintain 60FPS
                processing_time = asyncio.get_event_loop().time() - loop_start_time
                sleep_time = max(0.0, target_frame_interval - processing_time)
                await asyncio.sleep(sleep_time)

            # Stream Complete
            print(f"✅ Stream complete: {frame_count} frames sent")
            await self.send({
                "type": "stream_complete",
                "total_frames": frame_count
            })

        # --- Error Handling Blocks (Fixes Pylance Error) ---
        except FileNotFoundError:
            print(f"❌ Dataset not found: {self.difficulty}")
            await self.send_error(f"Dataset not found: {self.difficulty}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"❌ Stream error: {e}")
            await self.send_error(f"Stream error: {str(e)}")
        finally:
            self.state = StreamState.IDLE
            print("⏹️ Stream session ended")

    async def handle_start(self, data: dict):
        """Handle start command"""
        if self.state in (StreamState.STREAMING, StreamState.PAUSED):
            await self.send_error("Already streaming. Send 'stop' first.")
            return
        
        try:
            speed = float(data.get("speed", 1.0))
        except (TypeError, ValueError):
            speed = float("nan")
        if not 0 < speed <= 100:
            await self.send_error("speed must be a number in (0, 100]")
            return
        self.difficulty = data.get("difficulty", settings.DEFAULT_DIFFICULTY)
        self.speed = speed
        self.state = StreamState.STREAMING
        
        print(f"▶️ Starting stream: {self.difficulty} @ {self.speed}x speed")
        self.current_task = asyncio.create_task(self.stream_data())
    
    async def handle_stop(self):
        """Handle stop command"""
        self.state = StreamState.IDLE
        if self.current_task:
            self.current_task.cancel()
            try:
                await self.current_task
            except asyncio.CancelledError:
                pass
            self.current_task = None
        print("⏹️ Stream stopped")
        await self.send({"type": "stream_stopped"})
    
    async def handle_pause(self):
        if self.state == StreamState.STREAMING:
            self.state = StreamState.PAUSED
            print("⏸️ Stream paused")
            await self.send({"type": "stream_paused"})
    
    async def handle_resume(self):
        if self.state == StreamState.PAUSED:
            self.state = StreamState.STREAMING
            print("▶️ Stream resumed")
            await self.send({"type": "stream_resumed"})
            
    async def handle_reset(self):
        await self.handle_stop()
        self.processor = None
        print("🔄 Processor reset")
        await self.send({"type": "processor_reset"})
    
    async def handle_message(self, message: dict):
        """Route incoming messages to appropriate handler"""
        action = message.get("action", "")
        
        handlers = {
            "start": lambda: self.handle_start(message),
            "stop": self.handle_stop,
            "pause": self.handle_pause,
            "resume": self.handle_resume,
            "reset": self.handle_reset
        }
        
        handler = handlers.get(action)
        if handler:
            await handler()
        else:
            await self.send_error(f"Unknown action: {action}")

async def websocket_endpoint(websocket: WebSocket):
    """Main WebSocket endpoint handler"""
    n_connections = await manager.connect(websocket)
    print(f"📡 Client connected. Total: {n_connections}")
    
    session = StreamSession(websocket)
    
    try:
        # Send welcome message
        await session.send({
            "type": "connected",
            "contract_version": 1,
            "message": "Connected to Compass Backend",
            "config": {
                "sampling_rate": settings.SAMPLING_RATE,
                "grid_size": settings.GRID_SIZE,
                "frame_output_hz": settings.FRAME_OUTPUT_HZ
            }
        })
        
        # Message loop
        while True:
            message = await websocket.receive_json()
            await session.handle_message(message)
    
    except WebSocketDisconnect:
        print("📡 Client disconnected (WebSocketDisconnect)")
    except Exception as e:
        print(f"❌ WebSocket error: {e}")
    finally:
        await session.handle_stop()
        n_connections = manager.disconnect(websocket)
        print(f"📡 Client disconnected. Total: {n_connections}")