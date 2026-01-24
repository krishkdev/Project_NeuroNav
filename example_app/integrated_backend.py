# """
# Integrated Backend - Using Teammate's Production Processor
# ===========================================================

# This integrates the HighGammaPreprocessor from your teammate
# with the WebSocket streaming infrastructure.

# Author: Your Team
# """

# import asyncio
# import websockets
# import json
# import numpy as np
# import time
# import sys
# from typing import Set, Optional, Dict, Any

# # Import teammate's processor
# from process_batch import (
#     HighGammaPreprocessor,
#     ProcessorState,
#     init_processor,
#     process_batch as process_batch_func,
#     weighted_centroid
# )


# class IntegratedBackend:
#     """
#     Complete backend using teammate's production processor.
#     """
    
#     def __init__(
#         self,
#         data_stream_url: str = "ws://localhost:8765",
#         frontend_host: str = "localhost",
#         frontend_port: int = 8766,
#         window_ms: int = 200,          # 200ms rolling window
#         update_rate: int = 30,         # 30 Hz to frontend
#         top_k: int = 80,               # Top 80 pixels for centroid
#         power_tau_ms: float = 300.0,   # Power smoothing
#         z_tau_ms: float = 10000.0,     # Z-score baseline
#     ):
#         """
#         Initialize integrated backend.
        
#         Args:
#             data_stream_url: Data stream WebSocket URL
#             frontend_host: Frontend server host
#             frontend_port: Frontend server port
#             window_ms: Rolling window size in milliseconds
#             update_rate: Frontend update rate in Hz
#             top_k: Number of top pixels for weighted centroid
#             power_tau_ms: Power envelope smoothing time constant
#             z_tau_ms: Z-score normalization time constant
#         """
#         # Connection settings
#         self.data_stream_url = data_stream_url
#         self.frontend_host = frontend_host
#         self.frontend_port = frontend_port
#         self.update_rate = update_rate
#         self.update_interval = 1.0 / update_rate
        
#         # Initialize teammate's processor
#         self.processor_state = init_processor(
#             fs=500.0,
#             window_ms=window_ms,
#             top_k=top_k,
#             power_tau_ms=power_tau_ms,
#             z_tau_ms=z_tau_ms,
#             clip_z=5.0
#         )
        
#         # Frontend clients
#         self.frontend_clients: Set[websockets.WebSocketServerProtocol] = set()
        
#         # Rate limiting
#         self.last_update_time = 0.0
        
#         # Statistics
#         self.batches_processed = 0
#         self.frames_sent = 0
#         self.start_time = None
        
#         # Centroid smoothing (additional layer)
#         self.smoothed_centroid = None
#         self.centroid_alpha = 0.3  # EMA smoothing factor
    
#     def smooth_centroid(self, new_centroid):
#         """
#         Apply additional temporal smoothing to centroid.
        
#         Your teammate's code already does heavy smoothing in the rolling window,
#         but this adds one more layer for ultra-stable visual tracking.
#         """
#         if new_centroid is None or new_centroid == [None, None]:
#             return self.smoothed_centroid
        
#         if self.smoothed_centroid is None:
#             self.smoothed_centroid = new_centroid
#             return new_centroid
        
#         # Exponential moving average
#         smoothed = [
#             self.centroid_alpha * new_centroid[0] + (1 - self.centroid_alpha) * self.smoothed_centroid[0],
#             self.centroid_alpha * new_centroid[1] + (1 - self.centroid_alpha) * self.smoothed_centroid[1]
#         ]
        
#         self.smoothed_centroid = smoothed
#         return smoothed
    
#     def compute_guidance(self, centroid):
#         """
#         Compute guidance direction and metrics from centroid.
        
#         Args:
#             centroid: [row, col] or [None, None]
            
#         Returns:
#             Dictionary with guidance information
#         """
#         if centroid is None or centroid == [None, None] or centroid[0] is None:
#             return {
#                 'direction': 'NO SIGNAL',
#                 'distance': 0.0,
#                 'angle': 0,
#                 'score': 0.0,
#                 'arrow': [0.0, 0.0]
#             }
        
#         # Target is center (15.5, 15.5) for 0-indexed 32x32 grid
#         # But your teammate uses 0-31 indexing, so center is 15.5
#         target_row = 15.5
#         target_col = 15.5
        
#         # Compute offset
#         delta_row = target_row - centroid[0]
#         delta_col = target_col - centroid[1]
        
#         # Distance
#         distance = np.sqrt(delta_row**2 + delta_col**2)
        
#         # Angle (0° = North/Up, 90° = East/Right, 180° = South/Down, 270° = West/Left)
#         # In grid: row increases DOWN, col increases RIGHT
#         # We want: angle points toward where we need to MOVE
#         # If centroid is ABOVE (low row), delta_row is POSITIVE, we need to move DOWN (180°)
#         angle = np.arctan2(delta_col, -delta_row) * 180 / np.pi
#         if angle < 0:
#             angle += 360
        
#         # Alignment score (0-100)
#         max_distance = np.sqrt(15.5**2 + 15.5**2)  # Corner to center
#         score = max(0.0, 100.0 * (1.0 - distance / max_distance))
        
#         # Direction
#         if distance < 1.0:
#             direction = 'CENTERED'
#         elif abs(delta_col) > abs(delta_row):
#             direction = 'RIGHT' if delta_col > 0 else 'LEFT'
#         else:
#             direction = 'UP' if delta_row > 0 else 'DOWN'
        
#         # Arrow vector (for visualization)
#         arrow = [float(delta_col), float(-delta_row)]
        
#         return {
#             'direction': direction,
#             'distance': float(distance),
#             'angle': float(angle),
#             'score': float(score),
#             'arrow': arrow,
#             'vector_rc': [float(delta_row), float(delta_col)]  # Raw vector
#         }
    
#     # ========================================================================
#     # DATA STREAM CLIENT
#     # ========================================================================
    
#     async def connect_to_data_stream(self):
#         """Connect to neural data stream and process."""
#         print(f"📡 Connecting to: {self.data_stream_url}")
        
#         try:
#             async with websockets.connect(self.data_stream_url) as ws:
#                 print(f"✅ Connected to data stream!")
                
#                 async for message in ws:
#                     try:
#                         data = json.loads(message)
                        
#                         if data['type'] == 'init':
#                             await self.handle_init(data)
                        
#                         elif data['type'] == 'sample_batch':
#                             await self.handle_sample_batch(data)
                    
#                     except Exception as e:
#                         print(f"⚠️  Processing error: {e}")
#                         import traceback
#                         traceback.print_exc()
#                         continue
        
#         except Exception as e:
#             print(f"❌ Connection error: {e}")
    
#     async def handle_init(self, data):
#         """Handle initialization message."""
#         print(f"✅ Initialized:")
#         print(f"   Channels: {len(data['channels_coords'])}")
#         print(f"   Grid: {data['grid_size']}×{data['grid_size']}")
#         print(f"   Sampling rate: {data['fs']} Hz")
#         print()
#         print(f"⚙️  Processor Configuration:")
#         print(f"   Window: {self.processor_state.window_ms}ms")
#         print(f"   Top-K: {self.processor_state.top_k} pixels")
#         print(f"   Update rate: {self.update_rate} Hz")
#         print()
        
#         self.start_time = time.time()
    
#     async def handle_sample_batch(self, data):
#         """Process incoming neural data batch."""
#         neural_data = np.array(data['neural_data'], dtype=np.float32)  # (batch_size, 1024)
#         start_time_s = data['start_time_s']
        
#         # Handle 1023 channels (pad if needed)
#         if neural_data.shape[1] == 1023:
#             padded = np.zeros((neural_data.shape[0], 1024), dtype=np.float32)
#             padded[:, :1023] = neural_data
#             neural_data = padded
        
#         # Process with teammate's code
#         start_process = time.time()
#         result = process_batch_func(
#             state=self.processor_state,
#             neural_batch=neural_data,
#             start_time_s=start_time_s
#         )
#         processing_time_ms = (time.time() - start_process) * 1000
        
#         self.batches_processed += 1
        
#         # Check if ready to send to frontend (rate limiting)
#         current_time = time.time()
#         if (current_time - self.last_update_time) >= self.update_interval:
#             await self.send_to_frontend(result, processing_time_ms, start_time_s)
#             self.last_update_time = current_time
    
#     async def send_to_frontend(self, result, processing_time_ms, timestamp):
#         """Format and send results to frontend."""
        
#         # Extract data from teammate's result
#         centroid_raw = result['centroid_rc']  # [row, col] or [None, None]
        
#         # Apply additional smoothing
#         centroid_smooth = self.smooth_centroid(centroid_raw)
        
#         # Compute guidance using smoothed centroid
#         guidance = self.compute_guidance(centroid_smooth)
        
#         # Get heatmap (last sample from processed batch)
#         neural_processed = np.array(result['neural_data'])  # (batch, 1024)
#         last_frame = neural_processed[-1]  # (1024,)
#         hotspot_map = last_frame.reshape(32, 32)
        
#         # Normalize hotspot map to [0, 1] for visualization
#         if hotspot_map.max() > hotspot_map.min():
#             hotspot_map = (hotspot_map - hotspot_map.min()) / (hotspot_map.max() - hotspot_map.min())
#         else:
#             hotspot_map = np.zeros((32, 32))
        
#         self.frames_sent += 1
        
#         # Log progress
#         if self.frames_sent % 10 == 0:
#             elapsed = time.time() - self.start_time if self.start_time else 0
#             print(f"Frame {self.frames_sent:3d} | "
#                   f"Score: {guidance['score']:5.1f} | "
#                   f"Direction: {guidance['direction']:8s} | "
#                   f"Distance: {guidance['distance']:4.1f} | "
#                   f"Latency: {processing_time_ms:4.1f}ms | "
#                   f"Time: {elapsed:5.1f}s")
        
#         # Format message for frontend
#         message = {
#             'type': 'processed_data',
#             'timestamp': timestamp,
#             'hotspot_map': hotspot_map.tolist(),
#             'centroid': centroid_smooth,
#             'centroid_raw': centroid_raw,  # Include raw for debugging
#             'guidance': {
#                 'direction': guidance['direction'],
#                 'distance': guidance['distance'],
#                 'angle': guidance['angle'],
#                 'score': guidance['score'],
#                 'arrow': guidance['arrow']
#             },
#             'metrics': {
#                 'max_intensity': float(hotspot_map.max()),
#                 'mean_intensity': float(hotspot_map.mean()),
#                 'processing_time_ms': float(processing_time_ms)
#             }
#         }
        
#         # Broadcast to frontend
#         await self.broadcast(message)
    
#     # ========================================================================
#     # FRONTEND SERVER
#     # ========================================================================
    
#     async def frontend_handler(self, websocket):
#         """Handle frontend WebSocket connection."""
#         self.frontend_clients.add(websocket)
#         print(f"✅ Frontend connected ({len(self.frontend_clients)} clients)")
        
#         try:
#             async for _ in websocket:
#                 pass
#         except:
#             pass
#         finally:
#             self.frontend_clients.discard(websocket)
#             print(f"❌ Frontend disconnected")
    
#     async def broadcast(self, message):
#         """Broadcast to all frontend clients."""
#         if not self.frontend_clients:
#             return
        
#         message_str = json.dumps(message)
        
#         await asyncio.gather(
#             *[client.send(message_str) for client in self.frontend_clients],
#             return_exceptions=True
#         )
    
#     async def start_frontend_server(self):
#         """Start WebSocket server for frontend."""
#         print(f"🌐 Frontend server: ws://{self.frontend_host}:{self.frontend_port}")
        
#         async with websockets.serve(
#             self.frontend_handler,
#             self.frontend_host,
#             self.frontend_port
#         ):
#             print(f"✅ Frontend server ready")
#             print()
#             await asyncio.Future()
    
#     # ========================================================================
#     # MAIN
#     # ========================================================================
    
#     async def run(self):
#         """Run the complete backend system."""
#         print("="*70)
#         print("INTEGRATED BACKEND - PRODUCTION PROCESSOR")
#         print("="*70)
#         print()
#         print("Using teammate's HighGammaPreprocessor:")
#         print("  • Notch filters (60Hz, 120Hz)")
#         print("  • High-gamma bandpass (70-150 Hz)")
#         print("  • Power + EMA + Z-score")
#         print("  • Weighted top-K centroid")
#         print()
        
#         await asyncio.gather(
#             self.start_frontend_server(),
#             self.connect_to_data_stream()
#         )


# def main():
#     """Entry point."""
#     print("""
# ╔══════════════════════════════════════════════════════════════════════╗
# ║            INTEGRATED BACKEND - PRODUCTION READY                     ║
# ║                                                                       ║
# ║  This backend uses your teammate's production-grade processor       ║
# ║  with proper filtering, noise handling, and centroid calculation.   ║
# ║                                                                       ║
# ║  FEATURES:                                                           ║
# ║  • 60Hz notch filter (removes electrical noise)                     ║
# ║  • High-gamma extraction (70-150 Hz)                                ║
# ║  • Robust to bad channels and artifacts                             ║
# ║  • Weighted centroid (top-K pixels only)                            ║
# ║  • Temporal smoothing for stable guidance                           ║
# ║                                                                       ║
# ║  SETUP:                                                              ║
# ║  Terminal 1: uv run python -m scripts.stream_data --from-file data/hard/  ║
# ║  Terminal 2: python integrated_backend.py                            ║
# ║  Terminal 3: python -m http.server 8000                              ║
# ║  Browser: http://localhost:8000/frontend_clinical.html               ║
# ║                                                                       ║
# ╚══════════════════════════════════════════════════════════════════════╝
#     """)
    
#     backend = IntegratedBackend(
#         window_ms=200,
#         update_rate=30,
#         top_k=80,
#         power_tau_ms=300.0,   # Smooth visuals
#         z_tau_ms=10000.0      # Stable baseline
#     )
    
#     try:
#         asyncio.run(backend.run())
#     except KeyboardInterrupt:
#         print(f"\n\n✅ Stopped")
#         print(f"   Batches processed: {backend.batches_processed}")
#         print(f"   Frames sent: {backend.frames_sent}")


# if __name__ == "__main__":
#     main()
"""
Integrated Backend - Using Teammate's Production Processor
===========================================================

This integrates the HighGammaPreprocessor from your teammate
with the WebSocket streaming infrastructure.

Author: Your Team
"""

import asyncio
import websockets
import json
import numpy as np
import time
import sys
from typing import Set, Optional, Dict, Any

# Import teammate's processor
from process_batch import (
    HighGammaPreprocessor,
    ProcessorState,
    init_processor,
    process_batch as process_batch_func,
    weighted_centroid
)


class IntegratedBackend:
    """
    Complete backend using teammate's production processor.
    """
    
    def __init__(
        self,
        data_stream_url: str = "ws://192.168.1.139:8764/stream",
        frontend_host: str = "localhost",
        frontend_port: int = 8766,
        window_ms: int = 200,          # 200ms rolling window
        update_rate: int = 30,         # 30 Hz to frontend
        top_k: int = 80,               # Top 80 pixels for centroid
        power_tau_ms: float = 300.0,   # Power smoothing
        z_tau_ms: float = 10000.0,     # Z-score baseline
    ):
        """
        Initialize integrated backend.
        
        Args:
            data_stream_url: Data stream WebSocket URL
            frontend_host: Frontend server host
            frontend_port: Frontend server port
            window_ms: Rolling window size in milliseconds
            update_rate: Frontend update rate in Hz
            top_k: Number of top pixels for weighted centroid
            power_tau_ms: Power envelope smoothing time constant
            z_tau_ms: Z-score normalization time constant
        """
        # Connection settings
        self.data_stream_url = data_stream_url
        self.frontend_host = frontend_host
        self.frontend_port = frontend_port
        self.update_rate = update_rate
        self.update_interval = 1.0 / update_rate
        
        # Initialize teammate's processor
        self.processor_state = init_processor(
            fs=500.0,
            window_ms=window_ms,
            top_k=top_k,
            power_tau_ms=power_tau_ms,
            z_tau_ms=z_tau_ms,
            clip_z=5.0
        )
        
        # Frontend clients
        self.frontend_clients: Set[websockets.WebSocketServerProtocol] = set()
        
        # Rate limiting
        self.last_update_time = 0.0
        
        # Statistics
        self.batches_processed = 0
        self.frames_sent = 0
        self.start_time = None
        
        # Centroid smoothing (additional layer)
        self.smoothed_centroid = None
        self.centroid_alpha = 0.3  # EMA smoothing factor
    
    def smooth_centroid(self, new_centroid):
        """
        Apply additional temporal smoothing to centroid.
        
        Your teammate's code already does heavy smoothing in the rolling window,
        but this adds one more layer for ultra-stable visual tracking.
        """
        if new_centroid is None or new_centroid == [None, None]:
            return self.smoothed_centroid
        
        if self.smoothed_centroid is None:
            self.smoothed_centroid = new_centroid
            return new_centroid
        
        # Exponential moving average
        smoothed = [
            self.centroid_alpha * new_centroid[0] + (1 - self.centroid_alpha) * self.smoothed_centroid[0],
            self.centroid_alpha * new_centroid[1] + (1 - self.centroid_alpha) * self.smoothed_centroid[1]
        ]
        
        self.smoothed_centroid = smoothed
        return smoothed
    
    def compute_guidance(self, centroid):
        """
        Compute guidance direction and metrics from centroid.
        
        Args:
            centroid: [row, col] or [None, None]
            
        Returns:
            Dictionary with guidance information
        """
        if centroid is None or centroid == [None, None] or centroid[0] is None:
            return {
                'direction': 'NO SIGNAL',
                'distance': 0.0,
                'angle': 0,
                'score': 0.0,
                'arrow': [0.0, 0.0]
            }
        
        # Target is center (15.5, 15.5) for 0-indexed 32x32 grid
        # But your teammate uses 0-31 indexing, so center is 15.5
        target_row = 15.5
        target_col = 15.5
        
        # Compute offset
        delta_row = target_row - centroid[0]
        delta_col = target_col - centroid[1]
        
        # Distance
        distance = np.sqrt(delta_row**2 + delta_col**2)
        
        # Angle (0° = North, 90° = East, 180° = South, 270° = West, clockwise)
        # Negate delta_col to fix E/W flip in screen coordinates
        angle = np.arctan2(-delta_col, -delta_row) * 180 / np.pi
        if angle < 0:
            angle += 360
        
        # Alignment score (0-100)
        max_distance = np.sqrt(15.5**2 + 15.5**2)  # Corner to center
        score = max(0.0, 100.0 * (1.0 - distance / max_distance))
        
        # Direction
        if distance < 5.0:
            direction = 'FOUND IT'
        elif abs(delta_col) > abs(delta_row):
            direction = 'LEFT' if delta_col > 0 else 'RIGHT'
        else:
            direction = 'UP' if delta_row > 0 else 'DOWN'
        
        # Arrow vector (for visualization)
        arrow = [float(delta_col), float(-delta_row)]
        
        return {
            'direction': direction,
            'distance': float(distance),
            'angle': float(angle),
            'score': float(score),
            'arrow': arrow,
            'vector_rc': [float(delta_row), float(delta_col)]  # Raw vector
        }
    
    # ========================================================================
    # DATA STREAM CLIENT
    # ========================================================================
    
    async def connect_to_data_stream(self):
        """Connect to neural data stream and process."""
        print(f"📡 Connecting to: {self.data_stream_url}")
        
        try:
            async with websockets.connect(self.data_stream_url) as ws:
                print(f"✅ Connected to data stream!")
                
                async for message in ws:
                    try:
                        data = json.loads(message)
                        
                        if data['type'] == 'init':
                            await self.handle_init(data)
                        
                        elif data['type'] == 'sample_batch':
                            await self.handle_sample_batch(data)
                    
                    except Exception as e:
                        print(f"⚠️  Processing error: {e}")
                        import traceback
                        traceback.print_exc()
                        continue
        
        except Exception as e:
            print(f"❌ Connection error: {e}")
    
    async def handle_init(self, data):
        """Handle initialization message."""
        print(f"✅ Initialized:")
        print(f"   Channels: {len(data['channels_coords'])}")
        print(f"   Grid: {data['grid_size']}×{data['grid_size']}")
        print(f"   Sampling rate: {data['fs']} Hz")
        print()
        print(f"⚙️  Processor Configuration:")
        print(f"   Window: {self.processor_state.window_ms}ms")
        print(f"   Top-K: {self.processor_state.top_k} pixels")
        print(f"   Update rate: {self.update_rate} Hz")
        print()
        
        self.start_time = time.time()
    
    async def handle_sample_batch(self, data):
        """Process incoming neural data batch."""
        neural_data = np.array(data['neural_data'], dtype=np.float32)  # (batch_size, 1024)
        start_time_s = data['start_time_s']
        
        # Handle 1023 channels (pad if needed)
        if neural_data.shape[1] == 1023:
            padded = np.zeros((neural_data.shape[0], 1024), dtype=np.float32)
            padded[:, :1023] = neural_data
            neural_data = padded
        
        # Process with teammate's code
        start_process = time.time()
        result = process_batch_func(
            state=self.processor_state,
            neural_batch=neural_data,
            start_time_s=start_time_s
        )
        processing_time_ms = (time.time() - start_process) * 1000
        
        self.batches_processed += 1
        
        # Check if ready to send to frontend (rate limiting)
        current_time = time.time()
        if (current_time - self.last_update_time) >= self.update_interval:
            await self.send_to_frontend(result, processing_time_ms, start_time_s)
            self.last_update_time = current_time
    
    async def send_to_frontend(self, result, processing_time_ms, timestamp):
        """Format and send results to frontend."""
        
        # Extract data from teammate's result
        centroid_raw = result['centroid_rc']  # [row, col] or [None, None]
        
        # Apply additional smoothing
        centroid_smooth = self.smooth_centroid(centroid_raw)
        
        # Compute guidance using smoothed centroid
        guidance = self.compute_guidance(centroid_smooth)
        
        # Get heatmap (last sample from processed batch)
        neural_processed = np.array(result['neural_data'])  # (batch, 1024)
        last_frame = neural_processed[-1]  # (1024,)
        hotspot_map = last_frame.reshape(32, 32)
        
        # Normalize hotspot map to [0, 1] for visualization
        if hotspot_map.max() > hotspot_map.min():
            hotspot_map = (hotspot_map - hotspot_map.min()) / (hotspot_map.max() - hotspot_map.min())
        else:
            hotspot_map = np.zeros((32, 32))
        
        self.frames_sent += 1
        
        # Log progress
        if self.frames_sent % 10 == 0:
            elapsed = time.time() - self.start_time if self.start_time else 0
            print(f"Frame {self.frames_sent:3d} | "
                  f"Score: {guidance['score']:5.1f} | "
                  f"Direction: {guidance['direction']:8s} | "
                  f"Distance: {guidance['distance']:4.1f} | "
                  f"Latency: {processing_time_ms:4.1f}ms | "
                  f"Time: {elapsed:5.1f}s")
        
        # Format message for frontend
        message = {
            'type': 'processed_data',
            'timestamp': timestamp,
            'hotspot_map': hotspot_map.tolist(),
            'centroid': centroid_smooth,
            'centroid_raw': centroid_raw,  # Include raw for debugging
            'guidance': {
                'direction': guidance['direction'],
                'distance': guidance['distance'],
                'angle': guidance['angle'],
                'score': guidance['score'],
                'arrow': guidance['arrow']
            },
            'metrics': {
                'max_intensity': float(hotspot_map.max()),
                'mean_intensity': float(hotspot_map.mean()),
                'processing_time_ms': float(processing_time_ms)
            }
        }
        
        # Broadcast to frontend
        await self.broadcast(message)
    
    # ========================================================================
    # FRONTEND SERVER
    # ========================================================================
    
    async def frontend_handler(self, websocket):
        """Handle frontend WebSocket connection."""
        self.frontend_clients.add(websocket)
        print(f"✅ Frontend connected ({len(self.frontend_clients)} clients)")
        
        try:
            async for _ in websocket:
                pass
        except:
            pass
        finally:
            self.frontend_clients.discard(websocket)
            print(f"❌ Frontend disconnected")
    
    async def broadcast(self, message):
        """Broadcast to all frontend clients."""
        if not self.frontend_clients:
            return
        
        message_str = json.dumps(message)
        
        await asyncio.gather(
            *[client.send(message_str) for client in self.frontend_clients],
            return_exceptions=True
        )
    
    async def start_frontend_server(self):
        """Start WebSocket server for frontend."""
        print(f"🌐 Frontend server: ws://{self.frontend_host}:{self.frontend_port}")
        
        async with websockets.serve(
            self.frontend_handler,
            self.frontend_host,
            self.frontend_port
        ):
            print(f"✅ Frontend server ready")
            print()
            await asyncio.Future()
    
    # ========================================================================
    # MAIN
    # ========================================================================
    
    async def run(self):
        """Run the complete backend system."""
        print("="*70)
        print("INTEGRATED BACKEND - PRODUCTION PROCESSOR")
        print("="*70)
        print()
        print("Using teammate's HighGammaPreprocessor:")
        print("  • Notch filters (60Hz, 120Hz)")
        print("  • High-gamma bandpass (70-150 Hz)")
        print("  • Power + EMA + Z-score")
        print("  • Weighted top-K centroid")
        print()
        
        await asyncio.gather(
            self.start_frontend_server(),
            self.connect_to_data_stream()
        )


def main():
    """Entry point."""
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║            INTEGRATED BACKEND - PRODUCTION READY                     ║
║                                                                       ║
║  This backend uses your teammate's production-grade processor       ║
║  with proper filtering, noise handling, and centroid calculation.   ║
║                                                                       ║
║  FEATURES:                                                           ║
║  • 60Hz notch filter (removes electrical noise)                     ║
║  • High-gamma extraction (70-150 Hz)                                ║
║  • Robust to bad channels and artifacts                             ║
║  • Weighted centroid (top-K pixels only)                            ║
║  • Temporal smoothing for stable guidance                           ║
║                                                                       ║
║  SETUP:                                                              ║
║  Terminal 1: uv run python -m scripts.stream_data --from-file data/hard/  ║
║  Terminal 2: python integrated_backend.py                            ║
║  Terminal 3: python -m http.server 8000                              ║
║  Browser: http://localhost:8000/frontend_clinical.html               ║
║                                                                       ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    backend = IntegratedBackend(
        window_ms=200,
        update_rate=30,
        top_k=80,
        power_tau_ms=300.0,   # Smooth visuals
        z_tau_ms=10000.0      # Stable baseline
    )
    
    try:
        asyncio.run(backend.run())
    except KeyboardInterrupt:
        print(f"\n\n✅ Stopped")
        print(f"   Batches processed: {backend.batches_processed}")
        print(f"   Frames sent: {backend.frames_sent}")


if __name__ == "__main__":
    main()