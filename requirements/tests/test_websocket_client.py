"""
Test WebSocket client - run this to verify backend is working
Save as: server/test_websocket_client.py
"""
import asyncio
import websockets
import json


async def probe_backend():
    uri = "ws://localhost:8000/ws/stream"
    print(f"🔌 Connecting to {uri}...")
    
    try:
        async with websockets.connect(uri) as ws:
            # Wait for connection message
            msg = await ws.recv()
            data = json.loads(msg)
            print(f"✅ Connected: {data.get('message')}")
            print(f"   Config: {data.get('config')}")
            
            # Start streaming
            print("\n▶️ Starting stream (hard @ 2x speed)...")
            await ws.send(json.dumps({
                "action": "start",
                "difficulty": "hard",
                "speed": 2.0
            }))
            
            # Receive frames
            frame_count = 0
            try:
                while True:
                    msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    data = json.loads(msg)
                    msg_type = data.get("type", "frame")
                    
                    if msg_type == "stream_started":
                        print(f"📊 Stream started: {data.get('n_samples')} samples, "
                              f"{data.get('duration_seconds'):.1f}s")
                    
                    elif msg_type == "error":
                        print(f"❌ Error: {data.get('message')}")
                        break
                    
                    elif msg_type == "stream_complete":
                        print(f"\n✅ Stream complete! Total frames: {frame_count}")
                        break
                    
                    elif msg_type == "frame":
                        frame_count += 1
                        # Show progress every 10 frames
                        if frame_count % 10 == 0:
                            progress = data.get("progress", 0) * 100
                            hotspots = data.get("hotspots", [])
                            # FIX: guidance is an object, status is nested inside it
                            guidance = data.get("guidance", {})
                            status = guidance.get("status", "unknown")
                            confidence = guidance.get("confidence", 0)
                            print(f"   Frame {frame_count}: {progress:.1f}% | "
                                  f"Hotspots: {len(hotspots)} | "
                                  f"Status: {status} | Conf: {confidence:.2f}")
                    
                    # Stop after 100 frames for testing
                    if frame_count >= 100:
                        print("\n⏹️ Stopping after 100 frames (test complete)")
                        await ws.send(json.dumps({"action": "stop"}))
                        break
                        
            except asyncio.TimeoutError:
                print("⏱️ Timeout waiting for data")
            
    except ConnectionRefusedError:
        print("❌ Connection refused - is the backend running?")
        print("   Run: python run.py")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("=" * 50)
    print("🧪 Compass Backend WebSocket Test")
    print("=" * 50)
    asyncio.run(probe_backend())