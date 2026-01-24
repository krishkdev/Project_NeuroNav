#!/usr/bin/env python
"""
Quick start script for NeuroNav Compass Backend
Usage: python run.py [--reload] [--host HOST] [--port PORT]
"""
import argparse
import uvicorn
from app.config import settings

def main():
    parser = argparse.ArgumentParser(description="Run Compass Backend Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    
    args = parser.parse_args()
    
    print(f"""
    ╔═══════════════════════════════════════════════════════╗
    ║           🧭 NEURONAV COMPASS BACKEND                 ║
    ╠═══════════════════════════════════════════════════════╣
    ║  Mode:        RL-Enhanced (Stateful)                  ║
    ║  REST API:    http://{args.host}:{args.port}/api          ║
    ║  WebSocket:   ws://{args.host}:{args.port}/ws/stream      ║
    ║  Docs:        http://{args.host}:{args.port}/docs         ║
    ╚═══════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=1,
        log_level="info"
    )

if __name__ == "__main__":
    main()