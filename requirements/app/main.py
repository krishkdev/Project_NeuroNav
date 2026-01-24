"""
NeuroNav Compass Backend - Entry Point
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from .config import settings
from .api import routes, websocket

# Initialize FastAPI
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    description="Real-time BCI Signal Processing Backend with RL Guidance"
)

# CORS (Cross-Origin Resource Sharing)
# Allows the Frontend (running on a different port) to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow all for hackathon (safer: ["http://localhost:5173"])
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(routes.router, prefix="/api")

# WebSocket Endpoint
# Connects the high-performance streamer
app.add_api_websocket_route("/ws/stream", websocket.websocket_endpoint)

@app.get("/")
async def root():
    return {
        "message": "NeuroNav Compass Backend is Running",
        "status": "active",
        "mode": "RL-Enhanced"
    }

if __name__ == "__main__":
    # Dev run command
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)