"""
Pydantic models for API request/response schemas
"""
from pydantic import BaseModel, Field
from typing import Optional, Literal, List, Dict, Any
from enum import Enum


class GuidanceStatus(str, Enum):
    SEARCHING = "SEARCHING"
    ADJUSTING = "ADJUSTING"
    LOCKED = "LOCKED"


class Hotspot(BaseModel):
    """Detected neural hotspot region"""
    row: float = Field(..., ge=0, le=31, description="Row position (0-31)")
    col: float = Field(..., ge=0, le=31, description="Column position (0-31)")
    intensity: float = Field(..., ge=0, description="Activation intensity")
    size: int = Field(..., ge=1, description="Number of electrodes in region")


class Guidance(BaseModel):
    """Navigation guidance for array positioning"""
    status: GuidanceStatus
    direction: Optional[float] = Field(None, description="Direction in radians")
    magnitude: float = Field(..., ge=0, le=1, description="Movement magnitude")
    
    # --- NEW RL FIELDS ---
    confidence: float = Field(..., ge=0, le=1, description="RL Agent Confidence (0-1)")
    last_reward: float = Field(0.0, description="Feedback from last move")
    learning_step: int = Field(0, description="How many learning steps taken")
    
    offset_row: float = Field(..., description="Row offset from center")
    offset_col: float = Field(..., description="Column offset from center")
class GroundTruthRegion(BaseModel):
    """Ground truth position for a velocity-tuned region"""
    row: float
    col: float


class GroundTruth(BaseModel):
    """Ground truth data (development only)"""
    vx: float = Field(..., description="Cursor X velocity")
    vy: float = Field(..., description="Cursor Y velocity")
    vx_pos: GroundTruthRegion
    vx_neg: GroundTruthRegion
    vy_pos: GroundTruthRegion
    vy_neg: GroundTruthRegion


class ProcessedFrame(BaseModel):
    """Complete processed frame sent to frontend"""
    type: Literal["frame"] = "frame"
    timestamp: float
    activation_map: list[list[float]] = Field(..., description="32x32 activation grid")
    hotspots: list[Hotspot]
    guidance: Guidance
    bad_channels: list[int]
    progress: Optional[float] = Field(None, ge=0, le=1)
    ground_truth: Optional[GroundTruth] = None


class EnhancedFrame(ProcessedFrame):
    """Extended frame with advanced analysis - inherits from ProcessedFrame"""
    # Velocity tuning information
    tuned_regions: List[Dict[str, Any]] = Field(default_factory=list)
    vx_correlation_map: Optional[List[List[float]]] = None
    vy_correlation_map: Optional[List[List[float]]] = None
    
    # Kalman filtered positions
    filtered_positions: List[Dict[str, Any]] = Field(default_factory=list)
    
    # GMM clusters
    gmm_clusters: List[Dict[str, Any]] = Field(default_factory=list)
    
    # Estimated velocity (if no ground truth)
    estimated_vx: Optional[float] = None
    estimated_vy: Optional[float] = None


class StreamMessage(BaseModel):
    """Generic WebSocket message"""
    type: str
    message: Optional[str] = None


class StreamStartRequest(BaseModel):
    """Request to start data stream"""
    action: Literal["start"] = "start"
    difficulty: Literal["super_easy", "easy", "medium", "hard"] = "super_easy"
    speed: float = Field(1.0, ge=0.1, le=10.0, description="Playback speed multiplier")


class StreamControlRequest(BaseModel):
    """Request to control stream"""
    action: Literal["start", "stop", "reset", "pause", "resume"]
    difficulty: Optional[str] = None
    speed: Optional[float] = None


class DifficultyInfo(BaseModel):
    """Information about a difficulty level"""
    name: str
    samples: int
    duration_seconds: float
    has_ground_truth: bool


class HealthResponse(BaseModel):
    """Health check response"""
    status: str = "healthy"
    app_name: str
    version: str = "1.0.0"