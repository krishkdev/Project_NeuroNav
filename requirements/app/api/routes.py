"""
REST API routes
"""
from fastapi import APIRouter, HTTPException
from typing import List

from ..config import settings
from ..models.schemas import HealthResponse, DifficultyInfo
from ..utils.data_loader import DataLoader

router = APIRouter()


@router.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        app_name=settings.APP_NAME
    )


@router.get("/difficulties", response_model=List[DifficultyInfo])
async def list_difficulties():
    """List available difficulty levels"""
    try:
        difficulties = DataLoader.list_difficulties()
        return [DifficultyInfo(**d) for d in difficulties]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/config")
async def get_config():
    """Get current configuration (useful for frontend)"""
    return {
        "sampling_rate": settings.SAMPLING_RATE,
        "grid_size": settings.GRID_SIZE,
        "n_channels": settings.N_CHANNELS,
        "frame_output_hz": settings.FRAME_OUTPUT_HZ,
        "default_difficulty": settings.DEFAULT_DIFFICULTY,
        "highgamma_band": [settings.HIGHGAMMA_LOW, settings.HIGHGAMMA_HIGH]
    }


@router.get("/data/{difficulty}/info")
async def get_data_info(difficulty: str):
    """Get information about a specific dataset"""
    try:
        data, ground_truth = DataLoader.load_data(difficulty, use_cache=False)

        return {
            "difficulty": difficulty,
            "n_samples": len(data),
            "n_channels": data.shape[1],
            "duration_seconds": len(data) / settings.SAMPLING_RATE,
            "has_ground_truth": ground_truth is not None,
            "data_range": {
                "min": float(data.min()),
                "max": float(data.max()),
                "mean": float(data.mean())
            }
        }
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, detail=f"Dataset '{difficulty}' not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/cache/clear")
async def clear_cache():
    """Clear the data cache"""
    DataLoader.clear_cache()
    return {"status": "cache cleared"}
