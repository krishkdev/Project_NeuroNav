"""
Global Configuration Settings.
CORRECTED SAMPLING RATE: 500Hz
"""
from pydantic_settings import BaseSettings
from pathlib import Path

class Settings(BaseSettings):
    APP_NAME: str = "NeuroNav Compass Backend"
    VERSION: str = "2.2.0"
    
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    MODEL_DIR: Path = BASE_DIR / "models"
    
    # --- CRITICAL FIX HERE ---
    SAMPLING_RATE: int = 500  # Was 2000, fixed to match dataset
    # -------------------------
    
    GRID_SIZE: int = 32
    N_CHANNELS: int = 1024
    
    FRAME_OUTPUT_HZ: int = 60
    
    # Frequency Bands (Now these will map correctly)
    HIGHGAMMA_LOW: float = 75.0
    HIGHGAMMA_HIGH: float = 145.0
    LINE_NOISE_FREQ: float = 60.0
    
    # Window Settings (Adjusted for 500Hz)
    # 500Hz / 60FPS = ~8 samples per chunk.
    # But let's keep chunks slightly larger for stability
    window_size_samples: int = 500  # 1 second buffer
    window_overlap_samples: int = 8 # Update every ~16ms
    
    # Detection Thresholds
    HOTSPOT_THRESHOLD_STD: float = 2.0 
    MIN_HOTSPOT_SIZE: int = 3
    LOCK_DISTANCE_THRESHOLD: float = 3.0
    
    DEFAULT_DIFFICULTY: str = "medium"
    
    @property
    def grid_center(self) -> float:
        return (self.GRID_SIZE - 1) / 2.0

settings = Settings()