"""
Channel and grid utilities.
Optimized with caching for high-performance geometry lookups.
"""
import numpy as np
from typing import Tuple, List
from functools import lru_cache # <--- Added for optimization
from ..config import settings

@lru_cache(maxsize=1024) # Cache every channel lookup
def channel_to_grid(channel: int) -> Tuple[int, int]:
    """
    Convert channel index to (row, col) grid position.
    Cached for O(1) lookup speed.
    """
    row = channel // settings.GRID_SIZE
    col = channel % settings.GRID_SIZE
    return row, col

def grid_to_channel(row: int, col: int) -> int:
    """Convert (row, col) to channel index"""
    return row * settings.GRID_SIZE + col

@lru_cache(maxsize=1024) # Cache neighbor lookups
def get_neighbors(channel: int, connectivity: int = 8) -> List[int]:
    """
    Get neighboring channel indices.
    Cached because the grid topology never changes.
    """
    row, col = channel_to_grid(channel)
    neighbors = []
    
    if connectivity == 4:
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    else:  # 8-connectivity
        offsets = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]
    
    for dr, dc in offsets:
        nr, nc = row + dr, col + dc
        if 0 <= nr < settings.GRID_SIZE and 0 <= nc < settings.GRID_SIZE:
            neighbors.append(grid_to_channel(nr, nc))
    
    return neighbors

def reshape_to_grid(data: np.ndarray) -> np.ndarray:
    """Reshape channel data to 32x32 grid"""
    if data.ndim == 1:
        return data.reshape(settings.GRID_SIZE, settings.GRID_SIZE)
    else:
        return data.reshape(-1, settings.GRID_SIZE, settings.GRID_SIZE)

def flatten_grid(grid: np.ndarray) -> np.ndarray:
    """Flatten 32x32 grid to 1024 channels"""
    if grid.ndim == 2:
        return grid.reshape(settings.N_CHANNELS)
    else:
        return grid.reshape(-1, settings.N_CHANNELS)

# 
@lru_cache(maxsize=1) # Compute once and keep in memory forever
def compute_distance_matrix() -> np.ndarray:
    """
    Compute distance matrix between all channel pairs.
    Returns (1024, 1024) array. Heavy calculation, done once.
    """
    coords = np.array([channel_to_grid(i) for i in range(settings.N_CHANNELS)])
    # Vectorized Euclidean distance calculation
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))

def get_grid_center() -> Tuple[float, float]:
    center = settings.grid_center
    return center, center