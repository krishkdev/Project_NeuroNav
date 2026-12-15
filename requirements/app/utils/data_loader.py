"""
Data loading utilities for parquet files
"""
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from ..config import settings

# Must match "sources" in contracts/stream_contract.json.
DATA_SOURCES = ("recorded", "synthetic", "unspecified")


class DataLoader:
    """Handles loading and caching of neural data"""
    
    _cache: dict = {}
    
    @classmethod
    def get_data_path(cls, difficulty: str) -> Path:
        """Get path to data directory for given difficulty"""
        if not difficulty or Path(difficulty).name != difficulty or difficulty == "..":
            raise ValueError("Invalid dataset name")
        return settings.DATA_DIR / difficulty
    
    @classmethod
    def get_provenance(cls, difficulty: str) -> str:
        """Return the declared data source of a dataset.

        Parquet files carry no reliable provenance, so a dataset is only labelled
        "recorded" or "synthetic" when its directory has a provenance.json with
        {"source": "recorded" | "synthetic"}. Anything else is "unspecified".
        """
        path = cls.get_data_path(difficulty) / "provenance.json"
        try:
            source = json.loads(path.read_text(encoding="utf-8")).get("source")
        except (OSError, ValueError, AttributeError):
            return "unspecified"
        return source if source in DATA_SOURCES else "unspecified"

    @classmethod
    def list_difficulties(cls) -> list[dict]:
        """List all available difficulty levels with metadata"""
        difficulties = []
        if not settings.DATA_DIR.is_dir():
            return difficulties
        
        for d in settings.DATA_DIR.iterdir():
            if not d.is_dir():
                continue
            
            data_file = d / "track2_data.parquet"
            if not data_file.exists():
                continue
            
            # Get file info without loading full data
            try:
                df = pd.read_parquet(data_file)
                n_samples = len(df)
                duration = n_samples / settings.SAMPLING_RATE
                has_gt = (d / "ground_truth.parquet").exists()
                
                difficulties.append({
                    "name": d.name,
                    "samples": n_samples,
                    "duration_seconds": duration,
                    "has_ground_truth": has_gt
                })
            except Exception:
                continue
        
        return sorted(difficulties, key=lambda x: x["name"])
    
    @classmethod
    def load_data(
        cls, 
        difficulty: str, 
        use_cache: bool = True
    ) -> Tuple[np.ndarray, Optional[pd.DataFrame]]:
        """
        Load neural data and optional ground truth
        
        Returns:
            Tuple of (data array, ground_truth dataframe or None)
        """
        cache_key = f"data_{difficulty}"
        
        if use_cache and cache_key in cls._cache:
            return cls._cache[cache_key]
        
        data_dir = cls.get_data_path(difficulty)
        data_path = data_dir / "track2_data.parquet"
        gt_path = data_dir / "ground_truth.parquet"
        
        if not data_path.exists():
            raise FileNotFoundError(f"Data not found: {data_path}")
        
        # Load neural data
        df = pd.read_parquet(data_path)
        data = df.values.astype(np.float32)
        
        # Load ground truth if available
        ground_truth = None
        if gt_path.exists():
            ground_truth = pd.read_parquet(gt_path)
        
        result = (data, ground_truth)
        
        if use_cache:
            cls._cache[cache_key] = result
        
        return result
    
    @classmethod
    def clear_cache(cls):
        """Clear the data cache"""
        cls._cache.clear()
    
    @classmethod
    def get_sample_at_time(
        cls, 
        data: np.ndarray, 
        time_s: float
    ) -> np.ndarray:
        """Get the sample closest to the given timestamp"""
        idx = int(time_s * settings.SAMPLING_RATE)
        idx = max(0, min(idx, len(data) - 1))
        return data[idx]
    
    @classmethod
    def get_chunk(
        cls, 
        data: np.ndarray, 
        start_idx: int, 
        n_samples: int
    ) -> Tuple[np.ndarray, int]:
        """
        Get a chunk of data starting at given index
        
        Returns:
            Tuple of (chunk array, actual number of samples returned)
        """
        end_idx = min(start_idx + n_samples, len(data))
        chunk = data[start_idx:end_idx]
        return chunk, len(chunk)