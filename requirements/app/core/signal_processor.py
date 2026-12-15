"""
Main signal processing pipeline
Optimized for Stateful Filtering and RL Guidance.
"""
import numpy as np
from ..config import settings
from .filters import FilterBank
from .math_utils import GradientFieldAnalyzer, RLNavigator

class SignalProcessor:
    def __init__(self, trained_model=None):
        self.n_channels = settings.N_CHANNELS
        
        # Power Buffer: Stores historical POWER, not voltage.
        # We need history only for normalization (Z-score baseline).
        # 100 frames @ 60Hz ~= 1.6 seconds of history
        self.history_len = 100
        self.power_buffer = np.zeros((self.history_len, self.n_channels), dtype=np.float32)
        
        # Components
        # Keep causal filter history local to this stream.
        self.filter_bank = FilterBank() 
        
        # Math & RL
        self.gradient_analyzer = GradientFieldAnalyzer()
        self.rl_agent = RLNavigator()
        
    def reset(self):
        self.__init__()

    def process_chunk_vectorized(self, chunk: np.ndarray, timestamp: float) -> dict:
        """
        Processes a raw data chunk.
        Pipeline: Raw Chunk -> Stateful Filter -> Power -> Buffer -> Normalize -> Detect
        """
        n_new = len(chunk)
        if n_new == 0: return None

        # 1. Fast Filtering (Stateful)
        # This removes noise and extracts High Gamma power in one pass.
        # Crucial: We only filter the NEW samples.
        chunk_power = self.filter_bank.process_chunk(chunk, band="highgamma")
        
        # 2. Update History (Rolling Buffer)
        # Roll buffer back and add new power at the end
        self.power_buffer = np.roll(self.power_buffer, -1, axis=0)
        self.power_buffer[-1] = chunk_power
        
        # 3. Normalize (Z-Score against history)
        # Using history gives us a stable baseline for "what is high activation?"
        mean_p = np.mean(self.power_buffer, axis=0)
        std_p = np.std(self.power_buffer, axis=0) + 1e-6
        activation = (chunk_power - mean_p) / std_p
        
        # Reshape to 32x32 Grid
        grid_size = int(np.sqrt(self.n_channels))
        grid_map = activation.reshape((grid_size, grid_size))
        
        # 4. Detection (Peak)
        max_idx = np.argmax(grid_map)
        max_r, max_c = np.unravel_index(max_idx, grid_map.shape)
        current_intensity = float(grid_map[max_r, max_c])

        # 5. RL Guidance Loop
        # Calculate raw gradient vector as a hint for the RL agent
        center_pos = (15.5, 15.5)
        grad_dir, grad_mag, _ = self.gradient_analyzer.compute_navigation_vector(grid_map, center_pos)
        grad_vec = (grad_mag * np.sin(grad_dir), grad_mag * np.cos(grad_dir))
        
        # Update Agent with Reward (Intensity) and Hint (Gradient)
        rl_result = self.rl_agent.update(current_intensity, grad_vec)
        
        return {
            "timestamp": timestamp,
            "heatmap": grid_map.tolist(),
            "hotspot": {
                "row": int(max_r),
                "col": int(max_c),
                "intensity": current_intensity
            },
            "guidance": {
                "status": "ADJUSTING",
                "direction": rl_result["direction"],
                "magnitude": rl_result["magnitude"],
                "confidence": rl_result["confidence"],
                "last_reward": rl_result["last_reward"],
                "learning_step": rl_result["steps"],
                "offset_row": float(grad_vec[0] * 10),
                "offset_col": float(grad_vec[1] * 10)
            }
        }

def create_processor(trained_model=None) -> SignalProcessor:
    return SignalProcessor(trained_model=trained_model)