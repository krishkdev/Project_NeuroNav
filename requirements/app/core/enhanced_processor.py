"""
Enhanced Signal Processor (Production Ready)
Integrates: RL Agent + Kalman Filtering + Stateful Processing
"""
import numpy as np
from typing import Optional, List
from dataclasses import dataclass, field

from ..config import settings
from ..models.schemas import EnhancedFrame, Hotspot, Guidance, GuidanceStatus
from ..utils.channel_utils import reshape_to_grid

# Advanced Components
from .filters import FilterBank
from .data_cleaner import DataCleaner
from .math_utils import RLNavigator, GradientFieldAnalyzer
from .kalman_tracker import MultiHotspotTracker, SingleHotspotTracker
from .gmm_clustering import TemporalGMMTracker

@dataclass
class EnhancedProcessorState:
    # We store POWER history now, not raw voltage
    power_buffer: np.ndarray = field(default_factory=lambda: np.zeros((100, settings.N_CHANNELS)))
    prev_activation: Optional[np.ndarray] = None
    frame_count: int = 0

class EnhancedSignalProcessor:
    def __init__(self, use_velocity_tuning=True, use_kalman_filter=True, use_gmm_clustering=False, use_rl_guidance=True):
        self.state = EnhancedProcessorState()
        self.use_kalman = use_kalman_filter
        self.use_rl = use_rl_guidance
        self.use_gmm = use_gmm_clustering
        
        self.filter_bank = FilterBank()
        self.cleaner = DataCleaner()
        self.gradient_analyzer = GradientFieldAnalyzer()
        self.rl_agent = RLNavigator() if use_rl_guidance else None
        self.kalman = SingleHotspotTracker() if use_kalman_filter else None
        self.gmm = TemporalGMMTracker() if use_gmm_clustering else None

    def reset(self):
        self.__init__(use_kalman_filter=self.use_kalman, use_gmm_clustering=self.use_gmm,
                      use_rl_guidance=self.use_rl)

    def process_chunk(self, data: np.ndarray, start_time: float, velocities=None) -> List[EnhancedFrame]:
        # 1. Clean (Vectorized)
        data_clean, report = self.cleaner.clean(data, return_report=True)
        bad_chans = report.bad_channel_ids if report else []
        
        # 2. Filter & Extract Power (Stateful)
        chunk_power = self.filter_bank.process_chunk(data_clean, band="highgamma")
        
        # 3. Update Buffer
        self.state.power_buffer = np.roll(self.state.power_buffer, -1, axis=0)
        self.state.power_buffer[-1] = chunk_power
        
        # 4. Normalize
        mean_p = np.mean(self.state.power_buffer, axis=0)
        std_p = np.std(self.state.power_buffer, axis=0) + 1e-6
        activation = (chunk_power - mean_p) / std_p
        
        # 5. Smooth
        activation = reshape_to_grid(activation)
        if self.state.prev_activation is not None:
            activation = 0.6 * activation + 0.4 * self.state.prev_activation
        self.state.prev_activation = activation.copy()
        
        # 6. Detection (Peak + Kalman)
        max_idx = np.argmax(activation)
        r, c = np.unravel_index(max_idx, activation.shape)
        
        filt_r, filt_c, filt_conf = r, c, 0.5
        if self.use_kalman:
            filt_r, filt_c, filt_conf = self.kalman.update((r, c))
            
        # 7. RL Guidance
        guidance = None
        if self.use_rl and self.rl_agent:
            # Reward: Intensity at filtered position
            safe_r = min(31, max(0, int(filt_r)))
            safe_c = min(31, max(0, int(filt_c)))
            reward = float(activation[safe_r, safe_c])
            
            # Gradient hint
            grad_dir, grad_mag, _ = self.gradient_analyzer.compute_navigation_vector(activation, (15.5, 15.5))
            grad_vec = (grad_mag * np.sin(grad_dir), grad_mag * np.cos(grad_dir))
            
            # Update Agent
            rl_res = self.rl_agent.update(reward, grad_vec)
            
            # Logic for Status
            center_dist = np.sqrt((filt_r - 15.5)**2 + (filt_c - 15.5)**2)
            status = "ADJUSTING"
            if center_dist < 3.0 and rl_res["confidence"] > 0.6: status = "LOCKED"
            elif rl_res["confidence"] < 0.2: status = "SEARCHING"
            
            guidance = Guidance(
                status=status, direction=rl_res["direction"], magnitude=rl_res["magnitude"],
                confidence=rl_res["confidence"], last_reward=rl_res["last_reward"],
                learning_step=rl_res["steps"],
                offset_row=filt_r - 15.5, offset_col=filt_c - 15.5
            )
            
        hotspots = [Hotspot(row=filt_r, col=filt_c, intensity=float(activation.max()), size=10)]
        
        frame = EnhancedFrame(
            timestamp=start_time, activation_map=activation.tolist(), hotspots=hotspots,
            guidance=guidance, bad_channels=bad_chans, filtered_positions=[{"row": filt_r, "col": filt_c}]
        )
        self.state.frame_count += 1
        return [frame]

def create_enhanced_processor(**kwargs):
    return EnhancedSignalProcessor(**kwargs)