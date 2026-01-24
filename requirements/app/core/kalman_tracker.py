"""
Kalman Filter for Hotspot Tracking

Provides smooth, stable tracking of neural hotspot positions
by treating position as a hidden state to be estimated.

The Kalman filter optimally combines:
1. Prediction from motion model (where we expect hotspot to be)
2. Measurement from detection (where we observe hotspot)

This reduces jitter and handles momentary detection failures.

Mathematical Foundation:
- State: x = [row, col, d_row/dt, d_col/dt]^T
- Measurement: z = [observed_row, observed_col]^T
- Prediction: x̂_k|k-1 = F * x̂_k-1|k-1
- Update: x̂_k|k = x̂_k|k-1 + K * (z_k - H * x̂_k|k-1)
- Kalman Gain: K = P_k|k-1 * H^T * (H * P_k|k-1 * H^T + R)^-1
"""
import numpy as np
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass, field
from enum import Enum

from ..config import settings


class TrackState(Enum):
    """State of a tracked object"""
    TENTATIVE = "tentative"    # Just detected, not confirmed
    CONFIRMED = "confirmed"    # Stably tracked
    LOST = "lost"              # Lost tracking, predicting only
    DELETED = "deleted"        # Should be removed


@dataclass
class KalmanState:
    """State of a single Kalman filter"""
    x: np.ndarray          # State vector [row, col, vrow, vcol]
    P: np.ndarray          # State covariance (4x4)
    age: int = 0           # Frames since creation
    hits: int = 0          # Successful measurement updates
    misses: int = 0        # Consecutive frames without measurement
    state: TrackState = TrackState.TENTATIVE
    
    @property
    def position(self) -> Tuple[float, float]:
        """Current position estimate"""
        return float(self.x[0]), float(self.x[1])
    
    @property
    def velocity(self) -> Tuple[float, float]:
        """Current velocity estimate"""
        return float(self.x[2]), float(self.x[3])
    
    @property
    def position_uncertainty(self) -> float:
        """Position uncertainty (sqrt of trace of position covariance)"""
        return np.sqrt(self.P[0, 0] + self.P[1, 1])


class KalmanFilter2D:
    """
    2D Kalman filter for tracking a single point.
    
    State vector: [row, col, velocity_row, velocity_col]
    Measurement: [row, col]
    
    Motion model: Constant velocity with process noise
    """
    
    def __init__(
        self,
        dt: float = 1.0 / 15.0,  # Time step (frame interval)
        process_noise_pos: float = 0.5,
        process_noise_vel: float = 1.0,
        measurement_noise: float = 2.0
    ):
        self.dt = dt
        
        # State transition matrix (constant velocity model)
        # [row]     [1 0 dt 0 ] [row]
        # [col]   = [0 1 0  dt] [col]
        # [vrow]    [0 0 1  0 ] [vrow]
        # [vcol]    [0 0 0  1 ] [vcol]
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float64)
        
        # Measurement matrix (we observe position only)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float64)
        
        # Process noise covariance
        # Higher values = trust measurements more, allow faster changes
        q_pos = process_noise_pos ** 2
        q_vel = process_noise_vel ** 2
        self.Q = np.array([
            [q_pos, 0, 0, 0],
            [0, q_pos, 0, 0],
            [0, 0, q_vel, 0],
            [0, 0, 0, q_vel]
        ], dtype=np.float64)
        
        # Measurement noise covariance
        # Higher values = trust predictions more
        r = measurement_noise ** 2
        self.R = np.array([
            [r, 0],
            [0, r]
        ], dtype=np.float64)
    
    def initialize(
        self,
        position: Tuple[float, float],
        velocity: Tuple[float, float] = (0.0, 0.0),
        initial_uncertainty: float = 5.0
    ) -> KalmanState:
        """
        Initialize a new Kalman filter state
        """
        x = np.array([position[0], position[1], velocity[0], velocity[1]], dtype=np.float64)
        
        # Initial covariance (high uncertainty in velocity)
        p = initial_uncertainty ** 2
        P = np.diag([p, p, p * 4, p * 4])
        
        return KalmanState(x=x, P=P)
    
    def predict(self, state: KalmanState) -> KalmanState:
        """
        Predict next state (time update)
        
        x̂_k|k-1 = F * x̂_k-1|k-1
        P_k|k-1 = F * P_k-1|k-1 * F^T + Q
        """
        x_pred = self.F @ state.x
        P_pred = self.F @ state.P @ self.F.T + self.Q
        
        new_state = KalmanState(
            x=x_pred,
            P=P_pred,
            age=state.age + 1,
            hits=state.hits,
            misses=state.misses + 1,  # Assume miss until update
            state=state.state
        )
        
        return new_state
    
    def update(
        self,
        state: KalmanState,
        measurement: Tuple[float, float]
    ) -> KalmanState:
        """
        Update state with measurement (measurement update)
        
        y = z - H * x̂_k|k-1  (innovation/residual)
        S = H * P_k|k-1 * H^T + R  (innovation covariance)
        K = P_k|k-1 * H^T * S^-1  (Kalman gain)
        x̂_k|k = x̂_k|k-1 + K * y
        P_k|k = (I - K * H) * P_k|k-1
        """
        z = np.array([measurement[0], measurement[1]], dtype=np.float64)
        
        # Innovation
        y = z - self.H @ state.x
        
        # Innovation covariance
        S = self.H @ state.P @ self.H.T + self.R
        
        # Kalman gain
        K = state.P @ self.H.T @ np.linalg.inv(S)
        
        # Updated state
        x_upd = state.x + K @ y
        
        # Updated covariance (Joseph form for numerical stability)
        I_KH = np.eye(4) - K @ self.H
        P_upd = I_KH @ state.P @ I_KH.T + K @ self.R @ K.T
        
        new_state = KalmanState(
            x=x_upd,
            P=P_upd,
            age=state.age,
            hits=state.hits + 1,
            misses=0,  # Reset miss counter
            state=state.state
        )
        
        # Update track state
        if new_state.state == TrackState.TENTATIVE and new_state.hits >= 3:
            new_state.state = TrackState.CONFIRMED
        
        return new_state
    
    def gating_distance(
        self,
        state: KalmanState,
        measurement: Tuple[float, float]
    ) -> float:
        """
        Compute Mahalanobis distance for measurement gating.
        
        Used to determine if a measurement could belong to this track.
        """
        z = np.array([measurement[0], measurement[1]])
        
        # Predicted measurement
        z_pred = self.H @ state.x
        
        # Innovation covariance
        S = self.H @ state.P @ self.H.T + self.R
        
        # Mahalanobis distance
        d = z - z_pred
        dist = np.sqrt(d @ np.linalg.inv(S) @ d)
        
        return float(dist)


class MultiHotspotTracker:
    """
    Tracks multiple hotspots using multiple Kalman filters.
    
    Handles:
    - Data association (matching detections to existing tracks)
    - Track creation and deletion
    - Handling occlusions/missed detections
    
    Algorithm (Hungarian assignment):
    1. Predict all existing tracks
    2. Compute cost matrix (distance from each track to each detection)
    3. Solve assignment problem
    4. Update matched tracks, create new tracks for unmatched detections
    """
    
    def __init__(
        self,
        max_tracks: int = 4,
        gating_threshold: float = 5.0,
        max_misses: int = 5,
        min_hits_to_confirm: int = 3
    ):
        self.max_tracks = max_tracks
        self.gating_threshold = gating_threshold
        self.max_misses = max_misses
        self.min_hits_to_confirm = min_hits_to_confirm
        
        self.kf = KalmanFilter2D()
        self.tracks: Dict[int, KalmanState] = {}
        self.next_track_id = 0
    
    def reset(self):
        """Clear all tracks"""
        self.tracks = {}
        self.next_track_id = 0
    
    def _create_track(self, position: Tuple[float, float]) -> int:
        """Create a new track"""
        track_id = self.next_track_id
        self.next_track_id += 1
        
        self.tracks[track_id] = self.kf.initialize(position)
        return track_id
    
    def _delete_track(self, track_id: int):
        """Delete a track"""
        if track_id in self.tracks:
            del self.tracks[track_id]
    
    def _compute_cost_matrix(
        self,
        detections: List[Tuple[float, float]]
    ) -> np.ndarray:
        """
        Compute cost matrix for assignment.
        
        cost[i, j] = distance from track i to detection j
        """
        track_ids = list(self.tracks.keys())
        n_tracks = len(track_ids)
        n_detections = len(detections)
        
        if n_tracks == 0 or n_detections == 0:
            return np.array([]).reshape(n_tracks, n_detections)
        
        cost = np.zeros((n_tracks, n_detections))
        
        for i, track_id in enumerate(track_ids):
            track = self.tracks[track_id]
            for j, det in enumerate(detections):
                dist = self.kf.gating_distance(track, det)
                if dist > self.gating_threshold:
                    cost[i, j] = 1e6  # Very high cost for unlikely matches
                else:
                    cost[i, j] = dist
        
        return cost
    
    def _hungarian_assignment(
        self,
        cost_matrix: np.ndarray
    ) -> List[Tuple[int, int]]:
        """
        Solve assignment problem using Hungarian algorithm.
        
        Returns list of (track_idx, detection_idx) matches.
        """
        if cost_matrix.size == 0:
            return []
        
        from scipy.optimize import linear_sum_assignment
        
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        
        matches = []
        for r, c in zip(row_indices, col_indices):
            if cost_matrix[r, c] < 1e5:  # Only valid matches
                matches.append((r, c))
        
        return matches
    
    def update(
        self,
        detections: List[Tuple[float, float]]
    ) -> Dict[int, Tuple[float, float]]:
        """
        Update all tracks with new detections.
        
        Args:
            detections: List of (row, col) detected positions
        
        Returns:
            Dictionary of track_id -> filtered position
        """
        track_ids = list(self.tracks.keys())
        
        # Step 1: Predict all tracks
        for track_id in track_ids:
            self.tracks[track_id] = self.kf.predict(self.tracks[track_id])
        
        # Step 2: Compute cost matrix and solve assignment
        cost_matrix = self._compute_cost_matrix(detections)
        matches = self._hungarian_assignment(cost_matrix)
        
        matched_tracks = set()
        matched_detections = set()
        
        # Step 3: Update matched tracks
        for track_idx, det_idx in matches:
            track_id = track_ids[track_idx]
            detection = detections[det_idx]
            
            self.tracks[track_id] = self.kf.update(self.tracks[track_id], detection)
            matched_tracks.add(track_id)
            matched_detections.add(det_idx)
        
        # Step 4: Handle unmatched tracks (mark as lost)
        for track_id in track_ids:
            if track_id not in matched_tracks:
                track = self.tracks[track_id]
                if track.misses > self.max_misses:
                    track.state = TrackState.DELETED
                elif track.state == TrackState.CONFIRMED:
                    track.state = TrackState.LOST
        
        # Step 5: Create new tracks for unmatched detections
        if len(self.tracks) < self.max_tracks:
            for det_idx, detection in enumerate(detections):
                if det_idx not in matched_detections:
                    if len(self.tracks) < self.max_tracks:
                        self._create_track(detection)
        
        # Step 6: Remove deleted tracks
        to_delete = [tid for tid, t in self.tracks.items() if t.state == TrackState.DELETED]
        for track_id in to_delete:
            self._delete_track(track_id)
        
        # Return filtered positions
        result = {}
        for track_id, track in self.tracks.items():
            if track.state in [TrackState.CONFIRMED, TrackState.LOST]:
                result[track_id] = track.position
        
        return result
    
    def get_all_positions(self) -> List[Tuple[float, float, float]]:
        """
        Get all tracked positions with confidence.
        
        Returns:
            List of (row, col, confidence) for confirmed tracks
        """
        positions = []
        
        for track_id, track in self.tracks.items():
            if track.state == TrackState.CONFIRMED:
                confidence = 1.0 - (track.position_uncertainty / 10.0)
                confidence = max(0.0, min(1.0, confidence))
                positions.append((track.position[0], track.position[1], confidence))
            elif track.state == TrackState.LOST:
                # Lower confidence for predicted-only tracks
                confidence = 0.5 - (track.misses * 0.1)
                confidence = max(0.0, confidence)
                positions.append((track.position[0], track.position[1], confidence))
        
        return positions
    
    def get_track_info(self) -> Dict[int, Dict]:
        """Get detailed information about all tracks"""
        info = {}
        
        for track_id, track in self.tracks.items():
            info[track_id] = {
                "position": track.position,
                "velocity": track.velocity,
                "uncertainty": track.position_uncertainty,
                "state": track.state.value,
                "age": track.age,
                "hits": track.hits,
                "misses": track.misses
            }
        
        return info


# Convenience class combining single-point tracking
class SingleHotspotTracker:
    """
    Simplified tracker for single aggregate hotspot position.
    
    Use this when you want to track just the "optimal position"
    rather than individual regions.
    """
    
    def __init__(self):
        self.kf = KalmanFilter2D(
            process_noise_pos=1.0,
            process_noise_vel=2.0,
            measurement_noise=3.0
        )
        self.state: Optional[KalmanState] = None
        self.initialized = False
    
    def reset(self):
        """Reset tracker"""
        self.state = None
        self.initialized = False
    
    def update(
        self,
        measurement: Optional[Tuple[float, float]]
    ) -> Tuple[float, float, float]:
        """
        Update with new measurement (or None if no detection).
        
        Returns:
            (row, col, confidence) - filtered position
        """
        if not self.initialized:
            if measurement is not None:
                self.state = self.kf.initialize(measurement)
                self.initialized = True
                return measurement[0], measurement[1], 0.5
            else:
                center = settings.grid_center
                return center, center, 0.0
        
        # Predict
        self.state = self.kf.predict(self.state)
        
        # Update if we have measurement
        if measurement is not None:
            self.state = self.kf.update(self.state, measurement)
        
        # Compute confidence
        confidence = 1.0 - (self.state.position_uncertainty / 10.0)
        confidence = max(0.0, min(1.0, confidence))
        
        if measurement is None:
            confidence *= 0.5  # Reduce confidence when predicting
        
        pos = self.state.position
        return pos[0], pos[1], confidence


# Default instances
multi_tracker = MultiHotspotTracker()
single_tracker = SingleHotspotTracker()