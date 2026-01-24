# processor.py
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
from scipy.signal import butter, sosfilt

# ---- You must import / include your HighGammaPreprocessor implementation here ----
# from your_preproc_module import HighGammaPreprocessor

def weighted_centroid(grid2d: np.ndarray, top_k: int = 80, positive_only: bool = True):
    g = np.asarray(grid2d)
    flat = g.ravel()
    if positive_only:
        flat = np.maximum(flat, 0.0)

    k = min(top_k, flat.size)
    idx = np.argpartition(flat, -k)[-k:]
    vals = flat[idx]
    wsum = float(vals.sum())
    if wsum <= 1e-12:
        return None, 0.0

    rows, cols = np.unravel_index(idx, g.shape)
    r = float((rows * vals).sum() / wsum)
    c = float((cols * vals).sum() / wsum)
    return (r, c), wsum

def _make_sos_bandstop(f1: float, f2: float, fs: float, order: int = 4):
    return butter(order, [f1, f2], btype="bandstop", fs=fs, output="sos")

def _make_sos_bandpass(f1: float, f2: float, fs: float, order: int = 4):
    return butter(order, [f1, f2], btype="bandpass", fs=fs, output="sos")

def _ema_alpha_from_tau_ms(tau_ms: float, fs: float) -> float:
    # alpha = 1 - exp(-dt/tau); dt = 1/fs; tau in seconds
    tau_s = max(1e-6, tau_ms / 1000.0)
    dt = 1.0 / fs
    return float(1.0 - np.exp(-dt / tau_s))

class HighGammaPreprocessor:
    """Causal, stateful streaming preprocessing (HG-only).

    Input:  chunk (n_samples, n_channels) float32
    Output: hg_z (n_samples, n_channels) float32 where
            hg_z = zscore(log(EMA(power(HG))))

    Notes:
      - Causal: uses sosfilt (not sosfiltfilt) and EMA smoothing.
      - Normalization: running per-channel EW mean/var on log-power.
    """

    def __init__(
        self,
        fs: float = 500.0,
        n_channels: int = 1024,
        notch_hz=(60.0, 120.0),
        notch_width_hz: float = 2.0,   # total width, e.g., 2.0 -> [59,61]
        filter_order: int = 4,
        hg_band=(70.0, 150.0),
        power_tau_ms: float = 300.0,   # smoother visuals (latency-controlled)
        z_tau_ms: float = 10_000.0,    # stable baseline (seconds-scale)
        clip_z: float = 5.0,           # prevent color-map flashing
        eps: float = 1e-8,
        dtype=np.float32,
    ):
        self.fs = float(fs)
        self.n_channels = int(n_channels)
        self.eps = float(eps)
        self.dtype = dtype
        self.clip_z = float(clip_z) if clip_z is not None else None

        # --- Notch SOS (shared) ---
        self._notch_sos = []
        for f0 in notch_hz:
            half = notch_width_hz / 2.0
            f1, f2 = max(0.1, f0 - half), min(self.fs / 2 - 0.1, f0 + half)
            self._notch_sos.append(_make_sos_bandstop(f1, f2, fs=self.fs, order=filter_order))

        # Filter states for notch filters: (n_sections, 2, n_channels)
        self._notch_zi = [np.zeros((sos.shape[0], 2, self.n_channels), dtype=self.dtype) for sos in self._notch_sos]

        # --- HG bandpass SOS ---
        self.hg_low, self.hg_high = float(hg_band[0]), float(hg_band[1])
        self._hg_sos = _make_sos_bandpass(self.hg_low, self.hg_high, fs=self.fs, order=filter_order)
        self._hg_zi = np.zeros((self._hg_sos.shape[0], 2, self.n_channels), dtype=self.dtype)

        # --- EMA smoothing for power ---
        self.power_alpha = _ema_alpha_from_tau_ms(power_tau_ms, fs=self.fs)
        self._power_state = None  # last EMA value per channel

        # --- Running z-score stats (EW mean/var on log-power) ---
        self.z_alpha = _ema_alpha_from_tau_ms(z_tau_ms, fs=self.fs)
        self._mean = np.zeros((self.n_channels,), dtype=self.dtype)
        self._var  = np.ones((self.n_channels,), dtype=self.dtype)  # start at 1

    def reset(self):
        self._notch_zi = [np.zeros_like(z) for z in self._notch_zi]
        self._hg_zi = np.zeros_like(self._hg_zi)
        self._power_state = None
        self._mean = np.zeros_like(self._mean)
        self._var  = np.ones_like(self._var)

    def _apply_notches(self, x: np.ndarray) -> np.ndarray:
        y = x
        for i, sos in enumerate(self._notch_sos):
            y, self._notch_zi[i] = sosfilt(sos, y, axis=0, zi=self._notch_zi[i])
        return y

    def _bandpass_hg(self, x: np.ndarray) -> np.ndarray:
        y, self._hg_zi = sosfilt(self._hg_sos, x, axis=0, zi=self._hg_zi)
        return y

    def _ema_power(self, p: np.ndarray) -> np.ndarray:
        a = self.power_alpha
        y = np.empty_like(p, dtype=self.dtype)

        state = self._power_state
        if state is None:
            state = p[0].astype(self.dtype, copy=False)

        for t in range(p.shape[0]):
            state = a * p[t] + (1.0 - a) * state
            y[t] = state

        self._power_state = state
        return y

    def _running_z(self, x: np.ndarray) -> np.ndarray:
        """x: (n_samples, n_channels) log-power values."""
        a = self.z_alpha
        mu = self._mean
        var = self._var

        z = np.empty_like(x, dtype=self.dtype)
        for t in range(x.shape[0]):
            xt = x[t].astype(self.dtype, copy=False)

            # EW mean/var update (stable form)
            delta = xt - mu
            mu = mu + a * delta
            var = (1.0 - a) * var + a * delta * (xt - mu)

            z[t] = (xt - mu) / np.sqrt(var + self.eps)

        self._mean = mu
        self._var = np.maximum(var, self.eps).astype(self.dtype, copy=False)
        return z

    def update(self, chunk: np.ndarray) -> np.ndarray:
        """chunk: (n_samples, n_channels) -> hg_z (n_samples, n_channels)"""
        x = np.asarray(chunk, dtype=self.dtype)

        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"Expected chunk shape (n_samples, {self.n_channels}), got {x.shape}")

        # (A) Common average reference (instantaneous per-sample)
        x = x - x.mean(axis=1, keepdims=True)

        # (B) Notches (causal)
        x = self._apply_notches(x)

        # (C) High-gamma bandpass + power + EMA + log + z
        y = self._bandpass_hg(x)
        p = y * y
        p_ema = self._ema_power(p)
        lp = np.log(p_ema + self.eps)  # log-power
        hg_z = self._running_z(lp)

        if self.clip_z is not None:
            hg_z = np.clip(hg_z, -self.clip_z, self.clip_z)

        return hg_z.astype(np.float32, copy=False)


@dataclass
class ProcessorState:
    fs: float
    window_ms: int
    top_k: int
    pp: Any  # HighGammaPreprocessor
    score_buf: np.ndarray
    buf_fill: int


def init_processor(
    fs: float = 500.0,
    window_ms: int = 200,
    top_k: int = 80,
    power_tau_ms: float = 300.0,
    z_tau_ms: float = 10_000.0,
    clip_z: float = 5.0,
) -> ProcessorState:
    """Create and return a stateful processor."""
    pp = HighGammaPreprocessor(
        fs=fs,
        n_channels=1024,
        power_tau_ms=power_tau_ms,
        z_tau_ms=z_tau_ms,
        clip_z=clip_z,
    )

    n_window = max(1, int(fs * window_ms / 1000.0))
    score_buf = np.zeros((n_window, 1024), dtype=np.float32)

    return ProcessorState(
        fs=fs,
        window_ms=window_ms,
        top_k=top_k,
        pp=pp,
        score_buf=score_buf,
        buf_fill=0,
    )


def process_batch(
    state: ProcessorState,
    neural_batch: np.ndarray,
    start_time_s: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Input:
      neural_batch: (batch, 1024) raw voltages

    Output:
      dict with processed batch + centroid + direction (JSON-serializable)
    """
    x = np.asarray(neural_batch, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 1024:
        raise ValueError(f"Expected (batch, 1024), got {x.shape}")

    # 1) preprocess this batch (HG-only z-scored log-power)
    hg_z = state.pp.update(x)  # (batch, 1024)

    # 2) update rolling window buffer for stable centroid
    n_window = state.score_buf.shape[0]
    n = hg_z.shape[0]
    if n >= n_window:
        state.score_buf[:] = hg_z[-n_window:]
        state.buf_fill = n_window
    else:
        state.score_buf[:-n] = state.score_buf[n:]
        state.score_buf[-n:] = hg_z
        state.buf_fill = min(n_window, state.buf_fill + n)

    # 3) centroid + direction from trailing window average
    segment = state.score_buf[-state.buf_fill:]         # (fill, 1024)
    frame = segment.mean(axis=0)                        # (1024,)
    grid = frame.reshape(32, 32)

    centroid_rc, _ = weighted_centroid(grid, top_k=state.top_k, positive_only=True)
    if centroid_rc is None:
        centroid_out = [None, None]
        direction_out = [0.0, 0.0]
    else:
        r, c = centroid_rc
        center = (32 - 1) / 2.0  # 15.5
        centroid_out = [float(r), float(c)]
        direction_out = [float(-(r - center)), float(c - center)]

    # 4) package output
    return {
        "type": "processed_batch",
        "start_time_s": float(start_time_s) if start_time_s is not None else None,
        "fs": float(state.fs),
        "sample_count": int(hg_z.shape[0]),
        "neural_data": hg_z.tolist(),          # (batch, 1024)
        "centroid_rc": centroid_out,           # [row, col] 0..31
        "direction_rc": direction_out,         # [dr, dc]
        "window_ms": int(state.window_ms),
        "top_k": int(state.top_k),
    }
