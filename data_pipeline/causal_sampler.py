"""Strictly causal 32-frame sampler with 2x density in the final 1.0s pre-cutoff window."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def sample_causal_timestamps(
    event_time_s: float,
    horizon_ms: int,
    n_frames: int = 32,
    window_s: float = 6.0,
    cutoff_jitter_s: float = 0.0,
) -> tuple[np.ndarray, float]:
    """
    Return strictly causal timestamps <= event_time_s - horizon_ms/1000.0.
    Uses 2x density in the last 1.0s (12 frames in [cutoff-1.0, cutoff], 20 frames in [cutoff-6.0, cutoff-1.0)).
    Note: cutoff_jitter_s MUST be <= 0.0 (never shifts past the hard causal cutoff).
    """
    hard_cutoff = float(event_time_s) - float(horizon_ms) / 1000.0
    # Only allow jitter earlier than or up to hard_cutoff so post-cutoff frames are NEVER loaded
    safe_jitter = min(float(cutoff_jitter_s), 0.0)
    cutoff = max(0.5, hard_cutoff + safe_jitter)

    t_start = max(0.0, cutoff - window_s)
    dense_start = max(t_start + 0.05, cutoff - 1.0)

    n_dense = 12  # ~12 Hz in last 1.0s
    n_sparse = n_frames - n_dense  # ~4 Hz in preceding 5.0s (3x ratio / >=2x density)

    t_sparse = np.linspace(t_start, dense_start, num=n_sparse, endpoint=False)
    t_dense = np.linspace(dense_start, cutoff, num=n_dense, endpoint=True)
    ts = np.concatenate([t_sparse, t_dense]).astype(np.float64)
    ts = np.clip(ts, 0.0, hard_cutoff)
    assert float(np.max(ts)) <= hard_cutoff + 1e-6, "Causal cutoff violated!"
    return ts, hard_cutoff


def decode_causal_frames(
    video_path: Path | str,
    event_time_s: float,
    horizon_ms: int,
    n_frames: int = 32,
    target_size: tuple[int, int] | None = None,
    cutoff_jitter_s: float = 0.0,
    mask_last_500ms: bool = False,
) -> tuple[list[np.ndarray], np.ndarray, float, list[int]]:
    """
    Decode ONLY frames whose frame timestamp <= hard_cutoff.
    Returns (rgb_frames, timestamps_s, fps, frame_indices).
    """
    ts, hard_cutoff = sample_causal_timestamps(
        event_time_s, horizon_ms, n_frames=n_frames, cutoff_jitter_s=cutoff_jitter_s
    )
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_allowed_idx = min(int(np.floor(hard_cutoff * fps + 1e-6)), max(total_frames - 1, 0))

    raw_indices = [min(int(np.floor(t * fps)), max_allowed_idx) for t in ts]
    # Strictly single forward sequential grab from min_idx up to max(raw_indices) <= max_allowed_idx
    min_idx = min(raw_indices)
    max_idx = max(raw_indices)
    assert max_idx <= max_allowed_idx, f"Decoded frame {max_idx} exceeds causal bound {max_allowed_idx}"

    cap.set(cv2.CAP_PROP_POS_FRAMES, min_idx)
    needed = set(raw_indices)
    cached: dict[int, np.ndarray] = {}
    last_good: np.ndarray | None = None
    for idx in range(min_idx, max_idx + 1):
        grabbed = cap.grab()
        if not grabbed:
            break
        if idx in needed:
            ok, bgr = cap.retrieve()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if target_size is not None:
                    rgb = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)
                cached[idx] = rgb
                last_good = rgb
    cap.release()

    if last_good is None:
        h, w = (target_size[1], target_size[0]) if target_size else (360, 640)
        last_good = np.zeros((h, w, 3), dtype=np.uint8)

    frames: list[np.ndarray] = []
    actual_ts: list[float] = []
    for req_idx in raw_indices:
        fr = cached.get(req_idx)
        if fr is None:
            # Find nearest prior decoded frame (strictly causal)
            prior = [k for k in cached.keys() if k <= req_idx]
            fr = cached[max(prior)] if prior else last_good
        t_val = float(req_idx / fps)
        assert t_val <= hard_cutoff + 1e-6
        if mask_last_500ms and t_val > (hard_cutoff - 0.500):
            fr = np.zeros_like(fr)
        frames.append(fr.copy())
        actual_ts.append(t_val)

    return frames, np.array(actual_ts, dtype=np.float32), fps, raw_indices


def fit_apply_train_norm(
    train_arr: np.ndarray,
    *other_arrs: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, ...]:
    """Compute mean/std strictly from train_arr and standardize train_arr + other splits."""
    axes = tuple(range(train_arr.ndim - 1))
    mean = train_arr.mean(axis=axes, keepdims=True).astype(np.float32)
    std = np.maximum(train_arr.std(axis=axes, keepdims=True), eps).astype(np.float32)
    out = [((train_arr - mean) / std).astype(np.float32)]
    for arr in other_arrs:
        out.append(((arr - mean) / std).astype(np.float32))
    return tuple(out)
