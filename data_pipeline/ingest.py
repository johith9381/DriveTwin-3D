"""Nexar-only dataset manifest builder with class counts and length-matched pseudo-event sampling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

SEED = 42


def _probe_video_metadata(video_path: Path) -> tuple[float, float, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0, 0.0, 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if fps <= 1.0:
        fps = 30.0
    duration_s = float(n_frames / fps) if n_frames > 0 else 0.0
    return round(duration_s, 4), round(fps, 3), n_frames


def build_nexar_manifest(data_dir: Path = Path("data"), seed: int = SEED) -> pd.DataFrame:
    nexar_dir = data_dir / "nexar"
    vid_dir = nexar_dir / "videos"
    pos_csv = nexar_dir / "train_positive_metadata.csv"
    neg_csv = nexar_dir / "train_negative_metadata.csv"

    pos_df = pd.read_csv(pos_csv)
    pos_df["label"] = 1
    pos_df["event_type"] = "collision_or_nearmiss"

    neg_df = pd.read_csv(neg_csv)
    neg_df["label"] = 0
    neg_df["event_type"] = "normal"

    df = pd.concat([pos_df, neg_df], ignore_index=True)
    df["video_id"] = df["file_name"].astype(str).str.replace(".mp4", "", regex=False)
    df["lighting"] = df["light_conditions"].fillna("Unknown").astype(str)
    df["weather"] = df["weather"].fillna("Unknown").astype(str)
    df["scene"] = df["scene"].fillna("Unknown").astype(str)

    # Probe exact video durations from local MP4 files
    durations, fps_list, frame_counts, paths = [], [], [], []
    for fn in df["file_name"]:
        vp = vid_dir / str(fn)
        if not vp.exists():
            raise FileNotFoundError(f"Missing Nexar video: {vp}")
        dur, fps, nf = _probe_video_metadata(vp)
        durations.append(dur)
        fps_list.append(fps)
        frame_counts.append(nf)
        paths.append(str(vp.resolve()))

    df["duration_s"] = durations
    df["fps"] = fps_list
    df["n_frames"] = frame_counts
    df["video_path"] = paths

    # Sample pseudo time_of_event for normal clips from empirical positive time_of_event
    # distribution matched by clip-length quantile bins (deterministic RNG).
    rng = np.random.default_rng(seed)
    pos_mask = df["label"] == 1
    pos_events = df.loc[pos_mask, "time_of_event"].to_numpy(dtype=np.float64)
    pos_durs = df.loc[pos_mask, "duration_s"].to_numpy(dtype=np.float64)

    # Compute quantile bins of positive durations for length-matched sampling
    n_bins = 5
    q_edges = np.quantile(pos_durs, np.linspace(0.0, 1.0, n_bins + 1))
    pseudo_events = np.zeros(len(df), dtype=np.float64)
    for i, row in df.iterrows():
        if row["label"] == 1:
            te = float(row["time_of_event"])
            dur = float(row["duration_s"])
            pseudo_events[i] = min(te, max(dur - 0.05, 1.5))
        else:
            dur = float(row["duration_s"])
            bin_idx = int(np.searchsorted(q_edges[1:-1], dur, side="right"))
            lo, hi = q_edges[bin_idx], q_edges[bin_idx + 1]
            pool = pos_events[(pos_durs >= lo - 1e-6) & (pos_durs <= hi + 1e-6)]
            if len(pool) == 0:
                pool = pos_events
            sampled = float(rng.choice(pool))
            # Clamp inside valid clip timeline while preserving realistic margin
            pseudo_events[i] = round(float(np.clip(sampled, 3.0, max(dur - 0.10, 3.0))), 3)

    df["effective_event_time_s"] = np.round(pseudo_events, 3)
    df["alert_lead_s"] = np.where(
        df["label"] == 1,
        np.round(df["time_of_event"] - df["time_of_alert"], 3),
        np.nan,
    )

    # Declare tasks and count classes directly from metadata files
    counts: dict[str, Any] = {
        "dataset": "Nexar Dashcam Collision Prediction (labeled training corpus only; public/private test labels withheld)",
        "primary_task": "collision_or_nearmiss (1) vs normal (0)",
        "secondary_task_note": (
            "Official Nexar train metadata merges collisions and near-misses under positive=1 without an official "
            "sub-label. As an auxiliary metadata subset only, alert_lead_s <= 1.0s (immediate impact cue) vs normal "
            "is analyzed separately and explicitly labeled as metadata-derived."
        ),
        "total_videos": int(len(df)),
        "class_counts": {str(int(k)): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "event_type_counts": {str(k): int(v) for k, v in df["event_type"].value_counts().items()},
        "weather_counts": {str(k): int(v) for k, v in df["weather"].value_counts().items()},
        "lighting_counts": {str(k): int(v) for k, v in df["lighting"].value_counts().items()},
        "scene_counts": {str(k): int(v) for k, v in df["scene"].value_counts().items()},
        "positive_duration_summary_s": {
            "mean": round(float(pos_durs.mean()), 3),
            "min": round(float(pos_durs.min()), 3),
            "max": round(float(pos_durs.max()), 3),
        },
        "negative_duration_summary_s": {
            "mean": round(float(df.loc[~pos_mask, "duration_s"].mean()), 3),
            "min": round(float(df.loc[~pos_mask, "duration_s"].min()), 3),
            "max": round(float(df.loc[~pos_mask, "duration_s"].max()), 3),
        },
    }

    out_csv = data_dir / "nexar_manifest.csv"
    df.to_csv(out_csv, index=False)
    (data_dir / "dataset_counts.json").write_text(json.dumps(counts, indent=2))
    print("=== Declared Task & Nexar Class Counts ===")
    print(json.dumps(counts, indent=2))
    print(f"Manifest saved: {out_csv} ({len(df)} videos)")
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    build_nexar_manifest(args.data_dir, args.seed)


if __name__ == "__main__":
    main()
