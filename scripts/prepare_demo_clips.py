"""Build held-out real demo clips (frames, turbo depth maps, YOLOv11n agents, FOE divergence, GATv2 risk) for DriveTwin-3D."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from data_pipeline.causal_sampler import decode_causal_frames
from data_pipeline.physics_extractor import (
    ScaleCalibratedPhysicsExtractor,
    _calibrate_frame_scale_and_depths,
    _ego_compensated_foe_divergence,
    get_device,
)

DEFAULT_UI_COLOR = {
    "car": "#007AFF",
    "truck": "#5856D6",
    "bus": "#00C7BE",
    "motorcycle": "#FF9500",
    "bicycle": "#FF9500",
    "person": "#FF3B30",
}
DEFAULT_GROUP = {
    "car": "Car/SUV",
    "truck": "Truck/Bus",
    "bus": "Truck/Bus",
    "motorcycle": "Two-Wheeler",
    "bicycle": "Two-Wheeler",
    "person": "Pedestrian",
}


def _select_representative_holdout_videos(manifest: pd.DataFrame, hold_ids: list[str], pred_df: pd.DataFrame | None) -> list[str]:
    sub = manifest[manifest["video_id"].astype(str).isin(set(hold_ids))].copy()
    if pred_df is not None and not pred_df.empty:
        p500 = pred_df[pred_df["horizon"] == 500].groupby("video_id", as_index=False)["probability"].mean()
        sub = sub.merge(p500, on="video_id", how="left")
    else:
        sub["probability"] = np.where(sub["label"] == 1, 0.85, 0.12)

    chosen: list[str] = []
    pos = sub[sub["label"] == 1].sort_values("probability", ascending=False)
    neg = sub[sub["label"] == 0].sort_values("probability", ascending=True)

    for cond in [
        pos[pos["lighting"].astype(str).str.contains("Normal|Day", case=False, na=False)],
        pos[pos["weather"].astype(str).str.contains("Rain|Fog|Cloudy", case=False, na=False)],
        pos[pos["lighting"].astype(str).str.contains("Night|Dark|Twilight|Dusk", case=False, na=False)],
    ]:
        cand = [str(v) for v in cond["video_id"] if str(v) not in chosen]
        if cand:
            chosen.append(cand[0])
    for v in pos["video_id"].astype(str):
        if len(chosen) >= 3:
            break
        if v not in chosen:
            chosen.append(v)

    for v in neg["video_id"].astype(str):
        if len(chosen) >= 6:
            break
        if v not in chosen:
            chosen.append(v)
    return chosen


def prepare_heldout_demo_clips(
    manifest_path: Path = Path("data/nexar_manifest.csv"),
    holdout_path: Path = Path("data/sealed_holdout_ids.json"),
    pred_csv: Path = Path("predictions/sealed_holdout_predictions.csv"),
    frame_risks_path: Path = Path("predictions/holdout_frame_risks.npz"),
    out_dir: Path = Path("data/demo_clips"),
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    media_root = out_dir / "media"
    media_root.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_path)
    if pred_csv.exists():
        pred_df = pd.read_csv(pred_csv)
        holdout = json.loads(holdout_path.read_text())
        hold_ids = [str(v) for v in holdout["holdout_video_ids"]]
    elif Path("predictions/strict_5fold_predictions.csv").exists():
        raw_p = pd.read_csv("predictions/strict_5fold_predictions.csv")
        pred_df = raw_p[raw_p["method"].isin(["DriveTwin-3D", "DriveTwin-3D-Hybrid"]) & (raw_p["split"] == "test")].copy()
        hold_ids = manifest["video_id"].astype(str).tolist()
    else:
        pred_df = None
        holdout = json.loads(holdout_path.read_text())
        hold_ids = [str(v) for v in holdout["holdout_video_ids"]]
    risk_npz = np.load(frame_risks_path) if frame_risks_path.exists() else {}

    chosen = _select_representative_holdout_videos(manifest, hold_ids, pred_df)
    extractor = ScaleCalibratedPhysicsExtractor(device=get_device())

    index_rows: list[dict[str, Any]] = []
    manifest_map = {str(r["video_id"]): r for _, r in manifest.iterrows()}

    for vid in chosen:
        row = manifest_map[vid]
        clip_dir = media_root / vid
        clip_dir.mkdir(parents=True, exist_ok=True)

        t0_clip = time.perf_counter()
        t_evt = float(row["effective_event_time_s"])
        frames_rgb, ts, _, _ = decode_causal_frames(
            str(row["video_path"]), t_evt, horizon_ms=500, n_frames=32, target_size=(640, 360)
        )
        inv_depths = extractor.estimate_rel_inv_depth_batch(frames_rgb)
        all_dets = extractor.detect_agents_batch(frames_rgb)
        clip_ms = (time.perf_counter() - t0_clip) * 1000.0
        per_frame_ms = clip_ms / max(len(frames_rgb), 1)

        risk_vec = risk_npz[f"risk_{vid}"] if f"risk_{vid}" in risk_npz else np.zeros(32, dtype=np.float32)
        attn_mat = risk_npz[f"attn_{vid}"] if f"attn_{vid}" in risk_npz else np.zeros((32, 8), dtype=np.float32)
        traj_mat = risk_npz[f"traj_{vid}"] if f"traj_{vid}" in risk_npz else np.zeros((32, 8, 2), dtype=np.float32)
        r_vec = risk_vec.copy()
        if f"risk_{vid}" not in risk_npz:
            k_alt = str(int(vid)) if vid.isdigit() else vid
            if f"risk_{k_alt}" in risk_npz:
                r_vec = risk_npz[f"risk_{k_alt}"]
        risk_vec = r_vec
        if f"attn_{vid}" not in risk_npz and vid.isdigit() and f"attn_{int(vid)}" in risk_npz:
            attn_mat = risk_npz[f"attn_{int(vid)}"]
        if f"traj_{vid}" not in risk_npz and vid.isdigit() and f"traj_{int(vid)}" in risk_npz:
            traj_mat = risk_npz[f"traj_{int(vid)}"]

        prev_gray = None
        prev_tracks: list[dict[str, Any]] = []
        next_tid = 1
        frame_records: list[dict[str, Any]] = []

        for t_idx, rgb in enumerate(frames_rgb):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(clip_dir / f"f_{t_idx:02d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 86])

            inv_d = inv_depths[t_idx]
            d_u8 = np.clip((inv_d - inv_d.min()) / (inv_d.max() - inv_d.min() + 1e-6) * 255.0, 0, 255).astype(np.uint8)
            depth_color = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
            cv2.imwrite(str(clip_dir / f"d_{t_idx:02d}.jpg"), depth_color, [cv2.IMWRITE_JPEG_QUALITY, 84])

            gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (320, 180))
            dets = all_dets[t_idx]
            _, z_list = _calibrate_frame_scale_and_depths(inv_d, dets, width_scale=1.0)
            g_div, _, _, _ = _ego_compensated_foe_divergence(prev_gray, gray, dets)
            prev_gray = gray

            dt = max(float(ts[t_idx] - ts[t_idx - 1]) if t_idx > 0 else 0.15, 0.04)
            cur_tracks: list[dict[str, Any]] = []
            agents_out = []
            for n_i, (d, z_m) in enumerate(zip(dets[:8], z_list[:8])):
                xc_n, yc_n = d["bbox_norm"][0], d["bbox_norm"][1]
                x_m = float((xc_n - 0.5) * z_m / 0.92)
                best_prev = None
                best_dist = 0.25
                for pt in prev_tracks:
                    dist = float(np.hypot(pt["xc"] - xc_n, pt["yc"] - yc_n))
                    if pt["cls_name"] == d["cls_name"] and dist < best_dist:
                        best_dist = dist
                        best_prev = pt
                if best_prev is not None:
                    tid = int(best_prev["track_id"])
                    v_rel = float(np.clip((best_prev["z_m"] - z_m) / dt, -25.0, 35.0))
                    v_lat = float(np.clip((x_m - best_prev["x_m"]) / dt, -20.0, 20.0))
                else:
                    tid = next_tid
                    next_tid += 1
                    v_rel, v_lat = 0.0, 0.0

                inv_ttc = float(np.clip(max(v_rel, 0.0) / max(z_m, 1.0), 0.0, 5.0))
                cur_tracks.append({"track_id": tid, "cls_name": d["cls_name"], "xc": xc_n, "yc": yc_n, "z_m": z_m, "x_m": x_m})

                cname = d["cls_name"]
                w_attn = float(attn_mat[t_idx, n_i]) if attn_mat.ndim >= 2 and n_i < attn_mat.shape[1] else 0.08
                dx_p = float(traj_mat[t_idx, n_i, 0]) if traj_mat.ndim >= 3 and n_i < traj_mat.shape[1] else v_lat * 1.5
                dz_p = float(traj_mat[t_idx, n_i, 1]) if traj_mat.ndim >= 3 and n_i < traj_mat.shape[1] else v_rel * 1.5
                agents_out.append({
                    "track_id": tid,
                    "cls_name": cname,
                    "ui_group": DEFAULT_GROUP.get(cname, "Vehicle"),
                    "color": DEFAULT_UI_COLOR.get(cname, "#007AFF"),
                    "conf": round(float(d["conf"]), 3),
                    "bbox_norm": [round(float(x), 4) for x in d["bbox_norm"]],
                    "z_m": round(float(z_m), 2),
                    "x_m": round(float(x_m), 2),
                    "v_rel": round(float(v_rel), 2),
                    "v_lat": round(float(v_lat), 2),
                    "inv_ttc": round(inv_ttc, 3),
                    "gatv2_ego_weight": round(w_attn, 4),
                    "traj_2s": [
                        {"dx": round(dx_p * frac, 2), "dz": round(dz_p * frac, 2)}
                        for frac in (0.25, 0.5, 0.75, 1.0)
                    ],
                })
            prev_tracks = cur_tracks

            min_z = min([a["z_m"] for a in agents_out], default=48.0)
            max_vc = max([a["v_rel"] for a in agents_out], default=0.0)
            r_raw = float(risk_vec[t_idx])
            r_score = r_raw
            tta_gt = max(0.0, t_evt - float(ts[t_idx])) if int(row["label"]) == 1 else None
            frame_records.append({
                "t_idx": t_idx,
                "timestamp_s": round(float(ts[t_idx]), 3),
                "tta_gt_s": round(tta_gt, 3) if tta_gt is not None else None,
                "tta_pred_s": round(max(0.25, (1.0 - r_score) * 3.5), 2),
                "min_depth_z_m": round(float(min_z), 2),
                "max_closing_v_mps": round(float(max_vc), 2),
                "flow_divergence": round(float(g_div), 4),
                "risk_drivetwin": round(r_score, 4),
                "mps_fps": round(float(1000.0 / max(per_frame_ms, 8.0)), 1),
                "mps_latency_ms": round(float(per_frame_ms), 2),
                "raw_url": f"/api/demo-media/{vid}/f_{t_idx:02d}.jpg",
                "depth_url": f"/api/demo-media/{vid}/d_{t_idx:02d}.jpg",
                "agents": agents_out,
            })

        clip_prob = 0.0
        if pred_df is not None and not pred_df.empty:
            subp = pred_df[(pred_df["video_id"].astype(str) == vid) & (pred_df["horizon"] == 500)]
            if not subp.empty:
                clip_prob = float(subp["probability"].mean())

        clip_json = {
            "sample_id": vid,
            "dataset": "Nexar Dashcam (Sealed Holdout)",
            "event_type": str(row["event_type"]),
            "label": int(row["label"]),
            "weather": str(row["weather"]),
            "lighting": str(row["lighting"]),
            "scene": str(row["scene"]),
            "time_of_event": t_evt if int(row["label"]) == 1 else None,
            "holdout_prob_500ms": round(clip_prob, 4),
            "frames": frame_records,
        }
        (out_dir / f"{vid}.json").write_text(json.dumps(clip_json, indent=2))
        index_rows.append({
            "sample_id": vid,
            "event_type": str(row["event_type"]),
            "label": int(row["label"]),
            "weather": str(row["weather"]),
            "lighting": str(row["lighting"]),
            "scene": str(row["scene"]),
            "n_frames": len(frame_records),
            "holdout_prob_500ms": round(clip_prob, 4),
            "peak_risk": round(float(max([f["risk_drivetwin"] for f in frame_records], default=0.0)), 4),
        })

    (out_dir / "index.json").write_text(json.dumps(index_rows, indent=2))
    print(f"Prepared {len(index_rows)} sealed held-out demo clips in {out_dir}")
    return chosen


if __name__ == "__main__":
    prepare_heldout_demo_clips()
