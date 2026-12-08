"""Single-pass multi-horizon causal physics extractor (Depth-Anything-V2 + pinhole width priors,
YOLOv11n multi-agent tracking, ego-compensated optical flow FOE divergence, +/-10%/+/-20% sensitivity)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLO

from data_pipeline.causal_sampler import sample_causal_timestamps
from data_pipeline.taxonomy import CLASS_WIDTH_PRIORS_M, COCO_TO_DRIVETWIN, DRIVETWIN_CLASSES

MAX_NODES = 16
SEQ_LEN = 32
NODE_FEAT_DIM = 20
EDGE_FEAT_DIM = 6
FRAME_PHYS_DIM = 24
HORIZONS_MS = [500, 1000, 1500]


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ScaleCalibratedPhysicsExtractor:
    """Runs YOLOv11n + Depth-Anything-V2-Small on Apple Silicon MPS."""

    def __init__(self, device: torch.device | None = None, yolo_batch: int = 24, depth_batch: int = 48) -> None:
        self.device = device or get_device()
        self.yolo_batch = yolo_batch
        self.depth_batch = depth_batch
        print(f"Initializing ScaleCalibratedPhysicsExtractor on device={self.device}...")
        self.yolo = YOLO("yolo11n.pt")
        self.yolo_device = "mps" if self.device.type == "mps" else "cpu"

        model_id = "depth-anything/Depth-Anything-V2-Small-hf"
        self.depth_processor = AutoImageProcessor.from_pretrained(model_id)
        self.depth_model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()

    @torch.inference_mode()
    def estimate_rel_inv_depth_batch(self, rgb_list: list[np.ndarray]) -> list[np.ndarray]:
        if not rgb_list:
            return []
        H_out, W_out = 180, 320
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        out_maps: list[np.ndarray] = []
        for s in range(0, len(rgb_list), self.depth_batch):
            chunk = np.stack(rgb_list[s : s + self.depth_batch], axis=0)
            t = torch.from_numpy(chunk).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            t = torch.nn.functional.interpolate(t, size=(392, 518), mode="bilinear", align_corners=False)
            t = (t - mean) / std
            if self.device.type == "mps":
                with torch.autocast(device_type="mps", dtype=torch.float16):
                    preds = self.depth_model(pixel_values=t).predicted_depth
            else:
                preds = self.depth_model(pixel_values=t).predicted_depth
            preds_r = torch.nn.functional.interpolate(
                preds.unsqueeze(1).float(), size=(H_out, W_out), mode="bilinear", align_corners=False
            ).squeeze(1)
            for p in preds_r.detach().cpu().numpy():
                p_lo, p_hi = float(np.percentile(p, 2)), float(np.percentile(p, 98))
                inv_norm = np.clip((p - p_lo) / max(p_hi - p_lo, 1e-4), 0.02, 1.0)
                out_maps.append(inv_norm.astype(np.float32))
        return out_maps

    def detect_agents_batch(self, rgb_list: list[np.ndarray]) -> list[list[dict[str, Any]]]:
        if not rgb_list:
            return []
        H, W = rgb_list[0].shape[:2]
        bgrs = [cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) for rgb in rgb_list]
        all_dets: list[list[dict[str, Any]]] = []
        for s in range(0, len(bgrs), self.yolo_batch):
            chunk = bgrs[s : s + self.yolo_batch]
            results = self.yolo.predict(
                chunk, device=self.yolo_device, conf=0.22, imgsz=384, batch=len(chunk), verbose=False
            )
            for res in results:
                dets: list[dict[str, Any]] = []
                if res.boxes is not None:
                    for box in res.boxes:
                        coco_id = int(box.cls.item())
                        if coco_id not in COCO_TO_DRIVETWIN:
                            continue
                        cls_id = COCO_TO_DRIVETWIN[coco_id]
                        cls_name = DRIVETWIN_CLASSES[cls_id]
                        conf = float(box.conf.item())
                        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                        bw_n = max((x2 - x1) / W, 1e-3)
                        bh_n = max((y2 - y1) / H, 1e-3)
                        xc_n = 0.5 * (x1 + x2) / W
                        yc_n = 0.5 * (y1 + y2) / H
                        dets.append(
                            {
                                "cls_id": cls_id,
                                "cls_name": cls_name,
                                "w_prior_m": CLASS_WIDTH_PRIORS_M[cls_name],
                                "conf": conf,
                                "bbox_norm": [xc_n, yc_n, bw_n, bh_n],
                                "bbox_xyxy": [x1 / W, y1 / H, x2 / W, y2 / H],
                            }
                        )
                dets.sort(key=lambda d: d["bbox_norm"][2] * d["bbox_norm"][3] * d["conf"], reverse=True)
                all_dets.append(dets[: MAX_NODES - 1])
        return all_dets


def _ego_compensated_foe_divergence(
    prev_gray: np.ndarray | None,
    curr_gray: np.ndarray,
    dets: list[dict[str, Any]],
) -> tuple[float, float, float, list[float]]:
    H, W = curr_gray.shape
    if prev_gray is None:
        return 0.0, 0.0, 0.0, [0.0] * len(dets)

    flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 2, 13, 2, 5, 1.1, 0)
    bg_mask = np.ones((H, W), dtype=bool)
    for d in dets:
        x1n, y1n, x2n, y2n = d["bbox_xyxy"]
        ix1, iy1 = max(0, int(x1n * W)), max(0, int(y1n * H))
        ix2, iy2 = min(W, int(x2n * W)), min(H, int(y2n * H))
        bg_mask[iy1:iy2, ix1:ix2] = False

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn = (xx - 0.5 * W) / max(0.5 * W, 1.0)
    yn = (yy - 0.45 * H) / max(0.5 * H, 1.0)

    if int(bg_mask.sum()) >= 60:
        A = np.column_stack([np.ones(int(bg_mask.sum())), xn[bg_mask], yn[bg_mask]]).astype(np.float32)
        cx, *_ = np.linalg.lstsq(A, flow[..., 0][bg_mask], rcond=None)
        cy, *_ = np.linalg.lstsq(A, flow[..., 1][bg_mask], rcond=None)
        ego_fx = cx[0] + cx[1] * xn + cx[2] * yn
        ego_fy = cy[0] + cy[1] * xn + cy[2] * yn
    else:
        ego_fx = np.median(flow[..., 0])
        ego_fy = np.median(flow[..., 1])

    ego_speed = float(np.mean(np.hypot(ego_fx, ego_fy)))
    res_fx = flow[..., 0] - ego_fx
    res_fy = flow[..., 1] - ego_fy
    r2 = xn * xn + yn * yn + 0.08
    rad_div = (xn * res_fx + yn * res_fy) / r2

    global_mean_div = float(np.clip(np.mean(np.maximum(rad_div, 0.0)), 0.0, 20.0))
    global_p95_div = float(np.clip(np.percentile(np.maximum(rad_div, 0.0), 95), 0.0, 25.0))

    agent_divs: list[float] = []
    for d in dets:
        x1n, y1n, x2n, y2n = d["bbox_xyxy"]
        ix1, iy1 = max(0, int(x1n * W)), max(0, int(y1n * H))
        ix2, iy2 = min(W, max(ix1 + 1, int(x2n * W))), min(H, max(iy1 + 1, int(y2n * H)))
        patch_div = rad_div[iy1:iy2, ix1:ix2]
        agent_divs.append(float(np.clip(np.mean(patch_div), -5.0, 25.0)) if patch_div.size > 0 else 0.0)

    return global_mean_div, global_p95_div, ego_speed, agent_divs


def _calibrate_frame_scale_and_depths(
    inv_depth: np.ndarray,
    dets: list[dict[str, Any]],
    width_scale: float = 1.0,
) -> tuple[float, list[float]]:
    H, W = inv_depth.shape
    f_norm = 0.92
    scale_samples, patch_inv = [], []
    for d in dets:
        x1n, y1n, x2n, y2n = d["bbox_xyxy"]
        ix1, iy1 = max(0, int(x1n * W)), max(0, int(y1n * H))
        ix2, iy2 = min(W, max(ix1 + 1, int(x2n * W))), min(H, max(iy1 + 1, int(y2n * H)))
        patch = inv_depth[iy1:iy2, ix1:ix2]
        d_rel = max(float(np.percentile(patch, 35)) if patch.size > 0 else 0.25, 0.04)
        patch_inv.append(d_rel)
        z_pin = (f_norm * d["w_prior_m"] * width_scale) / max(d["bbox_norm"][2], 0.02)
        if 2.0 <= z_pin <= 75.0 and d["conf"] >= 0.30:
            scale_samples.append(z_pin * d_rel)

    scale_k = float(np.clip(float(np.median(scale_samples)) if scale_samples else 12.0 * width_scale, 3.0, 40.0))
    z_list = [float(np.clip(scale_k / d_rel, 1.5, 85.0)) for d_rel in patch_inv]
    return scale_k, z_list


def _assemble_horizon_physics(
    grays: list[np.ndarray],
    inv_depths: list[np.ndarray],
    all_dets: list[list[dict[str, Any]]],
    actual_ts: np.ndarray,
    width_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """Assemble strictly causal 32-frame physics graph sequence given decoded per-frame states <= cutoff."""
    node_feats = np.zeros((SEQ_LEN, MAX_NODES, NODE_FEAT_DIM), dtype=np.float32)
    edge_attr = np.zeros((SEQ_LEN, MAX_NODES, MAX_NODES, EDGE_FEAT_DIM), dtype=np.float32)
    node_mask = np.zeros((SEQ_LEN, MAX_NODES), dtype=np.float32)
    adj_mask = np.zeros((SEQ_LEN, MAX_NODES, MAX_NODES), dtype=np.float32)
    frame_phys = np.zeros((SEQ_LEN, FRAME_PHYS_DIM), dtype=np.float32)

    prev_gray: np.ndarray | None = None
    prev_tracks: list[dict[str, Any]] = []
    next_tid = 1

    for t in range(SEQ_LEN):
        dt = max(float(actual_ts[t] - actual_ts[t - 1]) if t > 0 else 0.25, 0.04)
        curr_gray = grays[t]
        dets = all_dets[t]
        scale_k, z_list = _calibrate_frame_scale_and_depths(inv_depths[t], dets, width_scale=width_scale)
        foe_mean, foe_p95, ego_speed, ag_divs = _ego_compensated_foe_divergence(prev_gray, curr_gray, dets)
        blur_score = float(min(cv2.Laplacian(curr_gray, cv2.CV_64F).var() / 400.0, 2.0))

        used_prev: set[int] = set()
        curr_tracks: list[dict[str, Any]] = []
        for j, d in enumerate(dets):
            z_cal = z_list[j]
            x_cal = (d["bbox_norm"][0] - 0.5) * z_cal * 1.15
            bh = d["bbox_norm"][3]
            area = d["bbox_norm"][2] * bh

            best_pi, best_dist = -1, 0.15
            for pi, pt in enumerate(prev_tracks):
                if pi in used_prev:
                    continue
                dist = float(np.hypot(d["bbox_norm"][0] - pt["xc"], d["bbox_norm"][1] - pt["yc"]))
                if dist < best_dist:
                    best_dist, best_pi = dist, pi

            if best_pi >= 0:
                used_prev.add(best_pi)
                pt = prev_tracks[best_pi]
                tid = pt["tid"]
                v_close = float(np.clip((pt["z_cal"] - z_cal) / dt, -25.0, 35.0))
                dlogh = float(np.clip(np.log(max(bh, 1e-4) / max(pt["bh"], 1e-4)) / dt, -4.0, 6.0))
                dloga = float(np.clip(np.log(max(area, 1e-5) / max(pt["area"], 1e-5)) / dt, -6.0, 8.0))
            else:
                tid = next_tid
                next_tid += 1
                v_close, dlogh, dloga = 0.0, 0.0, 0.0

            inv_ttc = float(np.clip(v_close / max(z_cal, 1.0), 0.0, 6.0)) if v_close > 0 else 0.0
            inv_ttc_comb = float(np.clip(0.65 * inv_ttc + 0.35 * max(dlogh, 0.0), 0.0, 6.0))
            curr_tracks.append(
                {
                    "tid": tid,
                    "xc": d["bbox_norm"][0],
                    "yc": d["bbox_norm"][1],
                    "bw": d["bbox_norm"][2],
                    "bh": bh,
                    "area": area,
                    "z_cal": z_cal,
                    "x_cal": x_cal,
                    "v_close": v_close,
                    "inv_ttc": inv_ttc_comb,
                    "dlogh": dlogh,
                    "dloga": dloga,
                    "foe_div": ag_divs[j],
                    "cls_id": d["cls_id"],
                    "conf": d["conf"],
                }
            )

        node_mask[t, 0] = 1.0
        adj_mask[t, 0, 0] = 1.0
        node_feats[t, 0, :4] = [0.5, 0.92, 0.20, 0.10]
        node_feats[t, 0, 5] = ego_speed / 10.0
        node_feats[t, 0, 13] = 1.0

        z_vals, v_vals, lat_vals, ttc_vals, exp_vals = [], [], [], [], []
        for idx_a, tr in enumerate(curr_tracks[: MAX_NODES - 1]):
            ni = idx_a + 1
            node_mask[t, ni] = 1.0
            adj_mask[t, ni, ni] = 1.0
            adj_mask[t, 0, ni] = 1.0
            adj_mask[t, ni, 0] = 1.0

            one_hot = np.zeros(7, dtype=np.float32)
            one_hot[min(tr["cls_id"], 6)] = 1.0
            node_feats[t, ni, :13] = [
                tr["xc"],
                tr["yc"],
                tr["bw"],
                tr["bh"],
                tr["z_cal"] / 50.0,
                tr["v_close"] / 20.0,
                tr["x_cal"] / 12.0,
                tr["inv_ttc"],
                tr["dlogh"],
                tr["dloga"],
                tr["foe_div"] / 5.0,
                tr["conf"],
                0.0,
            ]
            node_feats[t, ni, 13:] = one_hot

            edge_attr[t, 0, ni] = [
                tr["x_cal"] / 12.0,
                tr["z_cal"] / 50.0,
                tr["v_close"] / 20.0,
                tr["inv_ttc"],
                tr["dlogh"],
                tr["foe_div"] / 5.0,
            ]
            edge_attr[t, ni, 0] = -edge_attr[t, 0, ni]
            z_vals.append(tr["z_cal"])
            v_vals.append(tr["v_close"])
            lat_vals.append(abs(tr["x_cal"]))
            ttc_vals.append(tr["inv_ttc"])
            exp_vals.append(tr["dlogh"])

        for a_i in range(len(curr_tracks)):
            for b_i in range(a_i + 1, len(curr_tracks)):
                ta, tb = curr_tracks[a_i], curr_tracks[b_i]
                if np.hypot(tb["x_cal"] - ta["x_cal"], tb["z_cal"] - ta["z_cal"]) < 8.5:
                    na, nb = a_i + 1, b_i + 1
                    adj_mask[t, na, nb] = 1.0
                    adj_mask[t, nb, na] = 1.0
                    e_ab = [
                        (tb["x_cal"] - ta["x_cal"]) / 12.0,
                        (tb["z_cal"] - ta["z_cal"]) / 50.0,
                        (ta["v_close"] - tb["v_close"]) / 20.0,
                        max(ta["inv_ttc"], tb["inv_ttc"]),
                        0.0,
                        0.0,
                    ]
                    edge_attr[t, na, nb] = e_ab
                    edge_attr[t, nb, na] = [-x for x in e_ab[:3]] + e_ab[3:]

        frame_phys[t, :12] = [
            foe_mean,
            foe_p95,
            ego_speed,
            blur_score,
            scale_k / 20.0,
            float(min(z_vals) / 50.0) if z_vals else 1.0,
            float(max(v_vals) / 20.0) if v_vals else 0.0,
            float(min(lat_vals) / 12.0) if lat_vals else 1.0,
            float(max(ttc_vals)) if ttc_vals else 0.0,
            float(max(exp_vals)) if exp_vals else 0.0,
            float(len(curr_tracks) / 15.0),
            float(sum(1 for tr in curr_tracks if tr["cls_id"] in {4, 5, 6}) / 5.0),
        ]
        d_arr = inv_depths[t]
        frame_phys[t, 12:18] = np.percentile(d_arr, [10, 25, 50, 75, 90, 98])
        frame_phys[t, 18:24] = [
            float(np.mean(d_arr[:, :106])),
            float(np.mean(d_arr[:, 106:214])),
            float(np.mean(d_arr[:, 214:])),
            float(np.mean(d_arr[90:, 80:240])),
            float(curr_gray.mean() / 255.0),
            float(curr_gray.std() / 128.0),
        ]

        prev_gray = curr_gray
        prev_tracks = curr_tracks

    return {
        "timestamps": actual_ts,
        "node_feats": node_feats,
        "edge_attr": edge_attr,
        "node_mask": node_mask,
        "adj_mask": adj_mask,
        "frame_phys": frame_phys,
    }


def extract_video_all_horizons_single_pass(
    video_path: str,
    event_time_s: float,
    extractor: ScaleCalibratedPhysicsExtractor,
    horizons: list[int] = HORIZONS_MS,
) -> dict[int, dict[str, np.ndarray]]:
    """
    Decode unique causal timestamps needed across all horizons in ONE forward cv2 pass,
    run stateless per-frame Depth & YOLO once, and assemble strictly causal per-horizon graphs.
    """
    horizon_ts: dict[int, np.ndarray] = {}
    horizon_cutoffs: dict[int, float] = {}
    all_ts_set: set[float] = set()
    for h in horizons:
        ts_h, cut_h = sample_causal_timestamps(event_time_s, h, n_frames=SEQ_LEN)
        horizon_ts[h] = ts_h
        horizon_cutoffs[h] = cut_h

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    horizon_idx: dict[int, list[int]] = {}
    needed_indices: set[int] = set()
    for h in horizons:
        max_allowed = min(int(np.floor(horizon_cutoffs[h] * fps + 1e-6)), max(total_frames - 1, 0))
        idxs = [min(int(np.floor(t * fps)), max_allowed) for t in horizon_ts[h]]
        assert max(idxs) <= max_allowed
        horizon_idx[h] = idxs
        needed_indices.update(idxs)

    sorted_need = sorted(needed_indices)
    min_i, max_i = sorted_need[0], sorted_need[-1]
    cap.set(cv2.CAP_PROP_POS_FRAMES, min_i)
    decoded_rgb: dict[int, np.ndarray] = {}
    last_good: np.ndarray | None = None
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    for i in range(min_i, max_i + 1):
        if not cap.grab():
            break
        if i in needed_indices:
            ok, bgr = cap.retrieve()
            if ok and bgr is not None:
                small = cv2.resize(bgr, (480, 270), interpolation=cv2.INTER_AREA)
                lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
                decoded_rgb[i] = rgb
                last_good = rgb
    cap.release()

    if last_good is None:
        last_good = np.zeros((270, 480, 3), dtype=np.uint8)

    keys = sorted(decoded_rgb.keys())
    rgb_list = [decoded_rgb[k] for k in keys]
    inv_depths_u = extractor.estimate_rel_inv_depth_batch(rgb_list)
    dets_u = extractor.detect_agents_batch(rgb_list)
    grays_u = [cv2.cvtColor(cv2.resize(rgb, (192, 108)), cv2.COLOR_RGB2GRAY) for rgb in rgb_list]

    pos_of_key = {k: pos for pos, k in enumerate(keys)}
    out: dict[int, dict[str, np.ndarray]] = {}
    for h in horizons:
        cut_h = horizon_cutoffs[h]
        h_grays, h_depths, h_dets, h_ts = [], [], [], []
        for req_idx in horizon_idx[h]:
            k = req_idx if req_idx in pos_of_key else max([kk for kk in keys if kk <= req_idx], default=keys[0])
            pos = pos_of_key[k]
            t_actual = float(k / fps)
            assert t_actual <= cut_h + 1e-6, f"Horizon {h}ms frame {t_actual} > {cut_h}!"
            h_grays.append(grays_u[pos])
            h_depths.append(inv_depths_u[pos])
            h_dets.append(dets_u[pos])
            h_ts.append(t_actual)
        out[h] = _assemble_horizon_physics(h_grays, h_depths, h_dets, np.array(h_ts, dtype=np.float32))
    return out


def extract_all_horizons(
    manifest_path: Path = Path("data/nexar_manifest.csv"),
    cache_dir: Path = Path("data/cache"),
    horizons: list[int] = HORIZONS_MS,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest_path)
    part_dirs = {h: cache_dir / f"phys_partial_{h}ms" for h in horizons}
    for d in part_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    extractor = ScaleCalibratedPhysicsExtractor()
    print(f"Extracting causal physics graphs across horizons {horizons} for {len(df)} Nexar videos (single-pass decode)...")
    for idx, row in df.iterrows():
        vid = str(row["video_id"])
        missing_h = [h for h in horizons if not (part_dirs[h] / f"{vid}.npz").exists()]
        if missing_h:
            res = extract_video_all_horizons_single_pass(
                str(row["video_path"]), float(row["effective_event_time_s"]), extractor, missing_h
            )
            for h, arrays in res.items():
                np.savez_compressed(part_dirs[h] / f"{vid}.npz", video_id=vid, **arrays)
        if (idx + 1) % 50 == 0 or (idx + 1) == len(df):
            print(f"  Physics cached: {idx + 1}/{len(df)} videos ({(idx + 1) * len(horizons)} sequences)", flush=True)

    for h in horizons:
        out_path = cache_dir / f"physics_{h}ms.npz"
        vids, ts_l, nf_l, ea_l, nm_l, am_l, fp_l = [], [], [], [], [], [], []
        for _, row in df.iterrows():
            vid = str(row["video_id"])
            item = np.load(part_dirs[h] / f"{vid}.npz", allow_pickle=False)
            vids.append(vid)
            ts_l.append(item["timestamps"])
            nf_l.append(item["node_feats"])
            ea_l.append(item["edge_attr"])
            nm_l.append(item["node_mask"])
            am_l.append(item["adj_mask"])
            fp_l.append(item["frame_phys"])
        np.savez_compressed(
            out_path,
            video_id=np.array(vids),
            label=df["label"].to_numpy(dtype=np.int64),
            timestamps=np.stack(ts_l),
            node_feats=np.stack(nf_l),
            edge_attr=np.stack(ea_l),
            node_mask=np.stack(nm_l),
            adj_mask=np.stack(am_l),
            frame_phys=np.stack(fp_l),
        )
        print(f"Saved {out_path} ({len(vids)} x {SEQ_LEN} causal frames)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/nexar_manifest.csv"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS_MS)
    args = parser.parse_args()
    extract_all_horizons(args.manifest, args.cache_dir, args.horizons)


if __name__ == "__main__":
    main()
