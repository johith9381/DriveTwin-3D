"""One-shot evaluation on 10% sealed holdout AFTER tagging git commit 'config-frozen'."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluation.metrics_suite import compute_method_horizon_metrics
from experiments.nested_cv import (
    HORIZONS_MS,
    SEEDS,
    _build_frame_targets,
    _compute_tta_first_alert,
    _load_horizon_data,
    _predict_neural,
    _train_neural_model,
    get_device,
)
from models.drivetwin_net import InnerCVMetaCalibrator, build_clip_meta_features


def verify_config_frozen_tag(require_tag: bool = True) -> str:
    res = subprocess.run(["git", "rev-parse", "--verify", "config-frozen"], capture_output=True, text=True)
    if res.returncode != 0:
        if require_tag:
            raise RuntimeError("Git tag 'config-frozen' does not exist! Tag config-frozen before evaluating sealed holdout.")
        return "UNTAGGED"
    return res.stdout.strip()


def run_sealed_holdout(
    manifest_path: Path = Path("data/nexar_manifest.csv"),
    holdout_path: Path = Path("data/sealed_holdout_ids.json"),
    splits_path: Path = Path("data/nested_splits.json"),
    inner_artifacts_path: Path = Path("predictions/inner_cv_artifacts.json"),
    cache_dir: Path = Path("data/cache"),
    epochs: int = 24,
    require_tag: bool = True,
) -> dict[str, Any]:
    tag_hash = verify_config_frozen_tag(require_tag=require_tag)
    manifest = pd.read_csv(manifest_path)
    holdout = json.loads(holdout_path.read_text())
    splits = json.loads(splits_path.read_text())
    inner_art = json.loads(inner_artifacts_path.read_text())
    cfg = inner_art["chosen_config"]

    device = get_device()
    vid_to_pos = {str(v): i for i, v in enumerate(manifest["video_id"])}
    vids_all = manifest["video_id"].astype(str).to_numpy()
    labels_all = manifest["label"].to_numpy(dtype=np.int64)
    ev_times = manifest["effective_event_time_s"].to_numpy(dtype=np.float32)
    al_times = manifest["time_of_alert"].to_numpy(dtype=np.float32)

    hold_ids = set(holdout["holdout_video_ids"])
    hold_idx = np.array([vid_to_pos[v] for v in holdout["holdout_video_ids"]])
    dev_ids = [v for v in vids_all if v not in hold_ids]
    dev_idx = np.array([vid_to_pos[v] for v in dev_ids])
    assert len(set(hold_idx) & set(dev_idx)) == 0

    # Inner 3-fold-like grouping across dev_idx using outer fold test sets as CV blocks for threshold/temp fit
    dev_id_to_rel = {v: r for r, v in enumerate(dev_ids)}
    dev_inner_masks: list[tuple[np.ndarray, np.ndarray]] = []
    for f in splits["outer_folds"]:
        m_va = np.zeros(len(dev_idx), dtype=bool)
        for v in f["test_ids"]:
            if v in dev_id_to_rel:
                m_va[dev_id_to_rel[v]] = True
        m_tr = ~m_va
        dev_inner_masks.append((m_tr, m_va))

    top3_bb = [tuple(x) for x in cfg["top3_backbones"]]
    primary_bb, primary_sz = cfg["primary_backbone"], cfg["primary_size"]
    best_cfg = cfg["best_cfg"]
    use_tta = bool(cfg["use_tta"])

    records: list[dict[str, Any]] = []
    demo_store: dict[str, np.ndarray] = {}

    for h_ms in HORIZONS_MS:
        h_datasets = {
            (bb, sz): _load_horizon_data(h_ms, bb, sz, cache_dir)
            for bb, sz in top3_bb
            if (cache_dir / f"vid_{bb}_{sz}_{h_ms}ms.npz").exists()
        }
        if not h_datasets:
            h_datasets = {(primary_bb, primary_sz): _load_horizon_data(h_ms, primary_bb, primary_sz, cache_dir)}
        d_prim = h_datasets[(primary_bb, primary_sz)]
        f_tgt, tte, iw = _build_frame_targets(labels_all, d_prim["timestamps"], ev_times, al_times)

        for seed in SEEDS:
            bb_hold_probs, bb_dev_oof = [], []
            hold_frames_sum = np.zeros((len(hold_idx), 32), dtype=np.float32)
            dev_oof_frames_sum = np.zeros((len(dev_idx), 32), dtype=np.float32)
            total_params, total_ms = 0, 0.0

            for bb_rank, ((bb_name, bb_sz), d_bb) in enumerate(h_datasets.items()):
                dev_oof_f = np.zeros((len(dev_idx), 32), dtype=np.float32)
                for f_i, (m_tr, m_va) in enumerate(dev_inner_masks):
                    m_cv, _ = _train_neural_model(
                        "DriveTwin-3D", d_bb, dev_idx[m_tr], dev_idx[m_va], labels_all, f_tgt, tte, iw,
                        device, epochs=epochs, seed=seed + f_i * 17, **best_cfg
                    )
                    dev_oof_f[m_va] = _predict_neural(m_cv, d_bb, dev_idx[m_tr], dev_idx[m_va], device, tta_2view=use_tta)["probs"]

                m_full, _ = _train_neural_model(
                    "DriveTwin-3D", d_bb, dev_idx, dev_idx[dev_inner_masks[0][1]], labels_all, f_tgt, tte, iw,
                    device, epochs=epochs, seed=seed + 900 + bb_rank, **best_cfg
                )
                p_h = _predict_neural(m_full, d_bb, dev_idx, hold_idx, device, tta_2view=use_tta)
                total_params += sum(p.numel() for p in m_full.parameters())
                total_ms += p_h["ms_per_seq"]
                dev_oof_frames_sum += dev_oof_f / len(h_datasets)
                hold_frames_sum += p_h["probs"] / len(h_datasets)
                bb_dev_oof.append(dev_oof_f.max(axis=1))
                bb_hold_probs.append(p_h["probs"].max(axis=1))

                if bb_rank == 0 and h_ms == 500 and seed == 42:
                    for j, hi in enumerate(hold_idx):
                        vid = vids_all[hi]
                        demo_store[f"risk_{vid}"] = p_h["probs"][j]
                        if "attn_edges" in p_h:
                            demo_store[f"attn_{vid}"] = p_h["attn_edges"][j]
                        if "traj_deltas" in p_h:
                            demo_store[f"traj_{vid}"] = p_h["traj_deltas"][j]

            cal_h = InnerCVMetaCalibrator(seed=seed)
            X_dev_m = build_clip_meta_features(np.mean(bb_dev_oof, axis=0), dev_oof_frames_sum, d_prim["node_feats"][dev_idx], d_prim["frame_phys"][dev_idx], d_prim["node_mask"][dev_idx])
            X_hold_m = build_clip_meta_features(np.mean(bb_hold_probs, axis=0), hold_frames_sum, d_prim["node_feats"][hold_idx], d_prim["frame_phys"][hold_idx], d_prim["node_mask"][hold_idx])
            cal_h.fit_inner(X_dev_m, labels_all[dev_idx], dev_inner_masks)
            raw_p, cal_p = cal_h.predict(X_hold_m)
            tta_h = _compute_tta_first_alert(hold_frames_sum, d_prim["timestamps"][hold_idx], ev_times[hold_idx], cal_h.threshold)

            for j, hi in enumerate(hold_idx):
                records.append({
                    "video_id": vids_all[hi], "fold": 0, "seed": seed, "method": "DriveTwin-3D", "horizon": h_ms,
                    "label": int(labels_all[hi]), "probability": round(float(cal_p[j]), 6),
                    "raw_probability": round(float(raw_p[j]), 6), "prediction": int(cal_p[j] >= cal_h.threshold),
                    "threshold": cal_h.threshold, "tta_first_alert_s": round(float(tta_h[j]), 4),
                    "infer_ms": round(total_ms, 3), "n_params": total_params,
                })

    df_h = pd.DataFrame(records)
    df_h.to_csv("predictions/sealed_holdout_predictions.csv", index=False)
    np.savez_compressed("predictions/holdout_frame_risks.npz", **demo_store)

    # Pool across 3 seeds per (video_id, horizon)
    pooled = df_h.groupby(["video_id", "horizon"], as_index=False).agg({
        "label": "first", "probability": "mean", "threshold": "mean", "tta_first_alert_s": "mean"
    })
    pooled["prediction"] = (pooled["probability"] >= pooled["threshold"]).astype(int)
    summary: dict[str, Any] = {"config_frozen_commit": tag_hash, "n_holdout_videos": len(hold_idx), "by_horizon": {}}
    for h_ms in HORIZONS_MS:
        sub = pooled[pooled["horizon"] == h_ms]
        summary["by_horizon"][str(h_ms)] = compute_method_horizon_metrics(
            sub["video_id"].to_numpy(), sub["label"].to_numpy(), sub["probability"].to_numpy(),
            sub["prediction"].to_numpy(), sub["tta_first_alert_s"].to_numpy(),
        )
    Path("results/holdout_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Sealed holdout evaluated ONCE (config-frozen={tag_hash}): 500ms BalAcc={summary['by_horizon']['500']['balanced_accuracy']:.4f}, AUC={summary['by_horizon']['500']['roc_auc']:.4f}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--no-require-tag", action="store_true")
    args = parser.parse_args()
    run_sealed_holdout(epochs=args.epochs, require_tag=not args.no_require_tag)


if __name__ == "__main__":
    main()
