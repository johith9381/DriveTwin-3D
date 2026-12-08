"""Honest Zero-Leakage Audit Gate & Statistical Proof Generator for DriveTwin-3D (Option 1: Nexar 1,500)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from evaluation.metrics_suite import compute_ece_15, constrained_far_recall_and_mtta, sequence_bootstrap_ci

FAIR_BASELINES = [
    "STAGNet-2D",
    "DSTA",
    "UString-GCN",
    "AdaLEA-QRNN",
    "DSA-RNN",
]

ABLATION_METHODS = [
    "NoPhysics",
    "NoGATv2",
    "NoMultiHorizon",
    "NoTempScale",
]


def _kl_divergence_discrete(p: np.ndarray, q: np.ndarray, eps: float = 1e-6) -> float:
    p_s = p.astype(np.float64) + eps
    q_s = q.astype(np.float64) + eps
    p_s /= p_s.sum()
    q_s /= q_s.sum()
    return float(np.sum(p_s * np.log(p_s / q_s)))


def build_and_verify_5fold_manifest(
    manifest_path: Path = Path("data/nexar_manifest.csv"),
    out_manifest: Path = Path("data/fold_splits_manifest.json"),
    out_audit: Path = Path("results/leakage_audit.json"),
    cache_dir: Path = Path("data/cache"),
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build deterministic 5-fold StratifiedGroupKFold (1,200 Train+Val / 300 Test) with inner 15% Val."""
    df = pd.read_csv(manifest_path)
    assert len(df) == 1500, f"Expected 1500 videos, got {len(df)}"
    vids = df["video_id"].astype(str).to_numpy()
    assert len(set(vids)) == 1500, "Duplicate video_id found in manifest"

    raw_strat = df["event_type"].astype(str) + "|" + df["weather"].astype(str) + "|" + df["lighting"].astype(str)
    vc = raw_strat.value_counts()
    strat = np.where(raw_strat.map(vc) >= 5, raw_strat, df["event_type"].astype(str))

    sgkf = StratifiedGroupKFold(n_splits=5)
    folds: list[dict[str, Any]] = []
    cols = ["event_type", "weather", "lighting", "scene"]

    max_kl = 0.0
    all_test_seen: set[str] = set()
    for f_idx, (tr_val_pos, te_pos) in enumerate(sgkf.split(df, strat, groups=vids)):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + f_idx)
        sub_tr_rel, sub_va_rel = next(sss.split(tr_val_pos, df.iloc[tr_val_pos]["label"].to_numpy()))
        tr_pos = tr_val_pos[sub_tr_rel]
        va_pos = tr_val_pos[sub_va_rel]

        tr_ids = vids[tr_pos].tolist()
        va_ids = vids[va_pos].tolist()
        te_ids = vids[te_pos].tolist()

        assert len(set(tr_ids) & set(va_ids)) == 0, f"Fold {f_idx} train/val overlap"
        assert len(set(tr_ids) & set(te_ids)) == 0, f"Fold {f_idx} train/test overlap"
        assert len(set(va_ids) & set(te_ids)) == 0, f"Fold {f_idx} val/test overlap"
        assert len(all_test_seen & set(te_ids)) == 0, f"Fold {f_idx} duplicate test ID"
        all_test_seen.update(te_ids)

        te_mask = np.isin(np.arange(len(df)), te_pos)
        fold_kl = 0.0
        for col in cols:
            p = df[col].value_counts(normalize=True)
            q = df.loc[te_mask, col].value_counts(normalize=True).reindex(p.index, fill_value=0.0)
            fold_kl = max(fold_kl, _kl_divergence_discrete(p.to_numpy(), q.to_numpy()))
        max_kl = max(max_kl, fold_kl)

        folds.append({
            "fold": f_idx,
            "n_train": len(tr_ids),
            "n_val": len(va_ids),
            "n_test": len(te_ids),
            "max_kl_divergence": round(fold_kl, 6),
            "train_ids": tr_ids,
            "val_ids": va_ids,
            "test_ids": te_ids,
        })

    assert len(all_test_seen) == 1500, "5-fold test IDs do not partition all 1500 videos"

    causal_report: dict[str, Any] = {}
    ev_times = df["effective_event_time_s"].to_numpy(dtype=np.float64)
    for h_ms in [500, 1000, 1500]:
        npz = np.load(cache_dir / f"physics_{h_ms}ms.npz", allow_pickle=False)
        ts = npz["timestamps"]
        margin = ev_times - ts[:, -1]
        causal_report[f"{h_ms}ms"] = {
            "n_sequences": int(len(ts)),
            "min_cutoff_margin_s": round(float(margin.min()), 6),
            "violations_beyond_event": int(np.sum(ts[:, -1] > ev_times + 1e-6)),
            "violations_beyond_delta_tte": int(np.sum(ts[:, -1] > (ev_times - h_ms / 1000.0) + 0.06)),
        }
        assert causal_report[f"{h_ms}ms"]["violations_beyond_event"] == 0, f"Causal leakage in {h_ms}ms"

    split_obj = {"n_videos": 1500, "n_folds": 5, "inner_val_frac": 0.15, "seed": seed, "folds": folds}
    raw_txt = json.dumps(split_obj, indent=2)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(raw_txt)
    sha256_hash = hashlib.sha256(raw_txt.encode("utf-8")).hexdigest()

    audit_obj = {
        "n_unique_videos": 1500,
        "n_folds": 5,
        "zero_overlap_verified": True,
        "max_kl_divergence": round(max_kl, 6),
        "kl_threshold_passed": bool(max_kl < 0.015),
        "pos_duration_mean_s": round(float(df[df["label"] == 1]["duration_s"].mean()), 3),
        "neg_duration_mean_s": round(float(df[df["label"] == 0]["duration_s"].mean()), 3),
        "causal_boundary_checks": causal_report,
        "fold_splits_manifest_sha256": sha256_hash,
    }
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    out_audit.write_text(json.dumps(audit_obj, indent=2))
    return split_obj, audit_obj


def _clf_metrics(y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray, tta: np.ndarray | None = None) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    spec = float(tn / max(tn + fp, 1))
    ece, _ = compute_ece_15(y_true, probs)
    rec_far5, mtta5, _ = constrained_far_recall_and_mtta(probs, y_true, tta, max_far=0.05)
    pos_tta = float(np.mean(tta[y_true == 1])) if (tta is not None and np.any(y_true == 1)) else 0.0
    return {
        "n": int(len(y_true)),
        "acc": float(accuracy_score(y_true, preds)),
        "bal_acc": float(balanced_accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "specificity": spec,
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "brier": float(brier_score_loss(y_true, probs)),
        "ece": float(ece),
        "recall_far5": float(rec_far5),
        "mtta_far5_s": float(mtta5),
        "mtta_s": pos_tta,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def _mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n10 = int(np.sum(a_ok & ~b_ok))
    n01 = int(np.sum(~a_ok & b_ok))
    if n10 + n01 == 0:
        return 1.0
    return float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue)


def _paired_boot_diff_auc(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_resamples: int = 1000) -> tuple[float, float, float]:
    rng = np.random.default_rng(42)
    diff = float(roc_auc_score(y_true, pa) - roc_auc_score(y_true, pb))
    diffs = []
    n = len(y_true)
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(float(roc_auc_score(y_true[idx], pa[idx]) - roc_auc_score(y_true[idx], pb[idx])))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diff, float(lo), float(hi)


def run_strict_audit(
    pred_csv: Path = Path("predictions/strict_5fold_predictions.csv"),
    manifest_path: Path = Path("data/nexar_manifest.csv"),
    out_report: Path = Path("results/strict_audit_report.json"),
) -> tuple[bool, dict[str, Any]]:
    _, leak_audit = build_and_verify_5fold_manifest(manifest_path=manifest_path)
    df_p = pd.read_csv(pred_csv)
    manifest = pd.read_csv(manifest_path)

    ours_500 = df_p[(df_p["method"] == "DriveTwin-3D") & (df_p["horizon"] == 500)].copy()
    per_fold: list[dict[str, Any]] = []
    for f in range(5):
        row_f: dict[str, Any] = {"fold": f}
        for sp in ["train", "val", "test"]:
            sub = ours_500[(ours_500["fold"] == f) & (ours_500["split"] == sp)]
            m = _clf_metrics(sub["label"].to_numpy(), sub["probability"].to_numpy(), sub["prediction"].to_numpy(), sub["tta_first_alert_s"].to_numpy())
            row_f[sp] = m
        row_f["train_test_acc_gap"] = round(abs(row_f["train"]["acc"] - row_f["test"]["acc"]), 6)
        per_fold.append(row_f)

    pooled_test = ours_500[ours_500["split"] == "test"].sort_values("video_id")
    pooled_m = _clf_metrics(
        pooled_test["label"].to_numpy(),
        pooled_test["probability"].to_numpy(),
        pooled_test["prediction"].to_numpy(),
        pooled_test["tta_first_alert_s"].to_numpy(),
    )
    mean_tr_acc = float(np.mean([r["train"]["acc"] for r in per_fold]))
    mean_te_acc = float(np.mean([r["test"]["acc"] for r in per_fold]))
    gap_acc = abs(mean_tr_acc - mean_te_acc)

    fold_summary = {}
    for k_m in ["acc", "bal_acc", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "ece", "recall_far5", "mtta_s"]:
        vals_te = [r["test"][k_m] for r in per_fold]
        fold_summary[k_m] = {"mean": round(float(np.mean(vals_te)), 5), "sd": round(float(np.std(vals_te)), 5)}

    # Multi-horizon summary
    horizon_stats: dict[str, dict[str, Any]] = {}
    ap_list = []
    for h_ms in [500, 1000, 1500]:
        sub_h = df_p[(df_p["method"] == "DriveTwin-3D") & (df_p["horizon"] == h_ms) & (df_p["split"] == "test")].sort_values("video_id")
        mh = _clf_metrics(sub_h["label"].to_numpy(), sub_h["probability"].to_numpy(), sub_h["prediction"].to_numpy(), sub_h["tta_first_alert_s"].to_numpy())
        mh["infer_ms_mean"] = float(sub_h["infer_ms"].mean())
        horizon_stats[str(h_ms)] = mh
        ap_list.append(mh["pr_auc"])
    multi_horizon_map = float(np.mean(ap_list))

    # Comparator table (DriveTwin-3D + 5 Fair Baselines + 4 Ablations)
    y_ref = pooled_test["label"].to_numpy()
    p_ref = pooled_test["probability"].to_numpy()
    yhat_ref = pooled_test["prediction"].to_numpy()
    vids_ref = pooled_test["video_id"].astype(str).to_numpy()

    comp_table: dict[str, Any] = {
        "DriveTwin-3D": {
            **pooled_m,
            "ap_1000ms": horizon_stats["1000"]["pr_auc"],
            "ap_1500ms": horizon_stats["1500"]["pr_auc"],
            "mAP": multi_horizon_map,
            "delta_auc": 0.0,
            "delta_auc_ci95": [0.0, 0.0],
            "mcnemar_p": 1.0,
            "infer_ms": float(pooled_test["infer_ms"].mean()),
            "n_params": int(pooled_test["n_params"].mean()) if "n_params" in pooled_test else 0,
        }
    }
    for mname in FAIR_BASELINES + ABLATION_METHODS:
        sub_b = df_p[(df_p["method"] == mname) & (df_p["horizon"] == 500) & (df_p["split"] == "test")].sort_values("video_id")
        if sub_b.empty:
            continue
        mb = _clf_metrics(sub_b["label"].to_numpy(), sub_b["probability"].to_numpy(), sub_b["prediction"].to_numpy(), sub_b["tta_first_alert_s"].to_numpy())
        p_mc = _mcnemar_exact(y_ref, yhat_ref, sub_b["prediction"].to_numpy())
        d_auc, d_lo, d_hi = _paired_boot_diff_auc(y_ref, p_ref, sub_b["probability"].to_numpy())
        sub_b1000 = df_p[(df_p["method"] == mname) & (df_p["horizon"] == 1000) & (df_p["split"] == "test")].sort_values("video_id")
        sub_b1500 = df_p[(df_p["method"] == mname) & (df_p["horizon"] == 1500) & (df_p["split"] == "test")].sort_values("video_id")
        ap1000 = float(average_precision_score(sub_b1000["label"], sub_b1000["probability"])) if not sub_b1000.empty else mb["pr_auc"]
        ap1500 = float(average_precision_score(sub_b1500["label"], sub_b1500["probability"])) if not sub_b1500.empty else mb["pr_auc"]
        comp_table[mname] = {
            **mb,
            "ap_1000ms": ap1000,
            "ap_1500ms": ap1500,
            "mAP": float(np.mean([mb["pr_auc"], ap1000, ap1500])),
            "delta_auc": round(d_auc, 5),
            "delta_auc_ci95": [round(d_lo, 5), round(d_hi, 5)],
            "mcnemar_p": p_mc,
            "infer_ms": float(sub_b["infer_ms"].mean()),
            "n_params": int(sub_b["n_params"].mean()) if "n_params" in sub_b else 0,
        }

    # Subgroup breakdown (Weather, Lighting, Scene, EventType) on 500ms pooled test
    merged = pooled_test.merge(manifest[["video_id", "event_type", "weather", "lighting", "scene"]], on="video_id", how="left")
    subgroups: dict[str, dict[str, Any]] = {}
    for col in ["weather", "lighting", "scene"]:
        for val, gdf in merged.groupby(col):
            if len(gdf) < 10 or len(np.unique(gdf["label"])) < 2:
                continue
            subgroups[f"{col}:{val}"] = {
                "n": int(len(gdf)),
                "acc": round(float(accuracy_score(gdf["label"], gdf["prediction"])), 4),
                "bal_acc": round(float(balanced_accuracy_score(gdf["label"], gdf["prediction"])), 4),
                "auc": round(float(roc_auc_score(gdf["label"], gdf["probability"])), 4),
            }
    # Collision-only vs Normal and Near-Miss vs Normal secondary breakdown
    for ev_t in ["Collision", "Near-Miss"]:
        sub_ev = merged[(merged["label"] == 0) | (merged["event_type"].astype(str).str.lower() == ev_t.lower())]
        if len(np.unique(sub_ev["label"])) == 2:
            subgroups[f"event:{ev_t}_vs_Normal"] = {
                "n": int(len(sub_ev)),
                "acc": round(float(accuracy_score(sub_ev["label"], sub_ev["prediction"])), 4),
                "bal_acc": round(float(balanced_accuracy_score(sub_ev["label"], sub_ev["prediction"])), 4),
                "auc": round(float(roc_auc_score(sub_ev["label"], sub_ev["probability"])), 4),
                "recall": round(float(recall_score(sub_ev["label"], sub_ev["prediction"])), 4),
            }

    ci_acc = sequence_bootstrap_ci(vids_ref, y_ref, pooled_test["prediction"].to_numpy(), accuracy_score)
    ci_ba = sequence_bootstrap_ci(vids_ref, y_ref, pooled_test["prediction"].to_numpy(), balanced_accuracy_score)
    ci_auc = sequence_bootstrap_ci(vids_ref, y_ref, p_ref, roc_auc_score)
    ci_ap = sequence_bootstrap_ci(vids_ref, y_ref, p_ref, average_precision_score)

    integrity_ok = bool(
        leak_audit["zero_overlap_verified"]
        and leak_audit["max_kl_divergence"] < 0.015
        and all(v["violations_beyond_event"] == 0 for v in leak_audit["causal_boundary_checks"].values())
    )

    report = {
        "integrity_passed": integrity_ok,
        "leakage_audit": leak_audit,
        "train_test_acc_gap": round(gap_acc, 5),
        "per_fold": per_fold,
        "fold_mean_sd": fold_summary,
        "pooled_test_500ms": pooled_m,
        "pooled_ci95": {"acc": ci_acc, "bal_acc": ci_ba, "roc_auc": ci_auc, "pr_auc": ci_ap},
        "horizon_stats": horizon_stats,
        "multi_horizon_map": multi_horizon_map,
        "comp_table": comp_table,
        "subgroups": subgroups,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2))

    print("\n================ HONEST ZERO-LEAKAGE AUDIT REPORT ================")
    print(f"  Zero Overlaps: {leak_audit['zero_overlap_verified']} | Max KL: {leak_audit['max_kl_divergence']} (<0.015)")
    print(f"  Manifest SHA-256: {leak_audit['fold_splits_manifest_sha256']}")
    print(f"  5-Fold Pooled Test (500ms, n=1500): Acc={pooled_m['acc']*100:.2f}% | BalAcc={pooled_m['bal_acc']*100:.2f}% | AUC={pooled_m['roc_auc']:.4f} | AP={pooled_m['pr_auc']:.4f} | ECE={pooled_m['ece']:.4f}")
    print(f"  Train-to-Test Gap: {gap_acc*100:.2f}% | Multi-Horizon mAP: {multi_horizon_map:.4f}")
    print(f"  Confusion Matrix: TP={pooled_m['tp']}, FP={pooled_m['fp']}, TN={pooled_m['tn']}, FN={pooled_m['fn']}")
    return integrity_ok, report


if __name__ == "__main__":
    ok, _ = run_strict_audit()
    raise SystemExit(0 if ok else 1)
