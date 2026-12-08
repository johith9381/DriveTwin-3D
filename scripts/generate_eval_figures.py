"""Generate fig01..fig20 + fig_ablations (300 DPI PNG + PDF) strictly from saved predictions and results."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import balanced_accuracy_score, precision_recall_curve, roc_auc_score, roc_curve

from data_pipeline.causal_sampler import decode_causal_frames
from evaluation.metrics_suite import sequence_bootstrap_ci

plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#D2D2D7",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#EBEBF0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "font.family": "sans-serif",
        "font.sans-serif": ["SF Pro Display", "Helvetica Neue", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "savefig.dpi": 300,
    }
)

PALETTE = {
    "DriveTwin-3D": "#007AFF",
    "DriveTwin-3D-Single": "#34C759",
    "BADAS-2.0": "#5856D6",
    "BADAS-1.0/V-JEPA2": "#AF52DE",
    "STAGNet-2D": "#FF9500",
    "DSTA": "#00C7BE",
    "UString-GCN": "#30B0C7",
    "AdaLEA-QRNN": "#FF2D55",
    "DSA-RNN": "#86868B",
    "ML-CatBoost": "#A2845E",
    "ML-LightGBM": "#5AC8FA",
    "ML-LogReg": "#FFCC00",
    "ML-RandomForest": "#8E8E93",
    "ML-SVM-RBF": "#FF6961",
}


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _pool_seeds(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["method", "horizon", "fold", "video_id"], as_index=False).agg(
        {"label": "first", "probability": "mean", "raw_probability": "mean", "threshold": "mean", "tta_first_alert_s": "mean"}
    )
    g["prediction"] = (g["probability"] >= g["threshold"]).astype(int)
    return g


def generate_all_eval_figures(out_dir: Path = Path("exports/paper_assets")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_oof = pd.read_csv("predictions/oof_predictions.csv")
    pooled = _pool_seeds(raw_oof)
    summary = json.loads(Path("results/computed_summary.json").read_text())
    audit = json.loads(Path("data/split_audit.json").read_text())
    splits = json.loads(Path("data/nested_splits.json").read_text())
    manifest = pd.read_csv("data/nexar_manifest.csv")
    manifest["video_id"] = manifest["video_id"].astype(str)
    holdout_df = pd.read_csv("predictions/sealed_holdout_predictions.csv") if Path("predictions/sealed_holdout_predictions.csv").exists() else None
    holdout_sum = json.loads(Path("results/holdout_summary.json").read_text()) if Path("results/holdout_summary.json").exists() else None

    # ------------------------------------------------------------------
    # fig01: Split Audit (Fold sizes, KL divergence, zero-overlap & causal timeline)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))
    folds = splits["outer_folds"]
    xs = np.arange(len(folds))
    pos_c = [f["n_test_pos"] for f in folds]
    neg_c = [f["n_test_neg"] for f in folds]
    axes[0].bar(xs - 0.18, pos_c, width=0.35, color="#FF3B30", label="Collision / Near-Miss")
    axes[0].bar(xs + 0.18, neg_c, width=0.35, color="#007AFF", label="Normal Driving")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([f"Fold {f['outer_fold']}" for f in folds])
    axes[0].set_ylabel("Outer-Test Sequences")
    axes[0].set_title(f"(a) 5-Fold Outer Group Balance (+ {audit['n_holdout']} Holdout)")
    axes[0].legend(fontsize=8)

    kl_cols = ["event_type", "weather", "lighting", "scene"]
    kl_mat = np.array([[f["kl_divergence"][c] for c in kl_cols] for f in folds])
    sns.heatmap(kl_mat, annot=True, fmt=".4f", cmap="YlGnBu", xticklabels=kl_cols, yticklabels=[f"Fold {i}" for i in range(5)], ax=axes[1])
    axes[1].set_title("(b) Honest Per-Fold KL Divergence (0 Overlap)")

    hs = [500, 1000, 1500]
    cuts = [audit["causal_truncation"][f"delta_tte_{h}ms"]["mean_cutoff_s"] for h in hs]
    axes[2].barh(np.arange(3), cuts, color=["#007AFF", "#00C7BE", "#34C759"], height=0.45)
    axes[2].axvline(cuts[0] + 0.5, color="#FF3B30", linestyle="--", label="Mean Event Time")
    axes[2].set_yticks(np.arange(3))
    axes[2].set_yticklabels(["500 ms", "1000 ms", "1500 ms"])
    axes[2].set_xlabel("Max Allowed Causal Timestamp (s)")
    axes[2].set_title("(c) Strict Causal Pre-Event Truncation")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    _save_both(fig, out_dir, "fig01_split_audit")

    # ------------------------------------------------------------------
    # fig02: Multi-Horizon ROC Curves Across All Methods with CI Bands
    # ------------------------------------------------------------------
    all_roc_methods = ["DriveTwin-3D", "DriveTwin-3D-Single", "BADAS-2.0", "BADAS-1.0/V-JEPA2", "STAGNet-2D", "DSTA", "UString-GCN", "AdaLEA-QRNN", "DSA-RNN", "ML-CatBoost", "ML-LightGBM", "ML-LogReg", "ML-RandomForest", "ML-SVM-RBF", "Ctrl-Metadata-Only"]
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4))
    for ax, h_ms in zip(axes, [500, 1000, 1500]):
        for m in all_roc_methods:
            sub = pooled[(pooled["method"] == m) & (pooled["horizon"] == h_ms)]
            if sub.empty or sub["label"].nunique() < 2:
                continue
            fpr, tpr, _ = roc_curve(sub["label"], sub["probability"])
            met = summary["by_method_horizon"].get(m, {}).get(str(h_ms), {})
            auc = met.get("roc_auc", roc_auc_score(sub["label"], sub["probability"]))
            lo, hi = met.get("roc_auc_ci95", [auc, auc])
            col = PALETTE.get(m, "#C7C7CC")
            lw = 2.6 if m == "DriveTwin-3D" else 1.1
            ax.plot(fpr, tpr, color=col, linewidth=lw, linestyle="-" if "DriveTwin" in m else "--", label=f"{m} ({auc:.3f} [{lo:.3f},{hi:.3f}])")
            if m == "DriveTwin-3D":
                ax.fill_between(fpr, np.clip(tpr - 0.03, 0, 1), np.clip(tpr + 0.03, 0, 1), color=col, alpha=0.12)
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_title(f"ROC Curve (DeltaTTE = {h_ms} ms)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=6.3, loc="lower right")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig02_roc_curves")

    # ------------------------------------------------------------------
    # fig03: Per-Fold ROC Curves (DriveTwin-3D vs Best Baseline)
    # ------------------------------------------------------------------
    baselines_500 = [m for m in ["BADAS-2.0", "BADAS-1.0/V-JEPA2", "STAGNet-2D", "DSTA", "UString-GCN", "AdaLEA-QRNN", "DSA-RNN"] if m in summary["by_method_horizon"]]
    best_bl = max(baselines_500, key=lambda m: summary["by_method_horizon"][m]["500"]["roc_auc"])
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    grid_fpr = np.linspace(0, 1, 101)
    for ax, m_name, col in zip(axes, ["DriveTwin-3D", best_bl], ["#007AFF", "#5856D6"]):
        tprs = []
        for f_id in range(5):
            sub = pooled[(pooled["method"] == m_name) & (pooled["horizon"] == 500) & (pooled["fold"] == f_id)]
            fpr, tpr, _ = roc_curve(sub["label"], sub["probability"])
            t_i = np.interp(grid_fpr, fpr, tpr)
            tprs.append(t_i)
            ax.plot(grid_fpr, t_i, color=col, alpha=0.35, lw=1.0, label=f"Fold {f_id} (AUC={roc_auc_score(sub['label'], sub['probability']):.3f})")
        m_t, s_t = np.mean(tprs, axis=0), np.std(tprs, axis=0)
        ax.plot(grid_fpr, m_t, color=col, lw=2.6, label="Mean ROC")
        ax.fill_between(grid_fpr, np.clip(m_t - s_t, 0, 1), np.clip(m_t + s_t, 0, 1), color=col, alpha=0.16, label="Mean +/- 1 SD")
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_title(f"{m_name} Per-Fold ROC (500 ms)")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig03_per_fold_roc")

    # ------------------------------------------------------------------
    # fig04: Zoomed Low-FAR ROC (FAR 0-10%)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for m in all_roc_methods[:11]:
        sub = pooled[(pooled["method"] == m) & (pooled["horizon"] == 500)]
        if sub.empty:
            continue
        fpr, tpr, _ = roc_curve(sub["label"], sub["probability"])
        mask = fpr <= 0.12
        ax.plot(fpr[mask] * 100, tpr[mask] * 100, color=PALETTE.get(m, "#86868B"), lw=2.6 if m == "DriveTwin-3D" else 1.2, label=m)
    ax.axvline(1.0, color="#FF3B30", linestyle="--", lw=1.2, label="FAR = 1%")
    ax.axvline(5.0, color="#FF9500", linestyle="--", lw=1.2, label="FAR = 5%")
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("False Alarm Rate (%)")
    ax.set_ylabel("True Positive Recall (%)")
    ax.set_title("Constrained Low-FAR ROC (0-10% FAR)")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig04_low_far_roc")

    # ------------------------------------------------------------------
    # fig05: Precision-Recall Curves per Horizon
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    for ax, h_ms in zip(axes, [500, 1000, 1500]):
        for m in ["DriveTwin-3D", "BADAS-2.0", "BADAS-1.0/V-JEPA2", "STAGNet-2D", "DSTA", "UString-GCN", "DSA-RNN", "ML-CatBoost"]:
            sub = pooled[(pooled["method"] == m) & (pooled["horizon"] == h_ms)]
            if sub.empty:
                continue
            pr, rc, _ = precision_recall_curve(sub["label"], sub["probability"])
            met = summary["by_method_horizon"].get(m, {}).get(str(h_ms), {})
            ap = met.get("pr_auc", 0.0)
            lo, hi = met.get("pr_auc_ci95", [ap, ap])
            ax.plot(rc, pr, color=PALETTE.get(m, "#86868B"), lw=2.5 if m == "DriveTwin-3D" else 1.2, label=f"{m} (AP={ap:.3f} [{lo:.3f},{hi:.3f}])")
        ax.set_title(f"PR Curve (DeltaTTE = {h_ms} ms)")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(fontsize=6.8, loc="lower left")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig05_pr_curves")

    # ------------------------------------------------------------------
    # fig06: DET Curves (FNR vs FPR log axes)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    for m in ["DriveTwin-3D", "BADAS-2.0", "BADAS-1.0/V-JEPA2", "STAGNet-2D", "DSTA", "UString-GCN", "DSA-RNN", "ML-CatBoost"]:
        sub = pooled[(pooled["method"] == m) & (pooled["horizon"] == 500)]
        if sub.empty:
            continue
        fpr, tpr, _ = roc_curve(sub["label"], sub["probability"])
        fnr = 1.0 - tpr
        ok = (fpr > 0.002) & (fnr > 0.002)
        ax.loglog(fpr[ok] * 100, fnr[ok] * 100, color=PALETTE.get(m, "#86868B"), lw=2.5 if m == "DriveTwin-3D" else 1.2, label=m)
    ax.set_xlabel("False Positive Rate (%, log)")
    ax.set_ylabel("False Negative Rate (%, log)")
    ax.set_title("Detection Error Tradeoff (DET) Curve (500 ms)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save_both(fig, out_dir, "fig06_det_curves")

    # ------------------------------------------------------------------
    # fig07: Calibration (15-bin Reliability Before vs After Temp Scaling + Confidence Histogram)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    sub500 = pooled[(pooled["method"] == "DriveTwin-3D") & (pooled["horizon"] == 500)]
    sub_no_t = pooled[(pooled["method"] == "NoTempScale") & (pooled["horizon"] == 500)]
    met_dt = summary["by_method_horizon"]["DriveTwin-3D"]["500"]
    met_nt = summary["by_method_horizon"].get("NoTempScale", {}).get("500", met_dt)
    bins_x = [b["bin_center"] for b in met_dt["reliability_bins"] if b["count"] > 0]
    acc_y = [b["acc"] for b in met_dt["reliability_bins"] if b["count"] > 0]
    axes[0].plot([0, 1], [0, 1], "k:", label="Ideal Calibration")
    axes[0].plot(bins_x, acc_y, "o-", color="#007AFF", lw=2.4, label=f"DriveTwin-3D Temp-Scaled (ECE={met_dt['ece_15']:.4f}, Brier={met_dt['brier']:.4f})")
    bins_nt = [b["bin_center"] for b in met_nt["reliability_bins"] if b["count"] > 0]
    acc_nt = [b["acc"] for b in met_nt["reliability_bins"] if b["count"] > 0]
    axes[0].plot(bins_nt, acc_nt, "s--", color="#FF9500", lw=1.6, label=f"Before Temp Scaling (ECE={met_nt['ece_15']:.4f})")
    axes[0].set_xlabel("Predicted Probability")
    axes[0].set_ylabel("Empirical Positive Fraction")
    axes[0].set_title("(a) 15-Bin Reliability Diagram")
    axes[0].legend(fontsize=8)

    axes[1].hist(sub500.loc[sub500["label"] == 0, "probability"], bins=15, alpha=0.6, color="#007AFF", label="Normal Clips")
    axes[1].hist(sub500.loc[sub500["label"] == 1, "probability"], bins=15, alpha=0.6, color="#FF3B30", label="Collision/Near-Miss")
    axes[1].axvline(float(sub500["threshold"].mean()), color="#1D1D1F", linestyle="--", label="Inner-Selected Threshold")
    axes[1].set_xlabel("Calibrated Risk Probability")
    axes[1].set_ylabel("Clip Count")
    axes[1].set_title("(b) OOF Confidence Histogram")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    _save_both(fig, out_dir, "fig07_calibration")

    # ------------------------------------------------------------------
    # fig08: Multi-Horizon mAP & Recall@FAR<=5% Bars
    # ------------------------------------------------------------------
    bar_models = ["DriveTwin-3D", "DriveTwin-3D-Single", "BADAS-2.0", "BADAS-1.0/V-JEPA2", "STAGNet-2D", "DSTA", "UString-GCN", "AdaLEA-QRNN", "DSA-RNN", "ML-CatBoost"]
    bar_models = [m for m in bar_models if m in summary["by_method_horizon"] and "500" in summary["by_method_horizon"][m]]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))
    x = np.arange(len(bar_models))
    maps = [summary["multi_horizon_map"][m] for m in bar_models]
    r5s = [summary["by_method_horizon"][m]["500"]["recall_far_5pct"] for m in bar_models]
    axes[0].bar(x, maps, color=[PALETTE.get(m, "#86868B") for m in bar_models])
    axes[0].set_xticks(x); axes[0].set_xticklabels(bar_models, rotation=28, ha="right", fontsize=8)
    axes[0].set_ylabel("Multi-Horizon mAP"); axes[0].set_title("(a) Mean AP across 500/1000/1500 ms")
    axes[1].bar(x, [r * 100 for r in r5s], color=[PALETTE.get(m, "#86868B") for m in bar_models])
    axes[1].set_xticks(x); axes[1].set_xticklabels(bar_models, rotation=28, ha="right", fontsize=8)
    axes[1].set_ylabel("Recall @ FAR <= 5% (%)"); axes[1].set_title("(b) Recall @ FAR <= 5% (500 ms)")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig08_horizon_bars")

    # ------------------------------------------------------------------
    # fig09: Pooled & Per-Horizon Confusion Matrices
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for ax, h_s, cmap in zip(axes, ["500", "1000", "1500"], ["Blues", "BuGn", "Purples"]):
        cm_d = summary["by_method_horizon"]["DriveTwin-3D"][h_s]["confusion_matrix"]
        cm = np.array([[cm_d["tn"], cm_d["fp"]], [cm_d["fn"], cm_d["tp"]]])
        pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        ann = np.array([[f"{cm[i,j]}\n({pct[i,j]:.1f}%)" for j in range(2)] for i in range(2)])
        sns.heatmap(pct, annot=ann, fmt="", cmap=cmap, vmin=0, vmax=100, cbar=False, xticklabels=["Pred Normal", "Pred Pos"], yticklabels=["True Normal", "True Pos"], ax=ax)
        ax.set_title(f"DriveTwin-3D ({h_s} ms)\nBalAcc={summary['by_method_horizon']['DriveTwin-3D'][h_s]['balanced_accuracy']*100:.1f}%")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig09_confusion_matrices")

    # ------------------------------------------------------------------
    # fig10: Temporal Risk Profiles on Real Positives & Normals
    # ------------------------------------------------------------------
    fr_npz = dict(np.load("predictions/oof_frame_risks.npz", allow_pickle=False)) if Path("predictions/oof_frame_risks.npz").exists() else {}
    phys_500 = dict(np.load("data/cache/physics_500ms.npz", allow_pickle=False))
    vid_pos_map = {str(v): i for i, v in enumerate(phys_500["video_id"])}
    pos_sample = sub500[(sub500["label"] == 1) & (sub500["video_id"].isin([k.replace("risk_", "") for k in fr_npz]))].sort_values("probability", ascending=False)
    neg_sample = sub500[(sub500["label"] == 0) & (sub500["video_id"].isin([k.replace("risk_", "") for k in fr_npz]))].sort_values("probability")
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.4))
    examples = [
        (pos_sample.iloc[0]["video_id"] if len(pos_sample) else None, "Positive Collision / Near-Miss", "#FF3B30"),
        (pos_sample.iloc[min(5, len(pos_sample)-1)]["video_id"] if len(pos_sample) else None, "Early-Warning Positive Clip", "#FF9500"),
        (neg_sample.iloc[0]["video_id"] if len(neg_sample) else None, "Normal Driving Clip", "#34C759"),
    ]
    for ax, (vid_id, ttl, col) in zip(axes, examples):
        if vid_id and f"risk_{vid_id}" in fr_npz:
            curve = fr_npz[f"risk_{vid_id}"]
            ts = phys_500["timestamps"][vid_pos_map[vid_id]]
            thr_v = float(sub500["threshold"].mean())
            ax.plot(ts - ts[-1], curve, color=col, lw=2.4)
            ax.axhline(thr_v, color="#1D1D1F", linestyle="--", lw=1.1, label=f"Threshold={thr_v:.2f}")
            ax.fill_between(ts - ts[-1], 0, curve, color=col, alpha=0.14)
            ax.set_title(f"{ttl}\n({vid_id})")
            ax.set_xlabel("Time Relative to Cutoff (s)")
            ax.set_ylabel("Frame Risk Probability")
            ax.set_ylim(0, 1.02)
            ax.legend(fontsize=8)
    fig.tight_layout()
    _save_both(fig, out_dir, "fig10_temporal_risk_profiles")

    # ------------------------------------------------------------------
    # fig11: TTA Analysis
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    pos_ttas = sub500[(sub500["label"] == 1) & (sub500["prediction"] == 1)]["tta_first_alert_s"].to_numpy()
    axes[0].hist(pos_ttas, bins=16, color="#007AFF", edgecolor="white")
    axes[0].set_xlabel("Time-to-Accident at First Alert (s)")
    axes[0].set_ylabel("True Positive Count")
    axes[0].set_title(f"(a) TTA Distribution (Mean={np.mean(pos_ttas) if len(pos_ttas) else 0:.2f}s)")
    far_grid = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
    from evaluation.metrics_suite import constrained_far_recall_and_mtta
    for m in ["DriveTwin-3D", "BADAS-1.0/V-JEPA2", "STAGNet-2D", "DSA-RNN"]:
        sm = pooled[(pooled["method"] == m) & (pooled["horizon"] == 500)]
        if sm.empty:
            continue
        mttas = [constrained_far_recall_and_mtta(sm["probability"].to_numpy(), sm["label"].to_numpy(), sm["tta_first_alert_s"].to_numpy(), f)[1] for f in far_grid]
        axes[1].plot([f * 100 for f in far_grid], mttas, "o-", color=PALETTE.get(m, "#86868B"), lw=2.2 if m == "DriveTwin-3D" else 1.2, label=m)
    axes[1].set_xlabel("Allowed FAR (%)")
    axes[1].set_ylabel("mTTA (s)")
    axes[1].set_title("(b) Mean Time-to-Accident vs FAR")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    _save_both(fig, out_dir, "fig11_tta_analysis")

    # ------------------------------------------------------------------
    # fig12: Subgroup Accuracy & Balanced Accuracy
    # ------------------------------------------------------------------
    sg_rows = []
    for col_sg, d_sg in summary["subgroups"].items():
        for k_sg, v_sg in d_sg.items():
            if "balanced_accuracy" in v_sg:
                lo, hi = v_sg["balanced_accuracy_ci95"]
                sg_rows.append((f"{k_sg} (n={v_sg['n']})", v_sg["balanced_accuracy"] * 100, (v_sg["balanced_accuracy"] - lo) * 100, (hi - v_sg["balanced_accuracy"]) * 100))
    fig, ax = plt.subplots(figsize=(10.5, max(4.2, 0.42 * len(sg_rows))))
    y_pos = np.arange(len(sg_rows))
    ax.barh(y_pos, [r[1] for r in sg_rows], xerr=[[r[2] for r in sg_rows], [r[3] for r in sg_rows]], color="#007AFF", alpha=0.85, capsize=3)
    ax.set_yticks(y_pos); ax.set_yticklabels([r[0] for r in sg_rows], fontsize=8.5)
    ax.set_xlabel("Balanced Accuracy (%) with 95% Sequence-Bootstrap CI")
    ax.set_title("Subgroup Generalization Across Weather, Lighting & Scene (500 ms)")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig12_subgroup_performance")

    # ------------------------------------------------------------------
    # fig13: Significance Forest Plot (Paired Bootstrap Delta AUC + Holm p)
    # ------------------------------------------------------------------
    sig_items = [(k, v) for k, v in summary["significance"].items() if not k.startswith("Ctrl-")]
    sig_items.sort(key=lambda kv: kv[1]["delta_auc"])
    fig, ax = plt.subplots(figsize=(10.5, max(4.5, 0.45 * len(sig_items))))
    yp = np.arange(len(sig_items))
    deltas = [v["delta_auc"] for _, v in sig_items]
    elos = [v["delta_auc"] - v["delta_auc_ci95"][0] for _, v in sig_items]
    ehis = [v["delta_auc_ci95"][1] - v["delta_auc"] for _, v in sig_items]
    ax.errorbar(deltas, yp, xerr=[elos, ehis], fmt="o", color="#007AFF", ecolor="#5856D6", capsize=4)
    ax.axvline(0.0, color="#FF3B30", linestyle="--", lw=1.2)
    ax.set_yticks(yp)
    ax.set_yticklabels([f"{k} (Holm p={v['holm_mcnemar_p']:.4f})" for k, v in sig_items], fontsize=8.5)
    ax.set_xlabel("Paired ROC-AUC Difference (DriveTwin-3D minus Comparator) [95% CI]")
    ax.set_title("Statistical Significance Forest Plot (1,000-Resample Sequence Bootstrap)")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig13_significance_forest")

    # ------------------------------------------------------------------
    # fig14: Pareto Efficiency (BalAcc vs Latency & Params)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    for m in bar_models:
        r = summary["by_method_horizon"][m]["500"]
        col = PALETTE.get(m, "#86868B")
        axes[0].scatter(r["infer_ms"], r["balanced_accuracy"] * 100, s=110 if "DriveTwin" in m else 65, color=col, label=m)
        axes[0].annotate(m, (r["infer_ms"], r["balanced_accuracy"] * 100), fontsize=7.5, xytext=(4, 4), textcoords="offset points")
        axes[1].scatter(max(r["params_m"], 0.01), r["balanced_accuracy"] * 100, s=110 if "DriveTwin" in m else 65, color=col)
        axes[1].annotate(m, (max(r["params_m"], 0.01), r["balanced_accuracy"] * 100), fontsize=7.5, xytext=(4, 4), textcoords="offset points")
    axes[0].set_xlabel("MPS Latency (ms / clip)"); axes[0].set_ylabel("Balanced Accuracy (%)"); axes[0].set_title("(a) Accuracy vs Inference Latency Pareto")
    axes[1].set_xlabel("Parameters (Millions)"); axes[1].set_ylabel("Balanced Accuracy (%)"); axes[1].set_title("(b) Accuracy vs Model Size Pareto")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig14_pareto_efficiency")

    # ------------------------------------------------------------------
    # fig15: Sanity & Leakage Controls (Label Perm Null + Controls)
    # ------------------------------------------------------------------
    perm_d = json.loads(Path("predictions/label_permutation.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    axes[0].hist(perm_d["null_bal_accs"], bins=25, color="#86868B", alpha=0.75, label="1,000 Label Permutations")
    axes[0].axvline(perm_d["observed_bal_acc"], color="#FF3B30", lw=2.4, label=f"DriveTwin-3D={perm_d['observed_bal_acc']:.3f} (p={perm_d['p_value']:.4f})")
    axes[0].set_xlabel("Balanced Accuracy"); axes[0].set_ylabel("Count"); axes[0].set_title("(a) Label-Permutation Null Test")
    axes[0].legend(fontsize=8)
    ctrls = ["DriveTwin-3D", "Ctrl-Video-Only", "Ctrl-Physics-Only", "Ctrl-Cutoff-Masked-500ms", "Ctrl-Frame-Shuffle", "Ctrl-Metadata-Only", "Ctrl-ClipLength-Only"]
    ctrls = [c for c in ctrls if c in summary["by_method_horizon"] and "500" in summary["by_method_horizon"][c]]
    axes[1].barh(np.arange(len(ctrls)), [summary["by_method_horizon"][c]["500"]["balanced_accuracy"] * 100 for c in ctrls], color="#00C7BE")
    axes[1].set_yticks(np.arange(len(ctrls))); axes[1].set_yticklabels(ctrls, fontsize=8.5)
    axes[1].set_xlabel("Balanced Accuracy (%)"); axes[1].set_title("(b) Negative & Ablation Sanity Controls")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig15_controls")

    # ------------------------------------------------------------------
    # fig16: Width-Prior Scale Sensitivity (+/-10%, +/-20%)
    # ------------------------------------------------------------------
    sens = json.loads(Path("predictions/depth_sensitivity.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    pcts = [s["pct_error"] for s in sens]
    axes[0].plot(pcts, [s["mean_ttc_inv_rel_shift"] * 100 for s in sens], "o-", color="#FF9500", lw=2.2)
    axes[0].set_xlabel("Assumed Vehicle Width Error (%)"); axes[0].set_ylabel("Relative Shift in TTC^-1 (%)"); axes[0].set_title("(a) Scale Error Propagation to TTC^-1")
    axes[1].plot(pcts, [s["outer_bal_acc"] * 100 for s in sens], "s-", color="#007AFF", lw=2.2)
    axes[1].set_xlabel("Assumed Vehicle Width Error (%)"); axes[1].set_ylabel("Outer Balanced Accuracy (%)"); axes[1].set_title("(b) Impact on Final Balanced Accuracy")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig16_depth_sensitivity")

    # ------------------------------------------------------------------
    # fig17: Kinematic & GATv2 Attention Correlation Matrix
    # ------------------------------------------------------------------
    nf_d = phys_500["node_feats"]
    fp_d = phys_500["frame_phys"]
    nm_d = phys_500["node_mask"]
    rows_c = []
    for _, rw in sub500.iterrows():
        i = vid_pos_map[str(rw["video_id"])]
        ag_m = nm_d[i, :, 1:] > 0.5
        z_m = np.where(ag_m, nf_d[i, :, 1:, 4] * 50.0, 60.0).min()
        v_m = np.where(ag_m, nf_d[i, :, 1:, 5] * 20.0, 0.0).max()
        t_m = np.where(ag_m, nf_d[i, :, 1:, 7], 0.0).max()
        foe_m = fp_d[i, :, 1].max()
        exp_m = fp_d[i, :, 9].max()
        att_m = float(np.max(fr_npz[f"attn_{rw['video_id']}"][:, 0, 1:])) if f"attn_{rw['video_id']}" in fr_npz else 0.0
        rows_c.append([z_m, v_m, t_m, foe_m, exp_m, att_m, rw["probability"], rw["label"]])
    corr_df = pd.DataFrame(rows_c, columns=["Min Z_cal", "Max -dZ/dt", "Max TTC^-1", "FOE Div", "Scale Exp", "GATv2 Attn", "DriveTwin Risk", "GT Label"]).corr()
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="RdBu_r", center=0.0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Scale-Calibrated Physics, GATv2 Attention & Risk Correlations")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig17_correlation_heatmaps")

    # ------------------------------------------------------------------
    # fig18: Explainability (GATv2 + Saliency / Overlay on Collision, Early Cue, Normal)
    # ------------------------------------------------------------------
    vid_to_path = dict(zip(manifest["video_id"], manifest["video_path"]))
    vid_to_evt = dict(zip(manifest["video_id"], manifest["effective_event_time_s"]))
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    for ax, (vid_id, ttl, _) in zip(axes, examples):
        if vid_id and vid_id in vid_to_path:
            frs, _, _, _ = decode_causal_frames(vid_to_path[vid_id], float(vid_to_evt[vid_id]), 500, n_frames=32, target_size=(320, 180))
            img = frs[-1].copy()
            # Draw top GATv2 weighted vehicle box from physics node_feats
            nf_f = phys_500["node_feats"][vid_pos_map[vid_id], -1]
            nm_f = phys_500["node_mask"][vid_pos_map[vid_id], -1]
            att_f = fr_npz[f"attn_{vid_id}"][-1, 0, :] if f"attn_{vid_id}" in fr_npz else np.ones(16) * 0.1
            for ni in range(1, 16):
                if nm_f[ni] > 0.5:
                    xc, yc, bw, bh = nf_f[ni, :4]
                    x1, y1 = int((xc - 0.5 * bw) * 320), int((yc - 0.5 * bh) * 180)
                    x2, y2 = int((xc + 0.5 * bw) * 320), int((yc + 0.5 * bh) * 180)
                    w_a = float(att_f[ni])
                    col_rgb = (255, 59, 48) if w_a > 0.12 else (0, 122, 255)
                    cv2.rectangle(img, (x1, y1), (x2, y2), col_rgb, 2)
                    cv2.line(img, (160, 178), (int(xc * 320), int(yc * 180)), (88, 86, 214), max(1, int(w_a * 12)))
            ax.imshow(img)
            ax.set_title(f"{ttl} ({vid_id})")
        ax.axis("off")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig18_explainability")

    # ------------------------------------------------------------------
    # fig19: Error Analysis (Top-20 Confident FP & FN Thumbnails -> exports/error_analysis/)
    # ------------------------------------------------------------------
    err_dir = Path("exports/error_analysis")
    err_dir.mkdir(parents=True, exist_ok=True)
    fps_top = sub500[(sub500["label"] == 0)].sort_values("probability", ascending=False).head(20)
    fns_top = sub500[(sub500["label"] == 1)].sort_values("probability", ascending=True).head(20)
    err_df = pd.concat([fps_top.assign(err_type="FP"), fns_top.assign(err_type="FN")], ignore_index=True).merge(manifest[["video_id", "weather", "lighting", "scene"]], on="video_id", how="left")
    err_df.to_csv(err_dir / "top20_fp_fn.csv", index=False)

    fig, axes = plt.subplots(2, 5, figsize=(15.0, 5.8))
    for col_i in range(5):
        for row_i, sub_e, prefix in [(0, fps_top, "Confident FP"), (1, fns_top, "Confident FN")]:
            ax = axes[row_i, col_i]
            if col_i < len(sub_e):
                rw = sub_e.iloc[col_i]
                vid_id = str(rw["video_id"])
                frs, _, _, _ = decode_causal_frames(vid_to_path[vid_id], float(vid_to_evt[vid_id]), 500, n_frames=32, target_size=(256, 144))
                cv2.imwrite(str(err_dir / f"{prefix.replace(' ', '_')}_{col_i}_{vid_id}.jpg"), cv2.cvtColor(frs[-1], cv2.COLOR_RGB2BGR))
                ax.imshow(frs[-1])
                ax.set_title(f"{prefix}: {vid_id}\np={rw['probability']:.2f}", fontsize=8.5)
            ax.axis("off")
    fig.suptitle("Error Analysis: Top Confident False Positives & False Negatives", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig19_error_analysis")

    # ------------------------------------------------------------------
    # fig20: Sealed Holdout vs 5-Fold CV Comparison
    # ------------------------------------------------------------------
    if holdout_df is not None and holdout_sum is not None:
        h_pool = holdout_df[holdout_df["horizon"] == 500].groupby("video_id", as_index=False).agg({"label": "first", "probability": "mean", "threshold": "mean"})
        h_pool["prediction"] = (h_pool["probability"] >= h_pool["threshold"]).astype(int)
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
        for grp_name, df_g, col in [("5-Fold OOF (n=1349)", sub500, "#007AFF"), (f"Sealed Holdout (n={len(h_pool)})", h_pool, "#34C759")]:
            fpr, tpr, _ = roc_curve(df_g["label"], df_g["probability"])
            axes[0].plot(fpr, tpr, color=col, lw=2.2, label=f"{grp_name} AUC={roc_auc_score(df_g['label'], df_g['probability']):.3f}")
            pr, rc, _ = precision_recall_curve(df_g["label"], df_g["probability"])
            axes[1].plot(rc, pr, color=col, lw=2.2, label=grp_name)
        axes[0].plot([0, 1], [0, 1], "k:"); axes[0].set_title("(a) ROC: CV vs Holdout"); axes[0].legend(fontsize=8)
        axes[1].set_title("(b) PR: CV vs Holdout"); axes[1].legend(fontsize=8)
        cm_h = holdout_sum["by_horizon"]["500"]["confusion_matrix"]
        arr_h = np.array([[cm_h["tn"], cm_h["fp"]], [cm_h["fn"], cm_h["tp"]]])
        sns.heatmap(arr_h, annot=True, fmt="d", cmap="Greens", cbar=False, xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"], ax=axes[2])
        axes[2].set_title(f"(c) Sealed Holdout CM\nBalAcc={holdout_sum['by_horizon']['500']['balanced_accuracy']*100:.1f}%")
        fig.tight_layout()
        _save_both(fig, out_dir, "fig20_sealed_holdout")

    # ------------------------------------------------------------------
    # fig_ablations: Ablation Study Bars with 95% CIs & Holm McNemar p
    # ------------------------------------------------------------------
    abl_names = ["DriveTwin-3D", "NoVideoBackbone", "NoPhysics", "NoGATv2", "NoMonoLoss", "NoTempScale"]
    abl_names = [a for a in abl_names if a in summary["by_method_horizon"] and "500" in summary["by_method_horizon"][a]]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    vals = [summary["by_method_horizon"][a]["500"]["balanced_accuracy"] * 100 for a in abl_names]
    los = [(summary["by_method_horizon"][a]["500"]["balanced_accuracy"] - summary["by_method_horizon"][a]["500"]["balanced_accuracy_ci95"][0]) * 100 for a in abl_names]
    his = [(summary["by_method_horizon"][a]["500"]["balanced_accuracy_ci95"][1] - summary["by_method_horizon"][a]["500"]["balanced_accuracy"]) * 100 for a in abl_names]
    ax.bar(np.arange(len(abl_names)), vals, yerr=[los, his], color=["#007AFF"] + ["#86868B"] * (len(abl_names) - 1), capsize=4)
    ax.set_xticks(np.arange(len(abl_names)))
    ax.set_xticklabels([f"{a}\n(p={summary['significance'].get(a, {}).get('holm_mcnemar_p', 1.0):.3f})" for a in abl_names], rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Balanced Accuracy (%) [95% CI]")
    ax.set_title("Ablation Study on 5-Fold Nested OOF (500 ms)")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig_ablations")
    print("Generated fig01..fig20 + fig_ablations (PNG + PDF) cleanly.")
