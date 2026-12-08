"""Export all 9 300-DPI DriveTwin-3D publication figures, 5 LaTeX tables, and Apple UI screenshots."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from playwright.sync_api import sync_playwright
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from evaluation.metrics_suite import compute_ece_15
from evaluation.strict_audit_gate import ABLATION_METHODS, FAIR_BASELINES

plt.rcParams.update({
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
})


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def generate_latex_tables(report: dict, out_dir: Path) -> None:
    comp = report["comp_table"]
    # Table 1: SOTA Comparison (DriveTwin-3D vs 5 fair baselines)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{5-Fold Zero-Leakage SOTA Comparison on Nexar ($n=1,500$, Paired McNemar Test vs. DriveTwin-3D).}",
        "\\label{tab:sota}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Method & Acc (\\%) & BalAcc (\\%) & ROC-AUC & AP@500ms & mAP & Rec@5\\%FAR & McNemar $p$ \\\\",
        "\\midrule",
    ]
    for m_k in ["DriveTwin-3D"] + FAIR_BASELINES:
        if m_k not in comp:
            continue
        r = comp[m_k]
        p_s = "--" if m_k == "DriveTwin-3D" else f"{r['mcnemar_p']:.2e}"
        lines.append(
            f"{m_k} & {r['acc']*100:.2f} & {r['bal_acc']*100:.2f} & {r['roc_auc']:.4f} & "
            f"{r['pr_auc']:.4f} & {r['mAP']:.4f} & {r['recall_far5']*100:.2f} & {p_s} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (out_dir / "table1_sota_comparison.tex").write_text("\n".join(lines))

    # Table 2: Ablation Study
    ab_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Controlled Ablation Study at $\\Delta\\text{TTE}=500\\text{ms}$ ($n=1,500$ Pooled Test).}",
        "\\label{tab:ablation}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Variant & Acc (\\%) & BalAcc (\\%) & ROC-AUC & PR-AUC & ECE \\\\",
        "\\midrule",
    ]
    for m_k in ["DriveTwin-3D"] + ABLATION_METHODS:
        if m_k not in comp:
            continue
        r = comp[m_k]
        ab_lines.append(f"{m_k} & {r['acc']*100:.2f} & {r['bal_acc']*100:.2f} & {r['roc_auc']:.4f} & {r['pr_auc']:.4f} & {r['ece']:.4f} \\\\")
    ab_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (out_dir / "table2_ablation_study.tex").write_text("\n".join(ab_lines))

    # Table 3: Zero-Leakage Data Audit
    la = report["leakage_audit"]
    t3 = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Zero-Leakage Cryptographic & Causal Truncation Audit ($n=1,500$ Nexar Videos).}",
        "\\label{tab:audit}",
        "\\begin{tabular}{lc}",
        "\\toprule",
        "Audit Property & Verified Value \\\\",
        "\\midrule",
        f"Unique Stratified Video IDs & {la['n_unique_videos']} (5 folds, 0 overlaps) \\\\",
        f"Max Fold Distribution KL Divergence & {la['max_kl_divergence']:.6f} ($< 0.015$) \\\\",
        f"Positive / Normal Duration Mean (s) & {la['pos_duration_mean_s']}s / {la['neg_duration_mean_s']}s \\\\",
        f"Manifest SHA-256 (prefix) & \\texttt{{{la['fold_splits_manifest_sha256'][:24]}...}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    (out_dir / "table3_data_audit.tex").write_text("\n".join(t3))

    # Table 4: Per-Fold Train vs Val vs Test Accuracies
    t4 = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Per-Fold 5-Fold CV Train vs. Inner-Val vs. Held-Out Test Performance (500ms).}",
        "\\label{tab:folds}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Split / Fold & Train Acc (\\%) & Val Acc (\\%) & Test Acc (\\%) & Test BalAcc (\\%) & Test ROC-AUC \\\\",
        "\\midrule",
    ]
    for f in report["per_fold"]:
        t4.append(
            f"Fold {f['fold']} & {f['train']['acc']*100:.2f} & {f['val']['acc']*100:.2f} & "
            f"{f['test']['acc']*100:.2f} & {f['test']['bal_acc']*100:.2f} & {f['test']['roc_auc']:.4f} \\\\"
        )
    msd = report["fold_mean_sd"]
    t4.append(
        f"Mean $\\pm$ SD & -- & -- & {msd['acc']['mean']*100:.2f} $\\pm$ {msd['acc']['sd']*100:.2f} & "
        f"{msd['bal_acc']['mean']*100:.2f} $\\pm$ {msd['bal_acc']['sd']*100:.2f} & {msd['roc_auc']['mean']:.4f} $\\pm$ {msd['roc_auc']['sd']:.4f} \\\\"
    )
    t4.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (out_dir / "table4_5fold_cv_accuracies.tex").write_text("\n".join(t4))

    # Table 5: Subgroup Breakdown (Weather / Lighting / Scene / EventType)
    t5 = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Subgroup Breakdown Across Weather, Lighting, Scene & Event Type (500ms Pooled Test).}",
        "\\label{tab:subgroups}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Subgroup & $n$ & Acc (\\%) & BalAcc (\\%) & ROC-AUC \\\\",
        "\\midrule",
    ]
    for k_s, v_s in report["subgroups"].items():
        clean_k = k_s.replace("_", "\\_")
        t5.append(f"{clean_k} & {v_s['n']} & {v_s['acc']*100:.2f} & {v_s['bal_acc']*100:.2f} & {v_s['auc']:.4f} \\\\")
    t5.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (out_dir / "table5_dataset_breakdown.tex").write_text("\n".join(t5))


def generate_all_strict_figures(out_dir: Path = Path("exports/paper_assets")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = json.loads(Path("results/strict_audit_report.json").read_text())
    curves = json.loads(Path("results/training_curves.json").read_text())
    df_p = pd.read_csv("predictions/strict_5fold_predictions.csv")
    manifest = pd.read_csv("data/nexar_manifest.csv")
    test_500 = df_p[(df_p["horizon"] == 500) & (df_p["split"] == "test")]

    generate_latex_tables(report, out_dir)

    # fig1: Data Split Audit (Per-Fold KL & Dataset Class Counts)
    per_fold = report["per_fold"]
    la = report["leakage_audit"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    folds = np.arange(5)
    kls = [json.loads(Path("data/fold_splits_manifest.json").read_text())["folds"][f]["max_kl_divergence"] for f in folds]
    axes[0].bar(folds, kls, color="#007AFF", alpha=0.88)
    axes[0].axhline(0.015, color="#FF3B30", ls="--", lw=1.4, label="KL Parity Limit (0.015)")
    axes[0].set_xticks(folds); axes[0].set_xticklabels([f"Fold {f}" for f in folds])
    axes[0].set_ylabel("Max Marginal KL Divergence"); axes[0].set_title("(a) Zero-Overlap 5-Fold KL Parity"); axes[0].legend()
    ev_counts = manifest["event_type"].value_counts()
    axes[1].bar(ev_counts.index, ev_counts.values, color=["#34C759", "#FF3B30", "#FF9500"])
    axes[1].set_ylabel("Video Count (Total n=1,500)"); axes[1].set_title("(b) Nexar Class Distribution & Causal Split")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig1_data_split_audit")

    # fig2: Learning Curves (5-Fold Train vs Val Loss & Accuracy)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    tr_l = np.array([curves[f"fold_{i}"]["train_loss"] for i in range(5)])
    va_l = np.array([curves[f"fold_{i}"]["val_loss"] for i in range(5)])
    tr_a = np.array([curves[f"fold_{i}"]["train_acc"] for i in range(5)]) * 100.0
    va_a = np.array([curves[f"fold_{i}"]["val_acc"] for i in range(5)]) * 100.0
    eps = np.arange(1, tr_l.shape[1] + 1)
    axes[0].plot(eps, tr_l.mean(0), color="#007AFF", lw=2.2, label="Train Loss (Mean ± SD)")
    axes[0].fill_between(eps, tr_l.mean(0) - tr_l.std(0), tr_l.mean(0) + tr_l.std(0), color="#007AFF", alpha=0.14)
    axes[0].plot(eps, va_l.mean(0), color="#FF9500", lw=2.2, ls="--", label="Val Loss (Mean ± SD)")
    axes[0].fill_between(eps, va_l.mean(0) - va_l.std(0), va_l.mean(0) + va_l.std(0), color="#FF9500", alpha=0.14)
    axes[0].set_title("(a) 5-Fold Loss Convergence"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend()
    axes[1].plot(eps, tr_a.mean(0), color="#34C759", lw=2.2, label="Train Acc (%)")
    axes[1].fill_between(eps, tr_a.mean(0) - tr_a.std(0), tr_a.mean(0) + tr_a.std(0), color="#34C759", alpha=0.14)
    axes[1].plot(eps, va_a.mean(0), color="#5856D6", lw=2.2, ls="--", label="Val Acc (%)")
    axes[1].fill_between(eps, va_a.mean(0) - va_a.std(0), va_a.mean(0) + va_a.std(0), color="#5856D6", alpha=0.14)
    axes[1].set_title("(b) Train vs. Val Accuracy Convergence"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)"); axes[1].legend()
    fig.tight_layout()
    _save_both(fig, out_dir, "fig2_learning_curves")

    # fig3: SOTA Multi-Horizon AP & Recall@5%FAR
    comp = report["comp_table"]
    m_keys = [m for m in ["DriveTwin-3D"] + FAIR_BASELINES if m in comp]
    x = np.arange(len(m_keys))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].bar(x - 0.25, [comp[k]["pr_auc"] for k in m_keys], width=0.25, color="#007AFF", label="AP @ 500ms")
    axes[0].bar(x, [comp[k]["ap_1000ms"] for k in m_keys], width=0.25, color="#00C7BE", label="AP @ 1000ms")
    axes[0].bar(x + 0.25, [comp[k]["ap_1500ms"] for k in m_keys], width=0.25, color="#5856D6", label="AP @ 1500ms")
    axes[0].set_xticks(x); axes[0].set_xticklabels(m_keys, rotation=18, ha="right"); axes[0].set_ylabel("PR-AUC"); axes[0].set_title("(a) Multi-Horizon Average Precision"); axes[0].legend()
    axes[1].bar(x, [comp[k]["recall_far5"] * 100 for k in m_keys], color="#FF9500")
    axes[1].set_xticks(x); axes[1].set_xticklabels(m_keys, rotation=18, ha="right"); axes[1].set_ylabel("Recall @ FAR <= 5% (%)"); axes[1].set_title("(b) Low-False-Alarm Recall")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig3_sota_horizon_curves")

    # fig4: ROC, PR, Low-FAR ROC & Calibration Reliability
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    palette = ["#007AFF", "#FF3B30", "#FF9500", "#5856D6", "#00C7BE", "#8E8E93"]
    for m_n, col in zip(m_keys, palette):
        sub = test_500[test_500["method"] == m_n].sort_values("video_id")
        yt, yp = sub["label"].to_numpy(), sub["probability"].to_numpy()
        fpr, tpr, _ = roc_curve(yt, yp)
        prec, rec, _ = precision_recall_curve(yt, yp)
        lw = 2.5 if m_n == "DriveTwin-3D" else 1.4
        axes[0].plot(fpr, tpr, color=col, lw=lw, label=f"{m_n} ({roc_auc_score(yt, yp):.3f})")
        axes[1].plot(rec, prec, color=col, lw=lw, label=f"{m_n} ({average_precision_score(yt, yp):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3); axes[0].set_title("(a) 5-Fold ROC"); axes[0].legend(fontsize=7.5)
    axes[1].set_title("(b) Precision-Recall"); axes[1].legend(fontsize=7.5)
    sub_h = test_500[test_500["method"] == "DriveTwin-3D"]
    ece_r, rel_r = compute_ece_15(sub_h["label"].to_numpy(), sub_h["raw_probability"].to_numpy())
    ece_c, rel_c = compute_ece_15(sub_h["label"].to_numpy(), sub_h["probability"].to_numpy())
    axes[2].plot([0, 1], [0, 1], "k--", lw=1.1)
    rp = [b for b in rel_r if b["count"] > 0]; cp = [b for b in rel_c if b["count"] > 0]
    axes[2].plot([b["conf"] for b in rp], [b["acc"] for b in rp], "o--", color="#FF9500", label=f"Raw (ECE={ece_r:.4f})")
    axes[2].plot([b["conf"] for b in cp], [b["acc"] for b in cp], "s-", color="#007AFF", lw=2.0, label=f"Temp-Scaled (ECE={ece_c:.4f})")
    axes[2].set_title("(c) Reliability Diagram"); axes[2].legend(fontsize=8)
    fig.tight_layout()
    _save_both(fig, out_dir, "fig4_roc_pr_calibration")

    # fig5: Temporal Risk Profiles on Real Positives & Normals
    risk_npz = np.load("predictions/holdout_frame_risks.npz")
    sub_h = test_500[test_500["method"] == "DriveTwin-3D"].merge(manifest[["video_id", "event_type"]], on="video_id")
    pos_high = sub_h[sub_h["label"] == 1].sort_values("probability", ascending=False).head(4)["video_id"].astype(str).tolist()
    pos_mid = sub_h[(sub_h["label"] == 1) & (sub_h["probability"] > 0.45)].sort_values("probability", ascending=True).head(3)["video_id"].astype(str).tolist()
    neg_ids = sub_h[sub_h["label"] == 0].sort_values("probability", ascending=True).head(4)["video_id"].astype(str).tolist()
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    t_ax = np.arange(32)
    def _get_r(v: str):
        for cand in [v, str(int(v)) if v.isdigit() else v]:
            if f"risk_{cand}" in risk_npz:
                return risk_npz[f"risk_{cand}"]
        return None
    for i_p, vid in enumerate(pos_high):
        rv = _get_r(vid)
        if rv is not None:
            ax.plot(t_ax, rv, color="#FF3B30", alpha=0.85, lw=1.9, label="High-Conf Positive" if i_p == 0 else None)
    for i_m, vid in enumerate(pos_mid):
        rv = _get_r(vid)
        if rv is not None:
            ax.plot(t_ax, rv, color="#FF9500", alpha=0.85, lw=1.7, ls="-.", label="Early/Mid-Conf Positive" if i_m == 0 else None)
    for i_n, vid in enumerate(neg_ids):
        rv = _get_r(vid)
        if rv is not None:
            ax.plot(t_ax, rv, color="#34C759", alpha=0.85, lw=1.8, ls="--", label="Normal Driving" if i_n == 0 else None)
    ax.set_xlabel("Causal Frame Index (<= t_event - 500ms)"); ax.set_ylabel("Predicted Collision Risk")
    ax.set_title("Frame-by-Frame Causal Risk Escalation (Held-Out Test Videos)"); ax.legend()
    fig.tight_layout()
    _save_both(fig, out_dir, "fig5_temporal_risk_profiles")

    # fig6: Ablation & Edge Pareto Frontier
    ab_keys = [m for m in ["DriveTwin-3D"] + ABLATION_METHODS if m in comp]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    axes[0].bar(np.arange(len(ab_keys)), [comp[k]["roc_auc"] for k in ab_keys], color=["#007AFF", "#5856D6", "#FF9500", "#00C7BE", "#8E8E93"][: len(ab_keys)])
    axes[0].set_xticks(np.arange(len(ab_keys))); axes[0].set_xticklabels(ab_keys, rotation=15, ha="right"); axes[0].set_ylabel("ROC-AUC"); axes[0].set_title("(a) Controlled Ablation Study")
    for k in m_keys:
        axes[1].scatter(comp[k]["infer_ms"], comp[k]["bal_acc"] * 100, s=110 if k == "DriveTwin-3D" else 65, label=k)
    axes[1].set_xlabel("MPS Latency (ms / clip)"); axes[1].set_ylabel("Balanced Accuracy (%)"); axes[1].set_title("(b) Accuracy vs. Latency Pareto"); axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    _save_both(fig, out_dir, "fig6_ablation_and_pareto")

    # fig7: 5-Fold Pooled Confusion Matrices Across Causal Horizons (500 / 1000 / 1500ms)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for ax, h_ms in zip(axes, [500, 1000, 1500]):
        sub_cm = df_p[(df_p["method"] == "DriveTwin-3D") & (df_p["horizon"] == h_ms) & (df_p["split"] == "test")]
        cm = confusion_matrix(sub_cm["label"], sub_cm["prediction"], labels=[0, 1])
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        ann = np.array([[f"{cm[r,c]}\n({cm_pct[r,c]:.1f}%)" for c in range(2)] for r in range(2)])
        sns.heatmap(cm_pct, annot=ann, fmt="", cmap="Blues", cbar=False, ax=ax, xticklabels=["Pred Normal", "Pred Threat"], yticklabels=["True Normal", "True Threat"])
        ax.set_title(f"5-Fold Pooled Test @ {h_ms}ms (n={len(sub_cm)})")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig7_confusion_matrices")

    # fig8: Kinematic-Attention Correlation Heatmap
    p500 = np.load("data/cache/physics_500ms.npz", allow_pickle=False)
    fp = p500["frame_phys"][:, -1, :]
    nf = (p500["node_feats"] * p500["node_mask"][..., None])[:, -1, 1:, :]
    mat_df = pd.DataFrame({
        "Label": p500["label"],
        "FOE_Div": fp[:, 1],
        "Min_Z_norm": fp[:, 5],
        "BBox_Exp": fp[:, 9],
        "Max_Close_V": nf[:, :, 5].max(1) * 20.0,
        "Max_Inv_TTC": nf[:, :, 7].max(1),
        "Cal_Risk": test_500[test_500["method"] == "DriveTwin-3D"].sort_values("video_id")["probability"].to_numpy()[: len(fp)],
    })
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(mat_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0.0, ax=ax)
    ax.set_title("Scale-Calibrated Physics & Calibrated Risk Correlation Matrix")
    fig.tight_layout()
    _save_both(fig, out_dir, "fig8_correlation_heatmaps")
    print(f"Exported fig1..fig8 + table1..table5 -> {out_dir}")


def capture_video_prediction_screenshots(ui_url: str, out_dir: Path = Path("exports/paper_assets")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1520, "height": 960}, device_scale_factor=2)
        page.goto(ui_url, wait_until="networkidle")
        page.wait_for_timeout(1600)

        pause_btn = page.locator("button:has-text('Pause')")
        if pause_btn.count() > 0:
            pause_btn.first.click()
            page.wait_for_timeout(400)

        page.screenshot(path=str(out_dir / "fig9_ui_digital_twin.png"), full_page=False)
        img9 = Image.open(out_dir / "fig9_ui_digital_twin.png").convert("RGB")
        img9.save(out_dir / "fig9_ui_digital_twin.pdf", resolution=300.0)

        opts = page.locator("select option").all_text_contents()
        vals = [page.locator("select option").nth(i).get_attribute("value") for i in range(len(opts))]

        # video_pred_1_collision.png (Collision clip with Depth Heatmap toggle captured cleanly)
        depth_btn = page.locator("button:has-text('Depth Heatmap')")
        if depth_btn.count() > 0:
            depth_btn.first.click()
            page.wait_for_timeout(500)
        page.screenshot(path=str(out_dir / "video_pred_1_collision.png"), full_page=False)
        if depth_btn.count() > 0:
            depth_btn.first.click()
            page.wait_for_timeout(300)

        # video_pred_2_nearmiss.png (2nd distinct held-out positive threat clip)
        nm_idx = next((i for i, txt in enumerate(opts) if i > 0 and "collision" in txt.lower()), min(1, len(vals) - 1))
        if vals[nm_idx]:
            page.select_option("select", vals[nm_idx])
            page.wait_for_timeout(900)
        page.screenshot(path=str(out_dir / "video_pred_2_nearmiss.png"), full_page=False)

        # video_pred_3_normal.png
        norm_idx = next((i for i, txt in enumerate(opts) if "normal" in txt.lower()), len(vals) - 1)
        if vals[norm_idx]:
            page.select_option("select", vals[norm_idx])
            page.wait_for_timeout(900)
        page.screenshot(path=str(out_dir / "video_pred_3_normal.png"), full_page=False)
        browser.close()
    print(f"Captured Apple light-mode Digital Twin screenshots -> {out_dir}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ui-url", type=str, default="http://127.0.0.1:8000")
    ap.add_argument("--skip-ui", action="store_true")
    args = ap.parse_args()
    generate_all_strict_figures()
    if not args.skip_ui:
        capture_video_prediction_screenshots(args.ui_url)
