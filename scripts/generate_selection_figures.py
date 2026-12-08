"""Generate figS1..figS9 (Inner-CV model selection figures only, 300 DPI PNG + PDF)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def generate_all_selection_figures(out_dir: Path = Path("exports/paper_assets")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    art = json.loads(Path("predictions/inner_cv_artifacts.json").read_text())
    summary = json.loads(Path("results/computed_summary.json").read_text())
    oof_df = pd.read_csv("predictions/oof_predictions.csv")

    # figS1: Backbone x Head x Resolution Heatmap
    grid = pd.DataFrame(art["figS1_backbone_res_head"]["grid"])
    if not grid.empty:
        grid["bb_res"] = grid["backbone"] + "@" + grid["resolution"].astype(str)
        piv_ba = grid.pivot(index="bb_res", columns="head", values="inner_bal_acc")
        piv_auc = grid.pivot(index="bb_res", columns="head", values="inner_auc")
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
        sns.heatmap(piv_ba, annot=True, fmt=".4f", cmap="YlGnBu", ax=axes[0]); axes[0].set_title("(a) Inner CV Balanced Accuracy")
        sns.heatmap(piv_auc, annot=True, fmt=".4f", cmap="PuBu", ax=axes[1]); axes[1].set_title("(b) Inner CV ROC-AUC")
        fig.tight_layout()
        _save_both(fig, out_dir, "figS1_backbone_res_head")

    # figS2: Frozen vs LoRA vs Partial FT
    modes = art.get("figS2_tuning_modes", {})
    if modes:
        m_keys = list(modes.keys())
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        x = np.arange(len(m_keys))
        ax.bar(x - 0.18, [modes[k]["inner_bal_acc"] * 100 for k in m_keys], width=0.35, color="#007AFF", label="Inner Bal Acc (%)")
        ax.bar(x + 0.18, [modes[k]["inner_auc"] * 100 for k in m_keys], width=0.35, color="#00C7BE", label="Inner ROC-AUC x100")
        ax.set_xticks(x); ax.set_xticklabels(m_keys)
        ax.set_title("Inner-CV Fine-Tuning Mode Comparison (Frozen vs LoRA vs Partial FT)")
        ax.legend()
        fig.tight_layout()
        _save_both(fig, out_dir, "figS2_frozen_lora_partial")

    # figS3: Lever Ablation Waterfall (including failed levers)
    levers = art.get("figS3_levers", [])
    if levers:
        fig, ax = plt.subplots(figsize=(9.5, 4.6))
        names = [f"{r['lever']}\n({'KEPT' if r['kept'] else 'DROPPED'})" for r in levers]
        bas = [r["inner_bal_acc_after"] * 100 for r in levers]
        cols = ["#34C759" if r["kept"] else "#FF3B30" for r in levers]
        ax.bar(np.arange(len(names)), bas, color=cols, alpha=0.88)
        for i, r in enumerate(levers):
            ax.text(i, bas[i] + 0.2, f"{r['delta']*100:+.2f}%", ha="center", fontsize=8.5, fontweight="bold")
        ax.set_xticks(np.arange(len(names))); ax.set_xticklabels(names, fontsize=8)
        ax.set_ylabel("Inner CV Balanced Accuracy (%)")
        ax.set_title("Inner-CV Lever Waterfall (Kept vs Rejected)")
        fig.tight_layout()
        _save_both(fig, out_dir, "figS3_lever_waterfall")

    # figS4: Meta-Learner Comparison (LogReg vs LightGBM vs CatBoost)
    meta = art.get("figS4_meta_learners", {}).get("inner_scores", {})
    if meta:
        mk = list(meta.keys())
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        x = np.arange(len(mk))
        ax.bar(x - 0.18, [meta[k]["inner_bal_acc"] for k in mk], width=0.35, color="#007AFF", label="Inner Bal Acc")
        ax.bar(x + 0.18, [meta[k]["inner_auc"] for k in mk], width=0.35, color="#5856D6", label="Inner ROC-AUC")
        ax.set_xticks(x); ax.set_xticklabels(mk)
        ax.set_title(f"Inner-CV Meta-Learner Comparison (Chosen: {art['figS4_meta_learners'].get('chosen')})")
        ax.legend()
        fig.tight_layout()
        _save_both(fig, out_dir, "figS4_meta_learners")

    # figS5: Hyperparameter Search Plot
    hps = pd.DataFrame(art.get("figS5_hp_trials", []))
    if not hps.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.4))
        sc = ax.scatter(hps["lr"], hps["inner_bal_acc"] * 100, c=hps["mono_weight"], s=140, cmap="viridis")
        plt.colorbar(sc, ax=ax, label="Mono Weight")
        for _, r in hps.iterrows():
            ax.annotate(f"a={r['focal_alpha']}", (r["lr"], r["inner_bal_acc"] * 100), xytext=(5, 4), textcoords="offset points", fontsize=8)
        ax.set_xscale("log"); ax.set_xlabel("Learning Rate"); ax.set_ylabel("Inner Balanced Accuracy (%)")
        ax.set_title("Inner-CV Hyperparameter Search Landscape")
        fig.tight_layout()
        _save_both(fig, out_dir, "figS5_hp_search")

    # figS6: Threshold Selection Curve
    tc = art.get("figS4_meta_learners", {}).get("threshold_curve", [])
    if tc:
        chosen_t = art["figS4_meta_learners"].get("threshold", 0.5)
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.plot([p["threshold"] for p in tc], [p["inner_bal_acc"] * 100 for p in tc], color="#007AFF", lw=2.3)
        ax.axvline(chosen_t, color="#FF3B30", linestyle="--", lw=1.6, label=f"Frozen Threshold = {chosen_t:.3f}")
        ax.set_xlabel("Decision Threshold"); ax.set_ylabel("Inner CV Balanced Accuracy (%)")
        ax.set_title("Inner-Fold Operating Threshold Selection (Frozen Pre-Test)")
        ax.legend()
        fig.tight_layout()
        _save_both(fig, out_dir, "figS6_threshold_curve")

    # figS7: Per-Fold Training/Inner-Val Loss & AUC Curves
    lhs = art.get("figS7_loss_histories", [])
    if lhs:
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
        for h in lhs:
            ep = np.arange(len(h["train_loss"]))
            axes[0].plot(ep, h["train_loss"], alpha=0.5, linestyle="--", label=f"Fold {h['fold']} Train")
            axes[0].plot(ep, h["val_loss"], alpha=0.85, label=f"Fold {h['fold']} Val")
            axes[1].plot(ep, h["val_auc"], alpha=0.85, label=f"Fold {h['fold']} (best@{h['best_epoch']})")
            axes[1].scatter([h["best_epoch"]], [h["val_auc"][h["best_epoch"]]], color="#FF3B30", zorder=5)
        axes[0].set_title("(a) Inner Train & Val Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(fontsize=6.5, ncol=2)
        axes[1].set_title("(b) Inner Val AUC with Early Stopping"); axes[1].set_xlabel("Epoch"); axes[1].legend(fontsize=7)
        fig.tight_layout()
        _save_both(fig, out_dir, "figS7_loss_auc_curves")

    # figS8: Learning Curve
    lc = art.get("figS8_learning_curve", [])
    if lc:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.plot([p["n_train"] for p in lc], [p["inner_bal_acc"] * 100 for p in lc], "o-", color="#34C759", lw=2.4)
        ax.set_xlabel("Inner Training Set Size (Videos)"); ax.set_ylabel("Inner Balanced Accuracy (%)")
        ax.set_title("Learning Curve vs Inner Training Set Size")
        fig.tight_layout()
        _save_both(fig, out_dir, "figS8_learning_curve")

    # figS9: Ensemble Gain (Single vs Top-3 vs Top-3 x 3 Seeds + Latency)
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    s1 = oof_df[(oof_df["method"] == "DriveTwin-3D-Single") & (oof_df["horizon"] == 500) & (oof_df["seed"] == 42)]
    t3_1s = oof_df[(oof_df["method"] == "DriveTwin-3D") & (oof_df["horizon"] == 500) & (oof_df["seed"] == 42)]
    t3_3s = oof_df[(oof_df["method"] == "DriveTwin-3D") & (oof_df["horizon"] == 500)].groupby("video_id", as_index=False).agg({"label": "first", "probability": "mean", "threshold": "mean", "infer_ms": "mean"})
    t3_3s["prediction"] = (t3_3s["probability"] >= t3_3s["threshold"]).astype(int)
    stages = [
        ("Single (1 BB x 1 Seed)", balanced_accuracy_score(s1["label"], s1["prediction"]) * 100, float(s1["infer_ms"].mean())),
        ("Top-3 BB x 1 Seed", balanced_accuracy_score(t3_1s["label"], t3_1s["prediction"]) * 100, float(t3_1s["infer_ms"].mean())),
        ("Top-3 BB x 3 Seeds", balanced_accuracy_score(t3_3s["label"], t3_3s["prediction"]) * 100, float(t3_3s["infer_ms"].mean()) * 3.0),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.bar(np.arange(3), [s[1] for s in stages], color=["#5AC8FA", "#007AFF", "#5856D6"], width=0.5)
    for i, s in enumerate(stages):
        ax.text(i, s[1] + 0.25, f"{s[1]:.2f}%\n({s[2]:.1f} ms)", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels([s[0] for s in stages])
    ax.set_ylabel("Balanced Accuracy (%)")
    ax.set_title("Ensemble Progression & Inference Latency Tradeoff")
    fig.tight_layout()
    _save_both(fig, out_dir, "figS9_ensemble_gain")
    print("Generated figS1..figS9 (PNG + PDF) cleanly.")
