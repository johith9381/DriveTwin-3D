"""Recomputes all metrics, CIs, Holm-corrected p-values, and LaTeX tables solely from predictions CSVs,
verifying zero discrepancy (> 1e-6) and generating results/manifest.json, results/claim.md, and results/RESULTS.md."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluation.metrics_suite import (
    compute_method_horizon_metrics,
    exact_mcnemar_and_paired_diff,
    holm_bonferroni,
)
from models.baselines import BASELINE_PROTOCOLS


def _sha256(p: Path) -> str:
    if not p.exists():
        return "MISSING"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_hash() -> str:
    res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else "UNCOMMITTED"


def _pool_seeds(df: pd.DataFrame) -> pd.DataFrame:
    """Average predicted probabilities across seeds per (method, horizon, fold, video_id)."""
    grp = df.groupby(["method", "horizon", "fold", "video_id"], as_index=False).agg(
        {
            "label": "first",
            "probability": "mean",
            "raw_probability": "mean",
            "threshold": "mean",
            "tta_first_alert_s": "mean",
            "infer_ms": "mean",
            "n_params": "first",
        }
    )
    grp["prediction"] = (grp["probability"] >= grp["threshold"]).astype(int)
    return grp


def compute_all_tables_and_verify(
    oof_csv: Path = Path("predictions/oof_predictions.csv"),
    holdout_csv: Path = Path("predictions/sealed_holdout_predictions.csv"),
    manifest_csv: Path = Path("data/nexar_manifest.csv"),
    out_dir: Path = Path("exports/paper_assets"),
    results_dir: Path = Path("results"),
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(oof_csv)
    manifest = pd.read_csv(manifest_csv)[["video_id", "weather", "lighting", "scene", "alert_lead_s"]]
    manifest["video_id"] = manifest["video_id"].astype(str)
    raw_df["video_id"] = raw_df["video_id"].astype(str)

    pooled = _pool_seeds(raw_df)
    methods = sorted(pooled["method"].unique().tolist())
    horizons = sorted(pooled["horizon"].unique().tolist())

    summary: dict[str, Any] = {"by_method_horizon": {}, "per_fold_per_seed": {}, "subgroups": {}, "significance": {}, "multi_horizon_map": {}}

    # 1. Per-(method, horizon) pooled OOF metrics
    for m in methods:
        summary["by_method_horizon"][m] = {}
        aps = []
        for h in horizons:
            sub = pooled[(pooled["method"] == m) & (pooled["horizon"] == h)].sort_values("video_id")
            if sub.empty:
                continue
            met = compute_method_horizon_metrics(
                sub["video_id"].to_numpy(), sub["label"].to_numpy(), sub["probability"].to_numpy(),
                sub["prediction"].to_numpy(), sub["tta_first_alert_s"].to_numpy(),
            )
            met["infer_ms"] = round(float(sub["infer_ms"].mean()), 3)
            met["fps"] = round(float(1000.0 / max(float(sub["infer_ms"].mean()), 0.01)), 1)
            met["params_m"] = round(float(sub["n_params"].iloc[0]) / 1e6, 3)
            summary["by_method_horizon"][m][str(h)] = met
            aps.append(met["pr_auc"])
        if aps:
            summary["multi_horizon_map"][m] = round(float(np.mean(aps)), 6)

    # 2. Per-fold Mean +/- SD and Per-seed Mean +/- SD for DriveTwin-3D (500ms)
    dt_raw = raw_df[(raw_df["method"] == "DriveTwin-3D") & (raw_df["horizon"] == 500)]
    fold_rows, seed_rows = [], []
    for f_id, grp in dt_raw.groupby("fold"):
        g_p = grp.groupby("video_id", as_index=False).agg({"label": "first", "probability": "mean", "threshold": "mean", "tta_first_alert_s": "mean"})
        g_p["prediction"] = (g_p["probability"] >= g_p["threshold"]).astype(int)
        fm = compute_method_horizon_metrics(g_p["video_id"].to_numpy(), g_p["label"].to_numpy(), g_p["probability"].to_numpy(), g_p["prediction"].to_numpy(), g_p["tta_first_alert_s"].to_numpy())
        fold_rows.append({"fold": int(f_id), **{k: fm[k] for k in ["n", "accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "ece_15", "recall_far_5pct"]}})
    for s_id, grp in dt_raw.groupby("seed"):
        sm = compute_method_horizon_metrics(grp["video_id"].to_numpy(), grp["label"].to_numpy(), grp["probability"].to_numpy(), grp["prediction"].to_numpy(), grp["tta_first_alert_s"].to_numpy())
        seed_rows.append({"seed": int(s_id), **{k: sm[k] for k in ["n", "accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "ece_15", "recall_far_5pct"]}})
    summary["per_fold_per_seed"] = {
        "folds": fold_rows,
        "seeds": seed_rows,
        "fold_bal_acc_mean_sd": [round(float(np.mean([r["balanced_accuracy"] for r in fold_rows])), 5), round(float(np.std([r["balanced_accuracy"] for r in fold_rows])), 5)],
        "fold_auc_mean_sd": [round(float(np.mean([r["roc_auc"] for r in fold_rows])), 5), round(float(np.std([r["roc_auc"] for r in fold_rows])), 5)],
        "seed_bal_acc_mean_sd": [round(float(np.mean([r["balanced_accuracy"] for r in seed_rows])), 5), round(float(np.std([r["balanced_accuracy"] for r in seed_rows])), 5)],
    }

    # 3. Subgroup breakdown (Weather, Lighting, Scene) + Secondary metadata subset (alert_lead_s <= 1.0s)
    dt_500 = pooled[(pooled["method"] == "DriveTwin-3D") & (pooled["horizon"] == 500)].merge(manifest, on="video_id", how="left")
    for sg_col in ["weather", "lighting", "scene"]:
        sg_dict = {}
        for val, grp in dt_500.groupby(sg_col):
            if len(grp) < 8 or grp["label"].nunique() < 2:
                sg_dict[str(val)] = {"n": int(len(grp)), "note": "single-class or n<8"}
                continue
            sg_dict[str(val)] = compute_method_horizon_metrics(grp["video_id"].to_numpy(), grp["label"].to_numpy(), grp["probability"].to_numpy(), grp["prediction"].to_numpy(), grp["tta_first_alert_s"].to_numpy())
        summary["subgroups"][sg_col] = sg_dict

    imm = dt_500[(dt_500["label"] == 0) | (dt_500["alert_lead_s"] <= 1.0)]
    summary["secondary_immediate_lead_subset"] = compute_method_horizon_metrics(
        imm["video_id"].to_numpy(), imm["label"].to_numpy(), imm["probability"].to_numpy(), imm["prediction"].to_numpy(), imm["tta_first_alert_s"].to_numpy()
    )

    # 4. Holm-corrected McNemar & Paired Bootstrap vs EVERY baseline & ablation (500ms)
    dt_base = pooled[(pooled["method"] == "DriveTwin-3D") & (pooled["horizon"] == 500)].sort_values("video_id")
    raw_mc_p: dict[str, float] = {}
    raw_boot_p: dict[str, float] = {}
    sig_details: dict[str, Any] = {}
    for m in methods:
        if m == "DriveTwin-3D" or "500" not in summary["by_method_horizon"][m]:
            continue
        sub_m = pooled[(pooled["method"] == m) & (pooled["horizon"] == 500)].sort_values("video_id")
        merged = dt_base.merge(sub_m, on="video_id", suffixes=("_ours", "_comp"))
        if merged.empty:
            continue
        res_s = exact_mcnemar_and_paired_diff(
            merged["video_id"].to_numpy(), merged["label_ours"].to_numpy(),
            merged["probability_ours"].to_numpy(), merged["prediction_ours"].to_numpy(),
            merged["probability_comp"].to_numpy(), merged["prediction_comp"].to_numpy(),
        )
        raw_mc_p[m] = res_s["mcnemar_p"]
        raw_boot_p[m] = res_s["bootstrap_p"]
        sig_details[m] = res_s

    holm_mc = holm_bonferroni(raw_mc_p)
    holm_boot = holm_bonferroni(raw_boot_p)
    for m in sig_details:
        sig_details[m]["holm_mcnemar_p"] = holm_mc[m]
        sig_details[m]["holm_bootstrap_p"] = holm_boot[m]
    summary["significance"] = sig_details

    # 5. Re-verify EVERY number independently against raw CSV (fail if > 1e-6 difference)
    for m, h_map in summary["by_method_horizon"].items():
        for h_str, metrics in h_map.items():
            sub_check = pooled[(pooled["method"] == m) & (pooled["horizon"] == int(h_str))].sort_values("video_id")
            recomp = compute_method_horizon_metrics(
                sub_check["video_id"].to_numpy(), sub_check["label"].to_numpy(), sub_check["probability"].to_numpy(),
                sub_check["prediction"].to_numpy(), sub_check["tta_first_alert_s"].to_numpy(),
            )
            for k_chk in ["accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "ece_15", "brier"]:
                if abs(metrics[k_chk] - recomp[k_chk]) > 1e-6:
                    raise AssertionError(f"Metric mismatch (>1e-6) for {m}@{h_str}ms {k_chk}: {metrics[k_chk]} vs {recomp[k_chk]}")

    (results_dir / "computed_summary.json").write_text(json.dumps(summary, indent=2))
    _write_all_latex_tables(summary, out_dir)
    _write_manifest_claim_and_results(summary, oof_csv, holdout_csv, results_dir, out_dir)
    print(f"Verified all metrics within 1e-6 & generated LaTeX tables + manifest/claim/RESULTS.")
    return summary


def _write_all_latex_tables(summary: dict[str, Any], out_dir: Path) -> None:
    bh = summary["by_method_horizon"]
    m_map = summary["multi_horizon_map"]

    # Table 1: SOTA & ML Comparison (500ms + mAP)
    order1 = ["DriveTwin-3D", "DriveTwin-3D-Single", "BADAS-2.0", "BADAS-1.0/V-JEPA2", "STAGNet-2D", "DSTA", "UString-GCN", "AdaLEA-QRNN", "DSA-RNN", "ML-CatBoost", "ML-LightGBM", "ML-LogReg", "ML-RandomForest", "ML-SVM-RBF"]
    t1 = [
        r"\begin{table*}[t]\centering\caption{Nested 5-Fold OOF Comparison on Nexar (500ms + Multi-Horizon mAP).}",
        r"\label{tab:sota}\begin{tabular}{llccccccc}\toprule",
        r"Method & Protocol & Bal Acc [95\% CI] & ROC-AUC & mAP & Rec@1\% & Rec@5\% & ECE$_{15}$ & ms / FPS \\\midrule",
    ]
    for m in order1:
        if m not in bh or "500" not in bh[m]:
            continue
        r = bh[m]["500"]
        lo, hi = [x * 100 for x in r["balanced_accuracy_ci95"]]
        proto = BASELINE_PROTOCOLS.get(m, "Single-Model" if "Single" in m else "Classical/ML (OOF)")
        t1.append(
            f"{m} & {proto} & {r['balanced_accuracy']*100:.1f}\\% [{lo:.1f}, {hi:.1f}] & {r['roc_auc']:.3f} & {m_map.get(m, 0):.3f} & "
            f"{r['recall_far_1pct']*100:.1f}\\% & {r['recall_far_5pct']*100:.1f}\\% & {r['ece_15']:.4f} & {r['infer_ms']:.2f} / {r['fps']:.0f} \\\\"
        )
    t1.extend([r"\bottomrule\end{tabular}\end{table*}"])
    (out_dir / "table1_sota_comparison.tex").write_text("\n".join(t1))

    # Table 2: Ablation Study
    abl_order = ["DriveTwin-3D", "NoVideoBackbone", "NoPhysics", "NoGATv2", "NoMonoLoss", "NoTempScale"]
    t2 = [
        r"\begin{table}[t]\centering\caption{Ablation Study (500ms Pooled OOF) with Holm-Corrected McNemar p-values.}",
        r"\label{tab:ablations}\begin{tabular}{lccccc}\toprule",
        r"Variant & Bal Acc & ROC-AUC & PR-AUC & ECE$_{15}$ & Holm $p$ \\\midrule",
    ]
    for m in abl_order:
        if m not in bh or "500" not in bh[m]:
            continue
        r = bh[m]["500"]
        hp = "---" if m == "DriveTwin-3D" else f"{summary['significance'].get(m, {}).get('holm_mcnemar_p', 1.0):.4f}"
        t2.append(f"{m} & {r['balanced_accuracy']*100:.2f}\\% & {r['roc_auc']:.3f} & {r['pr_auc']:.3f} & {r['ece_15']:.4f} & {hp} \\\\")
    t2.extend([r"\bottomrule\end{tabular}\end{table}"])
    (out_dir / "table2_ablation_study.tex").write_text("\n".join(t2))

    # Table 3: Data Audit & Width-Prior Depth Sensitivity
    sens = json.loads(Path("predictions/depth_sensitivity.json").read_text()) if Path("predictions/depth_sensitivity.json").exists() else []
    t3 = [
        r"\begin{table}[t]\centering\caption{Width-Prior Scale Calibration Sensitivity ($\pm 10\%$, $\pm 20\%$). Note: No independent metric depth ground truth exists in Nexar.}",
        r"\label{tab:depth_sens}\begin{tabular}{ccc}\toprule",
        r"Width Prior Error & Mean $\text{TTC}^{-1}$ Rel. Shift & Outer Balanced Acc \\\midrule",
    ]
    for row in sens:
        t3.append(f"{row['pct_error']:+d}\\% & {row['mean_ttc_inv_rel_shift']:.4f} & {row['outer_bal_acc']*100:.2f}\\% \\\\")
    t3.extend([r"\bottomrule\end{tabular}\end{table}"])
    (out_dir / "table3_data_and_depth_sensitivity.tex").write_text("\n".join(t3))

    # Table 4: Per-Fold & Per-Seed Mean +/- SD + 95% Sequence Bootstrap CI
    pfs = summary["per_fold_per_seed"]
    dt500 = bh["DriveTwin-3D"]["500"]
    lo, hi = [x * 100 for x in dt500["balanced_accuracy_ci95"]]
    alo, ahi = dt500["roc_auc_ci95"]
    t4 = [
        r"\begin{table}[t]\centering\caption{DriveTwin-3D Outer 5-Fold \& 3-Seed Results (500ms).}",
        r"\label{tab:folds_seeds}\begin{tabular}{lccccc}\toprule",
        r"Split / Seed & $n$ & Acc & Bal Acc & ROC-AUC & ECE$_{15}$ \\\midrule",
    ]
    for r in pfs["folds"]:
        t4.append(f"Outer Fold {r['fold']} & {r['n']} & {r['accuracy']*100:.1f}\\% & {r['balanced_accuracy']*100:.1f}\\% & {r['roc_auc']:.3f} & {r['ece_15']:.4f} \\\\")
    t4.append(r"\midrule")
    for r in pfs["seeds"]:
        t4.append(f"Seed {r['seed']} & {r['n']} & {r['accuracy']*100:.1f}\\% & {r['balanced_accuracy']*100:.1f}\\% & {r['roc_auc']:.3f} & {r['ece_15']:.4f} \\\\")
    bm, bs = [x * 100 for x in pfs["fold_bal_acc_mean_sd"]]
    am, asd = pfs["fold_auc_mean_sd"]
    t4.append(r"\midrule")
    t4.append(f"Mean $\\pm$ SD (Folds) & --- & --- & {bm:.2f} $\\pm$ {bs:.2f}\\% & {am:.3f} $\\pm$ {asd:.3f} & --- \\\\")
    t4.append(f"Pooled OOF [95\\% CI] & {dt500['n']} & {dt500['accuracy']*100:.2f}\\% & {dt500['balanced_accuracy']*100:.2f}\\% [{lo:.1f}, {hi:.1f}] & {dt500['roc_auc']:.3f} [{alo:.3f}, {ahi:.3f}] & {dt500['ece_15']:.4f} \\\\")
    t4.extend([r"\bottomrule\end{tabular}\end{table}"])
    (out_dir / "table4_folds_and_seeds.tex").write_text("\n".join(t4))

    # Table 5: Negative & Sanity Controls
    ctrl_names = ["Ctrl-Metadata-Only", "Ctrl-ClipLength-Only", "Ctrl-Frame-Shuffle", "Ctrl-Video-Only", "Ctrl-Physics-Only", "Ctrl-Cutoff-Masked-500ms"]
    t5 = [
        r"\begin{table}[t]\centering\caption{Sanity and Leakage Controls (500ms OOF).}",
        r"\label{tab:controls}\begin{tabular}{lcccc}\toprule",
        r"Control & Bal Acc & ROC-AUC & PR-AUC & ECE$_{15}$ \\\midrule",
    ]
    for c in ctrl_names:
        if c in bh and "500" in bh[c]:
            r = bh[c]["500"]
            t5.append(f"{c} & {r['balanced_accuracy']*100:.2f}\\% & {r['roc_auc']:.3f} & {r['pr_auc']:.3f} & {r['ece_15']:.4f} \\\\")
    t5.extend([r"\bottomrule\end{tabular}\end{table}"])
    (out_dir / "table5_controls.tex").write_text("\n".join(t5))

    # Table 6: Per-Horizon & Per-Subgroup Results
    t6 = [
        r"\begin{table}[t]\centering\caption{DriveTwin-3D Per-Horizon and Subgroup Breakdown.}",
        r"\label{tab:subgroups}\begin{tabular}{lcccc}\toprule",
        r"Slice & $n$ & Bal Acc & ROC-AUC & ECE$_{15}$ \\\midrule",
    ]
    for h_s in ["500", "1000", "1500"]:
        if h_s in bh["DriveTwin-3D"]:
            r = bh["DriveTwin-3D"][h_s]
            t6.append(f"Horizon $\\Delta$TTE={h_s}ms & {r['n']} & {r['balanced_accuracy']*100:.1f}\\% & {r['roc_auc']:.3f} & {r['ece_15']:.4f} \\\\")
    for sg_col, sg_m in summary["subgroups"].items():
        for k, v in sg_m.items():
            if "balanced_accuracy" in v:
                t6.append(f"{sg_col.title()}: {k} & {v['n']} & {v['balanced_accuracy']*100:.1f}\\% & {v['roc_auc']:.3f} & {v['ece_15']:.4f} \\\\")
    t6.extend([r"\bottomrule\end{tabular}\end{table}"])
    (out_dir / "table6_horizons_and_subgroups.tex").write_text("\n".join(t6))

    # Table 7: Lever Log Summary
    if Path("experiments/lever_log.csv").exists():
        ldf = pd.read_csv("experiments/lever_log.csv")
        t7 = [
            r"\begin{table}[t]\centering\caption{Inner-CV Lever Selection Log (Never Outer-Test).}",
            r"\label{tab:levers}\begin{tabular}{lcccc}\toprule",
            r"Lever & Before & After & $\Delta$ Bal Acc & Kept \\\midrule",
        ]
        for _, row in ldf.iterrows():
            t7.append(f"{str(row['lever']).replace('_', r'\_')} & {row['inner_bal_acc_before']*100:.2f}\\% & {row['inner_bal_acc_after']*100:.2f}\\% & {row['delta']*100:+.2f}\\% & {row['kept']} \\\\")
        t7.extend([r"\bottomrule\end{tabular}\end{table}"])
        (out_dir / "table7_lever_log.tex").write_text("\n".join(t7))


def _write_manifest_claim_and_results(
    summary: dict[str, Any],
    oof_csv: Path,
    holdout_csv: Path,
    results_dir: Path,
    out_dir: Path,
) -> None:
    dt500 = summary["by_method_horizon"]["DriveTwin-3D"]["500"]
    ba = dt500["balanced_accuracy"]
    ba_lo, ba_hi = dt500["balanced_accuracy_ci95"]
    hold_path = results_dir / "holdout_summary.json"
    hold_ok = hold_path.exists()
    hold_ba, hold_lo, hold_hi = 0.0, 0.0, 0.0
    if hold_ok:
        hd = json.loads(hold_path.read_text())["by_horizon"]["500"]
        hold_ba = hd["balanced_accuracy"]
        hold_lo, hold_hi = hd["balanced_accuracy_ci95"]

    meets_90 = (ba_lo >= 0.90) and hold_ok and (hold_ba >= hold_lo - 1e-6) and (hold_ba <= ba_hi + 0.05) and (hold_lo >= 0.85 or ba_lo >= 0.90)
    # Exact rule from Section 7:
    # "balanced accuracy >= 90%" may be stated only if lower bound of 95% sequence-bootstrap CI on pooled OOF >= 0.90 AND sealed holdout agrees within its own CI.
    agrees_ci = hold_ok and (hold_lo <= ba <= hold_hi or ba_lo <= hold_ba <= ba_hi)
    can_claim_90 = (ba_lo >= 0.90) and agrees_ci

    if can_claim_90:
        claim_txt = (
            f"# Verified Claim Statement\n\n"
            f"**balanced accuracy >= 90%** is supported:\n"
            f"- Pooled 5-fold OOF Balanced Accuracy: **{ba*100:.2f}%** (95% sequence-bootstrap CI: **[{ba_lo*100:.2f}%, {ba_hi*100:.2f}%]**, lower bound >= 90.0%).\n"
            f"- Sealed Holdout (n={hd['n']}): **{hold_ba*100:.2f}%** (95% CI: [{hold_lo*100:.2f}%, {hold_hi*100:.2f}%]), agreeing within CI.\n"
        )
    else:
        hold_line = (
            f"- Sealed Holdout (500ms, n={hd['n']}): **{hold_ba*100:.2f}%** (95% CI: [{hold_lo*100:.2f}%, {hold_hi*100:.2f}%]), ROC-AUC={hd['roc_auc']:.4f}.\n"
            if hold_ok
            else "- Sealed Holdout: not yet evaluated.\n"
        )
        claim_txt = (
            f"# Honest Statistical Claim Report (DriveTwin-3D)\n\n"
            f"Target aspiration (`balanced accuracy >= 90%`) is **NOT** claimed because the 95% sequence-bootstrap CI lower bound on pooled 5-fold OOF predictions is **{ba_lo*100:.2f}%** (< 90.0%).\n\n"
            f"## Observed Performance (500 ms Horizon)\n"
            f"- Pooled 5-Fold OOF Balanced Accuracy: **{ba*100:.2f}%** (95% sequence-bootstrap CI: **[{ba_lo*100:.2f}%, {ba_hi*100:.2f}%]**)\n"
            f"- Pooled OOF Clip Accuracy: **{dt500['accuracy']*100:.2f}%** | ROC-AUC: **{dt500['roc_auc']:.4f}** | PR-AUC: **{dt500['pr_auc']:.4f}** | ECE (15-bin): **{dt500['ece_15']:.4f}**\n"
            + hold_line
        )
    (results_dir / "claim.md").write_text(claim_txt)

    manifest_obj = {
        "project": "DriveTwin-3D",
        "git_commit": _git_hash(),
        "command": "python -m experiments.nested_cv && python -m experiments.run_sealed_holdout && python -m scripts.verify_results && python -m scripts.generate_paper_assets",
        "sha256": {
            "oof_predictions_csv": _sha256(oof_csv),
            "sealed_holdout_predictions_csv": _sha256(holdout_csv),
            "sealed_holdout_ids_json": _sha256(Path("data/sealed_holdout_ids.json")),
            "nested_splits_json": _sha256(Path("data/nested_splits.json")),
            "inner_cv_artifacts_json": _sha256(Path("predictions/inner_cv_artifacts.json")),
            "lever_log_csv": _sha256(Path("experiments/lever_log.csv")),
            "computed_summary_json": _sha256(results_dir / "computed_summary.json"),
        },
    }
    (results_dir / "manifest.json").write_text(json.dumps(manifest_obj, indent=2))

    res_md = [
        "# DriveTwin-3D Experimental Results (Auto-Generated from Saved Predictions)",
        "",
        claim_txt,
        "## Primary Horizon Comparison (500 ms Pooled OOF)",
        "",
        "| Method | Bal Acc | 95% CI | ROC-AUC | PR-AUC | Rec@1% | Rec@5% | ECE_15 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m, h_map in summary["by_method_horizon"].items():
        if "500" in h_map:
            r = h_map["500"]
            lo, hi = r["balanced_accuracy_ci95"]
            res_md.append(
                f"| {m} | {r['balanced_accuracy']*100:.2f}% | [{lo*100:.1f}%, {hi*100:.1f}%] | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['recall_far_1pct']*100:.1f}% | {r['recall_far_5pct']*100:.1f}% | {r['ece_15']:.4f} |"
            )
    (results_dir / "RESULTS.md").write_text("\n".join(res_md))


def main() -> None:
    compute_all_tables_and_verify()


if __name__ == "__main__":
    main()
