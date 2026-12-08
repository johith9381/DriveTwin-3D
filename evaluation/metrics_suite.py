"""All publication metrics, 15-bin ECE, sequence-bootstrap 95% CIs, and Holm-corrected McNemar / bootstrap tests."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def compute_ece_15(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> tuple[float, list[dict[str, float]]]:
    """Expected Calibration Error with 15 uniform bins in [0, 1]."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rel = []
    n = max(len(y_true), 1)
    for idx, (b0, b1) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (y_prob >= b0) & (y_prob < b1) if idx < n_bins - 1 else (y_prob >= b0) & (y_prob <= b1)
        cnt = int(mask.sum())
        if cnt == 0:
            rel.append({"bin_center": round(float(0.5 * (b0 + b1)), 4), "acc": 0.0, "conf": 0.0, "count": 0})
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
        rel.append({"bin_center": round(float(0.5 * (b0 + b1)), 4), "acc": round(acc, 5), "conf": round(conf, 5), "count": cnt})
    return float(ece), rel


def constrained_far_recall_and_mtta(
    probs: np.ndarray,
    labels: np.ndarray,
    tta_first_s: np.ndarray | None = None,
    max_far: float = 0.05,
) -> tuple[float, float, float]:
    """Return (recall_at_far, mtta_at_far_s, threshold) strictly from predicted clip scores."""
    if len(np.unique(labels)) < 2:
        return 0.0, 0.0, 0.5
    fpr, tpr, thresholds = roc_curve(labels, probs)
    valid = np.where(fpr <= max_far + 1e-12)[0]
    if len(valid) == 0:
        return 0.0, 0.0, float(thresholds[0])
    best_i = int(valid[-1])
    thr = float(thresholds[best_i])
    rec = float(tpr[best_i])
    mtta = 0.0
    if tta_first_s is not None:
        pos_hits = (labels == 1) & (probs >= thr)
        vals = np.where(pos_hits, np.maximum(tta_first_s, 0.0), 0.0)[labels == 1]
        mtta = float(np.mean(vals)) if len(vals) > 0 else 0.0
    return round(rec, 6), round(mtta, 6), round(thr, 6)


def sequence_bootstrap_ci(
    video_ids: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
    metric_fn,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Resample SEQUENCES (unique video_ids) on pooled OOF predictions to compute 95% CI."""
    rng = np.random.default_rng(seed)
    point = float(metric_fn(y_true, scores))
    uniq_vids = np.unique(video_ids)
    vid_to_idx: dict[str, np.ndarray] = {v: np.where(video_ids == v)[0] for v in uniq_vids}
    n_v = len(uniq_vids)
    vals = []
    for _ in range(n_resamples):
        sampled_v = rng.choice(uniq_vids, size=n_v, replace=True)
        idx = np.concatenate([vid_to_idx[v] for v in sampled_v])
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(float(metric_fn(y_true[idx], scores[idx])))
    if not vals:
        return round(point, 6), round(point, 6), round(point, 6)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(point, 6), round(float(lo), 6), round(float(hi), 6)


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down family-wise error correction across hypotheses."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    prev_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, (m - rank) * float(p))
        adj = max(prev_max, adj)
        prev_max = adj
        adjusted[k] = round(float(adj), 8)
    return adjusted


def exact_mcnemar_and_paired_diff(
    video_ids: np.ndarray,
    y_true: np.ndarray,
    scores_a: np.ndarray,
    pred_a: np.ndarray,
    scores_b: np.ndarray,
    pred_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact McNemar p-value + sequence-bootstrap paired difference CI (AUC & BalAcc)."""
    ca = pred_a == y_true
    cb = pred_b == y_true
    n10 = int(np.sum(ca & (~cb)))
    n01 = int(np.sum((~ca) & cb))
    if n10 + n01 == 0:
        mc_p = 1.0
    else:
        mc_p = float(stats.binomtest(min(n10, n01), n=n10 + n01, p=0.5, alternative="two-sided").pvalue)

    rng = np.random.default_rng(seed)
    uniq_vids = np.unique(video_ids)
    vid_to_idx = {v: np.where(video_ids == v)[0] for v in uniq_vids}
    n_v = len(uniq_vids)
    auc_diffs, ba_diffs = [], []
    for _ in range(n_resamples):
        sv = rng.choice(uniq_vids, size=n_v, replace=True)
        idx = np.concatenate([vid_to_idx[v] for v in sv])
        if len(np.unique(y_true[idx])) < 2:
            continue
        auc_diffs.append(float(roc_auc_score(y_true[idx], scores_a[idx]) - roc_auc_score(y_true[idx], scores_b[idx])))
        ba_diffs.append(
            float(balanced_accuracy_score(y_true[idx], pred_a[idx]) - balanced_accuracy_score(y_true[idx], pred_b[idx]))
        )

    auc_pt = float(roc_auc_score(y_true, scores_a) - roc_auc_score(y_true, scores_b)) if len(np.unique(y_true)) > 1 else 0.0
    ba_pt = float(balanced_accuracy_score(y_true, pred_a) - balanced_accuracy_score(y_true, pred_b))
    auc_lo, auc_hi = np.percentile(auc_diffs, [2.5, 97.5]) if auc_diffs else (auc_pt, auc_pt)
    ba_lo, ba_hi = np.percentile(ba_diffs, [2.5, 97.5]) if ba_diffs else (ba_pt, ba_pt)
    # Two-sided bootstrap p-value on AUC difference
    if auc_diffs:
        arr_d = np.array(auc_diffs)
        boot_p = float(2.0 * min(np.mean(arr_d <= 0.0), np.mean(arr_d >= 0.0)))
    else:
        boot_p = 1.0

    return {
        "mcnemar_n10": n10,
        "mcnemar_n01": n01,
        "mcnemar_p": round(mc_p, 8),
        "bootstrap_p": round(min(boot_p, 1.0), 8),
        "delta_auc": round(auc_pt, 6),
        "delta_auc_ci95": [round(float(auc_lo), 6), round(float(auc_hi), 6)],
        "delta_bal_acc": round(ba_pt, 6),
        "delta_bal_acc_ci95": [round(float(ba_lo), 6), round(float(ba_hi), 6)],
    }


def compute_method_horizon_metrics(
    video_ids: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
    tta_s: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute all required classification, calibration, and constrained-FAR metrics from saved OOF arrays."""
    acc = float(accuracy_score(y_true, preds))
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5
    f1 = float(f1_score(y_true, preds, zero_division=0))
    ece, rel = compute_ece_15(y_true, probs, n_bins=15)
    brier = float(brier_score_loss(y_true, probs))
    rec1, mtta1, thr1 = constrained_far_recall_and_mtta(probs, y_true, tta_s, max_far=0.01)
    rec5, mtta5, thr5 = constrained_far_recall_and_mtta(probs, y_true, tta_s, max_far=0.05)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    _, ba_lo, ba_hi = sequence_bootstrap_ci(
        video_ids, y_true, preds, lambda yt, sc: balanced_accuracy_score(yt, sc)
    )
    _, auc_lo, auc_hi = sequence_bootstrap_ci(
        video_ids, y_true, probs, lambda yt, sc: roc_auc_score(yt, sc)
    )
    _, ap_lo, ap_hi = sequence_bootstrap_ci(
        video_ids, y_true, probs, lambda yt, sc: average_precision_score(yt, sc)
    )

    return {
        "n": int(len(y_true)),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "balanced_accuracy_ci95": [ba_lo, ba_hi],
        "roc_auc": round(auc, 6),
        "roc_auc_ci95": [auc_lo, auc_hi],
        "pr_auc": round(pr_auc, 6),
        "pr_auc_ci95": [ap_lo, ap_hi],
        "f1": round(f1, 6),
        "ece_15": round(ece, 6),
        "brier": round(brier, 6),
        "recall_far_1pct": rec1,
        "recall_far_5pct": rec5,
        "mtta_far_5pct_s": mtta5,
        "thr_far_1pct": thr1,
        "thr_far_5pct": thr5,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "reliability_bins": rel,
    }
