"""Zero-leakage splitting: 10% sealed holdout + 5-fold outer x 3-fold inner StratifiedGroupKFold."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
HORIZONS_MS = [500, 1000, 1500]


def _kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> float:
    p_n = np.clip(p / max(p.sum(), eps), eps, 1.0)
    q_n = np.clip(q / max(q.sum(), eps), eps, 1.0)
    return float(np.sum(p_n * np.log(p_n / q_n)))


def _build_strata_labels(df: pd.DataFrame) -> np.ndarray:
    """Stratify on EventType x Weather x Lighting x Scene with rare-bin fallback so all strata are split-valid."""
    raw = (
        df["event_type"].astype(str)
        + "__"
        + df["weather"].astype(str)
        + "__"
        + df["lighting"].astype(str)
        + "__"
        + df["scene"].astype(str)
    )
    vc = raw.value_counts()
    # Collapse singletons < 10 into EventType__Weather__Lighting, then EventType__Scene, then EventType
    collapsed = raw.copy()
    rare1 = raw.isin(vc[vc < 10].index)
    collapsed[rare1] = (
        df.loc[rare1, "event_type"].astype(str)
        + "__"
        + df.loc[rare1, "weather"].astype(str)
        + "__"
        + df.loc[rare1, "lighting"].astype(str)
    )
    vc2 = collapsed.value_counts()
    rare2 = collapsed.isin(vc2[vc2 < 6].index)
    collapsed[rare2] = df.loc[rare2, "event_type"].astype(str)
    return collapsed.to_numpy()


def create_nested_splits(
    manifest_path: Path = Path("data/nexar_manifest.csv"),
    holdout_path: Path = Path("data/sealed_holdout_ids.json"),
    nested_path: Path = Path("data/nested_splits.json"),
    audit_path: Path = Path("data/split_audit.json"),
    seed: int = SEED,
) -> dict[str, Any]:
    df = pd.read_csv(manifest_path)
    df["video_id"] = df["video_id"].astype(str)
    strata = _build_strata_labels(df)
    groups = df["video_id"].to_numpy()

    # 1. Partition 10% Sealed Holdout (10-fold StratifiedGroupKFold -> fold 0 is exact 10% stratified group holdout)
    sgkf_holdout = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    dev_idx, hold_idx = next(sgkf_holdout.split(df, strata, groups))

    hold_ids = sorted(df.iloc[hold_idx]["video_id"].tolist())
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    dev_ids = dev_df["video_id"].tolist()

    assert len(set(hold_ids) & set(dev_ids)) == 0, "Sealed holdout overlap detected!"
    assert len(set(df["video_id"])) == len(df), "Duplicate video_id detected!"

    holdout_payload = {
        "seed": seed,
        "fraction": 0.10,
        "n_holdout": len(hold_ids),
        "n_dev": len(dev_ids),
        "holdout_video_ids": hold_ids,
        "holdout_positive": int(df.iloc[hold_idx]["label"].sum()),
        "holdout_negative": int((1 - df.iloc[hold_idx]["label"]).sum()),
    }
    holdout_path.write_text(json.dumps(holdout_payload, indent=2))

    # 2. Outer 5-Fold StratifiedGroupKFold on remaining 90% (1,350 videos)
    dev_strata = _build_strata_labels(dev_df)
    dev_groups = dev_df["video_id"].to_numpy()
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)

    ref_dist: dict[str, pd.Series] = {}
    for col in ["event_type", "weather", "lighting", "scene"]:
        ref_dist[col] = dev_df[col].value_counts(normalize=True)

    outer_folds: list[dict[str, Any]] = []
    seen_outer_val: set[str] = set()
    for f_idx, (tr_rel, va_rel) in enumerate(outer_cv.split(dev_df, dev_strata, dev_groups)):
        tr_ids = dev_df.iloc[tr_rel]["video_id"].tolist()
        va_ids = dev_df.iloc[va_rel]["video_id"].tolist()
        assert len(set(tr_ids) & set(va_ids)) == 0, f"Outer fold {f_idx} train/val overlap!"
        assert len(set(va_ids) & set(hold_ids)) == 0, f"Outer fold {f_idx} holdout overlap!"
        assert len(seen_outer_val & set(va_ids)) == 0, f"Duplicate validation video in outer fold {f_idx}!"
        seen_outer_val.update(va_ids)

        # Log per-fold KL divergence honestly (report, never re-split)
        va_df = dev_df.iloc[va_rel]
        kl_map: dict[str, float] = {}
        for col in ["event_type", "weather", "lighting", "scene"]:
            cats = sorted(set(ref_dist[col].index) | set(va_df[col].unique()))
            p = np.array([ref_dist[col].get(c, 0.0) for c in cats], dtype=np.float64)
            q_s = va_df[col].value_counts(normalize=True)
            q = np.array([q_s.get(c, 0.0) for c in cats], dtype=np.float64)
            kl_map[col] = round(_kl_divergence(p, q), 6)

        # 3. Inner 3-Fold StratifiedGroupKFold strictly inside outer train fold
        tr_df = dev_df.iloc[tr_rel].reset_index(drop=True)
        in_strata = _build_strata_labels(tr_df)
        in_groups = tr_df["video_id"].to_numpy()
        inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + f_idx + 1)
        inner_folds: list[dict[str, Any]] = []
        for in_idx, (in_tr_rel, in_va_rel) in enumerate(inner_cv.split(tr_df, in_strata, in_groups)):
            in_tr_ids = tr_df.iloc[in_tr_rel]["video_id"].tolist()
            in_va_ids = tr_df.iloc[in_va_rel]["video_id"].tolist()
            assert len(set(in_tr_ids) & set(in_va_ids)) == 0, f"Inner fold {f_idx}.{in_idx} overlap!"
            assert len(set(in_tr_ids) & set(va_ids)) == 0, "Inner leaked into outer test!"
            inner_folds.append(
                {
                    "inner_fold": in_idx,
                    "train_ids": in_tr_ids,
                    "val_ids": in_va_ids,
                    "n_train": len(in_tr_ids),
                    "n_val": len(in_va_ids),
                }
            )

        outer_folds.append(
            {
                "outer_fold": f_idx,
                "train_ids": tr_ids,
                "test_ids": va_ids,
                "n_train": len(tr_ids),
                "n_test": len(va_ids),
                "n_test_pos": int(va_df["label"].sum()),
                "n_test_neg": int((1 - va_df["label"]).sum()),
                "kl_divergence": kl_map,
                "inner_folds": inner_folds,
            }
        )

    assert len(seen_outer_val) == len(dev_df), "Outer CV did not partition all 90% dev videos!"

    nested_payload = {
        "seed": seed,
        "n_total": len(df),
        "n_holdout": len(hold_ids),
        "n_dev": len(dev_df),
        "outer_folds": outer_folds,
    }
    nested_path.write_text(json.dumps(nested_payload, indent=2))

    # Causal truncation summary across ΔTTE horizons
    pos_ev = df.loc[df["label"] == 1, "effective_event_time_s"]
    causal_audit = {
        f"delta_tte_{h}ms": {
            "delta_tte_s": h / 1000.0,
            "mean_cutoff_s": round(float((pos_ev - h / 1000.0).mean()), 3),
            "min_cutoff_s": round(float((pos_ev - h / 1000.0).min()), 3),
            "max_cutoff_s": round(float((pos_ev - h / 1000.0).max()), 3),
        }
        for h in HORIZONS_MS
    }

    audit = {
        "seed": seed,
        "zero_overlap_holdout_vs_dev": True,
        "zero_overlap_outer_folds": True,
        "zero_overlap_inner_folds": True,
        "n_total": int(len(df)),
        "n_holdout": len(hold_ids),
        "n_dev": len(dev_df),
        "per_fold_kl": {f["outer_fold"]: f["kl_divergence"] for f in outer_folds},
        "max_kl_divergence": max(max(f["kl_divergence"].values()) for f in outer_folds),
        "mean_kl_divergence": round(
            float(np.mean([v for f in outer_folds for v in f["kl_divergence"].values()])), 6
        ),
        "causal_truncation": causal_audit,
    }
    audit_path.write_text(json.dumps(audit, indent=2))
    print(f"Sealed holdout saved: {holdout_path} ({len(hold_ids)} videos)")
    print(f"Nested 5x3 CV splits saved: {nested_path} (max_kl={audit['max_kl_divergence']:.4f})")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/nexar_manifest.csv"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    create_nested_splits(manifest_path=args.manifest, seed=args.seed)


if __name__ == "__main__":
    main()
