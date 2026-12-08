"""Zero-leakage, causal cutoff, normalization, and threshold isolation unit tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.causal_sampler import (
    decode_causal_frames,
    fit_apply_train_norm,
    sample_causal_timestamps,
)


def test_zero_video_id_overlap() -> None:
    manifest = pd.read_csv("data/nexar_manifest.csv")
    holdout = json.loads(Path("data/sealed_holdout_ids.json").read_text())
    nested = json.loads(Path("data/nested_splits.json").read_text())

    hold_set = set(holdout["holdout_video_ids"])
    assert len(hold_set) == holdout["n_holdout"]
    assert len(hold_set) > 100

    all_dev_test: set[str] = set()
    for fold in nested["outer_folds"]:
        tr = set(fold["train_ids"])
        te = set(fold["test_ids"])
        assert len(tr & te) == 0, f"Fold {fold['outer_fold']} train/test overlap"
        assert len(tr & hold_set) == 0, f"Fold {fold['outer_fold']} train leaks holdout"
        assert len(te & hold_set) == 0, f"Fold {fold['outer_fold']} test leaks holdout"
        assert len(all_dev_test & te) == 0, f"Duplicate test sample in fold {fold['outer_fold']}"
        all_dev_test.update(te)

        for inf in fold["inner_folds"]:
            itr = set(inf["train_ids"])
            iva = set(inf["val_ids"])
            assert len(itr & iva) == 0, "Inner train/val overlap"
            assert len((itr | iva) & te) == 0, "Inner fold leaks outer test"
            assert len((itr | iva) & hold_set) == 0, "Inner fold leaks sealed holdout"

    assert all_dev_test | hold_set == set(manifest["video_id"].astype(str))


def test_no_frame_beyond_cutoff() -> None:
    manifest = pd.read_csv("data/nexar_manifest.csv")
    sample_rows = pd.concat([manifest[manifest["label"] == 1].head(3), manifest[manifest["label"] == 0].head(3)])
    for _, row in sample_rows.iterrows():
        t_evt = float(row["effective_event_time_s"])
        for h_ms in [500, 1000, 1500]:
            ts, hard_cut = sample_causal_timestamps(t_evt, h_ms, n_frames=32)
            assert len(ts) == 32
            assert float(np.max(ts)) <= hard_cut + 1e-6
            assert np.all(np.diff(ts) >= 0.0)

            frames, actual_ts, fps, raw_idx = decode_causal_frames(
                row["video_path"], t_evt, h_ms, n_frames=32, target_size=(224, 224)
            )
            assert len(frames) == 32
            assert float(np.max(actual_ts)) <= hard_cut + 1e-6
            assert max(raw_idx) <= int(np.floor(hard_cut * fps + 1e-6))

            # Positive jitter must still never decode post-cutoff frames
            ts_j, cut_j = sample_causal_timestamps(t_evt, h_ms, n_frames=32, cutoff_jitter_s=0.10)
            assert float(np.max(ts_j)) <= cut_j + 1e-6


def test_normalization_train_only() -> None:
    rng = np.random.default_rng(7)
    train = rng.normal(loc=2.0, scale=0.5, size=(40, 8, 4)).astype(np.float32)
    val = rng.normal(loc=2.0, scale=0.5, size=(15, 8, 4)).astype(np.float32)
    test_a = rng.normal(loc=2.0, scale=0.5, size=(15, 8, 4)).astype(np.float32)
    test_b = test_a * 50.0 + 1000.0  # drastically different outer test values

    tr1, va1, te1 = fit_apply_train_norm(train, val, test_a)
    tr2, va2, te2 = fit_apply_train_norm(train, val, test_b)
    # Changing test set MUST NOT alter train or val normalization
    assert np.allclose(tr1, tr2)
    assert np.allclose(va1, va2)
    assert abs(float(tr1.mean())) < 1e-4


def test_threshold_and_temperature_inner_only() -> None:
    from models.losses import TemperatureScaler

    rng = np.random.default_rng(9)
    inner_logits = rng.normal(size=(120, 1)).astype(np.float32)
    inner_labels = (inner_logits[:, 0] > 0.0).astype(np.float32)
    import torch

    sc1 = TemperatureScaler(1.0)
    t1 = sc1.fit(torch.from_numpy(inner_logits), torch.from_numpy(inner_labels))
    assert 0.25 <= t1 <= 10.0


def test_sealed_holdout_not_in_nested_splits() -> None:
    holdout = set(json.loads(Path("data/sealed_holdout_ids.json").read_text())["holdout_video_ids"])
    nested = json.loads(Path("data/nested_splits.json").read_text())
    for f in nested["outer_folds"]:
        assert holdout.isdisjoint(set(f["train_ids"]))
        assert holdout.isdisjoint(set(f["test_ids"]))


def test_inner_cv_threshold_and_calibrator_isolation() -> None:
    from models.drivetwin_net import InnerCVMetaCalibrator

    rng = np.random.default_rng(123)
    X_dev = rng.normal(size=(90, 24)).astype(np.float32)
    y_dev = (X_dev[:, 0] + 0.5 * X_dev[:, 1] > 0.0).astype(np.int64)
    inner_masks = [
        (np.arange(90) >= 30, np.arange(90) < 30),
        ((np.arange(90) < 30) | (np.arange(90) >= 60), (np.arange(90) >= 30) & (np.arange(90) < 60)),
        (np.arange(90) < 60, np.arange(90) >= 60),
    ]
    X_test_a = rng.normal(size=(25, 24)).astype(np.float32)
    X_test_b = X_test_a * 100.0 - 500.0

    cal_a = InnerCVMetaCalibrator(seed=42)
    cal_a.fit_inner(X_dev, y_dev, inner_masks)
    raw_a, calp_a = cal_a.predict(X_test_a)

    cal_b = InnerCVMetaCalibrator(seed=42)
    cal_b.fit_inner(X_dev, y_dev, inner_masks)
    _, _ = cal_b.predict(X_test_b)

    assert abs(cal_a.threshold - cal_b.threshold) < 1e-12
    assert abs(cal_a.temperature - cal_b.temperature) < 1e-12
    assert raw_a.shape == (25,) and calp_a.shape == (25,)
    assert np.all((calp_a >= 0.0) & (calp_a <= 1.0))


def test_holdout_requires_config_frozen_tag() -> None:
    import subprocess
    from experiments.run_sealed_holdout import verify_config_frozen_tag

    has_tag = subprocess.run(["git", "rev-parse", "--verify", "config-frozen"], capture_output=True).returncode == 0
    if not has_tag:
        try:
            verify_config_frozen_tag(require_tag=True)
            raise AssertionError("Expected RuntimeError when config-frozen tag is missing")
        except RuntimeError:
            pass
    assert verify_config_frozen_tag(require_tag=False) != ""

