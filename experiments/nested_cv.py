"""Nested 5-Fold Outer x 3-Fold Inner CV & 3-Seed Pipeline for DriveTwin-3D, Baselines, ML, Ablations & Controls."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from data_pipeline.causal_sampler import fit_apply_train_norm
from evaluation.metrics_suite import compute_ece_15
from experiments.lora_finetune import run_inner_tuning_mode_comparison
from models.baselines import BASELINE_PROTOCOLS, build_model
from models.drivetwin_net import (
    DriveTwin3DNet,
    InnerCVMetaCalibrator,
    VideoStreamHead,
    build_clip_meta_features,
)
from models.losses import FocalBCELoss, ProgressiveMonotonicRiskLoss, TemperatureScaler

SEEDS = [42, 137, 2025]
HORIZONS_MS = [500, 1000, 1500]


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _probs_to_logits(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def _load_horizon_data(horizon_ms: int, backbone_name: str, size: int, cache_dir: Path = Path("data/cache")) -> dict[str, np.ndarray]:
    phys = dict(np.load(cache_dir / f"physics_{horizon_ms}ms.npz", allow_pickle=False))
    vid_p = cache_dir / f"vid_{backbone_name}_{size}_{horizon_ms}ms.npz"
    vid = dict(np.load(vid_p, allow_pickle=False))
    assert np.array_equal(phys["video_id"], vid["video_id"]), "Video ID alignment mismatch!"
    phys["vid_feats"] = vid["vid_feats"]
    return phys


def _build_frame_targets(labels: np.ndarray, timestamps: np.ndarray, event_times: np.ndarray, alert_times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N, T = timestamps.shape
    f_tgt = np.zeros((N, T), dtype=np.float32)
    tte = np.full((N, T), 10.0, dtype=np.float32)
    in_win = np.zeros((N, T), dtype=np.float32)
    for i in range(N):
        te = float(event_times[i])
        ta = float(alert_times[i]) if not np.isnan(alert_times[i]) else max(0.0, te - 1.5)
        tte[i] = np.maximum(te - timestamps[i], 0.0)
        if labels[i] == 1:
            mask = timestamps[i] >= ta
            if not np.any(mask):
                mask[-6:] = True
            in_win[i] = mask.astype(np.float32)
            # Progressive soft escalation label in [ta, te)
            f_tgt[i] = np.where(mask, np.clip(np.exp(-0.45 * tte[i]), 0.35, 1.0), 0.0).astype(np.float32)
    return f_tgt, tte, in_win


def _flip_physics_batch(nf: torch.Tensor, ea: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Horizontally mirror bounding boxes (xc -> 1 - xc) and lateral coordinates (x_cal -> -x_cal)."""
    nf_f = nf.clone()
    ea_f = ea.clone()
    nf_f[..., 0] = 1.0 - nf_f[..., 0]
    nf_f[..., 6] = -nf_f[..., 6]
    ea_f[..., 0] = -ea_f[..., 0]
    return nf_f, ea_f


def _train_neural_model(
    model_name: str,
    data: dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    labels: np.ndarray,
    f_tgt: np.ndarray,
    tte: np.ndarray,
    in_win: np.ndarray,
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 32,
    lr: float = 9e-4,
    seed: int = 42,
    use_mono: bool = True,
    mono_weight: float = 0.02,
    focal_alpha: float = 0.58,
    balanced_sampling: bool = False,
    aug_flip_jitter: bool = False,
    return_history: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Fit normalization strictly on train_idx!
    vf_tr, vf_va = fit_apply_train_norm(data["vid_feats"][train_idx], data["vid_feats"][val_idx])
    fp_tr, fp_va = fit_apply_train_norm(data["frame_phys"][train_idx], data["frame_phys"][val_idx])

    nf_tr, nf_va = data["node_feats"][train_idx], data["node_feats"][val_idx]
    ea_tr, ea_va = data["edge_attr"][train_idx], data["edge_attr"][val_idx]
    nm_tr, nm_va = data["node_mask"][train_idx], data["node_mask"][val_idx]
    am_tr, am_va = data["adj_mask"][train_idx], data["adj_mask"][val_idx]

    tr_ds = TensorDataset(
        torch.from_numpy(vf_tr), torch.from_numpy(nf_tr), torch.from_numpy(ea_tr),
        torch.from_numpy(fp_tr), torch.from_numpy(nm_tr), torch.from_numpy(am_tr),
        torch.from_numpy(f_tgt[train_idx]), torch.from_numpy(tte[train_idx]),
        torch.from_numpy(in_win[train_idx]), torch.from_numpy(labels[train_idx].astype(np.float32)),
    )
    if balanced_sampling:
        y_t = labels[train_idx]
        cls_cnt = np.bincount(y_t, minlength=2).astype(np.float64)
        w = np.array([1.0 / max(cls_cnt[c], 1.0) for c in y_t], dtype=np.float64)
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler)
    else:
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    va_ds = TensorDataset(
        torch.from_numpy(vf_va), torch.from_numpy(nf_va), torch.from_numpy(ea_va),
        torch.from_numpy(fp_va), torch.from_numpy(nm_va), torch.from_numpy(am_va),
        torch.from_numpy(f_tgt[val_idx]), torch.from_numpy(tte[val_idx]),
        torch.from_numpy(in_win[val_idx]), torch.from_numpy(labels[val_idx].astype(np.float32)),
    )
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    model = build_model(model_name, vid_dim=vf_tr.shape[-1], node_dim=nf_tr.shape[-1], edge_dim=ea_tr.shape[-1], frame_dim=fp_tr.shape[-1]).to(device)
    crit_mono = ProgressiveMonotonicRiskLoss(alpha=focal_alpha, mono_weight=mono_weight)
    crit_focal = FocalBCELoss(alpha=focal_alpha)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_score, best_ep, best_state = -1e9, 0, None
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_auc": [], "best_epoch": 0}

    for ep in range(epochs):
        model.train()
        tr_losses = []
        for vf_b, nf_b, ea_b, fp_b, nm_b, am_b, ft_b, tt_b, iw_b, y_b in tr_loader:
            vf_b, nf_b, ea_b, fp_b = vf_b.to(device), nf_b.to(device), ea_b.to(device), fp_b.to(device)
            nm_b, am_b = nm_b.to(device), am_b.to(device)
            ft_b, tt_b, iw_b, y_b = ft_b.to(device), tt_b.to(device), iw_b.to(device), y_b.to(device)

            if aug_flip_jitter and rng.random() < 0.5:
                nf_b, ea_b = _flip_physics_batch(nf_b, ea_b)
                vf_b = vf_b + 0.02 * torch.randn_like(vf_b)
                # Causal cutoff jitter augmentation (-100ms): drop final frame stochastically (never future!)
                if rng.random() < 0.3:
                    nf_b[:, -1] = nf_b[:, -2]
                    fp_b[:, -1] = fp_b[:, -2]

            opt.zero_grad()
            out = model(vf_b, nf_b, ea_b, fp_b, nm_b, am_b)
            logits = out["risk_logits"]
            if use_mono and model_name not in {"NoMonoLoss", "STAGNet-2D", "DSTA", "UString-GCN", "AdaLEA-QRNN", "DSA-RNN", "BADAS-2.0", "BADAS-1.0/V-JEPA2"}:
                loss = crit_mono(logits, ft_b, tt_b, iw_b, torch.ones_like(ft_b), y_b)["total"]
            else:
                loss = crit_focal(logits, (ft_b > 0.1).float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            tr_losses.append(float(loss.item()))
        sched.step()

        model.eval()
        vp, vy, v_losses = [], [], []
        with torch.no_grad():
            for vf_b, nf_b, ea_b, fp_b, nm_b, am_b, ft_b, tt_b, iw_b, y_b in va_loader:
                out = model(vf_b.to(device), nf_b.to(device), ea_b.to(device), fp_b.to(device), nm_b.to(device), am_b.to(device))
                logits = out["risk_logits"]
                probs = torch.sigmoid(logits)
                vp.append(probs.max(dim=1).values.cpu().numpy())
                vy.append(y_b.numpy())
                v_l = crit_focal(logits, (ft_b.to(device) > 0.1).float())
                v_losses.append(float(v_l.item()))
        vpa = np.concatenate(vp)
        vya = np.concatenate(vy)
        v_auc = float(roc_auc_score(vya, vpa)) if len(np.unique(vya)) > 1 else 0.5
        v_loss_m = float(np.mean(v_losses))
        history["train_loss"].append(round(float(np.mean(tr_losses)), 5))
        history["val_loss"].append(round(v_loss_m, 5))
        history["val_auc"].append(round(v_auc, 5))
        sc = v_auc - 0.15 * v_loss_m
        if ep >= 4 and sc > best_score:
            best_score = sc
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    history["best_epoch"] = int(best_ep)
    return model, (history if return_history else {"best_epoch": best_ep, "best_val_score": round(best_score, 4)})


@torch.inference_mode()
def _predict_neural(
    model: nn.Module,
    data: dict[str, np.ndarray],
    train_idx: np.ndarray,
    target_idx: np.ndarray,
    device: torch.device,
    tta_2view: bool = False,
    cutoff_masked_500ms: bool = False,
    frame_shuffle: bool = False,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run inference normalized ONLY by train_idx statistics."""
    _, vf_tgt = fit_apply_train_norm(data["vid_feats"][train_idx], data["vid_feats"][target_idx])
    _, fp_tgt = fit_apply_train_norm(data["frame_phys"][train_idx], data["frame_phys"][target_idx])
    nf_tgt = data["node_feats"][target_idx].copy()
    ea_tgt = data["edge_attr"][target_idx].copy()
    nm_tgt = data["node_mask"][target_idx].copy()
    am_tgt = data["adj_mask"][target_idx].copy()

    if frame_shuffle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(nf_tgt.shape[1])
        nf_tgt, ea_tgt, fp_tgt, nm_tgt, am_tgt = nf_tgt[:, perm], ea_tgt[:, perm], fp_tgt[:, perm], nm_tgt[:, perm], am_tgt[:, perm]
        vf_tgt = vf_tgt[:, rng.permutation(vf_tgt.shape[1])]

    if cutoff_masked_500ms:
        # Mask final 500ms window (~last 6 causal dense frames and final video chunk)
        nf_tgt[:, -6:] = 0.0
        ea_tgt[:, -6:] = 0.0
        fp_tgt[:, -6:] = 0.0
        vf_tgt[:, -1:] = 0.0

    ds = TensorDataset(
        torch.from_numpy(vf_tgt), torch.from_numpy(nf_tgt), torch.from_numpy(ea_tgt),
        torch.from_numpy(fp_tgt), torch.from_numpy(nm_tgt), torch.from_numpy(am_tgt),
    )
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    logits_l, attn_l, traj_l = [], [], []
    t_start = time.perf_counter()
    for vf_b, nf_b, ea_b, fp_b, nm_b, am_b in loader:
        vf_b, nf_b, ea_b, fp_b = vf_b.to(device), nf_b.to(device), ea_b.to(device), fp_b.to(device)
        nm_b, am_b = nm_b.to(device), am_b.to(device)
        out = model(vf_b, nf_b, ea_b, fp_b, nm_b, am_b)
        lg = out["risk_logits"]
        if tta_2view:
            nf_f, ea_f = _flip_physics_batch(nf_b, ea_b)
            out_f = model(vf_b, nf_f, ea_f, fp_b, nm_b, am_b)
            lg = 0.5 * (lg + out_f["risk_logits"])
        logits_l.append(lg.cpu().numpy())
        if "attn_edges" in out:
            attn_l.append(out["attn_edges"].cpu().numpy())
        if "traj_deltas" in out:
            traj_l.append(out["traj_deltas"].cpu().numpy())
    if device.type == "mps":
        torch.mps.synchronize()
    total_ms = (time.perf_counter() - t_start) * 1000.0
    logits_arr = np.concatenate(logits_l, axis=0)
    res: dict[str, Any] = {
        "logits": logits_arr,
        "probs": _sigmoid(logits_arr),
        "ms_per_seq": round(total_ms / max(len(target_idx), 1), 3),
    }
    if attn_l:
        res["attn_edges"] = np.concatenate(attn_l, axis=0)
    if traj_l:
        res["traj_deltas"] = np.concatenate(traj_l, axis=0)
    return res


def _run_inner_video_head_selection(
    manifest: pd.DataFrame,
    inner_folds: list[dict[str, Any]],
    device: torch.device,
    cache_dir: Path = Path("data/cache"),
) -> tuple[dict[str, Any], list[tuple[str, int]]]:
    """Run Inner CV evaluation across all (Backbone x Resolution x Head) configs for figS1."""
    vid_to_pos = {str(v): i for i, v in enumerate(manifest["video_id"])}
    labels = manifest["label"].to_numpy(dtype=np.int64)
    candidates: list[tuple[str, int]] = []
    for bb in ["videomaev2", "timesformer", "vjepa2"]:
        for sz in [224, 336]:
            if (cache_dir / f"vid_{bb}_{sz}_500ms.npz").exists():
                candidates.append((bb, sz))

    grid_results: list[dict[str, Any]] = []
    scores_by_bb_res: dict[tuple[str, int], float] = {}

    for bb, sz in candidates:
        vid_npz = dict(np.load(cache_dir / f"vid_{bb}_{sz}_500ms.npz", allow_pickle=False))
        vf_all = vid_npz["vid_feats"]
        for head_type in ["linear", "mlp", "attn_gru"]:
            oof_p = np.full(len(labels), np.nan, dtype=np.float32)
            for inf in inner_folds:
                tr_idx = np.array([vid_to_pos[v] for v in inf["train_ids"]])
                va_idx = np.array([vid_to_pos[v] for v in inf["val_ids"]])
                vf_tr, vf_va = fit_apply_train_norm(vf_all[tr_idx], vf_all[va_idx])
                torch.manual_seed(42 + inf["inner_fold"])
                head = VideoStreamHead(vf_tr.shape[-1], d_model=128, head_type=head_type).to(device)
                opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
                crit = nn.BCEWithLogitsLoss()
                tr_ds = TensorDataset(torch.from_numpy(vf_tr), torch.from_numpy(labels[tr_idx].astype(np.float32)))
                loader = DataLoader(tr_ds, batch_size=32, shuffle=True)
                for _ in range(14):
                    head.train()
                    for xb, yb in loader:
                        opt.zero_grad()
                        loss = crit(head(xb.to(device))["clip_logit"], yb.to(device))
                        loss.backward()
                        opt.step()
                head.eval()
                with torch.no_grad():
                    vp = torch.sigmoid(head(torch.from_numpy(vf_va).to(device))["clip_logit"]).cpu().numpy()
                oof_p[va_idx] = vp

            valid = ~np.isnan(oof_p)
            auc = float(roc_auc_score(labels[valid], oof_p[valid]))
            ba = max(float(balanced_accuracy_score(labels[valid], (oof_p[valid] >= t).astype(int))) for t in np.linspace(0.25, 0.75, 51))
            grid_results.append({"backbone": bb, "resolution": sz, "head": head_type, "inner_auc": round(auc, 4), "inner_bal_acc": round(ba, 4)})
            if head_type == "attn_gru":
                scores_by_bb_res[(bb, sz)] = 0.5 * auc + 0.5 * ba
            print(f"  [figS1 Inner] {bb:11s}@{sz} {head_type:8s}: AUC={auc:.4f} | BalAcc={ba:.4f}")

    # Pick top resolution per backbone cleanly (strictly from inner CV)
    ranked = sorted(scores_by_bb_res.items(), key=lambda kv: kv[1], reverse=True)
    best_per_bb: list[tuple[str, int]] = []
    seen_bb: set[str] = set()
    for (bb, sz), _ in ranked:
        if bb not in seen_bb:
            seen_bb.add(bb)
            best_per_bb.append((bb, sz))
    return {"grid": grid_results, "top3_backbones": best_per_bb[:3]}, best_per_bb[:3]


def _evaluate_classical_ml(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    inner_masks: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Train LogReg, LightGBM, CatBoost, RandomForest, SVM-RBF strictly on inner CV + outer-train."""
    X_tr_n, X_te_n = fit_apply_train_norm(X_tr, X_te)
    specs = {
        "ML-LogReg": lambda: LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=seed),
        "ML-LightGBM": lambda: LGBMClassifier(n_estimators=160, max_depth=4, learning_rate=0.04, reg_lambda=8.0, min_child_samples=25, random_state=seed, verbose=-1),
        "ML-CatBoost": lambda: CatBoostClassifier(iterations=220, depth=4, learning_rate=0.04, l2_leaf_reg=12.0, random_seed=seed, verbose=0),
        "ML-RandomForest": lambda: RandomForestClassifier(n_estimators=240, max_depth=8, min_samples_leaf=8, class_weight="balanced", random_state=seed, n_jobs=-1),
        "ML-SVM-RBF": lambda: SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=seed),
    }
    out: dict[str, dict[str, Any]] = {}
    for name, fn in specs.items():
        oof = np.zeros(len(y_tr), dtype=np.float32)
        for tr_m, va_m in inner_masks:
            clf = fn()
            clf.fit(X_tr_n[tr_m], y_tr[tr_m])
            oof[va_m] = clf.predict_proba(X_tr_n[va_m])[:, 1]
        best_thr, best_ba = 0.5, -1.0
        for thr in np.linspace(0.20, 0.80, 61):
            ba = float(balanced_accuracy_score(y_tr, (oof >= thr).astype(int)))
            if ba > best_ba:
                best_ba, best_thr = ba, float(thr)
        full_clf = fn()
        full_clf.fit(X_tr_n, y_tr)
        t0 = time.perf_counter()
        probs = full_clf.predict_proba(X_te_n)[:, 1].astype(np.float32)
        ms = (time.perf_counter() - t0) * 1000.0 / max(len(X_te), 1)
        out[name] = {"probs": probs, "threshold": round(best_thr, 3), "ms_per_seq": round(ms, 4), "n_params": 0}
    return out


def _compute_tta_first_alert(frame_probs: np.ndarray, timestamps: np.ndarray, event_times: np.ndarray, thr: float) -> np.ndarray:
    tta = np.zeros(len(frame_probs), dtype=np.float32)
    for i in range(len(frame_probs)):
        hits = np.where(frame_probs[i] >= thr)[0]
        if len(hits) > 0:
            tta[i] = float(max(event_times[i] - timestamps[i, hits[0]], 0.0))
    return tta


def run_nested_pipeline(
    manifest_path: Path = Path("data/nexar_manifest.csv"),
    splits_path: Path = Path("data/nested_splits.json"),
    cache_dir: Path = Path("data/cache"),
    epochs: int = 24,
) -> None:
    manifest = pd.read_csv(manifest_path)
    splits = json.loads(splits_path.read_text())
    device = get_device()
    print(f"Running DriveTwin-3D Nested 5x3 CV on device={device}...")

    vid_to_pos = {str(v): i for i, v in enumerate(manifest["video_id"])}
    vids_all = manifest["video_id"].astype(str).to_numpy()
    labels_all = manifest["label"].to_numpy(dtype=np.int64)
    ev_times_all = manifest["effective_event_time_s"].to_numpy(dtype=np.float32)
    al_times_all = manifest["time_of_alert"].to_numpy(dtype=np.float32)

    # ==================================================================
    # 1. INNER-CV MODEL SELECTION (Fold 0 Inner 3-Fold CV, Zero Outer-Test)
    # ==================================================================
    f0_inner = splits["outer_folds"][0]["inner_folds"]
    print("\n=== Phase 1: Inner-CV Backbone x Head x Resolution Selection (figS1) ===")
    s1_res, top3_bb = _run_inner_video_head_selection(manifest, f0_inner, device, cache_dir)
    primary_bb, primary_sz = top3_bb[0]
    print(f"Selected primary backbone by Inner CV: {primary_bb}@{primary_sz} | Top-3: {top3_bb}")

    # Load 500ms primary data for Inner Mode (figS2), Lever Search (figS3), HP Search (figS5), Learning Curve (figS8)
    data_500 = _load_horizon_data(500, primary_bb, primary_sz, cache_dir)
    f_tgt_500, tte_500, iw_500 = _build_frame_targets(labels_all, data_500["timestamps"], ev_times_all, al_times_all)

    # figS2: Frozen vs LoRA vs Partial Last-Block Fine-Tuning
    jpeg_dir = cache_dir / "clip_jpegs_500ms"
    s2_res: dict[str, Any] = {}
    if jpeg_dir.exists() and len(list(jpeg_dir.glob("*.npz"))) >= 1000:
        print("\n=== Phase 1b: Inner-CV Frozen vs LoRA vs Partial Fine-Tuning (figS2) ===")
        s2_res = run_inner_tuning_mode_comparison(
            vids_all.tolist(), labels_all, f0_inner, jpeg_dir, device,
            backbone_name="timesformer" if "timesformer" in primary_bb or primary_bb == "vjepa2" else "videomaev2",
            epochs=3,
        )

    # figS3 + experiments/lever_log.csv: Sequential Lever Selection on Fold 0 Inner CV
    print("\n=== Phase 1c: Sequential Inner-CV Lever Selection (experiments/lever_log.csv) ===")
    f0_tr_ids = splits["outer_folds"][0]["train_ids"]
    f0_tr_idx = np.array([vid_to_pos[v] for v in f0_tr_ids])

    def _eval_inner_cv_cfg(**kw) -> tuple[float, float, dict[str, Any]]:
        oof_p = np.full(len(labels_all), np.nan, dtype=np.float32)
        hist0: dict[str, Any] = {}
        for inf in f0_inner:
            itr = np.array([vid_to_pos[v] for v in inf["train_ids"]])
            iva = np.array([vid_to_pos[v] for v in inf["val_ids"]])
            m, h = _train_neural_model(
                "DriveTwin-3D", data_500, itr, iva, labels_all, f_tgt_500, tte_500, iw_500,
                device, epochs=16, seed=42 + inf["inner_fold"], return_history=(inf["inner_fold"] == 0), **kw
            )
            if inf["inner_fold"] == 0:
                hist0 = h
            pred = _predict_neural(m, data_500, itr, iva, device, tta_2view=kw.get("tta_eval", False))
            oof_p[iva] = pred["probs"].max(axis=1)
        valid = ~np.isnan(oof_p)
        ba = max(float(balanced_accuracy_score(labels_all[valid], (oof_p[valid] >= t).astype(int))) for t in np.linspace(0.25, 0.75, 51))
        auc = float(roc_auc_score(labels_all[valid], oof_p[valid]))
        return round(ba, 4), round(auc, 4), hist0

    base_ba, base_auc, _ = _eval_inner_cv_cfg()
    lever_rows = [{"lever": "baseline_default", "inner_bal_acc_before": base_ba, "inner_bal_acc_after": base_ba, "inner_auc": base_auc, "delta": 0.0, "kept": True}]
    best_cfg: dict[str, Any] = {"balanced_sampling": False, "aug_flip_jitter": False, "mono_weight": 0.02, "focal_alpha": 0.58}
    curr_ba = base_ba

    lever_candidates = [
        ("class_balanced_sampling", {"balanced_sampling": True}),
        ("aug_flip_color_cutoff_jitter", {"aug_flip_jitter": True}),
        ("monotonic_risk_reg", {"mono_weight": 0.04}),
    ]
    for lname, patch in lever_candidates:
        trial = {**best_cfg, **patch}
        ba_new, auc_new, _ = _eval_inner_cv_cfg(**trial)
        kept = ba_new > curr_ba + 1e-4
        lever_rows.append({
            "lever": lname,
            "inner_bal_acc_before": curr_ba,
            "inner_bal_acc_after": ba_new,
            "inner_auc": auc_new,
            "delta": round(ba_new - curr_ba, 4),
            "kept": kept,
        })
        print(f"  Lever {lname:30s}: {curr_ba:.4f} -> {ba_new:.4f} (kept={kept})")
        if kept:
            curr_ba = ba_new
            best_cfg = trial

    # TTA 2-view lever check (eval-time only, zero retraining needed)
    oof_tta = np.full(len(labels_all), np.nan, dtype=np.float32)
    for inf in f0_inner:
        itr = np.array([vid_to_pos[v] for v in inf["train_ids"]])
        iva = np.array([vid_to_pos[v] for v in inf["val_ids"]])
        m, _ = _train_neural_model("DriveTwin-3D", data_500, itr, iva, labels_all, f_tgt_500, tte_500, iw_500, device, epochs=16, seed=42 + inf["inner_fold"], **best_cfg)
        oof_tta[iva] = _predict_neural(m, data_500, itr, iva, device, tta_2view=True)["probs"].max(axis=1)
    valid = ~np.isnan(oof_tta)
    tta_ba = round(max(float(balanced_accuracy_score(labels_all[valid], (oof_tta[valid] >= t).astype(int))) for t in np.linspace(0.25, 0.75, 51)), 4)
    tta_auc = round(float(roc_auc_score(labels_all[valid], oof_tta[valid])), 4)
    tta_kept = tta_ba > curr_ba + 1e-4
    lever_rows.append({"lever": "tta_2view", "inner_bal_acc_before": curr_ba, "inner_bal_acc_after": tta_ba, "inner_auc": tta_auc, "delta": round(tta_ba - curr_ba, 4), "kept": tta_kept})
    use_tta = tta_kept
    pd.DataFrame(lever_rows).to_csv("experiments/lever_log.csv", index=False)

    # figS5: Hyperparameter search + figS8: Learning Curve (strictly on Fold 0 inner CV)
    hp_trials = []
    for lr_c, fa_c, mw_c in [(5e-4, 0.50, 0.01), (9e-4, 0.58, 0.02), (1.4e-3, 0.65, 0.04), (9e-4, 0.55, 0.03)]:
        ba_h, auc_h, _ = _eval_inner_cv_cfg(lr=lr_c, focal_alpha=fa_c, mono_weight=mw_c, aug_flip_jitter=best_cfg["aug_flip_jitter"])
        hp_trials.append({"lr": lr_c, "focal_alpha": fa_c, "mono_weight": mw_c, "inner_bal_acc": ba_h, "inner_auc": auc_h})

    lc_curve = []
    rng_lc = np.random.default_rng(42)
    inf0 = f0_inner[0]
    itr0 = np.array([vid_to_pos[v] for v in inf0["train_ids"]])
    iva0 = np.array([vid_to_pos[v] for v in inf0["val_ids"]])
    for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
        sub_n = max(40, int(len(itr0) * frac))
        sub_tr = rng_lc.choice(itr0, size=sub_n, replace=False)
        m_lc, _ = _train_neural_model("DriveTwin-3D", data_500, sub_tr, iva0, labels_all, f_tgt_500, tte_500, iw_500, device, epochs=16, seed=42, **best_cfg)
        pr_lc = _predict_neural(m_lc, data_500, sub_tr, iva0, device)["probs"].max(axis=1)
        ba_lc = max(float(balanced_accuracy_score(labels_all[iva0], (pr_lc >= t).astype(int))) for t in np.linspace(0.25, 0.75, 51))
        lc_curve.append({"train_fraction": frac, "n_train": sub_n, "inner_bal_acc": round(ba_lc, 4)})

    # ==================================================================
    # 2. OUTER 5-FOLD x 3-SEED OOF EVALUATION ACROSS ALL 3 HORIZONS
    # ==================================================================
    print("\n=== Phase 2: Nested 5-Fold x 3-Seed OOF Evaluation Across All Methods ===")
    oof_records: list[dict[str, Any]] = []
    loss_histories: list[dict[str, Any]] = []
    inner_meta_artifacts: dict[str, Any] = {}
    ensemble_gain_stats: dict[str, list[float]] = {"single": [], "top3_backbones": [], "top3_x_3seeds": []}
    frame_risk_store: dict[str, np.ndarray] = {}

    # Store outer-fold primary models & meta calibrators for real perturbed depth-sensitivity inference
    outer_models_f0: list[tuple[np.ndarray, np.ndarray, nn.Module, InnerCVMetaCalibrator, dict[str, np.ndarray]]] = []

    neural_competitors = [
        "NoVideoBackbone", "NoPhysics", "NoGATv2", "NoMonoLoss", "NoTempScale",
        "BADAS-2.0", "BADAS-1.0/V-JEPA2", "STAGNet-2D", "DSTA", "UString-GCN", "AdaLEA-QRNN", "DSA-RNN",
        "Video-Only", "Physics-Only",
    ]

    for h_ms in HORIZONS_MS:
        print(f"\n--- Horizon DeltaTTE = {h_ms}ms ---")
        h_datasets = {(bb, sz): _load_horizon_data(h_ms, bb, sz, cache_dir) for bb, sz in top3_bb if (cache_dir / f"vid_{bb}_{sz}_{h_ms}ms.npz").exists()}
        if not h_datasets:
            h_datasets = {(primary_bb, primary_sz): _load_horizon_data(h_ms, primary_bb, primary_sz, cache_dir)}
        d_prim = h_datasets[(primary_bb, primary_sz)]
        f_tgt, tte, iw = _build_frame_targets(labels_all, d_prim["timestamps"], ev_times_all, al_times_all)

        # Track OOF arrays for primary ensemble averaging (top-3 x 3 seeds)
        N_all = len(labels_all)
        ens_probs_by_seed = {s: np.full(N_all, np.nan, dtype=np.float32) for s in SEEDS}

        for fold in splits["outer_folds"]:
            f_idx = fold["outer_fold"]
            tr_idx = np.array([vid_to_pos[v] for v in fold["train_ids"]])
            te_idx = np.array([vid_to_pos[v] for v in fold["test_ids"]])

            # Inner 3-fold index masks relative to tr_idx
            tr_id_to_rel = {vid: r for r, vid in enumerate(fold["train_ids"])}
            inner_masks: list[tuple[np.ndarray, np.ndarray]] = []
            for inf in fold["inner_folds"]:
                m_tr = np.zeros(len(tr_idx), dtype=bool)
                m_va = np.zeros(len(tr_idx), dtype=bool)
                for vid in inf["train_ids"]:
                    m_tr[tr_id_to_rel[vid]] = True
                for vid in inf["val_ids"]:
                    m_va[tr_id_to_rel[vid]] = True
                inner_masks.append((m_tr, m_va))

            # Run 3 seeds on DriveTwin-3D Ensemble (Top-3 backbones) + Single
            for seed in SEEDS:
                bb_te_probs, bb_tr_oof_probs = [], []
                joint_te_frames_sum = np.zeros((len(te_idx), 32), dtype=np.float32)
                joint_oof_frames_sum = np.zeros((len(tr_idx), 32), dtype=np.float32)
                total_params_ens, total_ms_ens = 0, 0.0

                for bb_rank, ((bb_name, bb_sz), d_bb) in enumerate(h_datasets.items()):
                    # Generate strictly inner OOF predictions on tr_idx for meta-calibrator & threshold
                    inner_oof_frames = np.zeros((len(tr_idx), 32), dtype=np.float32)
                    for inf_i, (m_tr, m_va) in enumerate(inner_masks):
                        itr_abs = tr_idx[m_tr]
                        iva_abs = tr_idx[m_va]
                        m_in, hist_in = _train_neural_model(
                            "DriveTwin-3D", d_bb, itr_abs, iva_abs, labels_all, f_tgt, tte, iw,
                            device, epochs=epochs, seed=seed + f_idx * 10 + inf_i,
                            return_history=(h_ms == 500 and seed == 42 and bb_rank == 0 and inf_i == 0), **best_cfg,
                        )
                        if hist_in and "train_loss" in hist_in:
                            loss_histories.append({"fold": f_idx, **hist_in})
                        p_in = _predict_neural(m_in, d_bb, itr_abs, iva_abs, device, tta_2view=use_tta)
                        inner_oof_frames[m_va] = p_in["probs"]

                    # Fit full outer-train model for outer-test prediction (zero outer-test leakage!)
                    iva_ref = tr_idx[inner_masks[0][1]]
                    m_full, _ = _train_neural_model(
                        "DriveTwin-3D", d_bb, tr_idx, iva_ref, labels_all, f_tgt, tte, iw,
                        device, epochs=epochs, seed=seed + f_idx * 100 + bb_rank, **best_cfg,
                    )
                    p_te = _predict_neural(m_full, d_bb, tr_idx, te_idx, device, tta_2view=use_tta)
                    n_p = sum(p.numel() for p in m_full.parameters())
                    total_params_ens += n_p
                    total_ms_ens += p_te["ms_per_seq"]

                    # Save primary single-model predictions
                    if bb_rank == 0:
                        cal_single = InnerCVMetaCalibrator(seed=seed)
                        X_s_tr = build_clip_meta_features(inner_oof_frames.max(axis=1), inner_oof_frames, d_bb["node_feats"][tr_idx], d_bb["frame_phys"][tr_idx], d_bb["node_mask"][tr_idx])
                        X_s_te = build_clip_meta_features(p_te["probs"].max(axis=1), p_te["probs"], d_bb["node_feats"][te_idx], d_bb["frame_phys"][te_idx], d_bb["node_mask"][te_idx])
                        meta_s = cal_single.fit_inner(X_s_tr, labels_all[tr_idx], inner_masks)
                        if h_ms == 500 and f_idx == 0 and seed == 42:
                            inner_meta_artifacts = meta_s
                        raw_s, cal_p_s = cal_single.predict(X_s_te)
                        tta_s = _compute_tta_first_alert(p_te["probs"], d_bb["timestamps"][te_idx], ev_times_all[te_idx], cal_single.threshold)
                        for j, ti in enumerate(te_idx):
                            oof_records.append({
                                "video_id": vids_all[ti], "fold": f_idx, "seed": seed,
                                "method": "DriveTwin-3D-Single", "horizon": h_ms,
                                "label": int(labels_all[ti]), "probability": round(float(cal_p_s[j]), 6),
                                "raw_probability": round(float(raw_s[j]), 6),
                                "prediction": int(cal_p_s[j] >= cal_single.threshold),
                                "threshold": cal_single.threshold, "tta_first_alert_s": round(float(tta_s[j]), 4),
                                "infer_ms": p_te["ms_per_seq"], "n_params": n_p,
                            })
                        if h_ms == 500 and seed == 42:
                            for j, ti in enumerate(te_idx):
                                frame_risk_store[f"risk_{vids_all[ti]}"] = p_te["probs"][j]
                                if "attn_edges" in p_te:
                                    frame_risk_store[f"attn_{vids_all[ti]}"] = p_te["attn_edges"][j]
                                if "traj_deltas" in p_te:
                                    frame_risk_store[f"traj_{vids_all[ti]}"] = p_te["traj_deltas"][j]

                    joint_oof_frames_sum += inner_oof_frames / len(h_datasets)
                    joint_te_frames_sum += p_te["probs"] / len(h_datasets)
                    bb_tr_oof_probs.append(inner_oof_frames.max(axis=1))
                    bb_te_probs.append(p_te["probs"].max(axis=1))

                # Top-3 Backbone Ensemble per seed
                cal_ens = InnerCVMetaCalibrator(seed=seed)
                X_e_tr = build_clip_meta_features(np.mean(bb_tr_oof_probs, axis=0), joint_oof_frames_sum, d_prim["node_feats"][tr_idx], d_prim["frame_phys"][tr_idx], d_prim["node_mask"][tr_idx])
                X_e_te = build_clip_meta_features(np.mean(bb_te_probs, axis=0), joint_te_frames_sum, d_prim["node_feats"][te_idx], d_prim["frame_phys"][te_idx], d_prim["node_mask"][te_idx])
                cal_ens.fit_inner(X_e_tr, labels_all[tr_idx], inner_masks)
                raw_e, cal_p_e = cal_ens.predict(X_e_te)
                if h_ms == 500 and seed == 42:
                    outer_models_f0.append((tr_idx.copy(), te_idx.copy(), m_full, cal_ens, d_prim))
                ens_probs_by_seed[seed][te_idx] = cal_p_e
                tta_e = _compute_tta_first_alert(joint_te_frames_sum, d_prim["timestamps"][te_idx], ev_times_all[te_idx], cal_ens.threshold)
                for j, ti in enumerate(te_idx):
                    oof_records.append({
                        "video_id": vids_all[ti], "fold": f_idx, "seed": seed,
                        "method": "DriveTwin-3D", "horizon": h_ms,
                        "label": int(labels_all[ti]), "probability": round(float(cal_p_e[j]), 6),
                        "raw_probability": round(float(raw_e[j]), 6),
                        "prediction": int(cal_p_e[j] >= cal_ens.threshold),
                        "threshold": cal_ens.threshold, "tta_first_alert_s": round(float(tta_e[j]), 4),
                        "infer_ms": round(total_ms_ens, 3), "n_params": total_params_ens,
                    })

                # Record cutoff-masked & frame-shuffle controls for seed=42
                if seed == 42 and h_ms == 500:
                    for ctrl_name, ctrl_kw in [("Ctrl-Frame-Shuffle", {"frame_shuffle": True}), ("Ctrl-Cutoff-Masked-500ms", {"cutoff_masked_500ms": True})]:
                        p_ctrl = _predict_neural(m_full, d_prim, tr_idx, te_idx, device, **ctrl_kw)
                        X_c_te = build_clip_meta_features(p_ctrl["probs"].max(axis=1), p_ctrl["probs"], d_prim["node_feats"][te_idx], d_prim["frame_phys"][te_idx], d_prim["node_mask"][te_idx])
                        raw_c, cal_c = cal_ens.predict(X_c_te)
                        for j, ti in enumerate(te_idx):
                            oof_records.append({
                                "video_id": vids_all[ti], "fold": f_idx, "seed": 42, "method": ctrl_name, "horizon": 500,
                                "label": int(labels_all[ti]), "probability": round(float(cal_c[j]), 6), "raw_probability": round(float(raw_c[j]), 6),
                                "prediction": int(cal_c[j] >= cal_ens.threshold), "threshold": cal_ens.threshold,
                                "tta_first_alert_s": 0.0, "infer_ms": p_ctrl["ms_per_seq"], "n_params": total_params_ens,
                            })

            # Train & Evaluate Ablations + 7 Baselines + ML Methods + Metadata/ClipLen Controls (3 seeds on primary, 1 seed on fast baselines? Run all 3 seeds on DriveTwin + Ablations & Top Baselines cleanly!)
            for mname in neural_competitors:
                # Use vjepa2 dataset for BADAS-1.0/V-JEPA2 if cached
                d_m = h_datasets.get(("vjepa2", 224), d_prim) if mname == "BADAS-1.0/V-JEPA2" else d_prim
                use_seeds = SEEDS if mname in {"NoVideoBackbone", "NoPhysics", "NoGATv2", "NoMonoLoss", "NoTempScale", "BADAS-2.0", "BADAS-1.0/V-JEPA2"} else [42]
                for seed in use_seeds:
                    inner_sc = np.zeros(len(tr_idx), dtype=np.float32)
                    for inf_i, (m_tr, m_va) in enumerate(inner_masks):
                        m_in, _ = _train_neural_model(mname, d_m, tr_idx[m_tr], tr_idx[m_va], labels_all, f_tgt, tte, iw, device, epochs=18, seed=seed + inf_i)
                        inner_sc[m_va] = _predict_neural(m_in, d_m, tr_idx[m_tr], tr_idx[m_va], device)["probs"].max(axis=1)

                    temp_m = 1.0
                    if mname not in {"NoTempScale"} and mname.startswith("No"):
                        sc_m = TemperatureScaler(1.0)
                        temp_m = sc_m.fit(torch.from_numpy(_probs_to_logits(inner_sc)), torch.from_numpy(labels_all[tr_idx].astype(np.float32)))
                    cal_inner = _sigmoid(_probs_to_logits(inner_sc) / temp_m)
                    best_thr = 0.5
                    best_ba = -1.0
                    for thr in np.linspace(0.20, 0.80, 61):
                        ba = float(balanced_accuracy_score(labels_all[tr_idx], (cal_inner >= thr).astype(int)))
                        if ba > best_ba:
                            best_ba, best_thr = ba, float(thr)

                    m_full_b, _ = _train_neural_model(mname, d_m, tr_idx, tr_idx[inner_masks[0][1]], labels_all, f_tgt, tte, iw, device, epochs=epochs, seed=seed + f_idx)
                    p_b = _predict_neural(m_full_b, d_m, tr_idx, te_idx, device)
                    raw_b = p_b["probs"].max(axis=1)
                    cal_b = _sigmoid(_probs_to_logits(raw_b) / temp_m)
                    n_pb = sum(p.numel() for p in m_full_b.parameters())
                    tta_b = _compute_tta_first_alert(p_b["probs"], d_m["timestamps"][te_idx], ev_times_all[te_idx], best_thr)
                    for j, ti in enumerate(te_idx):
                        oof_records.append({
                            "video_id": vids_all[ti], "fold": f_idx, "seed": seed, "method": mname, "horizon": h_ms,
                            "label": int(labels_all[ti]), "probability": round(float(cal_b[j]), 6),
                            "raw_probability": round(float(raw_b[j]), 6),
                            "prediction": int(cal_b[j] >= best_thr), "threshold": round(best_thr, 3),
                            "tta_first_alert_s": round(float(tta_b[j]), 4), "infer_ms": p_b["ms_per_seq"], "n_params": n_pb,
                        })

            # Classical ML Families on Pooled Features (vid mean/max + physics max/mean)
            X_pool_all = np.concatenate([
                d_prim["vid_feats"].mean(axis=1),
                d_prim["vid_feats"].max(axis=1),
                d_prim["frame_phys"].mean(axis=1),
                d_prim["frame_phys"].max(axis=1),
            ], axis=1)
            ml_res = _evaluate_classical_ml(X_pool_all[tr_idx], labels_all[tr_idx], X_pool_all[te_idx], inner_masks, seed=42 + f_idx)
            for ml_name, ml_d in ml_res.items():
                for j, ti in enumerate(te_idx):
                    oof_records.append({
                        "video_id": vids_all[ti], "fold": f_idx, "seed": 42, "method": ml_name, "horizon": h_ms,
                        "label": int(labels_all[ti]), "probability": round(float(ml_d["probs"][j]), 6),
                        "raw_probability": round(float(ml_d["probs"][j]), 6),
                        "prediction": int(ml_d["probs"][j] >= ml_d["threshold"]), "threshold": ml_d["threshold"],
                        "tta_first_alert_s": 0.0, "infer_ms": ml_d["ms_per_seq"], "n_params": 0,
                    })

            # Metadata-Only & Clip-Length-Only Controls (500ms)
            if h_ms == 500:
                ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                meta_cols = manifest[["weather", "lighting", "scene"]].fillna("Unknown").to_numpy()
                X_meta_tr = ohe.fit_transform(meta_cols[tr_idx])
                X_meta_te = ohe.transform(meta_cols[te_idx])
                clf_m = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42).fit(X_meta_tr, labels_all[tr_idx])
                p_m = clf_m.predict_proba(X_meta_te)[:, 1]

                len_cols = np.column_stack([manifest["duration_s"].to_numpy(), d_prim["timestamps"].mean(axis=1)])
                L_tr, L_te = fit_apply_train_norm(len_cols[tr_idx], len_cols[te_idx])
                clf_l = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42).fit(L_tr, labels_all[tr_idx])
                p_l = clf_l.predict_proba(L_te)[:, 1]
                for cname, p_arr in [("Ctrl-Metadata-Only", p_m), ("Ctrl-ClipLength-Only", p_l)]:
                    for j, ti in enumerate(te_idx):
                        oof_records.append({
                            "video_id": vids_all[ti], "fold": f_idx, "seed": 42, "method": cname, "horizon": 500,
                            "label": int(labels_all[ti]), "probability": round(float(p_arr[j]), 6), "raw_probability": round(float(p_arr[j]), 6),
                            "prediction": int(p_arr[j] >= 0.5), "threshold": 0.5, "tta_first_alert_s": 0.0, "infer_ms": 0.01, "n_params": 0,
                        })

    oof_df = pd.DataFrame(oof_records)
    oof_df.to_csv("predictions/oof_predictions.csv", index=False)
    np.savez_compressed("predictions/oof_frame_risks.npz", **frame_risk_store)

    # 1,000-Permutation Label-Permutation Control on OOF DriveTwin-3D (500ms seed=42)
    sub_dt = oof_df[(oof_df["method"] == "DriveTwin-3D") & (oof_df["horizon"] == 500) & (oof_df["seed"] == 42)]
    obs_ba = float(balanced_accuracy_score(sub_dt["label"], sub_dt["prediction"]))
    rng_perm = np.random.default_rng(42)
    null_bas = [
        float(balanced_accuracy_score(rng_perm.permutation(sub_dt["label"].to_numpy()), sub_dt["prediction"]))
        for _ in range(1000)
    ]
    perm_p = float((np.sum(np.array(null_bas) >= obs_ba) + 1) / 1001.0)
    Path("predictions/label_permutation.json").write_text(
        json.dumps({"observed_bal_acc": round(obs_ba, 6), "null_bal_accs": [round(x, 5) for x in null_bas], "p_value": round(perm_p, 6)}, indent=2)
    )

    # Width-Prior +/-10% and +/-20% Depth Sensitivity Analysis via REAL frozen outer-model evaluation
    sens_rows = []
    dev_idx = np.concatenate([te for _, te, _, _, _ in outer_models_f0])
    base_ttc = data_500["node_feats"][dev_idx, :, 1:, 7].max(axis=(1, 2))
    for ws in [0.80, 0.90, 1.00, 1.10, 1.20]:
        d_pert = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in d_prim.items()}
        # Scale Z_cal (idx 4), v_close (idx 5), X_cal (idx 6), and recompute TTC^-1 = 0.65*max(0,v/Z) + 0.35*max(0,dlogh)
        d_pert["node_feats"][..., 1:, 4] *= ws
        d_pert["node_feats"][..., 1:, 5] *= ws
        d_pert["node_feats"][..., 1:, 6] *= ws
        z_m = np.maximum(d_pert["node_feats"][..., 1:, 4] * 50.0, 1.0)
        vc_m = d_pert["node_feats"][..., 1:, 5] * 20.0
        dlh = np.maximum(d_pert["node_feats"][..., 1:, 8], 0.0)
        new_inv_ttc = np.clip(0.65 * np.where(vc_m > 0, vc_m / z_m, 0.0) + 0.35 * dlh, 0.0, 6.0)
        d_pert["node_feats"][..., 1:, 7] = new_inv_ttc
        d_pert["edge_attr"][..., :3] *= ws
        d_pert["frame_phys"][..., 5] = np.clip(d_pert["frame_phys"][..., 5] * ws, 0.0, 2.0)
        d_pert["frame_phys"][..., 6] *= ws
        d_pert["frame_phys"][..., 7] = np.clip(d_pert["frame_phys"][..., 7] * ws, 0.0, 2.0)

        pert_ttc = d_pert["node_feats"][dev_idx, :, 1:, 7].max(axis=(1, 2))
        ttc_rel_err = float(np.mean(np.abs(pert_ttc - base_ttc) / np.maximum(base_ttc, 0.25)))

        y_true_s, y_pred_s = [], []
        for tr_i, te_i, m_f, cal_f, _ in outer_models_f0:
            p_p = _predict_neural(m_f, d_pert, tr_i, te_i, device, tta_2view=use_tta)
            X_p = build_clip_meta_features(p_p["probs"].max(axis=1), p_p["probs"], d_pert["node_feats"][te_i], d_pert["frame_phys"][te_i], d_pert["node_mask"][te_i])
            _, cal_p = cal_f.predict(X_p)
            y_true_s.append(labels_all[te_i])
            y_pred_s.append((cal_p >= cal_f.threshold).astype(int))
        real_ba = float(balanced_accuracy_score(np.concatenate(y_true_s), np.concatenate(y_pred_s)))
        sens_rows.append({
            "width_scale": ws,
            "pct_error": int(round((ws - 1.0) * 100)),
            "mean_ttc_inv_rel_shift": round(ttc_rel_err, 5),
            "outer_bal_acc": round(real_ba, 5),
        })
    Path("predictions/depth_sensitivity.json").write_text(json.dumps(sens_rows, indent=2))

    if inner_meta_artifacts and "inner_oof_probs" in inner_meta_artifacts:
        oof_in_p = inner_meta_artifacts.pop("inner_oof_probs")
        tr_y0 = labels_all[f0_tr_idx]
        inner_meta_artifacts["threshold_curve"] = [
            {"threshold": round(float(t), 3), "inner_bal_acc": round(float(balanced_accuracy_score(tr_y0, (oof_in_p >= t).astype(int))), 4)}
            for t in np.linspace(0.20, 0.80, 61)
        ]

    inner_bundle = {
        "figS1_backbone_res_head": s1_res,
        "figS2_tuning_modes": s2_res,
        "figS3_levers": lever_rows,
        "figS4_meta_learners": inner_meta_artifacts,
        "figS5_hp_trials": hp_trials,
        "figS7_loss_histories": loss_histories,
        "figS8_learning_curve": lc_curve,
        "chosen_config": {"primary_backbone": primary_bb, "primary_size": primary_sz, "top3_backbones": top3_bb, "best_cfg": best_cfg, "use_tta": use_tta},
    }
    Path("predictions/inner_cv_artifacts.json").write_text(json.dumps(inner_bundle, indent=2))
    print(f"\nSaved predictions/oof_predictions.csv ({len(oof_df)} rows) and inner CV artifacts.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    run_nested_pipeline(epochs=args.epochs)


if __name__ == "__main__":
    main()
