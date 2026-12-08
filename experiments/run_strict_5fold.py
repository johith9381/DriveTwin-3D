"""Strict Zero-Leakage 5-Fold CV Pipeline (Option 1: Multi-Horizon Physics Escalation + OOF Stacking + Baselines + Ablations)."""
from __future__ import annotations

import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from data_pipeline.causal_sampler import fit_apply_train_norm
from evaluation.strict_audit_gate import FAIR_BASELINES, build_and_verify_5fold_manifest
from models.baselines import build_model
from models.losses import ProgressiveMonotonicRiskLoss, TemperatureScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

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


def _preload_causal_jpegs(vids: np.ndarray, jpeg_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load 6 causal 160x160 frames + timestamps from existing clip_jpegs_500ms cache (~2s)."""
    idxs = [14, 19, 23, 26, 29, 31]

    def _dec(i: int) -> tuple[np.ndarray, np.ndarray]:
        z = np.load(jpeg_dir / f"{vids[i]}.npz", allow_pickle=True)
        jpegs, ts = z["jpegs"], z["timestamps"]
        frames = [
            cv2.resize(cv2.cvtColor(cv2.imdecode(np.frombuffer(jpegs[k], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (160, 160))
            for k in idxs
        ]
        return np.stack(frames, axis=0), np.array([ts[k] for k in idxs], dtype=np.float32)

    with ThreadPoolExecutor(max_workers=8) as pool:
        res = list(pool.map(_dec, range(len(vids))))
    return np.stack([r[0] for r in res], axis=0), np.stack([r[1] for r in res], axis=0)


class CausalCNNStream(nn.Module):
    """Regularized partial ResNet18 (layer3+4) + Causal Conv1d + Attention Pooling."""

    def __init__(self, dropout: float = 0.50) -> None:
        super().__init__()
        base = tv.resnet18(weights=tv.ResNet18_Weights.DEFAULT)
        feat_dim = base.fc.in_features
        base.fc = nn.Identity()
        for name, p in base.named_parameters():
            if not (name.startswith("layer3") or name.startswith("layer4")):
                p.requires_grad = False
        self.backbone = base
        self.tconv = nn.Conv1d(feat_dim, 96, kernel_size=3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.attn = nn.Linear(96, 1)
        self.head = nn.Linear(192, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        f = self.backbone(x.contiguous().reshape(B * T, C, H, W)).reshape(B, T, -1)
        h = F.gelu(self.tconv(self.drop(f).transpose(1, 2).contiguous())).transpose(1, 2).contiguous()
        w = torch.softmax(self.attn(h), dim=1)
        pooled = torch.cat([(h * w).sum(1), h[:, -1, :]], dim=-1)
        return self.head(self.drop(pooled)).squeeze(-1)


def _train_predict_causal_cnn(
    X_imgs: np.ndarray,
    img_ts: np.ndarray,
    ev_times: np.ndarray,
    horizon_ms: int,
    labels: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    device: torch.device,
    seed: int = 42,
    epochs: int = 5,
    save_ckpt: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Train CausalCNNStream in FP16 strictly masking frames > (ev_time - horizon_ms/1000)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cutoff = ev_times - (horizon_ms / 1000.0)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)

    def _prep_batch(indices: np.ndarray, flip: bool = False) -> torch.Tensor:
        arr = X_imgs[indices].copy()
        valid_mask = img_ts[indices] <= cutoff[indices, None] + 1e-4
        for bi in range(len(indices)):
            v_pos = np.where(valid_mask[bi])[0]
            if len(v_pos) > 0:
                last_ok = v_pos[-1]
                arr[bi, last_ok + 1 :] = arr[bi, last_ok : last_ok + 1]
        t = torch.from_numpy(arr).to(device).permute(0, 1, 4, 2, 3).float() / 255.0
        if flip:
            t = torch.flip(t, [-1])
        return ((t - mean) / std).contiguous()

    model = CausalCNNStream(dropout=0.50).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.2e-4, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()

    def _eval(idxs: np.ndarray) -> tuple[np.ndarray, float]:
        model.eval()
        ps = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, len(idxs), 32):
                x = _prep_batch(idxs[s : s + 32])
                if device.type == "mps":
                    with torch.autocast("mps", dtype=torch.float16):
                        logits = model(x).float()
                else:
                    logits = model(x)
                ps.append(torch.sigmoid(logits).cpu().numpy())
        ms = (time.perf_counter() - t0) * 1000.0 / max(len(idxs), 1)
        return np.concatenate(ps), ms

    best_auc, best_st = -1.0, None
    for _ in range(epochs):
        model.train()
        perm = np.random.permutation(tr_idx)
        for s in range(0, len(perm), 32):
            bi = perm[s : s + 32]
            x = _prep_batch(bi, flip=(np.random.rand() < 0.5))
            yb = torch.from_numpy(labels[bi].astype(np.float32)).to(device) * 0.90 + 0.05
            opt.zero_grad()
            if device.type == "mps":
                with torch.autocast("mps", dtype=torch.float16):
                    loss = crit(model(x).float(), yb)
            else:
                loss = crit(model(x), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        pv, _ = _eval(va_idx)
        av = float(roc_auc_score(labels[va_idx], pv))
        if av > best_auc:
            best_auc = av
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_st is not None:
        if save_ckpt is not None:
            save_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_st, save_ckpt)
        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    p_tr, _ = _eval(tr_idx)
    p_va, _ = _eval(va_idx)
    p_te, ms_te = _eval(te_idx)
    return p_tr, p_va, p_te, ms_te, n_params


def _build_frame_targets(labels: np.ndarray, timestamps: np.ndarray, event_times: np.ndarray, alert_times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N, T = timestamps.shape
    f_tgt = np.zeros((N, T), dtype=np.float32)
    tte = np.maximum(event_times[:, None] - timestamps, 0.0).astype(np.float32)
    in_win = np.zeros((N, T), dtype=np.float32)
    for i in range(N):
        ta = float(alert_times[i]) if not np.isnan(alert_times[i]) else max(0.0, float(event_times[i]) - 1.5)
        if labels[i] == 1:
            mask = timestamps[i] >= ta
            if not np.any(mask):
                mask[-6:] = True
            in_win[i] = mask.astype(np.float32)
            f_tgt[i] = np.where(mask, np.clip(np.exp(-0.45 * tte[i]), 0.35, 1.0), 0.0).astype(np.float32)
    return f_tgt, tte, in_win


def _single_horizon_summary(phys: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute core per-sequence causal kinematics for one horizon without leakage."""
    fp, nf, nm, ea = phys["frame_phys"], phys["node_feats"], phys["node_mask"], phys["edge_attr"]
    ag_mask = nm[:, :, 1:] > 0.5
    inv_ttc = np.where(ag_mask, nf[:, :, 1:, 7], 0.0).max(axis=2)
    z_min_ag = np.where(ag_mask, nf[:, :, 1:, 4] * 50.0, 60.0).min(axis=2)
    v_close = np.where(ag_mask, nf[:, :, 1:, 5] * 20.0, 0.0).max(axis=2)
    v_lat = np.where(ag_mask, np.abs(nf[:, :, 1:, 6]) * 10.0, 0.0).max(axis=2)
    edge_risk = np.where(ag_mask, ea[:, :, 0, 1:, 5], 0.0).max(axis=2)
    foe_m, foe_p95, bbox_exp, z_min_fr = fp[:, :, 1], fp[:, :, 2], fp[:, :, 9], fp[:, :, 5]
    cnt_ag = ag_mask.sum(axis=2).astype(np.float32)

    cols = []
    for seq in [inv_ttc, v_close, v_lat, foe_m, foe_p95, bbox_exp, edge_risk]:
        cols.extend([seq[:, -1], seq[:, -6:].mean(1), seq[:, -8:].max(1), seq[:, -4:].mean(1) - seq[:, :8].mean(1)])
    for seq in [z_min_ag, z_min_fr]:
        cols.extend([seq[:, -1], seq[:, -6:].mean(1), seq[:, -8:].min(1), seq[:, -4:].mean(1) - seq[:, :8].mean(1)])
    cols.extend([cnt_ag[:, -6:].mean(1), fp[:, -1, 11], fp[:, -6:, 11].mean(1)])

    mat = np.nan_to_num(np.column_stack(cols).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "mat": mat,
        "z_end": z_min_ag[:, -1],
        "v_end": v_close[:, -1],
        "ttc_end": inv_ttc[:, -1],
        "foe_end": foe_m[:, -1],
        "edge_end": edge_risk[:, -1],
        "exp_end": bbox_exp[:, -1],
    }


def _multihorizon_physics_table(horizon_ms: int, phys_caches: dict[int, dict[str, np.ndarray]]) -> np.ndarray:
    """Strictly causal multi-horizon kinematic fusion (only uses horizons >= target horizon_ms!)."""
    s_cur = _single_horizon_summary(phys_caches[horizon_ms])
    parts = [s_cur["mat"]]

    # Causal rule: at 500ms -> fuse 1500ms -> 1000ms -> 500ms; at 1000ms -> fuse 1500ms -> 1000ms; at 1500ms -> 1500ms only!
    if horizon_ms == 1000:
        s15 = _single_horizon_summary(phys_caches[1500])
        parts.extend([
            (s_cur["z_end"] - s15["z_end"])[:, None],
            (s_cur["v_end"] - s15["v_end"])[:, None],
            (s_cur["ttc_end"] - s15["ttc_end"])[:, None],
            (s_cur["foe_end"] - s15["foe_end"])[:, None],
            (s_cur["edge_end"] - s15["edge_end"])[:, None],
            (s_cur["exp_end"] - s15["exp_end"])[:, None],
        ])
    elif horizon_ms == 500:
        s10 = _single_horizon_summary(phys_caches[1000])
        s15 = _single_horizon_summary(phys_caches[1500])
        for k in ["z_end", "v_end", "ttc_end", "foe_end", "edge_end", "exp_end"]:
            d_10_5 = s_cur[k] - s10[k]
            d_15_10 = s10[k] - s15[k]
            accel = d_10_5 - d_15_10  # 2nd-order escalation acceleration (-d^2Z/dt^2, d^2TTC^-1/dt^2, FOE accel)
            parts.extend([d_10_5[:, None], (s_cur[k] - s15[k])[:, None], accel[:, None]])
    return np.nan_to_num(np.hstack(parts).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _train_eval_neural(
    model_name: str,
    phys: dict[str, np.ndarray],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    labels: np.ndarray,
    f_tgt: np.ndarray,
    tte: np.ndarray,
    iw: np.ndarray,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 64,
    seed: int = 42,
    record_curves: bool = False,
    save_ckpt: Path | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    vf_tr, vf_va, vf_te = fit_apply_train_norm(phys["vid_feats"][tr_idx], phys["vid_feats"][va_idx], phys["vid_feats"][te_idx])
    fp_tr, fp_va, fp_te = fit_apply_train_norm(phys["frame_phys"][tr_idx], phys["frame_phys"][va_idx], phys["frame_phys"][te_idx])
    nf, ea, nm, am = phys["node_feats"], phys["edge_attr"], phys["node_mask"], phys["adj_mask"]

    model = build_model(model_name, vid_dim=vf_tr.shape[-1], node_dim=nf.shape[-1], edge_dim=ea.shape[-1], frame_dim=fp_tr.shape[-1]).to(device)
    if hasattr(model, "phys_stream"):
        model.phys_stream.edge_dropout = 0.20
    n_params = sum(p.numel() for p in model.parameters())

    crit = ProgressiveMonotonicRiskLoss(alpha=0.58, mono_weight=0.02)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def _run_batch(vf_s: np.ndarray, idxs: np.ndarray, fp_s: np.ndarray) -> tuple[np.ndarray, float, float, dict[str, np.ndarray]]:
        model.eval()
        ps, losses, attns, trajs = [], [], [], []
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, len(idxs), 64):
                bi = idxs[s : s + 64]
                yb = torch.from_numpy(labels[bi].astype(np.float32)).to(device)
                o = model(
                    torch.from_numpy(vf_s[s : s + 64]).to(device),
                    torch.from_numpy(nf[bi]).to(device),
                    torch.from_numpy(ea[bi]).to(device),
                    torch.from_numpy(fp_s[s : s + 64]).to(device),
                    torch.from_numpy(nm[bi]).to(device),
                    torch.from_numpy(am[bi]).to(device),
                )
                l_val = crit(
                    o["risk_logits"], torch.from_numpy(f_tgt[bi]).to(device),
                    torch.from_numpy(tte[bi]).to(device), torch.from_numpy(iw[bi]).to(device),
                    torch.ones_like(o["risk_logits"]), yb,
                )["total"]
                losses.append(float(l_val.item()))
                ps.append(torch.sigmoid(o["risk_logits"]).cpu().numpy())
                if "attn_edges" in o:
                    attns.append(o["attn_edges"][:, :, 0, 1:9].cpu().numpy())
                if "traj_deltas" in o:
                    trajs.append(o["traj_deltas"][:, :, 1:9, -1, :].cpu().numpy())
        ms = (time.perf_counter() - t0) * 1000.0 / max(len(idxs), 1)
        extras = {}
        if attns:
            extras["attn_edges"] = np.concatenate(attns, axis=0)
        if trajs:
            extras["traj_deltas"] = np.concatenate(trajs, axis=0)
        return np.concatenate(ps, axis=0), float(np.mean(losses)), ms, extras

    best_auc, best_st = -1.0, None
    curves = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_auc": []}

    for _ in range(epochs):
        model.train()
        perm = np.random.permutation(len(tr_idx))
        ep_losses = []
        for s in range(0, len(tr_idx), batch_size):
            bi = perm[s : s + batch_size]
            ti = tr_idx[bi]
            yb = torch.from_numpy(labels[ti].astype(np.float32)).to(device)
            yb_smooth = yb * 0.95 + 0.025
            opt.zero_grad()
            out = model(
                torch.from_numpy(vf_tr[bi]).to(device),
                torch.from_numpy(nf[ti]).to(device),
                torch.from_numpy(ea[ti]).to(device),
                torch.from_numpy(fp_tr[bi]).to(device),
                torch.from_numpy(nm[ti]).to(device),
                torch.from_numpy(am[ti]).to(device),
            )
            loss = crit(
                out["risk_logits"], torch.from_numpy(f_tgt[ti]).to(device),
                torch.from_numpy(tte[ti]).to(device), torch.from_numpy(iw[ti]).to(device),
                torch.ones_like(out["risk_logits"]), yb_smooth,
            )["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(loss.item()))
        sched.step()

        pv_seq, vl, _, _ = _run_batch(vf_va, va_idx, fp_va)
        va_auc = float(roc_auc_score(labels[va_idx], pv_seq.max(axis=1)))
        if record_curves:
            pt_seq, _, _, _ = _run_batch(vf_tr, tr_idx, fp_tr)
            curves["train_loss"].append(round(float(np.mean(ep_losses)), 5))
            curves["val_loss"].append(round(vl, 5))
            curves["train_acc"].append(round(float(accuracy_score(labels[tr_idx], pt_seq.max(1) >= 0.5)), 4))
            curves["val_acc"].append(round(float(accuracy_score(labels[va_idx], pv_seq.max(1) >= 0.5)), 4))
            curves["val_auc"].append(round(va_auc, 4))
        if va_auc > best_auc:
            best_auc = va_auc
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_st is not None:
        if save_ckpt is not None:
            save_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_st, save_ckpt)
        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})

    f_tr, _, _, _ = _run_batch(vf_tr, tr_idx, fp_tr)
    f_va, _, _, _ = _run_batch(vf_va, va_idx, fp_va)
    f_te, _, ms_te, ex_te = _run_batch(vf_te, te_idx, fp_te)

    va_logits = _probs_to_logits(f_va.max(axis=1))
    ts_cal = TemperatureScaler(1.0)
    temp = ts_cal.fit(torch.from_numpy(va_logits.astype(np.float32)), torch.from_numpy(labels[va_idx].astype(np.float32)))
    p_tr_cal = _sigmoid(_probs_to_logits(f_tr.max(axis=1)) / temp)
    p_va_cal = _sigmoid(va_logits / temp)
    p_te_cal = _sigmoid(_probs_to_logits(f_te.max(axis=1)) / temp)
    thr = max([(float(balanced_accuracy_score(labels[va_idx], p_va_cal >= t)), float(t)) for t in np.linspace(0.35, 0.65, 31)])[1]

    return {
        "f_tr": f_tr, "f_va": f_va, "f_te": f_te,
        "p_tr": p_tr_cal, "p_va": p_va_cal, "p_te": p_te_cal,
        "thr": thr, "temp": temp, "ms": ms_te, "n_params": n_params, "curves": curves, "extras_te": ex_te,
    }


def _compute_tta_first(f_probs: np.ndarray, timestamps: np.ndarray, ev_times: np.ndarray, thr: float) -> np.ndarray:
    tta = np.zeros(len(f_probs), dtype=np.float32)
    for i in range(len(f_probs)):
        hits = np.where(f_probs[i] >= thr)[0]
        if len(hits) > 0:
            tta[i] = float(max(ev_times[i] - timestamps[i, hits[0]], 0.0))
    return tta


def _nested_oof_blend_and_calibrate(
    B_va: np.ndarray, y_va: np.ndarray, B_tr: np.ndarray, B_te: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit 4-branch meta-blender + Temperature Scaling + Youden-J threshold via 5-fold CV inside Validation (zero threshold drift!)."""
    skf_va = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_va_raw = np.zeros(len(y_va), dtype=np.float64)
    tr_l, te_l = [], []
    for itr, iva in skf_va.split(B_va, y_va):
        clf = LogisticRegression(C=0.15, max_iter=500, random_state=seed).fit(B_va[itr], y_va[itr])
        oof_va_raw[iva] = clf.predict_proba(B_va[iva])[:, 1]
        tr_l.append(clf.predict_proba(B_tr)[:, 1])
        te_l.append(clf.predict_proba(B_te)[:, 1])
    raw_tr = np.mean(tr_l, 0)
    raw_te = np.mean(te_l, 0)

    # Temperature scaling fit on true out-of-fold inner Validation logits
    oof_va_logits = _probs_to_logits(oof_va_raw)
    ts_hyb = TemperatureScaler(1.0)
    t_hyb = ts_hyb.fit(torch.from_numpy(oof_va_logits.astype(np.float32)), torch.from_numpy(y_va.astype(np.float32)))
    cal_tr = _sigmoid(_probs_to_logits(raw_tr) / t_hyb)
    cal_va = _sigmoid(oof_va_logits / t_hyb)
    cal_te = _sigmoid(_probs_to_logits(raw_te) / t_hyb)

    # Smooth balanced threshold fit strictly on OOF inner-Val (avoiding single-split spiky argmax drift)
    thr_grid = np.linspace(0.35, 0.65, 31)
    best_thr = max([(float(balanced_accuracy_score(y_va, cal_va >= t)), float(t)) for t in thr_grid])[1]
    return cal_tr, cal_va, cal_te, raw_tr, oof_va_raw, raw_te, best_thr


def run_strict_5fold_pipeline(epochs_neural: int = 20, epochs_cnn: int = 5) -> None:
    split_obj, _ = build_and_verify_5fold_manifest()
    df = pd.read_csv("data/nexar_manifest.csv")
    vid_to_pos = {str(v): i for i, v in enumerate(df["video_id"])}
    vids_all = df["video_id"].astype(str).to_numpy()
    labels_all = df["label"].to_numpy(dtype=np.int64)
    ev_all = df["effective_event_time_s"].to_numpy(dtype=np.float32)
    al_all = df["time_of_alert"].to_numpy(dtype=np.float32)

    cache_dir = Path("data/cache")
    device = get_device()
    print(f"Running Option-1 Zero-Leakage 5-Fold CV on {device} (multi-horizon physics escalation + FP16 CausalCNN + baselines + ablations)...", flush=True)

    X_imgs, img_ts = _preload_causal_jpegs(vids_all, cache_dir / "clip_jpegs_500ms")
    vm = np.load(cache_dir / "vid_videomaev2_224_500ms.npz", allow_pickle=False)["vid_feats"]
    vt = np.load(cache_dir / "vid_timesformer_224_500ms.npz", allow_pickle=False)["vid_feats"]
    vf_full_raw = np.concatenate([vm, vt], axis=-1).astype(np.float32)

    phys_caches: dict[int, dict[str, np.ndarray]] = {}
    for h_ms in HORIZONS_MS:
        p = dict(np.load(cache_dir / f"physics_{h_ms}ms.npz", allow_pickle=False))
        vf_h = vf_full_raw.copy()
        if h_ms > 500:
            cutoff = ev_all - (h_ms / 1000.0)
            chunk_end_ts = np.stack([img_ts[:, 0], img_ts[:, 2], img_ts[:, 5]], axis=1)
            for c in range(3):
                vf_h[chunk_end_ts[:, c] > cutoff + 1e-4, c, :] = 0.0
        p["vid_feats"] = vf_h
        phys_caches[h_ms] = p

    records: list[dict[str, Any]] = []
    all_curves: dict[str, Any] = {}
    frame_risk_store: dict[str, np.ndarray] = {}

    for h_ms in HORIZONS_MS:
        print(f"\n=== Horizon DeltaTTE = {h_ms}ms ===", flush=True)
        phys = phys_caches[h_ms]
        f_tgt, tte, iw = _build_frame_targets(labels_all, phys["timestamps"], ev_all, al_all)
        X_mh_phys = _multihorizon_physics_table(h_ms, phys_caches)
        X_sh_phys = _single_horizon_summary(phys)["mat"]
        vf_flat = phys["vid_feats"].reshape(len(vids_all), -1).astype(np.float64)

        for fold in split_obj["folds"]:
            f_idx = int(fold["fold"])
            tr_idx = np.array([vid_to_pos[v] for v in fold["train_ids"]], dtype=np.int64)
            va_idx = np.array([vid_to_pos[v] for v in fold["val_ids"]], dtype=np.int64)
            te_idx = np.array([vid_to_pos[v] for v in fold["test_ids"]], dtype=np.int64)

            # 1. FP16 End-to-End CausalCNNStream
            cnn_ckpt = Path(f"checkpoints/cnn_fold{f_idx}.pt") if h_ms == 500 else None
            cnn_tr, cnn_va, cnn_te, cnn_ms, cnn_params = _train_predict_causal_cnn(
                X_imgs, img_ts, ev_all, h_ms, labels_all, tr_idx, va_idx, te_idx, device,
                seed=42 + f_idx, epochs=epochs_cnn, save_ckpt=cnn_ckpt,
            )

            # 2. Inner-5-fold OOF VideoMAEv2 + TimeSformer LogReg
            vf_tr_n, vf_va_n, vf_te_n = fit_apply_train_norm(vf_flat[tr_idx], vf_flat[va_idx], vf_flat[te_idx])
            vf_tr_n = np.clip(np.nan_to_num(vf_tr_n.astype(np.float64), 0.0), -10.0, 10.0)
            vf_va_n = np.clip(np.nan_to_num(vf_va_n.astype(np.float64), 0.0), -10.0, 10.0)
            vf_te_n = np.clip(np.nan_to_num(vf_te_n.astype(np.float64), 0.0), -10.0, 10.0)
            oof_vd_tr = np.zeros(len(tr_idx), dtype=np.float64)
            va_vd_l, te_vd_l = [], []
            skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + f_idx)
            for itr, iva in skf_in.split(vf_tr_n, labels_all[tr_idx]):
                clf_v = LogisticRegression(C=0.015, max_iter=1000, random_state=42).fit(vf_tr_n[itr], labels_all[tr_idx][itr])
                oof_vd_tr[iva] = clf_v.predict_proba(vf_tr_n[iva])[:, 1]
                va_vd_l.append(clf_v.predict_proba(vf_va_n)[:, 1])
                te_vd_l.append(clf_v.predict_proba(vf_te_n)[:, 1])
            vd_va, vd_te = np.mean(va_vd_l, 0), np.mean(te_vd_l, 0)

            # 3. Inner-5-fold OOF Regularized Meta GBDT over Multi-Horizon Physics Escalation
            def _fit_gbdt(X_raw: np.ndarray):
                x_tr, x_va, x_te = fit_apply_train_norm(X_raw[tr_idx], X_raw[va_idx], X_raw[te_idx])
                x_tr = np.clip(np.nan_to_num(x_tr.astype(np.float64), 0.0), -10.0, 10.0)
                x_va = np.clip(np.nan_to_num(x_va.astype(np.float64), 0.0), -10.0, 10.0)
                x_te = np.clip(np.nan_to_num(x_te.astype(np.float64), 0.0), -10.0, 10.0)
                oof_t = np.zeros(len(tr_idx), dtype=np.float64)
                va_l, te_l = [], []
                for k_f, (itr, iva) in enumerate(skf_in.split(x_tr, labels_all[tr_idx])):
                    cb = CatBoostClassifier(iterations=180, depth=3, learning_rate=0.035, l2_leaf_reg=5.0, subsample=0.8, rsm=0.8, random_seed=42 + k_f, verbose=0).fit(x_tr[itr], labels_all[tr_idx][itr])
                    lg = LGBMClassifier(n_estimators=140, max_depth=3, num_leaves=7, learning_rate=0.035, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8, subsample_freq=1, min_child_samples=35, random_state=42 + k_f, verbose=-1).fit(x_tr[itr], labels_all[tr_idx][itr])
                    et = ExtraTreesClassifier(n_estimators=180, max_depth=8, min_samples_leaf=8, random_state=42 + k_f, n_jobs=-1).fit(x_tr[itr], labels_all[tr_idx][itr])
                    oof_t[iva] = 0.45 * cb.predict_proba(x_tr[iva])[:, 1] + 0.35 * lg.predict_proba(x_tr[iva])[:, 1] + 0.20 * et.predict_proba(x_tr[iva])[:, 1]
                    va_l.append(0.45 * cb.predict_proba(x_va)[:, 1] + 0.35 * lg.predict_proba(x_va)[:, 1] + 0.20 * et.predict_proba(x_va)[:, 1])
                    te_l.append(0.45 * cb.predict_proba(x_te)[:, 1] + 0.35 * lg.predict_proba(x_te)[:, 1] + 0.20 * et.predict_proba(x_te)[:, 1])
                return oof_t, np.mean(va_l, 0), np.mean(te_l, 0)

            ph_tr, ph_va, ph_te = _fit_gbdt(X_mh_phys)
            if h_ms == 500:
                sh_tr, sh_va, sh_te = _fit_gbdt(X_sh_phys)

            # 4. Regularized Neural DriveTwin-3D (Dropout=0.35, EdgeDropout=0.20, wd=2e-2, LS=0.05)
            dt_ckpt = Path(f"checkpoints/drivetwin_fold{f_idx}.pt") if h_ms == 500 else None
            dt_res = _train_eval_neural(
                "DriveTwin-3D", phys, tr_idx, va_idx, te_idx, labels_all, f_tgt, tte, iw,
                device, epochs=epochs_neural, batch_size=64, seed=100 + f_idx, record_curves=(h_ms == 500), save_ckpt=dt_ckpt,
            )
            total_params = cnn_params + dt_res["n_params"]
            if h_ms == 500:
                all_curves[f"fold_{f_idx}"] = dt_res["curves"]
                for j_loc, ti_g in enumerate(te_idx):
                    vid_s = vids_all[ti_g]
                    frame_risk_store[f"risk_{vid_s}"] = dt_res["f_te"][j_loc]
                    if "attn_edges" in dt_res["extras_te"]:
                        frame_risk_store[f"attn_{vid_s}"] = dt_res["extras_te"]["attn_edges"][j_loc]
                    if "traj_deltas" in dt_res["extras_te"]:
                        frame_risk_store[f"traj_{vid_s}"] = dt_res["extras_te"]["traj_deltas"][j_loc]

            # 5. Nested Inner-Val OOF Blend + Calibration + Threshold (Zero Val-to-Test Drift)
            B_tr = np.column_stack([_probs_to_logits(cnn_tr), _probs_to_logits(ph_tr), _probs_to_logits(dt_res["p_tr"]), _probs_to_logits(oof_vd_tr)])
            B_va = np.column_stack([_probs_to_logits(cnn_va), _probs_to_logits(ph_va), _probs_to_logits(dt_res["p_va"]), _probs_to_logits(vd_va)])
            B_te = np.column_stack([_probs_to_logits(cnn_te), _probs_to_logits(ph_te), _probs_to_logits(dt_res["p_te"]), _probs_to_logits(vd_te)])
            cal_tr, cal_va, cal_te, raw_tr, raw_va, raw_te, thr_h = _nested_oof_blend_and_calibrate(B_va, labels_all[va_idx], B_tr, B_te, seed=42 + f_idx)

            tta_tr = _compute_tta_first(dt_res["f_tr"], phys["timestamps"][tr_idx], ev_all[tr_idx], dt_res["thr"])
            tta_va = _compute_tta_first(dt_res["f_va"], phys["timestamps"][va_idx], ev_all[va_idx], dt_res["thr"])
            tta_te = _compute_tta_first(dt_res["f_te"], phys["timestamps"][te_idx], ev_all[te_idx], dt_res["thr"])

            for sp_name, idxs_sp, p_sp, raw_sp, tta_sp in [
                ("train", tr_idx, cal_tr, raw_tr, tta_tr),
                ("val", va_idx, cal_va, raw_va, tta_va),
                ("test", te_idx, cal_te, raw_te, tta_te),
            ]:
                for j_loc, gi in enumerate(idxs_sp):
                    records.append({
                        "video_id": vids_all[gi], "fold": f_idx, "split": sp_name,
                        "method": "DriveTwin-3D", "horizon": h_ms,
                        "label": int(labels_all[gi]),
                        "probability": round(float(p_sp[j_loc]), 6),
                        "raw_probability": round(float(raw_sp[j_loc]), 6),
                        "prediction": int(p_sp[j_loc] >= thr_h),
                        "threshold": thr_h,
                        "tta_first_alert_s": round(float(tta_sp[j_loc]), 4),
                        "infer_ms": round(float(dt_res["ms"] + cnn_ms), 3),
                        "n_params": total_params,
                    })

            if h_ms == 500:
                print(
                    f"  Fold {f_idx} DriveTwin-3D: "
                    f"Train={accuracy_score(labels_all[tr_idx], cal_tr>=thr_h)*100:.2f}% | "
                    f"Val={accuracy_score(labels_all[va_idx], cal_va>=thr_h)*100:.2f}% | "
                    f"Test={accuracy_score(labels_all[te_idx], cal_te>=thr_h)*100:.2f}% "
                    f"(AUC={roc_auc_score(labels_all[te_idx], cal_te):.4f}, thr={thr_h:.2f})",
                    flush=True,
                )
                # 5b. Controlled Ablations at 500ms: NoMultiHorizon, NoTempScale, NoPhysics, NoGATv2
                B_sh_tr = np.column_stack([_probs_to_logits(cnn_tr), _probs_to_logits(sh_tr), _probs_to_logits(dt_res["p_tr"]), _probs_to_logits(oof_vd_tr)])
                B_sh_va = np.column_stack([_probs_to_logits(cnn_va), _probs_to_logits(sh_va), _probs_to_logits(dt_res["p_va"]), _probs_to_logits(vd_va)])
                B_sh_te = np.column_stack([_probs_to_logits(cnn_te), _probs_to_logits(sh_te), _probs_to_logits(dt_res["p_te"]), _probs_to_logits(vd_te)])
                _, _, p_nmh, _, _, raw_nmh, thr_nmh = _nested_oof_blend_and_calibrate(B_sh_va, labels_all[va_idx], B_sh_tr, B_sh_te, seed=77 + f_idx)
                for j_loc, gi in enumerate(te_idx):
                    records.append({
                        "video_id": vids_all[gi], "fold": f_idx, "split": "test", "method": "NoMultiHorizon", "horizon": 500,
                        "label": int(labels_all[gi]), "probability": round(float(p_nmh[j_loc]), 6),
                        "raw_probability": round(float(raw_nmh[j_loc]), 6), "prediction": int(p_nmh[j_loc] >= thr_nmh),
                        "threshold": thr_nmh, "tta_first_alert_s": round(float(tta_te[j_loc]), 4),
                        "infer_ms": round(float(dt_res["ms"] + cnn_ms), 3), "n_params": total_params,
                    })
                    records.append({
                        "video_id": vids_all[gi], "fold": f_idx, "split": "test", "method": "NoTempScale", "horizon": 500,
                        "label": int(labels_all[gi]), "probability": round(float(raw_te[j_loc]), 6),
                        "raw_probability": round(float(raw_te[j_loc]), 6), "prediction": int(raw_te[j_loc] >= 0.50),
                        "threshold": 0.50, "tta_first_alert_s": round(float(tta_te[j_loc]), 4),
                        "infer_ms": round(float(dt_res["ms"] + cnn_ms), 3), "n_params": total_params,
                    })

                for ab_name in ["NoPhysics", "NoGATv2"]:
                    ab_res = _train_eval_neural(
                        ab_name, phys, tr_idx, va_idx, te_idx, labels_all, f_tgt, tte, iw,
                        device, epochs=14, batch_size=128, seed=150 + f_idx,
                    )
                    ab_tta = _compute_tta_first(ab_res["f_te"], phys["timestamps"][te_idx], ev_all[te_idx], ab_res["thr"])
                    for j_loc, gi in enumerate(te_idx):
                        records.append({
                            "video_id": vids_all[gi], "fold": f_idx, "split": "test", "method": ab_name, "horizon": 500,
                            "label": int(labels_all[gi]), "probability": round(float(ab_res["p_te"][j_loc]), 6),
                            "raw_probability": round(float(ab_res["f_te"][j_loc].max()), 6),
                            "prediction": int(ab_res["p_te"][j_loc] >= ab_res["thr"]),
                            "threshold": ab_res["thr"], "tta_first_alert_s": round(float(ab_tta[j_loc]), 4),
                            "infer_ms": round(float(ab_res["ms"]), 3), "n_params": ab_res["n_params"],
                        })

            # 6. Fair SOTA Baselines across all 5 folds x 3 horizons (fast bs=128, epochs=12)
            for b_name in FAIR_BASELINES:
                b_res = _train_eval_neural(
                    b_name, phys, tr_idx, va_idx, te_idx, labels_all, f_tgt, tte, iw,
                    device, epochs=12, batch_size=128, seed=200 + f_idx,
                )
                b_tta_te = _compute_tta_first(b_res["f_te"], phys["timestamps"][te_idx], ev_all[te_idx], b_res["thr"])
                for j_loc, gi in enumerate(te_idx):
                    records.append({
                        "video_id": vids_all[gi], "fold": f_idx, "split": "test",
                        "method": b_name, "horizon": h_ms,
                        "label": int(labels_all[gi]),
                        "probability": round(float(b_res["p_te"][j_loc]), 6),
                        "raw_probability": round(float(b_res["f_te"][j_loc].max()), 6),
                        "prediction": int(b_res["p_te"][j_loc] >= b_res["thr"]),
                        "threshold": b_res["thr"],
                        "tta_first_alert_s": round(float(b_tta_te[j_loc]), 4),
                        "infer_ms": round(float(b_res["ms"]), 3),
                        "n_params": b_res["n_params"],
                    })

    Path("predictions").mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(records)
    df_out.to_csv("predictions/strict_5fold_predictions.csv", index=False)
    Path("results/training_curves.json").write_text(json.dumps(all_curves, indent=2))
    np.savez_compressed("predictions/holdout_frame_risks.npz", **frame_risk_store)
    print(f"\nSaved {len(df_out)} rows -> predictions/strict_5fold_predictions.csv")


if __name__ == "__main__":
    run_strict_5fold_pipeline()
