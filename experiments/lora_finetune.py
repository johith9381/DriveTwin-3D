"""Inner-CV comparison of Frozen vs LoRA (peft) vs Partial Last-Block Fine-Tuning with augmentations."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from transformers import AutoModel, TimesformerModel

BACKBONE_IDS = {
    "videomaev2": "OpenGVLab/VideoMAEv2-Base",
    "timesformer": "facebook/timesformer-base-finetuned-k400",
}


def _load_jpegs_clip(
    jpeg_path: Path,
    flip: bool = False,
    brightness: float = 1.0,
    contrast: float = 1.0,
    crop_scale: float = 1.0,
    drop_tail_k: int = 0,
) -> np.ndarray:
    """Decode 32 causal JPEG frames with strictly causal augmentation (never loads post-cutoff)."""
    data = np.load(jpeg_path, allow_pickle=True)
    jpegs = data["jpegs"]
    # Select 16 dense causal frames ending at frame (31 - drop_tail_k) (<= cutoff)
    end_idx = max(16, 32 - drop_tail_k)
    idxs = np.linspace(max(0, end_idx - 20), end_idx - 1, num=16, dtype=int)
    frames = []
    for i in idxs:
        arr = np.frombuffer(jpegs[i], dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if flip:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
        if crop_scale < 0.99:
            H, W = rgb.shape[:2]
            ch, cw = int(H * crop_scale), int(W * crop_scale)
            y0, x0 = (H - ch) // 2, (W - cw) // 2
            rgb = cv2.resize(rgb[y0 : y0 + ch, x0 : x0 + cw], (W, H), interpolation=cv2.INTER_LINEAR)
        if abs(brightness - 1.0) > 1e-3 or abs(contrast - 1.0) > 1e-3:
            f = rgb.astype(np.float32)
            f = np.clip((f - 127.5) * contrast + 127.5 * brightness, 0.0, 255.0)
            rgb = f.astype(np.uint8)
        frames.append(rgb)
    return np.stack(frames, axis=0)  # (16, 224, 224, 3)


def _to_norm_tensor(clips: np.ndarray, device: torch.device, ch_first_vid: bool = False) -> torch.Tensor:
    t = torch.from_numpy(clips).to(device).permute(0, 1, 4, 2, 3).float() / 255.0  # (B, T, C, H, W)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)
    t = (t - mean) / std
    if ch_first_vid:
        return t.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)
    return t


class FineTunableVideoClassifier(nn.Module):
    """Wraps TimeSformer / VideoMAEv2 under Frozen, LoRA (peft), or Partial Last-2-Block Fine-Tuning."""

    def __init__(self, backbone_name: str, mode: str, device: torch.device) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.mode = mode
        if backbone_name == "timesformer":
            base = TimesformerModel.from_pretrained(BACKBONE_IDS["timesformer"])
            dim = 768
            if mode == "frozen":
                for p in base.parameters():
                    p.requires_grad = False
            elif mode == "lora":
                for p in base.parameters():
                    p.requires_grad = False
                cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["qkv", "dense"])
                base = get_peft_model(base, cfg)
            elif mode == "partial_ft":
                for p in base.parameters():
                    p.requires_grad = False
                for p in base.encoder.layer[-2:].parameters():
                    p.requires_grad = True
                for p in base.layernorm.parameters():
                    p.requires_grad = True
        else:
            base = AutoModel.from_pretrained(BACKBONE_IDS["videomaev2"], trust_remote_code=True)
            dim = 768
            for p in base.parameters():
                p.requires_grad = False
            inner = getattr(base, "model", base)
            if mode == "lora":
                cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["qkv", "proj"])
                base = get_peft_model(base, cfg)
            elif mode == "partial_ft":
                for p in inner.blocks[-2:].parameters():
                    p.requires_grad = True
                if hasattr(inner, "fc_norm"):
                    for p in inner.fc_norm.parameters():
                        p.requires_grad = True

        self.backbone = base
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, 1))
        self.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "timesformer":
            out = self.backbone(pixel_values=x).last_hidden_state[:, 0, :]
        else:
            out = self.backbone(x)
        return self.head(out).squeeze(-1)


def run_inner_tuning_mode_comparison(
    video_ids: list[str],
    labels: np.ndarray,
    inner_folds: list[dict[str, Any]],
    jpeg_dir: Path,
    device: torch.device,
    backbone_name: str = "timesformer",
    epochs: int = 3,
    batch_size: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Frozen vs LoRA vs Partial Last-Block Fine-Tuning on 3-Fold Inner CV."""
    vid_to_pos = {v: i for i, v in enumerate(video_ids)}
    results: dict[str, Any] = {}
    rng = np.random.default_rng(seed)

    for mode in ["frozen", "lora", "partial_ft"]:
        t0 = time.perf_counter()
        oof_probs = np.full(len(video_ids), np.nan, dtype=np.float32)
        fold_aucs, fold_bas = [], []

        for inf in inner_folds:
            tr_idx = [vid_to_pos[v] for v in inf["train_ids"] if v in vid_to_pos]
            va_idx = [vid_to_pos[v] for v in inf["val_ids"] if v in vid_to_pos]
            torch.manual_seed(seed + inf["inner_fold"])
            model = FineTunableVideoClassifier(backbone_name, mode, device)
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=2e-4 if mode == "frozen" else 8e-5, weight_decay=1e-2)
            crit = nn.BCEWithLogitsLoss()

            for ep in range(epochs):
                model.train()
                perm = rng.permutation(tr_idx)
                for s in range(0, len(perm), batch_size):
                    b_i = perm[s : s + batch_size]
                    clips = np.stack(
                        [
                            _load_jpegs_clip(
                                jpeg_dir / f"{video_ids[idx]}.npz",
                                flip=(mode != "frozen" and rng.random() < 0.5),
                                brightness=float(rng.uniform(0.92, 1.08)) if mode != "frozen" else 1.0,
                                contrast=float(rng.uniform(0.92, 1.08)) if mode != "frozen" else 1.0,
                                drop_tail_k=int(rng.integers(0, 2)) if mode != "frozen" else 0,
                            )
                            for idx in b_i
                        ],
                        axis=0,
                    )
                    x = _to_norm_tensor(clips, device, ch_first_vid=(backbone_name == "videomaev2"))
                    y = torch.from_numpy(labels[b_i].astype(np.float32)).to(device)
                    opt.zero_grad()
                    if device.type == "mps":
                        with torch.autocast(device_type="mps", dtype=torch.float16):
                            logits = model(x)
                            loss = crit(logits.float(), y)
                    else:
                        logits = model(x)
                        loss = crit(logits, y)
                    loss.backward()
                    opt.step()

            model.eval()
            vp = []
            with torch.no_grad():
                for s in range(0, len(va_idx), batch_size):
                    b_i = va_idx[s : s + batch_size]
                    clips = np.stack([_load_jpegs_clip(jpeg_dir / f"{video_ids[idx]}.npz") for idx in b_i], axis=0)
                    x = _to_norm_tensor(clips, device, ch_first_vid=(backbone_name == "videomaev2"))
                    if device.type == "mps":
                        with torch.autocast(device_type="mps", dtype=torch.float16):
                            p = torch.sigmoid(model(x)).float().cpu().numpy()
                    else:
                        p = torch.sigmoid(model(x)).cpu().numpy()
                    vp.append(p)
            vp_arr = np.concatenate(vp)
            oof_probs[va_idx] = vp_arr
            fold_aucs.append(float(roc_auc_score(labels[va_idx], vp_arr)))
            fold_bas.append(float(balanced_accuracy_score(labels[va_idx], (vp_arr >= 0.5).astype(int))))
            del model
            if device.type == "mps":
                torch.mps.empty_cache()

        valid = ~np.isnan(oof_probs)
        results[mode] = {
            "inner_auc": round(float(roc_auc_score(labels[valid], oof_probs[valid])), 4),
            "inner_bal_acc": round(float(balanced_accuracy_score(labels[valid], (oof_probs[valid] >= 0.5).astype(int))), 4),
            "fold_auc_mean": round(float(np.mean(fold_aucs)), 4),
            "fold_auc_sd": round(float(np.std(fold_aucs)), 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        print(f"  [Inner Mode {backbone_name}/{mode}] AUC={results[mode]['inner_auc']} | BalAcc={results[mode]['inner_bal_acc']} ({results[mode]['elapsed_s']}s)")
    return results
