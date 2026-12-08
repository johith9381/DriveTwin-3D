"""Spatiotemporal video backbone extractor (VideoMAEv2, TimeSformer, V-JEPA2) at 224 & 336 across 32 causal frames."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, TimesformerModel, VJEPA2Model

from data_pipeline.causal_sampler import decode_causal_frames

BACKBONE_IDS = {
    "videomaev2": "OpenGVLab/VideoMAEv2-Base",
    "timesformer": "facebook/timesformer-base-finetuned-k400",
    "vjepa2": "facebook/vjepa2-vitl-fpc64-256",
}


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _patch_videomaev2_size(model: torch.nn.Module, size: int) -> torch.nn.Module:
    if size == 224:
        return model
    inner = getattr(model, "model", model)
    pe = inner.pos_embed  # (1, t_tok*14*14, 768)
    gs_old = 14
    gs_new = size // 16
    t_tok = pe.shape[1] // (gs_old * gs_old)
    pe_sp = pe.view(1, t_tok, gs_old, gs_old, -1).permute(0, 1, 4, 2, 3).reshape(t_tok, -1, gs_old, gs_old)
    pe_new = F.interpolate(pe_sp.float(), size=(gs_new, gs_new), mode="bicubic", align_corners=False).to(pe.dtype)
    inner.pos_embed = torch.nn.Parameter(
        pe_new.reshape(1, t_tok, -1, gs_new * gs_new).permute(0, 1, 3, 2).reshape(1, t_tok * gs_new * gs_new, -1)
    )
    inner.patch_embed.img_size = (size, size)
    return model


def _frames_to_tensor(frames_list: list[np.ndarray], size: int, device: torch.device, channel_first_vid: bool = False) -> torch.Tensor:
    arr = np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in frames_list], axis=0)  # (T, H, W, 3)
    t = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    t = (t - mean) / std
    if channel_first_vid:
        return t.permute(1, 0, 2, 3)  # (C, T, H, W)
    return t  # (T, C, H, W)


def load_backbone(backbone_name: str, size: int, device: torch.device) -> torch.nn.Module:
    mid = BACKBONE_IDS[backbone_name]
    if backbone_name == "videomaev2":
        m = AutoModel.from_pretrained(mid, trust_remote_code=True)
        m = _patch_videomaev2_size(m, size)
    elif backbone_name == "timesformer":
        m = TimesformerModel.from_pretrained(mid)
    elif backbone_name == "vjepa2":
        m = VJEPA2Model.from_pretrained(mid)
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")
    return m.to(device).half().eval()


@torch.inference_mode()
def extract_backbone_cache(
    backbone_name: str,
    size: int,
    horizon_ms: int,
    manifest_path: Path = Path("data/nexar_manifest.csv"),
    cache_dir: Path = Path("data/cache"),
    batch_size: int = 4,
    save_saliency: bool = False,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"vid_{backbone_name}_{size}_{horizon_ms}ms.npz"
    if out_path.exists():
        print(f"Cache already exists: {out_path}")
        return out_path

    df = pd.read_csv(manifest_path)
    device = get_device()
    model = load_backbone(backbone_name, size, device)

    part_dir = cache_dir / f"vid_partial_{backbone_name}_{size}_{horizon_ms}ms"
    part_dir.mkdir(parents=True, exist_ok=True)
    sal_dir = cache_dir / f"saliency_{backbone_name}_{horizon_ms}ms"
    if save_saliency:
        sal_dir.mkdir(parents=True, exist_ok=True)

    # Extract 3 causal 16-frame chunks covering the 32-frame 2x-dense sequence: [0..15], [8..23], [16..31]
    # For V-JEPA2 @ 336 (O(N^2) ViT-L), use 8 strided causal frames per chunk ([0..15:2], [8..23:2], [16..31:2]) to stay tractable on MPS
    chunk_slices = [slice(0, 16), slice(8, 24), slice(16, 32)]
    stride = 2 if (backbone_name == "vjepa2" and size == 336) else 1
    if backbone_name == "vjepa2":
        bs = 1 if size == 336 else 2
    else:
        bs = 4 if size == 336 else 8
    jpeg_cache = cache_dir / "clip_jpegs_500ms"

    pending_rows = []
    for _, row in df.iterrows():
        vid = str(row["video_id"])
        if not (part_dir / f"{vid}.npz").exists():
            pending_rows.append(row)

    def _load_clip_frames(row: pd.Series) -> list[np.ndarray]:
        vid = str(row["video_id"])
        jp = jpeg_cache / f"{vid}.npz"
        if horizon_ms == 500 and size == 224 and jp.exists():
            z = np.load(jp, allow_pickle=True)
            out_f: list[np.ndarray] = []
            for raw_b in z["jpegs"]:
                arr = cv2.imdecode(np.frombuffer(raw_b, np.uint8), cv2.IMREAD_COLOR)
                out_f.append(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
            if len(out_f) == 32:
                return out_f
        frames, _, _, _ = decode_causal_frames(
            str(row["video_path"]), float(row["effective_event_time_s"]), horizon_ms, n_frames=32, target_size=(size, size)
        )
        return frames

    print(f"Extracting {backbone_name}@{size} ({horizon_ms}ms): {len(df) - len(pending_rows)} cached, {len(pending_rows)} remaining...")
    with ThreadPoolExecutor(max_workers=6) as pool:
        for s in range(0, len(pending_rows), bs):
            batch_rows = pending_rows[s : s + bs]
            decoded_batch = list(pool.map(_load_clip_frames, batch_rows))
            chunk_tensors: list[torch.Tensor] = []
            vids_b: list[str] = [str(r["video_id"]) for r in batch_rows]
            for frames in decoded_batch:
                for sl in chunk_slices:
                    sub = frames[sl][::stride]
                    t = _frames_to_tensor(sub, size, device, channel_first_vid=(backbone_name == "videomaev2"))
                    chunk_tensors.append(t)

            batch_in = torch.stack(chunk_tensors, dim=0).half()  # (B*3, ...)
            if backbone_name == "videomaev2":
                feats = model(batch_in)  # (B*3, 768)
                sal_maps = None
            elif backbone_name == "timesformer":
                out = model(pixel_values=batch_in).last_hidden_state  # (B*3, 1 + T*P, 768)
                feats = out[:, 0, :]
                if save_saliency:
                    patch_toks = out[:, 1:, :].float().norm(dim=-1)
                    n_t = 16 if stride == 1 else 8
                    n_hw = patch_toks.shape[1] // n_t
                    gs = int(round(n_hw ** 0.5))
                    sal_maps = patch_toks.view(len(batch_rows), 3, n_t, gs, gs)[:, -1, -4:].mean(dim=1).cpu().numpy()
                else:
                    sal_maps = None
            elif backbone_name == "vjepa2":
                out = model(pixel_values_videos=batch_in).last_hidden_state  # (B*3, N_tok, 1024)
                feats = out.mean(dim=1)
                sal_maps = None

            feats_np = feats.float().cpu().numpy().reshape(len(batch_rows), 3, -1)
            for bi, vid in enumerate(vids_b):
                np.savez_compressed(part_dir / f"{vid}.npz", feat=feats_np[bi])
                if save_saliency and sal_maps is not None:
                    np.save(sal_dir / f"{vid}.npy", sal_maps[bi])

            done_n = (len(df) - len(pending_rows)) + s + len(batch_rows)
            if done_n % 100 < bs or (s + len(batch_rows)) == len(pending_rows):
                print(f"  [{backbone_name}@{size} {horizon_ms}ms] {done_n}/{len(df)}", flush=True)
                if device.type == "mps":
                    torch.mps.empty_cache()

    all_feats = [np.load(part_dir / f"{row['video_id']}.npz", allow_pickle=False)["feat"] for _, row in df.iterrows()]
    np.savez_compressed(
        out_path,
        video_id=df["video_id"].astype(str).to_numpy(dtype=str),
        label=df["label"].to_numpy(dtype=np.int64),
        vid_feats=np.stack(all_feats).astype(np.float32),
    )
    print(f"Saved {out_path}: shape={np.stack(all_feats).shape}")
    return out_path


def extract_compact_clip_frames(
    manifest_path: Path = Path("data/nexar_manifest.csv"),
    out_dir: Path = Path("data/cache/clip_jpegs_500ms"),
    size: int = 224,
) -> None:
    """Save 32 causal 224x224 JPEG frames per video for fast zero-decode LoRA/FT, augmentations & TTA."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest_path)
    for idx, row in df.iterrows():
        vid = str(row["video_id"])
        dst = out_dir / f"{vid}.npz"
        if dst.exists():
            continue
        frames, ts, _, _ = decode_causal_frames(
            str(row["video_path"]), float(row["effective_event_time_s"]), 500, n_frames=32, target_size=(size, size)
        )
        encoded = []
        for fr in frames:
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            encoded.append(buf.tobytes() if ok else b"")
        np.savez(dst, jpegs=np.array(encoded, dtype=object), timestamps=ts)
        if (idx + 1) % 200 == 0 or (idx + 1) == len(df):
            print(f"  JPEG frames cached: {idx + 1}/{len(df)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, required=True, choices=["videomaev2", "timesformer", "vjepa2", "jpegs"])
    parser.add_argument("--size", type=int, default=224, choices=[224, 336])
    parser.add_argument("--horizon", type=int, default=500, choices=[500, 1000, 1500])
    parser.add_argument("--saliency", action="store_true")
    args = parser.parse_args()
    if args.backbone == "jpegs":
        extract_compact_clip_frames()
    else:
        extract_backbone_cache(args.backbone, args.size, args.horizon, save_saliency=args.saliency)


if __name__ == "__main__":
    main()
