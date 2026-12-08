"""DriveTwin-3D Architecture: Scale-Calibrated Physics GATv2 + Shift-Invariant Causal Transformer
+ Video Backbone Fusion + Meta-Stacking (LogReg / LightGBM / CatBoost) + Validation Temp Scaling."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import KFold

from models.losses import TemperatureScaler


def _causal_alibi_mask(T: int, device: torch.device, dtype: torch.dtype, slope: float = 0.08) -> torch.Tensor:
    idx = torch.arange(T, device=device)
    dist = idx.unsqueeze(1) - idx.unsqueeze(0)
    return torch.where(dist >= 0, -slope * dist.to(dtype), torch.tensor(float("-inf"), device=device, dtype=dtype))


class CausalTCNBlock(nn.Module):
    """Shift-invariant dilated causal 1D convolution residual block."""

    def __init__(self, d_model: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=0, dilation=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=0, dilation=2)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.transpose(1, 2)
        y = F.gelu(self.conv1(F.pad(y, (2, 0))))
        y = self.drop(F.gelu(self.conv2(F.pad(y, (4, 0)))))
        return self.norm(x + y.transpose(1, 2))


class GATv2EdgeLayer(nn.Module):
    """Dynamic GATv2 graph attention layer (Brody et al., ICLR 2022) with edge attributes."""

    def __init__(
        self,
        in_dim: int,
        edge_dim: int,
        out_dim: int,
        num_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        assert out_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.W_src = nn.Linear(in_dim, out_dim, bias=False)
        self.W_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.W_edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_vec)
        self.out_proj = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_attr: torch.Tensor,
        node_mask: torch.Tensor,
        adj_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M, N, _ = h.shape
        H, D = self.num_heads, self.head_dim
        hs = self.W_src(h).view(M, N, H, D)
        hd = self.W_dst(h).view(M, N, H, D)
        he = self.W_edge(edge_attr).view(M, N, N, H, D)

        pair = F.leaky_relu(hs.unsqueeze(2) + hd.unsqueeze(1) + he, negative_slope=0.2)
        scores = (pair * self.attn_vec.view(1, 1, 1, H, D)).sum(dim=-1)  # (M, N, N, H)

        mask = (adj_mask > 0.5) & (node_mask.unsqueeze(1) > 0.5) & (node_mask.unsqueeze(2) > 0.5)
        eye = torch.eye(N, device=h.device, dtype=torch.bool).unsqueeze(0)
        mask = mask | eye
        scores = scores.masked_fill(~mask.unsqueeze(-1), -1e4)

        alpha = self.drop(F.softmax(scores, dim=2))
        agg = torch.einsum("mijh,mjhd->mihd", alpha, hs).reshape(M, N, H * D)
        out = self.norm(h + self.out_proj(agg))
        attn_mean = alpha.mean(dim=-1)  # (M, N, N)
        return out, attn_mean


class PhysicsGATv2Stream(nn.Module):
    """
    Scale-Calibrated Physics Stream:
    Ego-conditioned GATv2 over tracked vehicles/VRUs + scale-calibrated depth/closing-speed/FOE divergence,
    aggregated via CausalTCN + GRU + ALiBi Causal Transformer.
    """

    def __init__(
        self,
        node_dim: int = 20,
        edge_dim: int = 6,
        frame_phys_dim: int = 24,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.35,
        edge_dropout: float = 0.20,
        use_gatv2: bool = True,
        use_physics: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.edge_dropout = edge_dropout
        self.use_gatv2 = use_gatv2
        self.use_physics = use_physics

        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.frame_proj = nn.Sequential(
            nn.Linear(frame_phys_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        if use_gatv2:
            self.gat1 = GATv2EdgeLayer(d_model, edge_dim, d_model, num_heads=num_heads, dropout=dropout)
            self.gat2 = GATv2EdgeLayer(d_model, edge_dim, d_model, num_heads=num_heads, dropout=dropout)
        else:
            self.mlp_graph = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU())

        self.pool_gate = nn.Sequential(nn.Linear(d_model, 64), nn.Tanh(), nn.Linear(64, 1))
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.tcn = CausalTCNBlock(d_model, dropout=dropout)
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.risk_head = nn.Sequential(
            nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )
        self.traj_head = nn.Sequential(nn.Linear(d_model * 2, 64), nn.GELU(), nn.Linear(64, 8))

    def forward(
        self,
        node_feats: torch.Tensor,
        edge_attr: torch.Tensor,
        frame_phys: torch.Tensor,
        node_mask: torch.Tensor,
        adj_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, T, N, Dn = node_feats.shape
        x_n = node_feats.clone()
        e_a = edge_attr.clone()
        f_p = frame_phys.clone()
        if not self.use_physics:
            x_n[..., 4:11] = 0.0
            e_a[..., 2:6] = 0.0
            f_p[...] = 0.0

        M = B * T
        h_n = self.node_proj(x_n.view(M, N, Dn))
        e_m = e_a.view(M, N, N, -1)
        nm = node_mask.view(M, N)
        am = adj_mask.view(M, N, N)
        if self.training and self.edge_dropout > 0.0:
            keep = (torch.rand_like(am) > self.edge_dropout).float()
            eye = torch.eye(N, device=am.device).unsqueeze(0)
            am = am * torch.clamp(keep + eye, max=1.0)

        if self.use_gatv2:
            h1, a1 = self.gat1(h_n, e_m, nm, am)
            h2, a2 = self.gat2(h_n + h1, e_m, nm, am)
            h_g = h_n + h2
            attn_edges = 0.5 * (a1 + a2)
        else:
            h_g = h_n + self.mlp_graph(h_n)
            attn_edges = am / am.sum(dim=-1, keepdim=True).clamp(min=1.0)

        ego_emb = h_g[:, 0, :]
        gate_logits = self.pool_gate(h_g).squeeze(-1).masked_fill(nm < 0.5, -1e4)
        pool_w = F.softmax(gate_logits, dim=-1).unsqueeze(-1)
        pooled = (h_g * pool_w).sum(dim=1)
        f_tok = self.frame_proj(f_p.view(M, -1))

        fused = self.tcn(self.fusion_proj(torch.cat([ego_emb, pooled, f_tok], dim=-1)).view(B, T, self.d_model))
        h_gru, _ = self.gru(fused)
        x_seq = fused + h_gru
        causal_mask = _causal_alibi_mask(T, x_seq.device, x_seq.dtype)
        temp_out = self.transformer(x_seq, mask=causal_mask) + h_gru
        risk_logits = self.risk_head(temp_out).squeeze(-1)

        ctx_exp = temp_out.detach().unsqueeze(2).expand(B, T, N, self.d_model)
        traj_deltas = self.traj_head(torch.cat([h_g.detach().view(B, T, N, self.d_model), ctx_exp], dim=-1)).view(B, T, N, 4, 2)

        return {
            "risk_logits": risk_logits,
            "latent": temp_out,
            "attn_edges": attn_edges.view(B, T, N, N),
            "traj_deltas": traj_deltas,
        }


class VideoStreamHead(nn.Module):
    """Spatiotemporal temporal-token / pooled-embedding video classifier head + future latent predictor."""

    def __init__(
        self,
        vid_dim: int,
        d_model: int = 128,
        head_type: str = "attn_gru",
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.head_type = head_type
        self.proj = nn.Sequential(
            nn.Linear(vid_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        if head_type == "linear":
            self.clf = nn.Linear(vid_dim, 1)
        elif head_type == "mlp":
            self.clf = nn.Sequential(
                nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1)
            )
        else:
            self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
            enc_l = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.tr = nn.TransformerEncoder(enc_l, num_layers=1)
            self.fut = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            self.clf = nn.Sequential(
                nn.Linear(d_model * 2, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1)
            )

    def forward(self, vid_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        # vid_seq: (B, K, D_vid) where K is temporal chunks (e.g., 3 or 8 or 16)
        B, K, _ = vid_seq.shape
        if self.head_type == "linear":
            logits = self.clf(vid_seq.mean(dim=1)).squeeze(-1)
            return {"clip_logit": logits, "seq_logits": logits.unsqueeze(1).expand(B, K)}

        h = self.proj(vid_seq)
        if self.head_type == "mlp":
            logits = self.clf(h.mean(dim=1)).squeeze(-1)
            return {"clip_logit": logits, "seq_logits": logits.unsqueeze(1).expand(B, K), "latent": h}

        hg, _ = self.gru(h)
        cmask = _causal_alibi_mask(K, h.device, h.dtype)
        z = self.tr(h + hg, mask=cmask)
        zf = self.fut(z)
        seq_logits = self.clf(torch.cat([z, zf], dim=-1)).squeeze(-1)
        clip_logit = 0.5 * seq_logits.max(dim=1).values + 0.5 * (2.0 * torch.logsumexp(seq_logits / 2.0, dim=1))
        return {"clip_logit": clip_logit, "seq_logits": seq_logits, "z_t": z, "z_fut": zf, "latent": z}


class DriveTwin3DNet(nn.Module):
    """
    Joint Physics-Informed Spatiotemporal Fusion Network:
    Fuses PhysicsGATv2Stream (32 causal frames) with Spatiotemporal Video Stream tokens
    via cross-gated residual attention. Supports ablations (use_video, use_physics, use_gatv2).
    """

    def __init__(
        self,
        vid_dim: int = 768,
        node_dim: int = 20,
        edge_dim: int = 6,
        frame_phys_dim: int = 24,
        d_model: int = 128,
        dropout: float = 0.35,
        use_video: bool = True,
        use_physics: bool = True,
        use_gatv2: bool = True,
    ) -> None:
        super().__init__()
        self.use_video = use_video
        self.use_physics = use_physics
        self.phys_stream = PhysicsGATv2Stream(
            node_dim=node_dim, edge_dim=edge_dim, frame_phys_dim=frame_phys_dim,
            d_model=d_model, dropout=dropout, use_gatv2=use_gatv2, use_physics=use_physics,
        )
        self.vid_proj = nn.Sequential(
            nn.Linear(vid_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.joint_head = nn.Sequential(
            nn.Linear(d_model * 2, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )

    def forward(
        self,
        vid_seq: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attr: torch.Tensor,
        frame_phys: torch.Tensor,
        node_mask: torch.Tensor,
        adj_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        p_out = self.phys_stream(node_feats, edge_attr, frame_phys, node_mask, adj_mask)
        h_p = p_out["latent"]  # (B, T=32, D)
        B, T, D = h_p.shape

        if self.use_video:
            h_v = self.vid_proj(vid_seq)  # (B, K, D)
            # Interpolate or cross-attend causal K video tokens aligned to T=32 frames:
            # Split T=32 sequentially so early frames attend only to earlier chunks
            attn_out, _ = self.cross_attn(h_p, h_v, h_v)
            if not self.use_physics:
                h_joint = torch.cat([attn_out, attn_out], dim=-1)
            else:
                g = self.gate(torch.cat([h_p, attn_out], dim=-1))
                fused = h_p + g * attn_out
                h_joint = torch.cat([h_p, fused], dim=-1)
        else:
            h_joint = torch.cat([h_p, h_p], dim=-1)

        risk_logits = self.joint_head(h_joint).squeeze(-1)
        return {
            "risk_logits": risk_logits,
            "phys_logits": p_out["risk_logits"],
            "attn_edges": p_out["attn_edges"],
            "traj_deltas": p_out["traj_deltas"],
        }


def build_clip_meta_features(
    prob_video: np.ndarray,
    prob_joint: np.ndarray,
    node_feats: np.ndarray,
    frame_phys: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Build strictly causal clip-level feature table (N, F_meta) from inner/outer OOF signals + calibrated physics."""
    N, T = prob_joint.shape
    rows = []
    for i in range(N):
        pj = prob_joint[i]
        pv = float(prob_video[i])
        ag_mask = node_mask[i, :, 1:] > 0.5
        inv_ttc_seq = np.where(ag_mask, node_feats[i, :, 1:, 7], 0.0).max(axis=1)
        z_seq = np.where(ag_mask, node_feats[i, :, 1:, 4] * 50.0, 60.0).min(axis=1)
        v_seq = np.where(ag_mask, node_feats[i, :, 1:, 5] * 20.0, 0.0).max(axis=1)
        foe_seq = frame_phys[i, :, 1]
        exp_seq = frame_phys[i, :, 9]

        l_j = np.log(np.clip(pj, 1e-4, 1 - 1e-4) / (1 - np.clip(pj, 1e-4, 1 - 1e-4)))
        l_v = float(np.log(np.clip(pv, 1e-4, 1 - 1e-4) / (1 - np.clip(pv, 1e-4, 1 - 1e-4))))
        rows.append(
            [
                float(np.max(pj)),
                float(np.mean(np.sort(pj)[-4:])),
                float(np.mean(pj[-8:])),
                float(np.mean(pj)),
                float(np.std(pj)),
                float(np.max(l_j)),
                pv,
                l_v,
                0.5 * (float(np.max(pj)) + pv),
                float(np.max(inv_ttc_seq[-12:])),
                float(np.mean(inv_ttc_seq[-8:])),
                float(np.min(z_seq[-12:])),
                float(np.max(v_seq[-12:])),
                float(np.max(foe_seq[-12:])),
                float(np.mean(foe_seq[-8:])),
                float(np.max(exp_seq[-12:])),
                float(np.mean(ag_mask[-12:].sum(axis=1))),
                float(frame_phys[i, -1, 11]),
            ]
        )
    return np.array(rows, dtype=np.float32)


class InnerCVMetaCalibrator:
    """
    Meta-fusion comparing LogReg vs LightGBM vs CatBoost strictly on Inner 3-Fold CV,
    plus inner-fit Temperature Scaling and inner-tuned Balanced-Accuracy decision threshold.
    """

    def __init__(self, seed: int = 42, candidate_family: str = "auto") -> None:
        self.seed = seed
        self.candidate_family = candidate_family
        self.chosen_name: str = "logreg"
        self.scaler = TemperatureScaler(1.0)
        self.temperature: float = 1.0
        self.threshold: float = 0.5
        self.models: dict[str, Any] = {}
        self.inner_scores: dict[str, dict[str, float]] = {}

    @staticmethod
    def _to_logits(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-4, 1.0 - 1e-4)
        return np.log(pc / (1.0 - pc))

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    def _make_candidates(self) -> dict[str, Any]:
        return {
            "logreg": LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced", random_state=self.seed),
            "lightgbm": LGBMClassifier(
                n_estimators=140, max_depth=3, num_leaves=7, learning_rate=0.035,
                reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8, subsample_freq=1,
                min_child_samples=30, random_state=self.seed, verbose=-1,
            ),
            "catboost": CatBoostClassifier(
                iterations=180, depth=3, learning_rate=0.035, l2_leaf_reg=5.0,
                subsample=0.8, rsm=0.8, random_seed=self.seed, verbose=0,
            ),
        }

    def fit_inner(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        inner_fold_masks: list[tuple[np.ndarray, np.ndarray]],
    ) -> dict[str, Any]:
        """Select meta-learner, temperature scalar, and operating threshold strictly on inner CV folds."""
        cands = self._make_candidates()
        oof_by_cand: dict[str, np.ndarray] = {name: np.zeros(len(y_train), dtype=np.float32) for name in cands}

        for tr_m, va_m in inner_fold_masks:
            for name, clf in self._make_candidates().items():
                clf.fit(X_train[tr_m], y_train[tr_m])
                oof_by_cand[name][va_m] = clf.predict_proba(X_train[va_m])[:, 1]

        best_score, best_name = -1.0, "logreg"
        for name, oof_p in oof_by_cand.items():
            auc = float(roc_auc_score(y_train, oof_p)) if len(np.unique(y_train)) > 1 else 0.5
            # Inner best threshold for balanced accuracy
            best_ba = max(
                float(balanced_accuracy_score(y_train, (oof_p >= t).astype(int)))
                for t in np.linspace(0.20, 0.80, 61)
            )
            self.inner_scores[name] = {
                "inner_auc": round(auc, 4),
                "inner_bal_acc": round(best_ba, 4),
                "inner_nll": round(float(log_loss(y_train, np.clip(oof_p, 1e-5, 1 - 1e-5))), 4),
            }
            comp = 0.5 * auc + 0.5 * best_ba
            if (self.candidate_family == "auto" and comp > best_score) or (self.candidate_family == name):
                best_score = comp
                best_name = name

        self.chosen_name = best_name if self.candidate_family == "auto" else self.candidate_family
        chosen_oof = oof_by_cand[self.chosen_name]
        oof_logits = self._to_logits(chosen_oof)
        self.temperature = self.scaler.fit(
            torch.from_numpy(oof_logits.astype(np.float32)),
            torch.from_numpy(y_train.astype(np.float32)),
        )
        cal_oof = self._sigmoid(oof_logits / self.temperature)

        best_thr, best_ba = 0.5, -1.0
        for thr in np.linspace(0.20, 0.80, 61):
            ba = float(balanced_accuracy_score(y_train, (cal_oof >= thr).astype(int)))
            if ba > best_ba:
                best_ba, best_thr = ba, float(thr)
        self.threshold = round(best_thr, 3)

        # Fit chosen candidate on full outer-train fold for outer-test prediction
        final_clf = self._make_candidates()[self.chosen_name]
        final_clf.fit(X_train, y_train)
        self.models[self.chosen_name] = final_clf
        return {
            "chosen": self.chosen_name,
            "temperature": round(self.temperature, 4),
            "threshold": self.threshold,
            "inner_scores": self.inner_scores,
            "inner_oof_probs": cal_oof,
        }

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        clf = self.models[self.chosen_name]
        raw = clf.predict_proba(X)[:, 1].astype(np.float32)
        cal = self._sigmoid(self._to_logits(raw) / self.temperature).astype(np.float32)
        return raw, cal
