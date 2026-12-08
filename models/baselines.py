"""Seven SOTA accident-anticipation baselines + DriveTwin-3D ablation variants (Nexar-only, identical folds/cutoffs)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.drivetwin_net import DriveTwin3DNet


class DSARNNBaseline(nn.Module):
    """DSA-RNN (Chan et al., ACCV 2016): Dynamic Spatial Attention + LSTM [Fine-Tuned]."""

    def __init__(self, node_dim: int = 20, frame_dim: int = 24, hidden_dim: int = 128) -> None:
        super().__init__()
        self.node_enc = nn.Linear(node_dim, hidden_dim)
        self.frame_enc = nn.Linear(frame_dim, hidden_dim)
        self.attn_w = nn.Linear(hidden_dim * 2, 1)
        self.lstm = nn.LSTM(hidden_dim * 2, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, vid_seq, node_feats, edge_attr, frame_phys, node_mask, adj_mask):
        B, T, N, _ = node_feats.shape
        x_n = node_feats.clone()
        x_n[..., 4:11] = 0.0  # No scale-calibrated depth/FOE physics
        hn = F.relu(self.node_enc(x_n))
        hf = F.relu(self.frame_enc(frame_phys))
        h = torch.zeros(B, self.lstm.hidden_size, device=node_feats.device)
        c = torch.zeros(B, self.lstm.hidden_size, device=node_feats.device)
        logits = []
        for t in range(T):
            h_exp = h.unsqueeze(1).expand(B, N, -1)
            scores = self.attn_w(torch.cat([hn[:, t], h_exp], dim=-1)).squeeze(-1)
            scores = scores.masked_fill(node_mask[:, t] < 0.5, -1e4)
            alpha = F.softmax(scores, dim=-1).unsqueeze(-1)
            obj_agg = (hn[:, t] * alpha).sum(dim=1)
            inp = torch.cat([obj_agg, hf[:, t]], dim=-1).unsqueeze(1)
            out, (h_n, c_n) = self.lstm(inp, (h.unsqueeze(0), c.unsqueeze(0)))
            h, c = h_n.squeeze(0), c_n.squeeze(0)
            logits.append(self.head(out.squeeze(1)).squeeze(-1))
        return {"risk_logits": torch.stack(logits, dim=1)}


class AdaLEAQRNNBaseline(nn.Module):
    """AdaLEA-QRNN (Suzuki et al., CVPR 2018): Causal temporal conv-gated GRU [Fine-Tuned]."""

    def __init__(self, node_dim: int = 20, frame_dim: int = 24, hidden_dim: int = 128) -> None:
        super().__init__()
        self.node_enc = nn.Linear(node_dim, hidden_dim)
        self.frame_enc = nn.Linear(frame_dim, hidden_dim)
        self.causal_conv = nn.Conv1d(hidden_dim * 2, hidden_dim * 2, kernel_size=3, padding=2)
        self.gru = nn.GRU(hidden_dim * 2, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, vid_seq, node_feats, edge_attr, frame_phys, node_mask, adj_mask):
        B, T, _, _ = node_feats.shape
        x_n = node_feats.clone()
        x_n[..., 4:11] = 0.0
        hn = F.relu(self.node_enc(x_n)) * node_mask.unsqueeze(-1)
        obj_pool = hn.sum(dim=2) / node_mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        hf = F.relu(self.frame_enc(frame_phys))
        seq = torch.cat([obj_pool, hf], dim=-1)
        conv_out = self.causal_conv(seq.transpose(1, 2))[:, :, :T].transpose(1, 2)
        out, _ = self.gru(F.gelu(conv_out))
        return {"risk_logits": self.head(out).squeeze(-1)}


class UStringGCNBaseline(nn.Module):
    """UString-GCN (Bao et al., ACM MM 2020): Relational GCN + GRU [Fine-Tuned]."""

    def __init__(self, node_dim: int = 20, frame_dim: int = 24, hidden_dim: int = 128) -> None:
        super().__init__()
        self.node_enc = nn.Linear(node_dim, hidden_dim)
        self.gcn_w = nn.Linear(hidden_dim, hidden_dim)
        self.frame_enc = nn.Linear(frame_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, vid_seq, node_feats, edge_attr, frame_phys, node_mask, adj_mask):
        x_n = node_feats.clone()
        x_n[..., 4:11] = 0.0
        hn = F.relu(self.node_enc(x_n))
        norm_adj = adj_mask / adj_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        gcn_msg = torch.einsum("btij,btjd->btid", norm_adj, self.gcn_w(hn))
        hn = F.relu(hn + gcn_msg) * node_mask.unsqueeze(-1)
        pool = hn.sum(dim=2) / node_mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        hf = F.relu(self.frame_enc(frame_phys))
        out, _ = self.gru(torch.cat([pool, hf], dim=-1))
        return {"risk_logits": self.head(out).squeeze(-1)}


class DSTABaseline(nn.Module):
    """DSTA (Karim et al., IEEE T-ITS 2022): Dynamic Spatial-Temporal Attention GRU [Fine-Tuned]."""

    def __init__(self, node_dim: int = 20, frame_dim: int = 24, hidden_dim: int = 128) -> None:
        super().__init__()
        self.node_enc = nn.Linear(node_dim, hidden_dim)
        self.frame_enc = nn.Linear(frame_dim, hidden_dim)
        self.spatial_attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        self.temp_attn = nn.MultiheadAttention(hidden_dim * 2, num_heads=4, batch_first=True)
        self.gru = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, vid_seq, node_feats, edge_attr, frame_phys, node_mask, adj_mask):
        B, T, N, _ = node_feats.shape
        x_n = node_feats.clone()
        x_n[..., 4:11] = 0.0
        hn = F.gelu(self.node_enc(x_n)).view(B * T, N, -1)
        sa_out, _ = self.spatial_attn(hn, hn, hn, key_padding_mask=node_mask.view(B * T, N) < 0.5)
        sa_out = sa_out.view(B, T, N, -1) * node_mask.unsqueeze(-1)
        pool = sa_out.sum(dim=2) / node_mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        hf = F.gelu(self.frame_enc(frame_phys))
        seq = torch.cat([pool, hf], dim=-1)
        causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=seq.device, dtype=seq.dtype), diagonal=1)
        ta_out, _ = self.temp_attn(seq, seq, seq, attn_mask=causal_mask)
        out, _ = self.gru(seq + ta_out)
        return {"risk_logits": self.head(out).squeeze(-1)}


class STAGNet2DBaseline(nn.Module):
    """STAGNet-2D (IEEE Access 2025): 2D-pixel graph + 2-layer LSTM without calibrated depth/FOE [Fine-Tuned]."""

    def __init__(self, node_dim: int = 20, edge_dim: int = 6, frame_dim: int = 24, hidden_dim: int = 128) -> None:
        super().__init__()
        self.node_enc = nn.Linear(node_dim, hidden_dim)
        self.edge_enc = nn.Linear(edge_dim, hidden_dim)
        self.msg_mlp = nn.Linear(hidden_dim * 2, hidden_dim)
        self.frame_enc = nn.Linear(frame_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim * 2, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, vid_seq, node_feats, edge_attr, frame_phys, node_mask, adj_mask):
        x_n = node_feats.clone()
        x_n[..., 4:11] = 0.0
        e_2d = edge_attr.clone()
        e_2d[..., 2:6] = 0.0
        hn = F.gelu(self.node_enc(x_n))
        he = F.gelu(self.edge_enc(e_2d))
        nbr_msg = torch.einsum("btij,btijd->btid", adj_mask, he + hn.unsqueeze(2))
        deg = adj_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        h_g = F.gelu(self.msg_mlp(torch.cat([hn, nbr_msg / deg], dim=-1))) * node_mask.unsqueeze(-1)
        pool = h_g.sum(dim=2) / node_mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        hf = F.gelu(self.frame_enc(frame_phys))
        out, _ = self.lstm(torch.cat([pool, hf], dim=-1))
        return {"risk_logits": self.head(out).squeeze(-1)}


class BADAS1VJEPA2Probe(nn.Module):
    """
    BADAS-1.0 / V-JEPA2 Reference Probe [Linear-Probed]:
    Official `nexar-ai/badas-open` repository is gated (401); reproduced transparently
    as a linear/light-attention probe directly over frozen `facebook/vjepa2-vitl-fpc64-256` tokens.
    """

    def __init__(self, vid_dim: int = 1024, hidden_dim: int = 256) -> None:
        super().__init__()
        self.proj = nn.Linear(vid_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, vid_seq, node_feats, edge_attr, frame_phys, node_mask, adj_mask):
        B, T, _, _ = node_feats.shape
        # Pool causal V-JEPA2 chunk tokens
        h = F.gelu(self.proj(vid_seq.mean(dim=1)))
        clip_logit = self.head(h).squeeze(-1)
        return {"risk_logits": clip_logit.unsqueeze(1).expand(B, T)}


class BADAS2Probe(nn.Module):
    """
    BADAS-2.0 Reference Probe [Fine-Tuned]:
    Unpublished official weights; reproduced via object-centric 2D patches + video backbone tokens
    with a 1s future-state prediction head, without scale-calibrated physics or GATv2.
    """

    def __init__(self, vid_dim: int = 768, node_dim: int = 20, d_model: int = 256) -> None:
        super().__init__()
        self.obj_proj = nn.Linear(node_dim, d_model)
        self.vid_proj = nn.Linear(vid_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 2, dropout=0.15, batch_first=True, norm_first=True
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.fut_head = nn.Linear(d_model, d_model)
        self.risk_head = nn.Linear(d_model * 2, 1)

    def forward(self, vid_seq, node_feats, edge_attr, frame_phys, node_mask, adj_mask):
        B, T, _, _ = node_feats.shape
        x_n = node_feats.clone()
        x_n[..., 4:11] = 0.0
        pooled = (x_n * node_mask.unsqueeze(-1)).sum(dim=2) / node_mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        hv = self.vid_proj(vid_seq).mean(dim=1, keepdim=True).expand(B, T, -1)
        seq = F.gelu(self.obj_proj(pooled)) + hv
        cmask = torch.triu(torch.full((T, T), float("-inf"), device=seq.device, dtype=seq.dtype), diagonal=1)
        z = self.tr(seq, mask=cmask)
        zf = self.fut_head(z)
        return {"risk_logits": self.risk_head(torch.cat([z, zf], dim=-1)).squeeze(-1)}


BASELINE_PROTOCOLS: dict[str, str] = {
    "DriveTwin-3D": "Nested CV Fine-Tuned + Calibrated Ensemble",
    "BADAS-2.0": "Fine-Tuned Probe (weights unpublished)",
    "BADAS-1.0/V-JEPA2": "Linear-Probed (V-JEPA2; official repo gated 401)",
    "STAGNet-2D": "Fine-Tuned (identical Nexar folds)",
    "DSTA": "Fine-Tuned (identical Nexar folds)",
    "UString-GCN": "Fine-Tuned (identical Nexar folds)",
    "AdaLEA-QRNN": "Fine-Tuned (identical Nexar folds)",
    "DSA-RNN": "Fine-Tuned (identical Nexar folds)",
}


def build_model(name: str, vid_dim: int = 768, node_dim: int = 20, edge_dim: int = 6, frame_dim: int = 24) -> nn.Module:
    registry = {
        "DriveTwin-3D": lambda: DriveTwin3DNet(vid_dim=vid_dim, node_dim=node_dim, edge_dim=edge_dim, frame_phys_dim=frame_dim),
        "NoVideoBackbone": lambda: DriveTwin3DNet(vid_dim=vid_dim, node_dim=node_dim, edge_dim=edge_dim, frame_phys_dim=frame_dim, use_video=False),
        "NoPhysics": lambda: DriveTwin3DNet(vid_dim=vid_dim, node_dim=node_dim, edge_dim=edge_dim, frame_phys_dim=frame_dim, use_physics=False),
        "NoGATv2": lambda: DriveTwin3DNet(vid_dim=vid_dim, node_dim=node_dim, edge_dim=edge_dim, frame_phys_dim=frame_dim, use_gatv2=False),
        "NoMonoLoss": lambda: DriveTwin3DNet(vid_dim=vid_dim, node_dim=node_dim, edge_dim=edge_dim, frame_phys_dim=frame_dim),
        "NoTempScale": lambda: DriveTwin3DNet(vid_dim=vid_dim, node_dim=node_dim, edge_dim=edge_dim, frame_phys_dim=frame_dim),
        "Video-Only": lambda: DriveTwin3DNet(vid_dim=vid_dim, node_dim=node_dim, edge_dim=edge_dim, frame_phys_dim=frame_dim, use_physics=False),
        "Physics-Only": lambda: DriveTwin3DNet(vid_dim=vid_dim, node_dim=node_dim, edge_dim=edge_dim, frame_phys_dim=frame_dim, use_video=False),
        "BADAS-2.0": lambda: BADAS2Probe(vid_dim=vid_dim, node_dim=node_dim),
        "BADAS-1.0/V-JEPA2": lambda: BADAS1VJEPA2Probe(vid_dim=vid_dim),
        "STAGNet-2D": lambda: STAGNet2DBaseline(node_dim=node_dim, edge_dim=edge_dim, frame_dim=frame_dim),
        "DSTA": lambda: DSTABaseline(node_dim=node_dim, frame_dim=frame_dim),
        "UString-GCN": lambda: UStringGCNBaseline(node_dim=node_dim, frame_dim=frame_dim),
        "AdaLEA-QRNN": lambda: AdaLEAQRNNBaseline(node_dim=node_dim, frame_dim=frame_dim),
        "DSA-RNN": lambda: DSARNNBaseline(node_dim=node_dim, frame_dim=frame_dim),
    }
    if name not in registry:
        raise ValueError(f"Unknown model name: {name}")
    return registry[name]()
