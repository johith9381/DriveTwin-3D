"""Loss functions and post-hoc temperature scaling for DriveTwin-3D."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalBCELoss(nn.Module):
    """Binary Focal Loss (Lin et al., ICCV 2017) for imbalanced collision frames."""

    def __init__(self, alpha: float = 0.72, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal = alpha_t * ((1.0 - p_t).clamp(min=1e-6) ** self.gamma) * bce
        if mask is not None:
            focal = focal * mask
            return focal.sum() / mask.sum().clamp(min=1.0)
        return focal.mean() if self.reduction == "mean" else focal.sum()


class ProgressiveMonotonicRiskLoss(nn.Module):
    """
    Physics-informed progressive risk loss for accident anticipation:
    1. Focal BCE weighted by exponential time-to-accident ramp inside [t_alert, t_event).
    2. Monotonic rising hinge inside [t_alert, t_event) so risk rises smoothly toward impact.
    3. False-spike suppression on normal traffic frames (t < t_alert - margin or negative videos)
       penalizing risk probabilities > 0.15.
    """

    def __init__(
        self,
        alpha: float = 0.58,
        gamma: float = 2.0,
        mono_weight: float = 0.015,
        suppress_weight: float = 0.06,
        suppress_cap: float = 0.12,
        clip_weight: float = 0.42,
        rank_weight: float = 0.30,
        early_weight: float = 0.14,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.focal = FocalBCELoss(alpha=alpha, gamma=gamma, reduction="none")
        self.mono_weight = mono_weight
        self.suppress_weight = suppress_weight
        self.suppress_cap = suppress_cap
        self.clip_weight = clip_weight
        self.rank_weight = rank_weight
        self.early_weight = early_weight

    def forward(
        self,
        logits: torch.Tensor,
        frame_targets: torch.Tensor,
        time_to_event: torch.Tensor,
        in_alert_window: torch.Tensor,
        valid_mask: torch.Tensor,
        is_positive_clip: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            logits: (B, T) raw frame logits
            frame_targets: (B, T) binary/soft labels in [0, 1]
            time_to_event: (B, T) seconds remaining to event (large value for negatives)
            in_alert_window: (B, T) 1.0 when frame is in [t_alert, t_event)
            valid_mask: (B, T) 1.0 for valid causal frames
            is_positive_clip: (B,) 1.0 for collision clips, 0.0 for normal clips
        """
        probs = torch.sigmoid(logits)
        hard_targets = (frame_targets > 0.1).float()
        # Exponential temporal urgency weight (AdaLEA-inspired, clipped safely)
        urgency = torch.where(
            in_alert_window > 0.5,
            1.0 + 0.8 * torch.exp(-0.45 * time_to_event.clamp(min=0.0, max=6.0)),
            torch.ones_like(time_to_event),
        )
        bce = F.binary_cross_entropy_with_logits(logits, hard_targets, reduction="none")
        p_t = probs * hard_targets + (1.0 - probs) * (1.0 - hard_targets)
        alpha_t = self.alpha * hard_targets + (1.0 - self.alpha) * (1.0 - hard_targets)
        focal_map = alpha_t * ((1.0 - p_t).clamp(min=1e-6) ** self.gamma) * bce * urgency
        focal_loss = (focal_map * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)

        # Monotonicity penalty inside alert window: penalize drops probs[:, t] < probs[:, t-1]
        diffs = probs[:, :-1] - probs[:, 1:]  # positive when risk drops unexpectedly
        win_pair = in_alert_window[:, 1:] * valid_mask[:, 1:] * valid_mask[:, :-1]
        mono_loss = (F.relu(diffs + 0.005) * win_pair).sum() / win_pair.sum().clamp(min=1.0)

        # False-spike suppression strictly on negative clips (< 0.12)
        neg_clip_mask = (1.0 - is_positive_clip).unsqueeze(1) * valid_mask
        spike_excess = F.relu(probs - self.suppress_cap) ** 2
        suppress_loss = (spike_excess * neg_clip_mask).sum() / neg_clip_mask.sum().clamp(min=1.0)

        # Clip-level Smooth-Max MIL loss directly penalizing negative clip peaks
        tau = 2.0
        clip_logit = 0.55 * logits.max(dim=1).values + 0.45 * (tau * torch.logsumexp(logits / tau, dim=1))
        clip_bce = F.binary_cross_entropy_with_logits(clip_logit, is_positive_clip)

        # Hard-negative pairwise margin ranking loss (optimizes partial-AUC at FAR<=1% & FAR<=5%)
        pos_l = clip_logit[is_positive_clip > 0.5]
        neg_l = clip_logit[is_positive_clip < 0.5]
        if len(pos_l) > 0 and len(neg_l) > 0:
            k_hard = max(1, len(neg_l) // 3)
            hard_neg = torch.topk(neg_l, k=k_hard).values
            rank_loss = F.softplus(1.6 - (pos_l.unsqueeze(1) - hard_neg.unsqueeze(0))).mean()
        else:
            rank_loss = logits.new_zeros(())

        # Early-horizon pre-alert confidence boost (>= 0.75s before impact) for high mTTA
        early_mask = (in_alert_window > 0.5) & (time_to_event >= 0.75) & (valid_mask > 0.5)
        has_early = early_mask.any(dim=1)
        if has_early.any():
            early_max = logits[has_early].masked_fill(~early_mask[has_early], -1e4).max(dim=1).values
            early_loss = F.binary_cross_entropy_with_logits(early_max, torch.ones_like(early_max))
        else:
            early_loss = logits.new_zeros(())

        total = (
            focal_loss
            + self.mono_weight * mono_loss
            + self.suppress_weight * suppress_loss
            + self.clip_weight * clip_bce
            + self.rank_weight * rank_loss
            + self.early_weight * early_loss
        )
        return {
            "total": total,
            "focal": focal_loss.detach(),
            "monotonic": mono_loss.detach(),
            "suppress": suppress_loss.detach(),
        }


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling (Guo et al., ICML 2017) for calibrated risk probabilities."""

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(torch.log(torch.tensor([init_temp], dtype=torch.float32)))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature).clamp(min=0.25, max=10.0)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 80) -> float:
        """Fit scalar temperature T on validation logits minimizing NLL."""
        device = logits.device
        self.to(device)
        logits_flat = logits.detach().reshape(-1)
        labels_flat = labels.detach().reshape(-1).float()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.05, max_iter=max_iter)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(self.forward(logits_flat), labels_flat)
            loss.backward()
            return loss

        optimizer.step(closure)
        return float(self.temperature.item())
