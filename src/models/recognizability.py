"""Recognizability-index components (Chai et al., CVPR 2023) for FaceMoE.

Implements, as additive modules and losses that compose with FaceMoE's
existing CosFace + router z-loss + load-balancing objective:

* ``recognizability_index``   - RI = d_UI * d_N / (d_P + eps)
* ``PerceptibilityRegressor`` - learns to predict RI from the feature map
* ``index_diversion_loss``    - pushes hard-to-recognize embeddings off the UI centre
* ``PerceptibilityAttention`` - channel+spatial attention regressed toward the
  UI-orthogonal projection of the embedding
* ``RIConditionedRouter``     - the novel bit: feeds predicted recognizability
  into the gate, so experts can specialise by degradation level rather than
  only by face region.

Known small-data caveat: the RI needs a nearest-NEGATIVE prototype across the
classifier's identities. With only a few dozen World identities, d_N is noisy
and RI will be unstable. Report that instability rather than hiding it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-7


# ------------------------------------------------------------------- RI


def recognizability_index(
    embeddings: torch.Tensor,
    prototypes: torch.Tensor,
    labels: torch.Tensor,
    ui_center: torch.Tensor,
    eps: float = EPS,
) -> torch.Tensor:
    """RI per sample.

    embeddings (B, D)   - will be L2-normalised
    prototypes (C, D)   - classifier weights, one row per identity
    labels     (B,)     - index into prototypes
    ui_center  (D,)     - mean of L2-normalised unrecognizable-face embeddings
    """
    v = F.normalize(embeddings, dim=1)
    w = F.normalize(prototypes, dim=1)
    u = F.normalize(ui_center.reshape(1, -1), dim=1)

    cos_all = v @ w.t()  # (B, C)
    cos_pos = cos_all.gather(1, labels.view(-1, 1)).squeeze(1)

    neg = cos_all.clone()
    neg.scatter_(1, labels.view(-1, 1), float("-inf"))
    cos_neg = neg.max(dim=1).values

    d_p = 1.0 - cos_pos
    d_n = 1.0 - cos_neg
    d_ui = 1.0 - (v @ u.t()).squeeze(1)
    return d_ui * d_n / (d_p + eps)


class PerceptibilityRegressor(nn.Module):
    """Predicts RI from a flattened feature map, so RI exists at test time.

    Trained with smooth L1 against the computed RI. Beta switches between the
    L1 and L2 regimes; the paper fixes it at 0.75.
    """

    def __init__(self, in_dim: int, hidden: int = 0, dropout: float = 0.3, beta: float = 0.75):
        super().__init__()
        self.beta = beta
        layers: list[nn.Module] = [nn.Flatten(), nn.Dropout(dropout)]
        if hidden:
            layers += [nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1)]
        else:
            layers += [nn.Linear(in_dim, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        return self.net(feature_map).squeeze(-1)

    def loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.smooth_l1_loss(predicted, target.detach(), beta=self.beta)


def index_diversion_loss(
    predicted_ri: torch.Tensor, mu_ui: float, sigma_ui: float, tau: float = 1.0
) -> torch.Tensor:
    """Hinge on the standardised deviation of predicted RI from the UI mean.

    mu_ui/sigma_ui are estimated once by forwarding the harvested UI set
    through the regressor (K=5000 in the original work). Recompute them
    whenever the backbone changes, or the loss silently targets a stale centre.
    """
    div = (predicted_ri - mu_ui) / max(sigma_ui, EPS)
    return F.relu(tau - div).mean()


class PerceptibilityAttention(nn.Module):
    """Channel-then-spatial attention regressed toward the UI-orthogonal embedding.

    Operates on a token grid (B, N, C) as produced by a Swin stage, rather than
    the (B, C, H, W) CNN map in the original paper. Pass `grid` if you need
    genuine 2D spatial structure; otherwise spatial attention runs over tokens.
    """

    def __init__(self, dim: int, embed_dim: int, reduction: int = 8):
        super().__init__()
        self.channel = nn.Sequential(
            nn.Linear(dim, max(dim // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(max(dim // reduction, 8), dim),
            nn.Sigmoid(),
        )
        self.spatial = nn.Sequential(nn.Linear(dim, 1), nn.Sigmoid())
        self.project = nn.Linear(dim, embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        ch = self.channel(tokens.mean(dim=1)).unsqueeze(1)  # (B, 1, C)
        x = tokens * ch
        sp = self.spatial(x)  # (B, N, 1)
        x = (x * sp).sum(dim=1) / sp.sum(dim=1).clamp_min(EPS)
        return self.project(x)

    @staticmethod
    def ui_orthogonal(embeddings: torch.Tensor, ui_center: torch.Tensor) -> torch.Tensor:
        """v' = v - <v, u> u : the component of the embedding away from the UI centre."""
        u = F.normalize(ui_center.reshape(1, -1), dim=1)
        return embeddings - (embeddings * u).sum(dim=1, keepdim=True) * u

    def loss(self, attended: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(attended, target.detach())


class RIConditionedRouter(nn.Module):
    """Wraps an existing gate so recognizability participates in routing.

    Concatenates a scalar recognizability estimate to every token's router
    input. The extra input column is zero-initialised, so at step 0 this is
    EXACTLY the original router - any measured difference is attributable to
    the conditioning, not to a re-initialised gate.

    Usage: build with the original gate's Linear, then swap it in. Set the
    current batch's RI with `set_ri` before the forward pass (a hook on the
    regressor is the tidiest way).
    """

    def __init__(self, original_gate: nn.Linear):
        super().__init__()
        in_f, out_f = original_gate.in_features, original_gate.out_features
        self.gate = nn.Linear(in_f + 1, out_f, bias=original_gate.bias is not None)
        with torch.no_grad():
            self.gate.weight[:, :in_f].copy_(original_gate.weight)
            self.gate.weight[:, in_f:].zero_()
            if original_gate.bias is not None:
                self.gate.bias.copy_(original_gate.bias)
        self._ri: torch.Tensor | None = None

    def set_ri(self, ri: torch.Tensor) -> None:
        """ri: (B,) recognizability per image, broadcast across its tokens."""
        self._ri = ri

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if self._ri is None:
            pad = tokens.new_zeros(*tokens.shape[:-1], 1)
        else:
            ri = self._ri.to(tokens.dtype).to(tokens.device)
            shape = [ri.shape[0]] + [1] * (tokens.dim() - 1)
            pad = ri.view(shape).expand(*tokens.shape[:-1], 1)
        return self.gate(torch.cat([tokens, pad], dim=-1))


class RecognizabilityLoss(nn.Module):
    """Bundles the three auxiliary terms with the paper's default weights.

    Total objective for the combined model:

        L = L_cosface + lambda_z * L_z + lambda_lb * L_balance
            + alpha * L_l1 + beta * L_id + gamma * L_mse

    Defaults alpha=5, beta=2, gamma=1 follow the published ablation; alpha>10
    was reported to hinder convergence, so do not sweep upward blindly.
    """

    def __init__(self, alpha: float = 5.0, beta: float = 2.0, gamma: float = 1.0, tau: float = 1.0):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.tau = alpha, beta, gamma, tau

    def forward(
        self,
        predicted_ri: torch.Tensor,
        target_ri: torch.Tensor,
        attended: torch.Tensor,
        ui_orthogonal: torch.Tensor,
        mu_ui: float,
        sigma_ui: float,
        regressor: PerceptibilityRegressor,
    ) -> dict[str, torch.Tensor]:
        l_l1 = regressor.loss(predicted_ri, target_ri)
        l_id = index_diversion_loss(predicted_ri, mu_ui, sigma_ui, self.tau)
        l_mse = F.mse_loss(attended, ui_orthogonal.detach())
        total = self.alpha * l_l1 + self.beta * l_id + self.gamma * l_mse
        return {"total": total, "l1": l_l1, "id": l_id, "mse": l_mse}


@torch.no_grad()
def estimate_ui_statistics(regressor: PerceptibilityRegressor, ui_features) -> tuple[float, float]:
    """mu_UI and sigma_UI from the harvested UI set. Recompute after each stage."""
    scores = torch.cat([regressor(f).flatten() for f in ui_features])
    return float(scores.mean()), float(scores.std(unbiased=True).clamp_min(EPS))
