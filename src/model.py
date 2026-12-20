"""1-D CNN for speech emotion recognition (PyTorch).

Input:  (batch, 84 feature channels, 350 frames)  - MFCC, delta-MFCC, pitch, energy over time
Output: (batch, 6) emotion logits

The convolutions slide along TIME, treating the 84 acoustic features as input
channels, which is the usual design for frame-level acoustic features. Global
average + max pooling makes the prediction independent of where in the clip an
emotional cue occurs.

The optional adversarial heads (extension experiment) try to predict the
speaker's sex and race from the shared embedding; a gradient-reversal layer
pushes the encoder to REMOVE that information (Ganin & Lempitsky, 2015).
"""
from __future__ import annotations

import torch
from torch import nn

from . import config as C


def conv_block(c_in: int, c_out: int, k: int, dropout: float, pool: bool = True) -> nn.Sequential:
    layers = [nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.ReLU()]
    if pool:
        layers.append(nn.MaxPool1d(2))
    layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class GradReverse(torch.autograd.Function):
    """Identity on the forward pass; multiplies the gradient by -lambda on the backward pass."""

    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


class EmotionCNN(nn.Module):
    def __init__(self, n_channels: int = C.N_CHANNELS, n_classes: int = len(C.EMOTIONS),
                 n_adv_sex: int = 0, n_adv_race: int = 0):
        super().__init__()
        self.encoder = nn.Sequential(
            conv_block(n_channels, 128, 5, 0.2),   # 350 -> 175 frames
            conv_block(128, 128, 5, 0.2),          # 175 -> 87
            conv_block(128, 256, 3, 0.3),          # 87  -> 43
            conv_block(256, 256, 3, 0.3, pool=False),
        )
        self.classifier = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, n_classes))
        self.adv_sex = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, n_adv_sex)) if n_adv_sex else None
        self.adv_race = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, n_adv_race)) if n_adv_race else None
        self.grl_lambda = 0.0

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)   # (batch, 512)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Emotion logits only - this is what evaluation, SHAP and prediction use."""
        return self.classifier(self.embed(x))

    def forward_with_adversary(self, x: torch.Tensor):
        z = self.embed(x)
        rev = GradReverse.apply(z, self.grl_lambda)
        return (self.classifier(z),
                self.adv_sex(rev) if self.adv_sex is not None else None,
                self.adv_race(rev) if self.adv_race is not None else None)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
