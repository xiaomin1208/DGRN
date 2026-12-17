"""Feature extractor, disentangling branches and expandable classifier."""

import torch
from torch import nn
import config as cfg


def mlp(i, h, o, last_norm=True, norm=True):
    layers = [
        nn.Linear(i, h),
        nn.LayerNorm(h) if norm else nn.Identity(),
        nn.GELU(),
        nn.Linear(h, o),
    ]
    if last_norm:
        layers.append(nn.LayerNorm(o))
    return nn.Sequential(*layers)


class Net(nn.Module):
    def __init__(self, d_in, classes, d_u=128, d_f=64):
        super().__init__()
        self.extractor = mlp(d_in, 256, d_u, norm=cfg.EXTRACTOR_NORM == "ln")  # G_FE
        self.rel = nn.Sequential(mlp(d_u, 128, d_f), nn.GELU())  # G_D, fault-relevant branch
        self.irr = nn.Sequential(mlp(d_u, 128, d_f), nn.GELU())  # G_D, fault-irrelevant branch
        self.reconstructor = mlp(2 * d_f, 128, d_u, last_norm=False)  # G_R
        self.classifier = nn.Linear(d_f, classes)  # G_FC

    def disentangler_parameters(self):
        return list(self.rel.parameters()) + list(self.irr.parameters())

    def disentangle(self, u):
        return self.rel(u), self.irr(u)

    def forward(self, x, shared=False):
        u = x if shared else self.extractor(x)
        return self.classifier(self.rel(u))

    @torch.no_grad()
    def expand(self, classes):
        old = self.classifier
        if classes == old.out_features:
            return
        new = nn.Linear(old.in_features, classes).to(old.weight)
        new.weight[: old.out_features] = old.weight
        new.bias[: old.out_features] = old.bias
        self.classifier = new
