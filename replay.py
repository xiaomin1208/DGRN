"""Covariance-aware input replay and alternative sampling rules."""

import torch
import config as cfg


class Memory:
    """Class statistics for replay. Only the sample baseline retains raw rows."""

    def __init__(self, v, shrink):
        self.v, self.shrink = v, shrink
        self.mu, self.S, self.chol, self.var, self.raw, self.radius = [], [], [], [], [], []

    def add(self, z):
        n, d = z.shape
        S = torch.cov(z.T) if n > 1 else torch.zeros(d, d, device=z.device)
        self.mu.append(z.mean(0))
        self.S.append(S)
        self.var.append(S.diagonal().clamp_min(1e-8))
        if self.v["replay"] == "sample":  # only the raw-sample reference variant keeps records
            self.raw.append(z.clone())
        self.radius.append((S.trace() / d).sqrt())
        self.refresh()

    def refresh(self):
        """Sigma_k = (1-g-b) S_k + g tr(S_k)/d I + b mean_j S_j, using stored statistics only."""
        d = self.mu[0].numel()
        eye = torch.eye(d, device=self.mu[0].device)
        pooled = torch.stack(self.S).mean(0)
        b = cfg.POOLED_SHRINK
        self.chol = []
        for S in self.S:
            Ss = (1 - self.shrink - b) * S + self.shrink * S.trace() / d * eye + b * pooled
            self.chol.append(torch.linalg.cholesky(Ss + 1e-6 * eye))

    def log_density(self, x):
        """Gaussian log-density (up to a constant) of x under every stored class."""
        out = []
        for mu, L in zip(self.mu, self.chol):
            r = torch.linalg.solve_triangular(L, (x - mu).T, upper=False)
            out.append(-0.5 * r.square().sum(0) - L.diagonal().log().sum())
        return torch.stack(out, 1)

    def sample(self, k, m, gen):
        mu, d = self.mu[k], self.mu[k].numel()
        eps = torch.randn(m, d, device=mu.device, generator=gen)
        r = self.v["replay"]
        if r == "cov":
            return mu + eps @ self.chol[k].T
        if r == "diag":
            return mu + eps * self.var[k].sqrt()
        if r == "pass":
            base = torch.stack(self.radius[: self.base_classes]).mean()
            return mu + eps * base
        if r == "fixed":
            return mu + eps * cfg.ISO_STD
        if r == "mean":
            return mu.expand(m, d).clone()
        if r == "sample":
            raw = self.raw[k]
            idx = torch.randint(len(raw), (m,), device=mu.device, generator=gen)
            return raw[idx]
        raise ValueError(r)

    def nbytes(self, d):
        """Compact FP32 replay budget, excluding temporary and auxiliary tensors."""
        r, C = self.v["replay"], len(self.mu)
        if r == "none":
            return 0
        if r == "sample":
            return 4 * sum(len(z) * d for z in self.raw)
        if r == "cov":
            return 4 * C * (d + d * (d + 1) // 2)
        if r == "diag":
            return 4 * C * 2 * d
        if r == "pass":
            return 4 * (C * d + 1)
        return 4 * C * d
