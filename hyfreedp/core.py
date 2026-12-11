"""Research implementation of HyFreeDP Algorithm 1 for PyTorch."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Sampler, default_collate


@dataclass(frozen=True)
class NoiseCalibration:
    baseline_sigma: float
    gradient_sigma: float
    loss_sigma: Optional[float]
    target_epsilon: float
    achieved_epsilon: float
    gradient_steps: int
    loss_queries: int


def composed_epsilon(gradient_sigma, loss_sigma, sample_rate, target_delta,
                     gradient_steps, loss_rounds, alphas=None, queries_per_round=3):
    """End-to-end RDP epsilon with the loss queries sharing the round's Poisson sample.

    In a tuning round the gradient release and the `queries_per_round` scalar loss
    releases are computed on the SAME Poisson-sampled batch, so they form ONE
    sampled mechanism: the record shifts every output simultaneously. Without
    subsampling that joint Gaussian mechanism is equivalent to a single Gaussian with
        1 / sigma_eff^2 = 1 / sigma_g^2 + queries_per_round / sigma_l^2
    and subsampling is applied once to it. Composing separately-subsampled loss
    mechanisms (as if they used independent samples) UNDERESTIMATES epsilon.

    Rounds: (gradient_steps - loss_rounds) plain gradient rounds with sigma_g and
    `loss_rounds` tuning rounds with sigma_eff.
    """
    from fastDP.accounting import rdp_accounting
    from fastDP.accounting.accounting_manager import DEFAULT_ALPHAS

    if alphas is None:
        alphas = DEFAULT_ALPHAS
    if not 0 < sample_rate <= 1 or not 0 < target_delta < 1:
        raise ValueError("Invalid sample_rate or target_delta.")
    if gradient_steps <= 0 or loss_rounds < 0 or gradient_sigma <= 0:
        raise ValueError("Invalid mechanism counts or gradient noise.")
    if loss_rounds > gradient_steps:
        raise ValueError("loss_rounds cannot exceed gradient_steps.")
    orders = np.asarray(alphas, dtype=float)
    plain = gradient_steps - loss_rounds
    rdp = np.zeros_like(orders)
    if plain:
        rdp = rdp + rdp_accounting.compute_rdp(sample_rate, gradient_sigma, plain, orders)
    if loss_rounds:
        if loss_sigma is None or loss_sigma <= 0:
            raise ValueError("Positive loss_sigma is required when loss rounds exist.")
        sigma_eff = 1.0 / math.sqrt(1.0 / gradient_sigma ** 2
                                    + queries_per_round / loss_sigma ** 2)
        rdp = rdp + rdp_accounting.compute_rdp(sample_rate, sigma_eff, loss_rounds, orders)
    epsilon, order = rdp_accounting.get_privacy_spent(orders, rdp, target_delta)
    return float(epsilon), float(order)


def calibrate_noise(target_epsilon, target_delta, sample_rate, gradient_steps,
                    update_interval=5, gamma=1.01, alphas=None, tolerance=1e-6):
    """Calibrate sigma_g and sigma_l using the composition in paper Appendix C."""
    from fastDP.accounting.accounting_manager import DEFAULT_ALPHAS, RDPManager

    if alphas is None:
        alphas = DEFAULT_ALPHAS
    if (not math.isfinite(target_epsilon) or target_epsilon <= 0
            or not math.isfinite(target_delta) or not 0 < target_delta < 1
            or not math.isfinite(sample_rate) or not 0 < sample_rate <= 1
            or gradient_steps <= 0 or update_interval <= 0
            or not math.isfinite(gamma) or gamma <= 1
            or not math.isfinite(tolerance) or tolerance <= 0):
        raise ValueError("Invalid privacy calibration arguments.")
    loss_rounds = gradient_steps // update_interval
    loss_queries = 3 * loss_rounds
    manager = RDPManager(alphas=alphas)
    sigma = manager.compute_sigma(
        target_epsilon=target_epsilon, target_delta=target_delta,
        sample_rate=sample_rate, steps=gradient_steps, threshold=tolerance
    )
    sigma_g = gamma * sigma
    eps_g, _ = composed_epsilon(sigma_g, None, sample_rate, target_delta,
                                gradient_steps, 0, alphas)
    # With shared-sample (joint) accounting the loss releases can only ADD privacy cost,
    # so gamma must leave headroom: the loss budget is target_epsilon - eps_g.
    if eps_g >= target_epsilon:
        raise RuntimeError("Gradient mechanism alone exhausts the privacy budget.")
    if loss_queries == 0:
        return NoiseCalibration(sigma, sigma_g, None, target_epsilon, eps_g,
                                gradient_steps, 0)

    def eps_at(sigma_l):
        return composed_epsilon(sigma_g, sigma_l, sample_rate, target_delta,
                                gradient_steps, loss_rounds, alphas)[0]

    lo, hi = 1e-6, 1.0
    if eps_at(lo) <= target_epsilon:
        raise RuntimeError("Could not bracket loss noise multiplier from below.")
    while eps_at(hi) > target_epsilon:
        hi *= 2
        if hi > 1e6:
            raise RuntimeError(
                "No finite loss noise fits the budget under joint accounting; "
                f"increase gamma (gradient-only epsilon is {eps_g:.4f} of {target_epsilon}).")
    while hi - lo > tolerance * max(1.0, hi):
        mid = (lo + hi) / 2
        if eps_at(mid) > target_epsilon:
            lo = mid
        else:
            hi = mid
    return NoiseCalibration(sigma, sigma_g, hi, target_epsilon, eps_at(hi),
                            gradient_steps, loss_queries)


def privatize_per_sample_losses(losses, clip_threshold, noise_multiplier, generator=None,
                                *, normalizer):
    """Privatize the clipped loss sum using the EXPECTED Poisson batch size.

    Implements Eq. (7): [sum_i min(L_i, R_l) + sigma_l R_l Z] / B,
    where B is the expected batch size, not the realized Poisson batch size.
    """
    if not torch.is_tensor(losses) or losses.ndim != 1 or losses.numel() == 0:
        raise ValueError("losses must be a non-empty tensor with shape [b].")
    if (not math.isfinite(float(clip_threshold)) or clip_threshold <= 0
            or not math.isfinite(float(noise_multiplier)) or noise_multiplier < 0):
        raise ValueError("Invalid loss clipping threshold or noise multiplier.")
    losses = losses.detach().to(dtype=torch.float64)
    if not torch.all(torch.isfinite(losses)) or torch.any(losses < 0):
        raise ValueError("Per-sample losses must be finite and non-negative.")
    denominator = int(normalizer)
    if denominator <= 0:
        raise ValueError("normalizer must be a positive expected batch size.")
    clipped_sum = torch.clamp(losses, max=float(clip_threshold)).sum()
    noise = torch.randn((), device=losses.device, dtype=losses.dtype,
                        generator=generator) * (noise_multiplier * clip_threshold)
    return (clipped_sum + noise) / denominator


def fit_symmetric_quadratic(loss_at_w_plus_eta_g, loss_at_w,
                            loss_at_w_minus_eta_g, probe_eta):
    """Fit L(w-sG)=L(w)-b*s+(a/2)*s^2 from the paper's three points."""
    if probe_eta <= 0:
        raise ValueError("probe_eta must be positive.")
    b = (loss_at_w_plus_eta_g - loss_at_w_minus_eta_g) / (2 * probe_eta)
    a = (loss_at_w_plus_eta_g - 2 * loss_at_w + loss_at_w_minus_eta_g) / (probe_eta ** 2)
    return float(b), float(a)


def paper_learning_rate(b, a, current_eta):
    """Apply the paper's eta=b/a rule when the fitted quadratic has a valid minimum.

    Retaining current_eta for non-positive/non-finite curvature or direction is a
    numerical safety fallback; it is not an additional formula claimed by the paper.
    No arbitrary positive-curvature floor is imposed.
    """
    if not math.isfinite(a) or not math.isfinite(b) or a <= 0.0 or b <= 0.0:
        return float(current_eta), False
    candidate = b / a
    if not math.isfinite(candidate) or candidate <= 0.0:
        return float(current_eta), False
    return float(candidate), True


def gated_learning_rate(b, a, current_eta, sd_b, sd_a, snr_gate=3.0, max_ratio=2.0):
    """Paper's eta=b/a, accepted only when b and a clear the KNOWN loss-noise level.

    DEVIATION FROM THE PAPER (privacy-neutral post-processing): sd_b and sd_a are
    deterministic functions of public quantities (sigma_l, R_l, B, probe radius).
    When b or a is within `snr_gate` standard deviations of zero the fit is noise, and
    b/a is then a heavy-tailed multiplicative random walk with E[log ratio] ~ -1.24,
    which drives eta to zero. Rejected updates keep the current eta. Accepted updates
    are clamped to [current/max_ratio, current*max_ratio]. snr_gate=None disables both.
    """
    if snr_gate is None:
        return paper_learning_rate(b, a, current_eta)
    if not (math.isfinite(a) and math.isfinite(b)) or b <= snr_gate * sd_b or a <= snr_gate * sd_a:
        return float(current_eta), False
    eta, ok = paper_learning_rate(b, a, current_eta)
    if not ok:
        return float(current_eta), False
    eta = min(max(eta, current_eta / max_ratio), current_eta * max_ratio)
    return float(eta), True


def safe_learning_rate(b, a, current_eta):
    """Backward-compatible alias for paper_learning_rate."""
    return paper_learning_rate(b, a, current_eta)


class PoissonBatchSampler(Sampler):
    """Draw each example independently with probability q for each of T rounds."""
    def __init__(self, dataset_size, sample_rate, steps, generator=None):
        if dataset_size <= 0 or not 0 < sample_rate <= 1 or steps <= 0:
            raise ValueError("Invalid Poisson sampler arguments.")
        self.dataset_size = int(dataset_size)
        self.sample_rate = float(sample_rate)
        self.steps = int(steps)
        self.generator = generator

    def __iter__(self):
        for _ in range(self.steps):
            mask = torch.rand(self.dataset_size, generator=self.generator) < self.sample_rate
            yield torch.nonzero(mask, as_tuple=False).flatten().tolist()

    def __len__(self):
        return self.steps


def poisson_collate(batch):
    """Return None for an empty Poisson draw; otherwise use PyTorch default collation."""
    return None if len(batch) == 0 else default_collate(batch)


class HyFreeDPTrainer:
    """Single-process Algorithm 1 trainer using fastDP per-sample gradient normalization.

    The optimizer's initial learning rates are interpreted as relative parameter-group
    scales. The global learning rate is eta, initialized to 1e-4. Supported optimizers
    are AdamW and SGD. loss_fn must return non-negative per-example losses [B].
    """
    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                 loss_fn: Callable, *, batch_size: int, sample_size: int,
                 total_steps: int, target_epsilon: float, target_delta: float,
                 update_interval: int = 5, gamma: float = 1.01,
                 initial_eta: float = 1e-4, initial_loss_clip: float = 1.0,
                 alphas=None, snr_gate: Optional[float] = 3.0, max_eta_ratio: float = 2.0,
                 probe_scale: float = 1.0):
        from fastDP import PrivacyEngine

        if not 0 < batch_size <= sample_size or total_steps <= 0:
            raise ValueError("Require 0 < batch_size <= sample_size and total_steps > 0.")
        if update_interval <= 0 or initial_eta <= 0 or initial_loss_clip <= 0:
            raise ValueError("Invalid update interval or initialization.")
        if not isinstance(optimizer, (torch.optim.AdamW, torch.optim.SGD)):
            raise TypeError("Only torch.optim.AdamW and torch.optim.SGD are currently supported.")
        for group in optimizer.param_groups:
            if group.get("maximize", False) or group["lr"] <= 0:
                raise ValueError("Optimizer groups need positive lr and maximize=False.")
        bn = [name or "<root>" for name, layer in model.named_modules()
              if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm)]
        if bn:
            raise ValueError("BatchNorm is incompatible with this per-example DP path: " + ", ".join(bn))

        self.model, self.optimizer, self.loss_fn = model, optimizer, loss_fn
        self.batch_size, self.sample_size = int(batch_size), int(sample_size)
        self.total_steps, self.update_interval = int(total_steps), int(update_interval)
        self.sample_rate = float(batch_size) / float(sample_size)
        self.target_delta, self.alphas = float(target_delta), alphas
        if probe_scale <= 0 or max_eta_ratio <= 1:
            raise ValueError("probe_scale must be > 0 and max_eta_ratio > 1.")
        self.snr_gate, self.max_eta_ratio, self.probe_scale = snr_gate, float(max_eta_ratio), float(probe_scale)
        self.eta, self.loss_clip_threshold = float(initial_eta), float(initial_loss_clip)
        # The paper's conservative autoregressive choice: sum the three privatized
        # losses from the previous tuning round for the next round's clipping threshold.
        self.steps = self.tuning_rounds = 0

        base_lr = float(optimizer.param_groups[0]["lr"])
        self.lr_scales = [float(g["lr"]) / base_lr for g in optimizer.param_groups]
        self.calibration = calibrate_noise(
            target_epsilon, target_delta, self.sample_rate, total_steps,
            update_interval, gamma, alphas
        )
        self.privacy_engine = PrivacyEngine(
            model, batch_size=batch_size, sample_size=sample_size, num_steps=total_steps,
            target_epsilon=target_epsilon, target_delta=target_delta,
            noise_multiplier=self.calibration.gradient_sigma, max_grad_norm=1.0,
            clipping_fn="automatic", clipping_mode="MixOpt", clipping_style="all-layer",
            loss_reduction="mean", numerical_stability_constant=1e-12, num_GPUs=1
        )
        if not self.privacy_engine.named_layers:
            raise RuntimeError("No model layers are supported by fastDP.")
        covered = {id(p) for _, layer in self.privacy_engine.named_layers
                   for p in layer.parameters() if p.requires_grad}
        unsupported = [n for n, p in model.named_parameters()
                       if p.requires_grad and id(p) not in covered]
        if unsupported:
            raise RuntimeError("Refusing non-private updates; unsupported trainable parameters: "
                               + ", ".join(unsupported))

    def _validate_losses(self, losses, batch_size):
        if not torch.is_tensor(losses) or losses.ndim != 1 or losses.shape[0] != batch_size:
            raise ValueError("loss_fn must return one scalar loss per example (shape [B]).")
        x = losses.detach()
        if not torch.all(torch.isfinite(x)) or torch.any(x < 0):
            raise ValueError("Per-sample losses must be finite and non-negative.")
        return losses

    def _optimizer_direction(self):
        params, seen = [], set()
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if p.requires_grad and p.grad is not None and id(p) not in seen:
                    params.append(p)
                    seen.add(id(p))
        if not params:
            raise RuntimeError("No DP gradients were produced.")
        saved = {p: p.detach().clone() for p in params}
        old_lrs = [g["lr"] for g in self.optimizer.param_groups]
        direction = {}
        try:
            for group, scale in zip(self.optimizer.param_groups, self.lr_scales):
                group["lr"] = scale
            self.optimizer.step()  # advances optimizer state exactly once
            with torch.no_grad():
                for p in params:
                    direction[p] = saved[p] - p.detach()
                    p.copy_(saved[p])
        except Exception:
            with torch.no_grad():
                for p, value in saved.items():
                    p.copy_(value)
            raise
        finally:
            for group, lr in zip(self.optimizer.param_groups, old_lrs):
                group["lr"] = lr
        return direction

    def _evaluate_losses(self, inputs, targets, direction, signed_eta):
        saved = {p: p.detach().clone() for p in direction}
        try:
            with torch.no_grad():
                for p, vector in direction.items():
                    p.add_(vector, alpha=float(signed_eta))
                return self._validate_losses(
                    self.loss_fn(self.model(inputs), targets), int(inputs.shape[0])
                ).detach()
        finally:
            with torch.no_grad():
                for p, value in saved.items():
                    p.copy_(value)

    def skip_empty_batch(self):
        if self.steps >= self.total_steps:
            raise RuntimeError("Configured training rounds are exhausted.")
        self.steps += 1
        self.privacy_engine.steps += 1
        return {"step": self.steps, "skipped_empty_batch": True, "eta": self.eta}

    def step(self, inputs, targets):
        if self.steps >= self.total_steps:
            raise RuntimeError("Configured training rounds are exhausted.")
        self.model.train()
        bsz = int(inputs.shape[0])
        if bsz == 0:
            return self.skip_empty_batch()
        self.optimizer.zero_grad(set_to_none=True)
        losses = self._validate_losses(self.loss_fn(self.model(inputs), targets), bsz)
        losses.mean().backward()
        self.privacy_engine._create_noisy_clipped_gradient()

        # Never allow ordinary gradients from parameters fastDP did not privatize.
        private_ids = {id(p) for _, p in self.privacy_engine.named_params}
        for p in self.model.parameters():
            if p.requires_grad and id(p) not in private_ids:
                p.grad = None

        direction = self._optimizer_direction()
        probe_eta = self.eta * self.probe_scale  # probe radius s; fit is in step s, eta*=b/a
        diagnostics = {"step": self.steps + 1, "eta": self.eta, "lr_updated": False}
        tune = ((self.steps + 1) % self.update_interval == 0
                and self.calibration.loss_sigma is not None)
        if tune:
            # +eta direction is ascent; -eta direction is the descent point in Eq. (6).
            losses_plus = self._evaluate_losses(inputs, targets, direction, +probe_eta)
            losses_minus = self._evaluate_losses(inputs, targets, direction, -probe_eta)
            private_plus = privatize_per_sample_losses(
                losses_plus, self.loss_clip_threshold, self.calibration.loss_sigma,
                normalizer=self.batch_size)
            private_zero = privatize_per_sample_losses(
                losses.detach(), self.loss_clip_threshold, self.calibration.loss_sigma,
                normalizer=self.batch_size)
            private_minus = privatize_per_sample_losses(
                losses_minus, self.loss_clip_threshold, self.calibration.loss_sigma,
                normalizer=self.batch_size)
            b, a = fit_symmetric_quadratic(
                float(private_plus.item()), float(private_zero.item()),
                float(private_minus.item()), probe_eta)
            # noise SDs of b and a from public quantities (R_l is the threshold USED above)
            s_loss = self.calibration.loss_sigma * self.loss_clip_threshold / self.batch_size
            sd_b = s_loss / (math.sqrt(2.0) * probe_eta)
            sd_a = math.sqrt(6.0) * s_loss / probe_eta ** 2
            used_eta = self.eta
            self.eta, updated = gated_learning_rate(
                b, a, self.eta, sd_b, sd_a, self.snr_gate, self.max_eta_ratio)
            self.tuning_rounds += 1
            diagnostics.update({"lr_updated": updated, "quadratic_b": b, "quadratic_a": a,
                                "probe_eta": probe_eta, "eta_before": used_eta,
                                "loss_noise_sd": s_loss, "z_b": b / sd_b, "z_a": a / sd_a,
                                "private_loss_center": float(private_zero.item())})
            threshold = float(private_plus.item() + private_zero.item() + private_minus.item())
            # A positive floor is a post-processing safeguard for a negative noisy sum.
            self.loss_clip_threshold = max(threshold, 1e-12)

        with torch.no_grad():
            for p, vector in direction.items():
                p.add_(vector, alpha=-self.eta)
        self.privacy_engine.unlock()
        self.steps += 1
        self.privacy_engine.steps += 1
        diagnostics.update({"eta": self.eta, "loss_clip_threshold": self.loss_clip_threshold})
        return diagnostics

    def get_privacy_spent(self):
        if self.steps == 0:
            return {"epsilon": 0.0, "delta": self.target_delta, "optimal_order": None,
                    "gradient_steps": 0, "loss_queries": 0}
        eps, order = composed_epsilon(
            self.calibration.gradient_sigma, self.calibration.loss_sigma,
            self.sample_rate, self.target_delta, self.steps, self.tuning_rounds,
            self.alphas
        )
        return {"epsilon": eps, "delta": self.target_delta, "optimal_order": order,
                "gradient_steps": self.steps, "loss_queries": 3 * self.tuning_rounds}
