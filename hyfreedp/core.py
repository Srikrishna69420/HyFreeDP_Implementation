"""HyFreeDP (Liu & Bu, ICLR 2025), Algorithm 1, with explicit eta bounds.

The algorithmic path follows the paper:
  * Poisson sampling with expected lot size B.
  * Automatic per-sample gradient normalization through fastDP.
  * An arbitrary optimizer G (AdamW or SGD here) applied to the privatized gradient.
  * Every K steps, three independently privatized scalar losses at w +/- eta G_DP
    and w, using the same previous R_l.
  * A three-point quadratic fit and eta <- b/a.
  * R_l <- sum of the three privatized losses (the conservative practical choice
    described in Section 4.1 of the paper).

The only intentional algorithmic safeguard beyond the paper is clipping the
computed eta to [eta_min, eta_max]. This is post-processing of DP quantities,
so it does not spend additional privacy budget. It does, however, mean this is
HyFreeDP with bounded eta, not a literal unmodified reproduction.

Requires fastDP. The implementation assumes the model's trainable parameters
are supported by fastDP's automatic clipping hooks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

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
                     gradient_steps, loss_queries, alphas=None):
    """RDP composition of gradient and scalar-loss sampled Gaussian mechanisms."""
    from fastDP.accounting import rdp_accounting
    from fastDP.accounting.accounting_manager import DEFAULT_ALPHAS

    if alphas is None:
        alphas = DEFAULT_ALPHAS
    if not 0 < sample_rate <= 1 or not 0 < target_delta < 1:
        raise ValueError("sample_rate must be in (0,1] and target_delta in (0,1).")
    if gradient_steps < 0 or loss_queries < 0 or gradient_sigma <= 0:
        raise ValueError("Invalid mechanism counts or gradient noise multiplier.")
    orders = np.asarray(alphas, dtype=float)
    rdp = rdp_accounting.compute_rdp(sample_rate, gradient_sigma,
                                     int(gradient_steps), orders)
    if loss_queries:
        if loss_sigma is None or loss_sigma <= 0:
            raise ValueError("A positive loss_sigma is required for loss queries.")
        rdp = rdp + rdp_accounting.compute_rdp(
            sample_rate, loss_sigma, int(loss_queries), orders)
    epsilon, order = rdp_accounting.get_privacy_spent(orders, rdp, target_delta)
    return float(epsilon), float(order)


def calibrate_noise(target_epsilon, target_delta, sample_rate, gradient_steps,
                    update_interval=5, gamma=1.01, alphas=None, tolerance=1e-6):
    """Solve the paper's end-to-end RDP budget allocation (Appendix C / Eq. 10)."""
    from fastDP.accounting.accounting_manager import DEFAULT_ALPHAS, RDPManager

    if alphas is None:
        alphas = DEFAULT_ALPHAS
    if target_epsilon <= 0 or not 0 < target_delta < 1:
        raise ValueError("Invalid target privacy parameters.")
    if not 0 < sample_rate <= 1 or gradient_steps <= 0 or update_interval <= 0:
        raise ValueError("Invalid sampling or training-step configuration.")
    if gamma <= 1 or tolerance <= 0:
        raise ValueError("gamma must be > 1 and tolerance must be positive.")

    number_of_tuning_rounds = gradient_steps // update_interval
    loss_queries = 3 * number_of_tuning_rounds
    manager = RDPManager(alphas=alphas)
    sigma = manager.compute_sigma(
        target_epsilon=target_epsilon,
        target_delta=target_delta,
        sample_rate=sample_rate,
        steps=gradient_steps,
        threshold=tolerance,
    )
    sigma_g = gamma * sigma
    eps_gradient, _ = composed_epsilon(
        sigma_g, None, sample_rate, target_delta, gradient_steps, 0, alphas)
    if eps_gradient >= target_epsilon:
        raise RuntimeError("Gradient mechanism alone consumes the target privacy budget.")
    if loss_queries == 0:
        return NoiseCalibration(float(sigma), float(sigma_g), None,
                                float(target_epsilon), eps_gradient,
                                int(gradient_steps), 0)

    def epsilon_for_loss_sigma(sigma_l):
        return composed_epsilon(sigma_g, sigma_l, sample_rate, target_delta,
                                gradient_steps, loss_queries, alphas)[0]

    low, high = 1e-8, 1.0
    if epsilon_for_loss_sigma(low) <= target_epsilon:
        raise RuntimeError("Could not bracket loss noise multiplier from below.")
    while epsilon_for_loss_sigma(high) > target_epsilon:
        high *= 2.0
        if high > 1e12:
            raise RuntimeError("Could not bracket loss noise multiplier from above.")
    while high - low > tolerance * max(1.0, high):
        mid = (low + high) / 2.0
        if epsilon_for_loss_sigma(mid) > target_epsilon:
            low = mid
        else:
            high = mid
    achieved = epsilon_for_loss_sigma(high)
    return NoiseCalibration(float(sigma), float(sigma_g), float(high),
                            float(target_epsilon), float(achieved),
                            int(gradient_steps), int(loss_queries))


def privatize_per_sample_losses(losses, clip_threshold, noise_multiplier,
                                generator=None, normalizer=None):
    """Equation (7): [sum_i min(L_i,R_l) + sigma_l R_l Z] / B."""
    if not torch.is_tensor(losses) or losses.ndim != 1 or losses.numel() == 0:
        raise ValueError("losses must be a non-empty [batch] tensor.")
    if not math.isfinite(float(clip_threshold)) or clip_threshold <= 0:
        raise ValueError("clip_threshold must be finite and positive.")
    if noise_multiplier < 0:
        raise ValueError("noise_multiplier must be non-negative.")
    if normalizer is not None and normalizer <= 0:
        raise ValueError("normalizer must be positive.")
    x = losses.detach().to(dtype=torch.float64)
    if not torch.isfinite(x).all() or torch.any(x < 0):
        raise ValueError("Per-example losses must be finite and non-negative.")
    batch_normalizer = float(normalizer) if normalizer is not None else float(x.numel())
    clipped_sum = torch.clamp(x, max=float(clip_threshold)).sum()
    noise = torch.randn((), device=x.device, dtype=x.dtype, generator=generator)
    noise = noise * (float(noise_multiplier) * float(clip_threshold))
    return (clipped_sum + noise) / batch_normalizer


def fit_symmetric_quadratic(loss_plus, loss_zero, loss_minus, eta):
    """Fit L(w-sG)=L(w)-b*s+(a/2)*s^2 from probes at w +/- eta*G."""
    if not math.isfinite(float(eta)) or eta <= 0:
        raise ValueError("Probe eta must be finite and positive.")
    values = (float(loss_plus), float(loss_zero), float(loss_minus))
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Privatized probe losses must be finite.")
    # loss_plus is L(w + eta G); loss_minus is L(w - eta G).
    b = (values[0] - values[2]) / (2.0 * eta)
    a = (values[0] - 2.0 * values[1] + values[2]) / (eta * eta)
    return b, a


class PoissonBatchSampler(Sampler):
    """Independent Bernoulli/Poisson sampling, one batch for each training step."""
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
    """Represent an empty Poisson sample by None."""
    return None if len(batch) == 0 else default_collate(batch)


class HyFreeDPTrainer:
    """HyFreeDP Algorithm 1 with explicit lower/upper bounds on the global eta."""

    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                 loss_fn: Callable, *, batch_size: int, sample_size: int,
                 total_steps: int, target_epsilon: float, target_delta: float,
                 update_interval: int = 5, gamma: float = 1.01,
                 initial_eta: float = 1e-4, initial_loss_clip: float = 1.0,
                 eta_min: float = 5e-5, eta_max: float = 5e-3,
                 alphas=None, noise_generator=None):
        from fastDP import PrivacyEngine

        if not 0 < batch_size <= sample_size or total_steps <= 0:
            raise ValueError("Require 0 < batch_size <= sample_size and total_steps > 0.")
        if update_interval <= 0:
            raise ValueError("update_interval must be positive.")
        if not (0 < eta_min <= initial_eta <= eta_max < float("inf")):
            raise ValueError("Require 0 < eta_min <= initial_eta <= eta_max < infinity.")
        if initial_loss_clip <= 0:
            raise ValueError("initial_loss_clip must be positive.")
        if not isinstance(optimizer, (torch.optim.AdamW, torch.optim.SGD)):
            raise TypeError("Supported optimizers are torch.optim.AdamW and torch.optim.SGD.")
        for group in optimizer.param_groups:
            if group.get("maximize", False) or group["lr"] <= 0:
                raise ValueError("Optimizer groups require positive lr and maximize=False.")
        batch_norms = [name or "<root>" for name, layer in model.named_modules()
                       if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm)]
        if batch_norms:
            raise ValueError("BatchNorm is incompatible with this fastDP path: "
                             + ", ".join(batch_norms))

        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.batch_size = int(batch_size)
        self.sample_size = int(sample_size)
        self.total_steps = int(total_steps)
        self.update_interval = int(update_interval)
        self.sample_rate = self.batch_size / self.sample_size
        self.target_delta = float(target_delta)
        self.target_epsilon = float(target_epsilon)
        self.alphas = alphas
        self.eta = float(initial_eta)
        self.eta_min = float(eta_min)
        self.eta_max = float(eta_max)
        self.loss_clip_threshold = float(initial_loss_clip)
        self.steps = 0
        self.tuning_rounds = 0
        self.lr_updates_clipped = 0
        self.lr_updates_unusable = 0
        self.noise_generator = noise_generator

        # Optimizer learning rates encode relative group scales. The first group's
        # initial lr is the reference scale; eta is the global multiplier.
        reference_lr = float(optimizer.param_groups[0]["lr"])
        self.lr_scales = [float(group["lr"]) / reference_lr
                          for group in optimizer.param_groups]

        self.calibration = calibrate_noise(
            target_epsilon, target_delta, self.sample_rate, self.total_steps,
            self.update_interval, gamma, alphas)

        self.privacy_engine = PrivacyEngine(
            model,
            batch_size=self.batch_size,
            sample_size=self.sample_size,
            num_steps=self.total_steps,
            noise_multiplier=self.calibration.gradient_sigma,
            max_grad_norm=1.0,  # ignored by fastDP's automatic clipping function
            clipping_fn="automatic",
            clipping_mode="MixOpt",
            clipping_style="all-layer",
            loss_reduction="mean",
            numerical_stability_constant=1e-12,
            num_GPUs=1,
        )
        if not self.privacy_engine.named_layers:
            raise RuntimeError("fastDP found no supported trainable layers.")
        covered = {id(p) for _, layer in self.privacy_engine.named_layers
                   for p in layer.parameters() if p.requires_grad}
        unsupported = [name for name, p in model.named_parameters()
                       if p.requires_grad and id(p) not in covered]
        if unsupported:
            raise RuntimeError("Refusing to update parameters not privatized by fastDP: "
                               + ", ".join(unsupported))

    @staticmethod
    def _validate_losses(losses, expected_batch_size):
        if (not torch.is_tensor(losses) or losses.ndim != 1
                or losses.shape[0] != expected_batch_size):
            raise ValueError("loss_fn must return one scalar per example, shape [B].")
        detached = losses.detach()
        if not torch.isfinite(detached).all() or torch.any(detached < 0):
            raise ValueError("Per-example losses must be finite and non-negative.")
        return losses

    def _optimizer_direction(self):
        """Return G_DP = optimizer(m_DP), advancing optimizer state exactly once."""
        params = [p for group in self.optimizer.param_groups for p in group["params"]
                  if p.requires_grad and p.grad is not None]
        # Deduplicate shared parameters while preserving order.
        unique_params = list(dict.fromkeys(params))
        if not unique_params:
            raise RuntimeError("No privatized gradients were produced.")
        saved = {p: p.detach().clone() for p in unique_params}
        old_lrs = [group["lr"] for group in self.optimizer.param_groups]
        direction = {}
        try:
            for group, scale in zip(self.optimizer.param_groups, self.lr_scales):
                group["lr"] = scale
            self.optimizer.step()
            with torch.no_grad():
                for p in unique_params:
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

    def _release_fastdp_cache(self):
        for module in self.model.modules():
            if getattr(module, "activations", None) is not None:
                module.activations = None
            if hasattr(module, "backprops"):
                del module.backprops

    def _probe_losses(self, inputs, targets, direction, signed_eta):
        saved = {p: p.detach().clone() for p in direction}
        try:
            with torch.no_grad():
                for p, vector in direction.items():
                    p.add_(vector, alpha=float(signed_eta))
                result = self._validate_losses(
                    self.loss_fn(self.model(inputs), targets), int(inputs.shape[0]))
                return result.detach()
        finally:
            with torch.no_grad():
                for p, value in saved.items():
                    p.copy_(value)
            self._release_fastdp_cache()

    def skip_empty_batch(self):
        """Count an empty Poisson draw as a no-op round (conservative accounting)."""
        if self.steps >= self.total_steps:
            raise RuntimeError("Configured training steps are exhausted.")
        self.steps += 1
        self.privacy_engine.steps += 1
        return {"step": self.steps, "skipped_empty_batch": True, "eta": self.eta}

    def step(self, inputs, targets):
        if self.steps >= self.total_steps:
            raise RuntimeError("Configured training steps are exhausted.")
        self.model.train()
        actual_batch_size = int(inputs.shape[0])
        if actual_batch_size == 0:
            return self.skip_empty_batch()

        # fastDP's mean reduction must divide by expected Poisson lot size B, not
        # the realized size of this particular draw.
        self.privacy_engine.batch_size = self.batch_size
        for parameter in self.model.parameters():
            if hasattr(parameter, "batch_size"):
                parameter.batch_size = self.batch_size

        self.optimizer.zero_grad(set_to_none=True)
        per_example_losses = self._validate_losses(
            self.loss_fn(self.model(inputs), targets), actual_batch_size)
        per_example_losses.mean().backward()
        self.privacy_engine._create_noisy_clipped_gradient()

        private_parameter_ids = {id(parameter)
                                 for _, parameter in self.privacy_engine.named_params}
        for parameter in self.model.parameters():
            if parameter.requires_grad and id(parameter) not in private_parameter_ids:
                parameter.grad = None

        # Optimizer post-processing G_DP is computed once from the privatized gradient.
        direction = self._optimizer_direction()
        next_step = self.steps + 1
        tuning_now = (next_step % self.update_interval == 0
                      and self.calibration.loss_sigma is not None)
        diagnostics = {
            "step": next_step,
            "eta_before_update": self.eta,
            "lr_tuned": False,
            "eta_clipped": False,
            "loss_clip_threshold_before_update": self.loss_clip_threshold,
        }

        if tuning_now:
            eta_probe = self.eta
            losses_plus = self._probe_losses(inputs, targets, direction, +eta_probe)
            losses_minus = self._probe_losses(inputs, targets, direction, -eta_probe)
            sigma_l = self.calibration.loss_sigma
            # All three releases use the same R_l, as specified in Algorithm 1.
            private_plus = privatize_per_sample_losses(
                losses_plus, self.loss_clip_threshold, sigma_l,
                generator=self.noise_generator, normalizer=self.batch_size)
            private_zero = privatize_per_sample_losses(
                per_example_losses, self.loss_clip_threshold, sigma_l,
                generator=self.noise_generator, normalizer=self.batch_size)
            private_minus = privatize_per_sample_losses(
                losses_minus, self.loss_clip_threshold, sigma_l,
                generator=self.noise_generator, normalizer=self.batch_size)

            l_plus = float(private_plus.item())
            l_zero = float(private_zero.item())
            l_minus = float(private_minus.item())
            b, a = fit_symmetric_quadratic(l_plus, l_zero, l_minus, eta_probe)
            raw_eta = b / a if a != 0 else float("nan")

            # User-requested safeguard: bound the paper's GeN-DP ratio. No EMA,
            # noise gate, trust region, probe floor, or heuristic curvature rule.
            if math.isfinite(raw_eta):
                bounded_eta = min(self.eta_max, max(self.eta_min, raw_eta))
                diagnostics["eta_clipped"] = not math.isclose(
                    bounded_eta, raw_eta, rel_tol=1e-12, abs_tol=0.0)
                if diagnostics["eta_clipped"]:
                    self.lr_updates_clipped += 1
                self.eta = bounded_eta
                diagnostics["lr_tuned"] = True
            else:
                # Degenerate quadratic (a=0) or non-finite DP ratio: retain last
                # valid eta; explicitly count this instead of silently accepting it.
                self.lr_updates_unusable += 1

            # Conservative practical choice from Section 4.1: next R_l is the
            # sum of the three *privatized* loss estimates from this tuning round.
            proposed_r_l = l_plus + l_zero + l_minus
            self.loss_clip_threshold = max(proposed_r_l, 1e-12)
            diagnostics.update({
                "quadratic_b": b,
                "quadratic_a": a,
                "eta_raw": raw_eta,
                "eta_after_update": self.eta,
                "probe_eta": eta_probe,
                "private_loss_plus": l_plus,
                "private_loss_zero": l_zero,
                "private_loss_minus": l_minus,
                "loss_clip_threshold_proposed": proposed_r_l,
                "loss_clip_threshold_floored": proposed_r_l <= 1e-12,
                "loss_clip_threshold_after_update": self.loss_clip_threshold,
            })
            self.tuning_rounds += 1

        # Apply w <- w - eta * G_DP. eta is guaranteed to be within user bounds.
        if not (self.eta_min <= self.eta <= self.eta_max):
            raise RuntimeError(f"eta escaped configured bounds: {self.eta}.")
        with torch.no_grad():
            for parameter, vector in direction.items():
                parameter.add_(vector, alpha=-self.eta)

        self.privacy_engine.unlock()
        self.steps += 1
        self.privacy_engine.steps += 1
        diagnostics.update({
            "eta": self.eta,
            "loss_clip_threshold": self.loss_clip_threshold,
            "tuning_rounds": self.tuning_rounds,
            "lr_updates_clipped": self.lr_updates_clipped,
            "lr_updates_unusable": self.lr_updates_unusable,
        })
        return diagnostics

    def get_privacy_spent(self):
        if self.steps == 0:
            return {"epsilon": 0.0, "delta": self.target_delta,
                    "optimal_order": None, "gradient_steps": 0, "loss_queries": 0}
        epsilon, order = composed_epsilon(
            self.calibration.gradient_sigma,
            self.calibration.loss_sigma,
            self.sample_rate,
            self.target_delta,
            self.steps,
            3 * self.tuning_rounds,
            self.alphas,
        )
        return {"epsilon": epsilon, "delta": self.target_delta,
                "optimal_order": order, "gradient_steps": self.steps,
                "loss_queries": 3 * self.tuning_rounds}

    @property
    def active_deviations(self):
        return [
            f"eta is clipped to [{self.eta_min:g}, {self.eta_max:g}] (user-requested safeguard; not in paper)"
        ]
