"""HyFreeDP for PyTorch with a selectable learning-rate mode (``eta_mode``).

  "stabilised"  (default) HyFreeDP plus numerical safeguards (NOT in the paper).
  "paper"       HyFreeDP Algorithm 1: unguarded privatized loss probes and GeN-DP eta updates.
  "fixed"       baseline only: disables GeN-DP and behaves like DP-AdamW with fixed eta.

``trainer.active_deviations`` lists whatever differs from the paper.
"""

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
                     gradient_steps, loss_queries, alphas=None):
    """Compose T gradient and loss_queries scalar sampled-Gaussian mechanisms."""
    from fastDP.accounting import rdp_accounting
    from fastDP.accounting.accounting_manager import DEFAULT_ALPHAS

    if alphas is None:
        alphas = DEFAULT_ALPHAS
    if not 0 < sample_rate <= 1 or not 0 < target_delta < 1:
        raise ValueError("Invalid sample_rate or target_delta.")
    if gradient_steps <= 0 or loss_queries < 0 or gradient_sigma <= 0:
        raise ValueError("Invalid mechanism counts or gradient noise.")
    orders = np.asarray(alphas, dtype=float)
    rdp = rdp_accounting.compute_rdp(sample_rate, gradient_sigma, gradient_steps, orders)
    if loss_queries:
        if loss_sigma is None or loss_sigma <= 0:
            raise ValueError("Positive loss_sigma is required when loss queries exist.")
        rdp += rdp_accounting.compute_rdp(sample_rate, loss_sigma, loss_queries, orders)
    epsilon, order = rdp_accounting.get_privacy_spent(orders, rdp, target_delta)
    return float(epsilon), float(order)


def calibrate_noise(target_epsilon, target_delta, sample_rate, gradient_steps,
                    update_interval=5, gamma=1.01, alphas=None, tolerance=1e-6):
    """Calibrate sigma_g and sigma_l using the composition in paper Appendix C."""
    from fastDP.accounting.accounting_manager import DEFAULT_ALPHAS, RDPManager

    if alphas is None:
        alphas = DEFAULT_ALPHAS
    if target_epsilon <= 0 or update_interval <= 0 or gamma <= 1 or tolerance <= 0:
        raise ValueError("Invalid privacy calibration arguments.")
    loss_queries = 3 * (gradient_steps // update_interval)
    manager = RDPManager(alphas=alphas)
    sigma = manager.compute_sigma(
        target_epsilon=target_epsilon, target_delta=target_delta,
        sample_rate=sample_rate, steps=gradient_steps, threshold=tolerance
    )
    sigma_g = gamma * sigma
    eps_g, _ = composed_epsilon(sigma_g, None, sample_rate, target_delta,
                                gradient_steps, 0, alphas)
    if eps_g >= target_epsilon:
        raise RuntimeError("Gradient mechanism alone exhausts the privacy budget.")
    if loss_queries == 0:
        return NoiseCalibration(sigma, sigma_g, None, target_epsilon, eps_g,
                                gradient_steps, 0)

    def eps_at(sigma_l):
        return composed_epsilon(sigma_g, sigma_l, sample_rate, target_delta,
                                gradient_steps, loss_queries, alphas)[0]

    lo, hi = 1e-6, 1.0
    if eps_at(lo) <= target_epsilon:
        raise RuntimeError("Could not bracket loss noise multiplier from below.")
    while eps_at(hi) > target_epsilon:
        hi *= 2
        if hi > 1e12:
            raise RuntimeError("Could not bracket loss noise multiplier from above.")
    while hi - lo > tolerance * max(1.0, hi):
        mid = (lo + hi) / 2
        if eps_at(mid) > target_epsilon:
            lo = mid
        else:
            hi = mid
    return NoiseCalibration(sigma, sigma_g, hi, target_epsilon, eps_at(hi),
                            gradient_steps, loss_queries)


def privatize_per_sample_losses(losses, clip_threshold, noise_multiplier, generator=None,
                                normalizer=None):
    """Implement Eq. (7): (1/B) * [sum_i min(L_i, R_l) + sigma_l * R_l * N(0, 1)].

    ``normalizer`` is B. Under Poisson sampling it must be the *expected* batch size (a
    constant), not the realized batch size, so that the released quantity is the noisy
    sum that the sampled-Gaussian accountant covers. If omitted it falls back to the
    realized size ``losses.numel()`` (legacy behaviour).
    """
    if not torch.is_tensor(losses) or losses.ndim != 1 or losses.numel() == 0:
        raise ValueError("losses must be a non-empty tensor with shape [B].")
    if clip_threshold <= 0 or noise_multiplier < 0:
        raise ValueError("Invalid loss clipping threshold or noise multiplier.")
    if normalizer is not None and normalizer <= 0:
        raise ValueError("normalizer must be positive.")
    losses = losses.detach().to(dtype=torch.float64)
    if not torch.all(torch.isfinite(losses)) or torch.any(losses < 0):
        raise ValueError("Per-sample losses must be finite and non-negative.")
    denom = float(normalizer) if normalizer is not None else float(losses.numel())
    clipped_sum = torch.clamp(losses, max=float(clip_threshold)).sum()
    noise = torch.randn((), device=losses.device, dtype=losses.dtype,
                        generator=generator) * (noise_multiplier * clip_threshold)
    return (clipped_sum + noise) / denom


def fit_symmetric_quadratic(loss_at_w_plus_eta_g, loss_at_w,
                            loss_at_w_minus_eta_g, probe_eta, allow_negative_probe=False):
    """Fit L(w-sG)=L(w)-b*s+(a/2)*s^2 from the paper's three points.

    With ``allow_negative_probe`` a negative probe step is accepted: the formulas stay
    correct (the two probe points simply swap roles), which the paper's unguarded
    eta = b / a needs if eta ever becomes negative.
    """
    if probe_eta == 0 or (probe_eta < 0 and not allow_negative_probe):
        raise ValueError("probe_eta must be positive." if not allow_negative_probe
                         else "probe_eta must be non-zero.")
    b = (loss_at_w_plus_eta_g - loss_at_w_minus_eta_g) / (2 * probe_eta)
    a = (loss_at_w_plus_eta_g - 2 * loss_at_w + loss_at_w_minus_eta_g) / (probe_eta ** 2)
    return float(b), float(a)


def paper_learning_rate(b, a, current_eta, reject_nonpositive=True):
    """Paper line 11: eta_GeN-DP = (G.m)_DP / (m^T H m)_DP = b / a.

    No heuristic gate (trust region, noise gate, curvature floor) is applied. The only
    case handled is one where b / a does not exist as a usable step size: a non-finite
    ratio, or a non-positive one (the probe step must be a positive number, since the
    next round probes at +/- eta). Then the previous eta is kept. All inputs are DP
    outputs, so this is post-processing.

    ``reject_nonpositive=False`` removes the non-positive check and returns b / a exactly as in
    the paper (only a == 0 or non-finite values, where the ratio does not exist, are skipped).
    """
    if a == 0 or not (math.isfinite(a) and math.isfinite(b)):
        return float(current_eta), False
    candidate = b / a
    if not math.isfinite(candidate) or (reject_nonpositive and candidate <= 0):
        return float(current_eta), False
    return float(candidate), True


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
    """Single-process HyFreeDP Algorithm 1 trainer using fastDP automatic normalization.

    By default, ``eta_mode="stabilised"`` performs the three privatized loss queries every
    ``update_interval`` steps and updates eta using the GeN-DP ratio b/a. ``fixed`` is
    only a DP-AdamW/DP-SGD baseline; ``stabilised`` adds explicitly non-paper heuristics.

    Optimizer learning rates are interpreted as relative parameter-group scales; the
    global, data-adaptive learning rate is ``eta`` (initially 1e-4). ``loss_fn`` must
    return one non-negative loss per example, shape [B].
    """
    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                 loss_fn: Callable, *, batch_size: int, sample_size: int,
                 total_steps: int, target_epsilon: float, target_delta: float,
                 update_interval: int = 5, gamma: float = 1.01,
                 initial_eta: float = 1e-4, initial_loss_clip: float = 1.0,
                 loss_clip_threshold_mode: str = "sum_previous", alphas=None,
                 # ---- everything below is NOT in the paper; all OFF by default ----
                 reject_nonpositive_eta: bool = True,
                 probe_floor: Optional[float] = None,
                 ema_beta: float = 0.0,
                 noise_gate: Optional[float] = None,
                 max_ratio: Optional[float] = None,
                 eta_floor: Optional[float] = None,
                 eta_ceil: Optional[float] = None,
                 loss_clip_floor: Optional[float] = None,
                 eta_mode: str = "stabilised"):
        from fastDP import PrivacyEngine

        if not 0 < batch_size <= sample_size or total_steps <= 0:
            raise ValueError("Require 0 < batch_size <= sample_size and total_steps > 0.")
        if update_interval <= 0 or initial_eta <= 0 or initial_loss_clip <= 0:
            raise ValueError("Invalid update interval or initialization.")
        if loss_clip_threshold_mode not in ("sum_previous", "center_previous"):
            raise ValueError("Unknown loss_clip_threshold_mode.")
        if eta_mode not in ("fixed", "stabilised", "paper"):
            raise ValueError("eta_mode must be 'paper', 'stabilised' or 'fixed'.")
        if eta_mode == "fixed":
            # No tuning round ever fires => 0 loss queries, whole budget goes to gradients.
            update_interval = int(total_steps) + 1
        elif eta_mode == "stabilised":
            reject_nonpositive_eta = True
            probe_floor = 1e-3 if probe_floor is None else probe_floor
            ema_beta = 0.9 if ema_beta == 0.0 else ema_beta
            noise_gate = 2.0 if noise_gate is None else noise_gate
            max_ratio = 2.0 if max_ratio is None else max_ratio
            eta_floor = 1e-6 if eta_floor is None else eta_floor
            eta_ceil = 5e-4 if eta_ceil is None else eta_ceil
            loss_clip_floor = 1.0 if loss_clip_floor is None else loss_clip_floor
        if not 0 <= ema_beta < 1:
            raise ValueError("ema_beta must be in [0, 1).")
        for name, val in (("probe_floor", probe_floor), ("noise_gate", noise_gate),
                          ("eta_floor", eta_floor), ("eta_ceil", eta_ceil),
                          ("loss_clip_floor", loss_clip_floor)):
            if val is not None and val < 0:
                raise ValueError(f"{name} must be non-negative.")
        if max_ratio is not None and max_ratio < 1:
            raise ValueError("max_ratio must be >= 1.")
        if (max_ratio is not None or eta_floor is not None or eta_ceil is not None) \
                and not reject_nonpositive_eta:
            raise ValueError("max_ratio / eta_floor / eta_ceil assume a positive eta; "
                             "set reject_nonpositive_eta=True to use them.")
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
        self.eta, self.loss_clip_threshold = float(initial_eta), float(initial_loss_clip)
        self.loss_clip_threshold_mode = loss_clip_threshold_mode
        self.steps = self.tuning_rounds = 0
        self.eta_mode = eta_mode
        self.reject_nonpositive_eta = bool(reject_nonpositive_eta)
        self.probe_floor, self.ema_beta = probe_floor, float(ema_beta)
        self.noise_gate, self.max_ratio = noise_gate, max_ratio
        self.eta_floor, self.eta_ceil = eta_floor, eta_ceil
        self.loss_clip_floor = loss_clip_floor
        # weighted sums for the (optional) EMA; with ema_beta = 0 they equal the current round
        self._sw = self._sb = self._sa = self._sv = 0.0

        base_lr = float(optimizer.param_groups[0]["lr"])
        self.lr_scales = [float(g["lr"]) / base_lr for g in optimizer.param_groups]
        self.calibration = calibrate_noise(
            target_epsilon, target_delta, self.sample_rate, total_steps,
            update_interval, gamma, alphas
        )
        self.privacy_engine = PrivacyEngine(
            model, batch_size=batch_size, sample_size=sample_size, num_steps=total_steps,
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

    def release_activations(self):
        """Drop activations that fastDP's forward hooks cache on every forward pass.

        The hooks also fire for probe/eval forwards (which have no backward to free them),
        so a 256-image eval batch would otherwise stay pinned on the GPU until the next
        training forward.
        """
        for module in self.model.modules():
            if getattr(module, "activations", None) is not None:
                module.activations = None
            if hasattr(module, "backprops"):
                del module.backprops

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
            self.release_activations()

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
        # fastDP divides the noisy clipped gradient sum by privacy_engine.batch_size. Use the
        # EXPECTED batch size B (constant), as in Eq. (2) and in the accountant's
        # sampled-Gaussian analysis, not the realized Poisson batch size. (Per-sample
        # gradients themselves are unaffected: the backward hook rescales by the realized size.)
        self.privacy_engine.batch_size = self.batch_size
        for p in self.model.parameters():
            if hasattr(p, "batch_size"):
                p.batch_size = self.batch_size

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
        probe_eta = self.eta if self.probe_floor is None else max(self.eta, self.probe_floor)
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
                float(private_minus.item()), probe_eta,
                allow_negative_probe=not self.reject_nonpositive_eta)
            # Public std of b from the DP noise alone (R_l here is last round's release).
            noise_std_b = (math.sqrt(2.0) * self.calibration.loss_sigma
                           * self.loss_clip_threshold / self.batch_size
                           / (2.0 * abs(probe_eta)))
            beta = self.ema_beta  # beta = 0  ->  b_bar = b, a_bar = a (paper)
            self._sw = beta * self._sw + 1.0
            self._sb = beta * self._sb + b
            self._sa = beta * self._sa + a
            self._sv = beta * beta * self._sv + noise_std_b ** 2
            b_bar, a_bar = self._sb / self._sw, self._sa / self._sw
            std_b_bar = math.sqrt(self._sv) / self._sw
            # Paper line 11: eta = b / a.
            candidate, updated = paper_learning_rate(
                b_bar, a_bar, self.eta, reject_nonpositive=self.reject_nonpositive_eta)
            if updated and self.noise_gate is not None:
                updated = abs(b_bar) > self.noise_gate * std_b_bar
            if updated:
                new_eta = candidate
                if self.max_ratio is not None:
                    new_eta = min(max(new_eta, self.eta / self.max_ratio),
                                  self.eta * self.max_ratio)
                if self.eta_floor is not None:
                    new_eta = max(new_eta, self.eta_floor)
                if self.eta_ceil is not None:
                    new_eta = min(new_eta, self.eta_ceil)
                self.eta = float(new_eta)
            if not math.isfinite(self.eta) or self.eta <= 0.0:
                raise RuntimeError(f"eta is {self.eta!r} after tuning round "
                                   f"{self.tuning_rounds + 1}: the learning rate has collapsed.")
            self.tuning_rounds += 1
            diagnostics.update({"lr_updated": updated, "quadratic_b": b, "quadratic_a": a,
                                "eta_candidate": candidate, "probe_eta": probe_eta,
                                "noise_std_b": noise_std_b, "b_bar": b_bar, "a_bar": a_bar,
                                "std_b_bar": std_b_bar,
                                "private_loss_center": float(private_zero.item())})
            if self.loss_clip_threshold_mode == "sum_previous":
                threshold = float(private_plus.item() + private_zero.item() + private_minus.item())
            else:
                threshold = float(private_zero.item())
            # R_l must be strictly positive to be a clipping threshold / noise scale. The paper
            # is silent on a non-positive noisy sum, so 1e-12 is the one unavoidable numerical guard.
            self.loss_clip_threshold = max(
                threshold, 1e-12 if self.loss_clip_floor is None else self.loss_clip_floor)

        if not math.isfinite(self.eta) or self.eta <= 0.0:
            raise RuntimeError(f"Refusing optimizer update with non-positive/non-finite eta={self.eta!r}.")

        with torch.no_grad():
            for p, vector in direction.items():
                p.add_(vector, alpha=-self.eta)
        self.privacy_engine.unlock()
        self.steps += 1
        self.privacy_engine.steps += 1
        diagnostics.update({"eta": self.eta, "loss_clip_threshold": self.loss_clip_threshold})
        return diagnostics

    @property
    def active_deviations(self):
        """Everything that differs from Algorithm 1 of the paper (empty list = exact)."""
        d = []
        if self.eta_mode == "fixed":
            d.append("eta tuning disabled: constant eta, no loss queries (paper: GeN-DP tuning)")
        if self.reject_nonpositive_eta:
            d.append("keep previous eta when b/a <= 0 (paper: eta = b/a unguarded)")
        if self.probe_floor is not None:
            d.append(f"probe step floored at {self.probe_floor} (paper: probe at +/- eta)")
        if self.ema_beta > 0:
            d.append(f"EMA of b and a, beta={self.ema_beta} (paper: single-round fit)")
        if self.noise_gate is not None:
            d.append(f"noise gate {self.noise_gate} (paper: none)")
        if self.max_ratio is not None:
            d.append(f"trust region x{self.max_ratio} (paper: none)")
        if self.eta_floor is not None:
            d.append(f"eta floor {self.eta_floor} (paper: none)")
        if self.eta_ceil is not None:
            d.append(f"eta ceiling {self.eta_ceil} (paper: none)")
        if self.loss_clip_floor is not None:
            d.append(f"R_l floor {self.loss_clip_floor} (paper: none)")
        if self.loss_clip_threshold_mode == "center_previous":
            d.append("R_l = previous center loss (Algorithm 1 line 8 literally; the paper's "
                     "text says it uses the sum in practice)")
        return d

    def get_privacy_spent(self):
        if self.steps == 0:
            return {"epsilon": 0.0, "delta": self.target_delta, "optimal_order": None,
                    "gradient_steps": 0, "loss_queries": 0}
        eps, order = composed_epsilon(
            self.calibration.gradient_sigma, self.calibration.loss_sigma,
            self.sample_rate, self.target_delta, self.steps, 3 * self.tuning_rounds,
            self.alphas
        )
        return {"epsilon": eps, "delta": self.target_delta, "optimal_order": order,
                "gradient_steps": self.steps, "loss_queries": 3 * self.tuning_rounds}
