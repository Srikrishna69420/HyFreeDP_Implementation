import pytest
import torch

from hyfreedp import (
    PoissonBatchSampler, fit_symmetric_quadratic,
    privatize_per_sample_losses, paper_learning_rate,
)


def test_three_point_fit_recovers_quadratic():
    l0, b0, a0, eta = 3.2, 0.7, 4.0, 0.05
    loss_plus = l0 + b0 * eta + 0.5 * a0 * eta**2
    loss_minus = l0 - b0 * eta + 0.5 * a0 * eta**2
    b, a = fit_symmetric_quadratic(loss_plus, l0, loss_minus, eta)
    assert b == pytest.approx(b0)
    assert a == pytest.approx(a0)


def test_loss_clipping_without_noise():
    losses = torch.tensor([0.2, 0.8, 1.5, 2.0], dtype=torch.float64)
    result = privatize_per_sample_losses(losses, 1.0, 0.0, normalizer=4)
    assert result.item() == pytest.approx(0.75)


def test_loss_clipping_rejects_negative_losses():
    with pytest.raises(ValueError, match="non-negative"):
        privatize_per_sample_losses(torch.tensor([1.0, -0.1]), 1.0, 1.0, normalizer=2)


def test_paper_learning_rate_is_b_over_a():
    eta, updated = paper_learning_rate(2.0, 4.0, 1e-4)
    assert eta == 0.5 and updated
    # a step size that does not exist (negative / undefined) keeps the previous eta
    assert paper_learning_rate(1.0, -1.0, 1e-4) == (1e-4, False)
    assert paper_learning_rate(1.0, 0.0, 1e-4) == (1e-4, False)
    # tiny positive curvature is NOT gated: the paper formula is used as-is
    eta, updated = paper_learning_rate(1e-3, 1e-13, 1e-4)
    assert updated and eta == pytest.approx(1e10)


def test_poisson_sampler_round_count():
    sampler = PoissonBatchSampler(100, 0.1, 7)
    batches = list(sampler)
    assert len(batches) == 7
    assert all(all(0 <= i < 100 for i in batch) for batch in batches)


def test_accountant_calibrates_both_mechanisms():
    pytest.importorskip("fastDP")
    from hyfreedp import calibrate_noise
    result = calibrate_noise(8.0, 1e-5, 0.01, 1000, update_interval=5, tolerance=1e-5)
    assert result.loss_queries == 600
    assert result.gradient_sigma > result.baseline_sigma
    assert result.loss_sigma is not None
    assert result.achieved_epsilon <= 8.0 + 1e-4


def test_loss_normalizer_uses_expected_batch_size():
    losses = torch.tensor([0.2, 0.8, 1.5, 2.0], dtype=torch.float64)
    # clipped sum at R=1: 0.2 + 0.8 + 1 + 1 = 3.0 ; divide by expected B=8 -> 0.375
    result = privatize_per_sample_losses(losses, 1.0, 0.0, normalizer=8)
    assert result.item() == pytest.approx(0.375)


def test_loss_noise_scales_with_expected_batch_size():
    losses = torch.ones(4, dtype=torch.float64)
    gen = torch.Generator().manual_seed(0)
    base = privatize_per_sample_losses(losses, 1.0, 0.0, normalizer=10).item()
    draws = [privatize_per_sample_losses(losses, 2.0, 1.5, generator=gen, normalizer=10).item()
             for _ in range(4000)]
    std = torch.tensor(draws).std().item()
    assert std == pytest.approx(1.5 * 2.0 / 10, rel=0.1)   # sigma_l * R_l / B
    assert base == pytest.approx(0.4)


def test_trainer_divides_by_expected_batch_size():
    pytest.importorskip("fastDP")
    from hyfreedp import HyFreeDPTrainer
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
    opt = torch.optim.AdamW(model.parameters(), lr=1.0)
    loss_fn = lambda out, y: torch.nn.functional.cross_entropy(out, y, reduction="none")
    trainer = HyFreeDPTrainer(model, opt, loss_fn, batch_size=8, sample_size=1000, total_steps=4,
                              target_epsilon=8.0, target_delta=1e-5, update_interval=2)
    for realized in (5, 11):
        trainer.step(torch.randn(realized, 4), torch.randint(0, 3, (realized,)))
        assert trainer.privacy_engine.batch_size == 8


def test_joint_accounting_exceeds_independent_composition():
    """Loss queries share the round's Poisson sample, so epsilon must be at least
    that of the (invalid-for-shared-sample) independent-composition shortcut."""
    pytest.importorskip("fastDP")
    import numpy as np
    from fastDP.accounting import rdp_accounting
    from fastDP.accounting.accounting_manager import DEFAULT_ALPHAS
    from hyfreedp import composed_epsilon
    q, d, T, sg, sl = 0.00064, 1e-6, 5000, 0.97, 1.5
    orders = np.asarray(DEFAULT_ALPHAS, dtype=float)
    rdp = (rdp_accounting.compute_rdp(q, sg, T, orders)
           + rdp_accounting.compute_rdp(q, sl, 3 * (T // 5), orders))
    independent = rdp_accounting.get_privacy_spent(orders, rdp, d)[0]
    joint = composed_epsilon(sg, sl, q, d, T, T // 5)[0]
    assert joint > independent


def test_calibration_meets_budget_under_joint_accounting():
    pytest.importorskip("fastDP")
    from hyfreedp import calibrate_noise, composed_epsilon
    c = calibrate_noise(1.0, 1e-6, 0.00256, 5865, update_interval=5, gamma=1.05)
    eps = composed_epsilon(c.gradient_sigma, c.loss_sigma, 0.00256, 1e-6, 5865, 5865 // 5)[0]
    assert eps <= 1.0 + 1e-5


def test_gate_rejects_noise_and_clamps():
    from hyfreedp import gated_learning_rate
    # b, a within noise -> keep eta
    assert gated_learning_rate(1.0, 5.0, 1e-4, sd_b=10, sd_a=100) == (1e-4, False)
    # clear signal but b/a far larger than 2x -> clamped
    eta, ok = gated_learning_rate(100.0, 1.0, 1e-4, sd_b=1, sd_a=0.1)
    assert ok and eta == pytest.approx(2e-4)
    # gate disabled -> paper rule
    assert gated_learning_rate(2.0, 4.0, 1e-4, 1, 1, snr_gate=None) == (0.5, True)
