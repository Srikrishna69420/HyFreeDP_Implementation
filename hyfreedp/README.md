# HyFreeDP implementation notes

This is a research implementation of the algorithmic components in the ICLR 2025 paper “Towards Hyperparameter-Free Optimization with Differential Privacy” (Liu and Bu), especially Algorithm 1 and the privacy composition described in Appendix C. The implementation-specific choices and departures below are not claims made by the paper.

## Implemented

- Per-sample gradient normalization using fastDP's automatic clipping path, with a 1e-12 stabilizer to approximate the paper's R_g -> 0+ limit.
- Three-point quadratic fitting from privatized losses at w - eta G_DP, w, and w + eta G_DP.
- Scalar per-example loss clipping and Gaussian noise according to Eq. (7). The implementation computes `(sum_i min(L_i, R_l) + sigma_l * R_l * Z) / B`; callers must pass the expected Poisson batch size B explicitly. The realized batch size is never used as the denominator.
- End-to-end RDP composition of T gradient mechanisms and 3 floor(T/K) loss mechanisms, with bisection calibration of sigma_l following the paper's RDP composition structure.
- AdamW and SGD post-processing. Optimizer state advances once per training round; the resulting direction is then scaled by HyFreeDP's eta.

## Scope and explicit caveats

- Algorithm 1 specifies three points. Five points are shown only in an illustration.
- The loss-threshold policy uses the sum of the three previous privatized loss estimates, following the paper's practical recommendation. The positive floor applied when this noisy sum is non-positive is an implementation safeguard and post-processing step.
- The paper gives eta = b/a. The implementation applies this when a and b are finite and positive; otherwise it retains the previous eta as a numerical safeguard. No arbitrary positive-curvature floor is imposed.
- The loss function must return finite, non-negative per-example losses with shape [B], e.g. CrossEntropyLoss(reduction="none").
- The RDP accountant assumes independent Poisson sampling with q = expected_batch_size / N. Use PoissonBatchSampler and poisson_collate. Fixed-size shuffled batches are not silently treated as an exact Poisson sampler.
- This initial implementation is single-process and supports torch.optim.AdamW and torch.optim.SGD only. It rejects BatchNorm and any trainable parameter not covered by fastDP's supported per-sample layers, rather than allowing a non-private gradient update.
- The repository's RDP implementation is reused for both mechanisms. The composition structure follows Appendix C, but this is not a claim that the authors' AutoDP backend is reproduced bit-for-bit.
- Do not use a publicly fixed random seed for a run claiming a formal DP guarantee. Sampling and Gaussian-noise randomness must be unknown to the adversary.

## Minimal setup

Create an AdamW optimizer with the paper's defaults (betas=(0.9, 0.999), weight_decay=0.01), and use CrossEntropyLoss(reduction="none"). Instantiate HyFreeDPTrainer with the expected batch size, dataset size, total number of Poisson sampling rounds, epsilon, delta, and K=5.

Use a DataLoader with batch_sampler=PoissonBatchSampler(N, B/N, T) and collate_fn=poisson_collate. For an empty Poisson draw, call trainer.skip_empty_batch(); otherwise pass inputs and targets to trainer.step(inputs, targets). Use `trainer.get_privacy_spent()` for the end-to-end report; FastDP's own engine report only covers gradient releases and does not include HyFreeDP's three scalar loss releases per tuning round.

The optimizer's initial learning rates are used only as relative scales across parameter groups. The global learning rate is trainer.eta, initialized to 1e-4. Do not attach an external learning-rate scheduler.
