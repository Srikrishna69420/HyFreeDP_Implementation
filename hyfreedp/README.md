# HyFreeDP paper-faithful implementation

This package implements the ICLR 2025 paper “Towards Hyperparameter-Free Optimization with Differential Privacy” (Liu and Bu), Algorithm 1 and Appendix C.

## Implemented

- Per-sample gradient normalization using fastDP's automatic clipping path, with a 1e-12 stabilizer to approximate the paper's R_g -> 0+ limit.
- Three-point quadratic fitting from privatized losses at w - eta G_DP, w, and w + eta G_DP.
- Scalar per-example loss clipping and Gaussian noise according to Eq. (7).
- End-to-end RDP composition of T gradient mechanisms and 3 floor(T/K) loss mechanisms, with bisection calibration of sigma_l following Appendix C.
- AdamW and SGD post-processing. Optimizer state advances once per training round; the resulting direction is then scaled by HyFreeDP's eta.

## Scope and explicit caveats

- Algorithm 1 specifies three points. Five points are shown only in an illustration.
- The default loss-threshold policy, sum_previous, follows the paper's practical recommendation to use the sum of the previous private losses. Set loss_clip_threshold_mode="center_previous" for the literal pseudocode's previous center loss.
- The paper does not specify how to handle noisy non-positive curvature or a non-descent fitted slope. When b/a is undefined or non-positive, the previous eta is kept; no other guard (trust region, noise gate, curvature floor) is applied.
- The loss function must return finite, non-negative per-example losses with shape [B], e.g. CrossEntropyLoss(reduction="none").
- The RDP accountant assumes independent Poisson sampling with q = expected_batch_size / N. Use PoissonBatchSampler and poisson_collate. Fixed-size shuffled batches are not silently treated as an exact Poisson sampler.
- This initial implementation is single-process and supports torch.optim.AdamW and torch.optim.SGD only. It rejects BatchNorm and any trainable parameter not covered by fastDP's supported per-sample layers, rather than allowing a non-private gradient update.
- The repository's RDP implementation is reused for both mechanisms. The composition structure follows Appendix C, but this is not a claim that the authors' AutoDP backend is reproduced bit-for-bit.
- Do not use a publicly fixed random seed for a run claiming a formal DP guarantee. Sampling and Gaussian-noise randomness must be unknown to the adversary.

## Minimal setup

Create an AdamW optimizer with the paper's defaults (betas=(0.9, 0.999), weight_decay=0.01), and use CrossEntropyLoss(reduction="none"). Instantiate HyFreeDPTrainer with the expected batch size, dataset size, total number of Poisson sampling rounds, epsilon, delta, and K=5.

Use a DataLoader with batch_sampler=PoissonBatchSampler(N, B/N, T) and collate_fn=poisson_collate. For an empty Poisson draw, call trainer.skip_empty_batch(); otherwise pass inputs and targets to trainer.step(inputs, targets).

The optimizer's initial learning rates are used only as relative scales across parameter groups. The global learning rate is trainer.eta, initialized to 1e-4. Do not attach an external learning-rate scheduler.
