# HyFreeDP

A PyTorch implementation of :

**Towards Hyperparameter-Free Optimization with Differential Privacy**  
Ruixuan Liu and Zhiqi Bu, ICLR 2025.

This repository contains the HyFreeDP implementation.

## Repository layout

```text
hyfreedp/       HyFreeDP implementation
tests/          Unit tests
notebooks/      End-to-end verification experiments
README.md       Project overview and setup
pyproject.toml  Package metadata and dependencies
requirements.txt
```

## Installation

FastDP is hosted in the public `fast_differential_privacy` repository and is pinned to a specific commit in `pyproject.toml`. Installing from the public repository does not require GitHub authentication. Then install HyFreeDP and its pinned FastDP dependency:

```bash
git clone https://github.com/Srikrishna69420/HyFreeDP_Implementation.git
cd HyFreeDP_Implementation
pip install -e .
```

For development and tests:

```bash
pip install -e ".[dev]"
pytest
```

The FastDP dependency is pinned to commit `ef53d8db2fe26d7345bdbe475cd810c32aa69968` in `pyproject.toml`. This keeps the external implementation reproducible without copying it into this repository.

## Quick start

Use a per-example loss function, such as:

```python
loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
```

Create an optimizer and a `HyFreeDPTrainer`. The optimizer's initial learning rate is a direction scale; HyFreeDP applies its own global `eta`.

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1.0,
    betas=(0.9, 0.999),
    weight_decay=0.01,
)

trainer = HyFreeDPTrainer(
    model,
    optimizer,
    loss_fn,
    batch_size=expected_batch_size,
    sample_size=len(train_dataset),
    total_steps=training_steps,
    target_epsilon=epsilon,
    target_delta=delta,
    update_interval=5,
)
```

Use `PoissonBatchSampler` and `poisson_collate` for the training loader; a shuffled fixed-size loader does not match the accountant's Poisson-sampling assumption:

```python
loader = DataLoader(
    train_dataset,
    batch_sampler=PoissonBatchSampler(N, expected_batch_size / N, training_steps),
    collate_fn=poisson_collate,
)
for batch in loader:
    if batch is None:
        trainer.skip_empty_batch()
    else:
        inputs, targets = batch
        trainer.step(inputs, targets)
```

The runnable ImageNet-pretrained ViT-Small/CIFAR-10 experiment is in [notebooks/verify_hyfreedp_vit_small_cifar10_eps1.ipynb](notebooks/verify_hyfreedp_vit_small_cifar10_eps1.ipynb). It uses Poisson sampling, the expected batch size in both mechanisms, and reports the composed privacy loss for gradient and loss releases.

## Implementation status

This is a research implementation, not a certified DP library. The current trainer is single-process and supports PyTorch AdamW and SGD. It relies on FastDP's supported per-sample gradient layers, Poisson sampling, add/remove adjacency, and the exact dependency commit pinned in `pyproject.toml`. The trainer refuses to proceed when a trainable parameter is not covered by FastDP. Run the included unit tests and the notebook's preflight checks in the target environment; a successful import or training run alone is not a proof of a formal privacy guarantee.

## Dependency

FastDP source: [the separate FastDP fork](https://github.com/Srikrishna69420/fast_differential_privacy). HyFreeDP imports FastDP at runtime; it does not copy or modify that repository.
