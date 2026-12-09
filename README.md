# HyFreeDP

A PyTorch implementation of :

**Towards Hyperparameter-Free Optimization with Differential Privacy**  
Ruixuan Liu and Zhiqi Bu, ICLR 2025.

This repository contains the HyFreeDP implementation.

## Repository layout

```text
hyfreedp/       HyFreeDP implementation
tests/          Unit tests
README.md       Project overview and setup
pyproject.toml  Package metadata and dependencies
requirements.txt
```

## Installation

FastDP is currently hosted in fast_differential_privacy, so you must have access to it and configure Git authentication first. With GitHub CLI:

```bash
gh auth login
gh auth setup-git
```

Then install HyFreeDP and its pinned FastDP dependency:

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

The FastDP dependency is pinned to a specific commit in `pyproject.toml`. This keeps the external implementation reproducible without copying it into this repository.

## Quick start

Use a per-example loss function, such as:

```python
loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
```

Create an optimizer and a `HyFreeDPTrainer`:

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

For the complete sampler/DataLoader pattern and implementation caveats, see [the package documentation](hyfreedp/README.md).

## Implementation status

This is an initial research implementation, not a certified or independently validated DP library. In particular, the current trainer is single-process, supports AdamW and SGD, and relies on the documented assumptions and limitations in [hyfreedp/README.md](hyfreedp/README.md). Verify the privacy accounting and run an end-to-end experiment in your target environment before relying on a formal privacy guarantee.

## Dependency

FastDP source: [the separate private FastDP repository](https://github.com/Srikrishna69420/fast_differential_privacy). HyFreeDP imports FastDP at runtime; it does not copy or modify that repository.
