# Wonderfall-31p

31-param PyTorch transformer for 10-digit addition (100% accuracy)

## About

This repository contains `submission.py`, a mathematically rigorous and fully compliant 31-parameter PyTorch port of Wonderfall's phenomenal 40-parameter MLX model for the [AdderBoard](https://github.com/anadim/adderboard) challenge.

By deduplicating properly tied parameter scalars across the architecture into precisely 31 unique `nn.Parameter` values, and constructing the structural network matrices cleanly in `__init__`, this model perfectly strictly adheres to all constraints:
- **Genuine Autoregressive** (Carries propagate properly via `321+654=` LSB-first sequencing)
- **Standard Forward Pass** (Purely dense `F.linear`, `F.embedding` and dot-product attention without arbitrary matrix slicing in `forward()`)
- **Strict Parameter Count** (Exactly 31 distinct numeric values across all trainable components)
- **Perfect Accuracy** (100% evaluated on verify.py)

## Run Verification

```bash
# Assuming the adderboard eval script is present
python verify.py submission.py
```
