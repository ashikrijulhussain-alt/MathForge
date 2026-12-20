# MathForge

A NumPy-first laboratory for studying the mathematics and behaviour of machine-learning optimization algorithms.

## Features
- Linear and binary logistic regression
- Mean squared error and binary cross-entropy
- Gradient Descent, Momentum, RMSProp, and Adam
- Central-difference gradient checking
- Reproducible synthetic datasets
- Optimizer comparison example
- Automated tests and GitHub Actions

## Install
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q
```

## Run examples
```bash
python examples/gradient_check.py
python examples/linear_regression.py
python examples/optimizer_comparison.py
```

## Research integrity
This repository is an educational and experimental framework. It implements established methods; it does not claim a novel optimizer or a scientific discovery. Any future proposed method must be compared fairly with published baselines and evaluated using reproducible experiments.

See [mathematical notes](docs/MATHEMATICAL_NOTES.md) and [research protocol](docs/RESEARCH_PROTOCOL.md).
