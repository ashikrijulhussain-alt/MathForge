# Research Protocol

MathForge is an experimental framework, not a claim of a novel optimizer.

## Research question
How do common first-order optimizers behave under different curvature, feature scales, noise levels, and initial conditions?

## Baselines
Gradient Descent, Momentum, RMSProp, and Adam.

## Experimental discipline
- State a falsifiable hypothesis before running experiments.
- Fix and report random seeds.
- Compare methods on identical data and initial conditions.
- Tune hyperparameters using comparable search budgets.
- Repeat stochastic trials and report mean and standard deviation.
- Record runtime, objective value, iteration count, and divergence.
- Include negative results and limitations.
- Review related literature before claiming novelty.

## Suggested test functions
Sphere, anisotropic quadratic, Rosenbrock, and synthetic regression objectives.

## Novelty checklist
Identify the closest published methods, write the precise mathematical difference, analyze computational cost, run ablations, and validate across multiple problem families before claiming a contribution.
