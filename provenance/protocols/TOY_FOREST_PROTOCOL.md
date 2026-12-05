# Learned RF-Forest-2x7 Stress-Test Protocol

Frozen: 2026-07-13, after RF-Tree-7 analysis and before any RF-Forest-2x7 result.

## Question

RF-Tree-7 compressed the raw correction factor but showed neither lower practical
centralized-GAE surrogate variance nor a meaningful return gain. This predeclared stress test
asks whether that conclusion changes when irrelevant predecessors are increased without
increasing true ancestor depth.

## Frozen Changes from RF-Tree-7

- Graph: two independent balanced seven-agent trees, 14 agents total.
- Each tree uses the same parent-local transition, uniform reward, horizon 4, noise 0.03,
  ancestor-local observation, and binary actions as RF-Tree-7.
- The scalar team reward remains the mean over all local rewards and is bounded in `[0,1]`.
- Legal topological orders are sampled uniformly from the 14-agent forest. Paired methods use
  the same seed-specific order RNG, so nodes from the other independent tree can inflate the
  predecessor factor but never the ancestor factor.

Everything else is unchanged: HAPPO-predecessor vs R-HAPPO-ancestor, seeds 0--9, 200K steps,
evaluation every 10K, identical networks/PPO settings, final-five median, IQM with 20,000
bootstrap replicates, late final-20% mechanism window, and no seed replacement.

## Decision Rule

The experiment is reported regardless of sign. If it again shows factor compression without
practical-surrogate or return benefit, RF-Tree-15 is stopped for this submission: additional
depth scaling would not repair the demonstrated theorem-to-centralized-GAE gap. A positive
result is interpreted as evidence specific to irrelevant-predecessor stress, not as a general
return guarantee.
