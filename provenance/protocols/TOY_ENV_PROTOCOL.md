# Learned Rooted-Forest Toy Protocol

Frozen: 2026-07-13, before any learned-toy result was observed.

## Purpose

This experiment is a learned bridge between the exact dynamic-programming certificate in
`CERTIFIED_GAME.md` and approximate benchmark training. It does not re-prove the theorem and
is not accepted or rejected according to whether R-HAPPO obtains higher return.

The primary question is whether replacing the order-induced predecessor factor by the true
ancestor factor changes the same-rollout practical clipped-surrogate statistics in the
theorem-predicted direction. Return is secondary because neural PPO, centralized GAE, clipping,
and finite optimization are outside the exact local-surrogate theorem.

## Frozen Main Setting

- Environment: `RF-Tree-7`, edges `0->1, 0->2, 1->3, 1->4, 2->5, 2->6`.
- Horizon: 4; discount `gamma=0.99`; transition noise `eta=0.03`.
- Initial local states: independent Bernoulli(0.5).
- Actions: binary and simultaneous.
- Observation: the current states of self and all graph ancestors, with non-visible slots set
  to `-1`, plus normalized time. This is ancestor-local and does not reveal non-ancestors.
- Reward: uniform average of bounded parent-local terms. No depth weighting is used in the main
  experiment.
- Critic input: full state and normalized time, identical for both methods.
- Update order: a uniformly sampled legal topological order from an independent RNG stream.
  Paired methods use the same order seed.
- Methods: HAPPO with the full predecessor factor and R-HAPPO with the ancestor factor. All
  other code and hyperparameters are identical.
- Seeds: `0..9`; failed runs are resumed with the same seed and configuration, never replaced.
- Budget: 200,000 environment steps per run; evaluation every 10,000 steps.
- Network: separate two-layer tanh MLPs, width 32; Adam actor/critic learning rate `3e-4`.
- PPO: 5 epochs, 4 minibatches, clip 0.2, GAE lambda 0.95, entropy 0.01, value coefficient 0.5,
  maximum gradient norm 10.

## Environment Equations

For root node `i`:

```text
reward_i = 1[action_i == state_i]
next_state_i = state_i XOR action_i XOR noise_i
```

For non-root node `i` with parent `p(i)`:

```text
reward_i = 1[action_i == (state_i XOR action_p(i))]
next_state_i = state_i XOR action_i XOR state_p(i) XOR action_p(i) XOR noise_i
```

The scalar team reward returned to every actor is `mean_i(reward_i)`. Therefore reward and
transition are exactly parent-local, rewards are bounded in `[0,1]`, and the graph is a rooted
tree. The policy remains a decentralized product policy.

## Outcomes and Statistics

Primary diagnostics are computed after each actor update on the same complete rollout and do
not enter backpropagation:

- predecessor and ancestor factor variance and normalized ESS;
- predecessor/ancestor conditioning-set sizes;
- mean, variance, mean absolute gap, variance ratio, and correlation of the two practical
  clipped-surrogate samples;
- current-agent clipping fraction and update runtime.

Secondary performance summaries are the median of the final five evaluations per seed,
across-seed IQM, learning-curve normalized AUC, paired-seed IQM differences, 95% bootstrap
intervals (20,000 replicates; seed 20270713), and probability of improvement. AUC uses the
10,000-step evaluation grid and carries the first observed evaluation back to step zero. We
report all ten seeds regardless of direction. Mean/std, best/worst-seed gaps, and post-hoc
success thresholds are not primary evidence. Mechanism summaries use the final 20% of training.

## Gates

1. Unit tests must verify graph closure, local transition/reward invariance, bounded rewards,
   observation locality, deterministic seeding, and HARL-compatible array shapes.
2. A two-arm smoke must reach an evaluation event, emit finite diagnostics, and use identical
   sampled topological orders at common steps.
3. If the smoke passes, all ten paired seeds are launched without inspecting performance for
   a favorable subset.
4. `RF-Forest-2x7` is run next regardless of the sign of the Tree-7 return difference; it is a
   predeclared irrelevant-predecessor stress test. `RF-Tree-15` remains lower priority.

## Interpretation Rules

- Lower practical-surrogate variance supports the implementation-level compression mechanism,
  not exact theorem equivalence under centralized GAE.
- A return gain is supportive but not guaranteed by the theorem.
- No return gain with successful factor compression is a valid negative performance result.
- A violation of the predicted exact identities is first treated as an implementation or
  assumption-audit failure, not explained away using benchmark complexity.
