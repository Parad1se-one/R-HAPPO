# Certified Finite-Horizon Forest Markov Game

This document certificates the deterministic audit implemented by
`scripts/analyze_aaai2027_certified_forest_game.py`. It is a theorem-facing
finite model, not a learned benchmark or evidence that SMAC satisfies the same
conditions.

## Model

- Agents: five binary-action agents with edges `0 -> 1`, `0 -> 2`, `1 -> 3`,
  and `2 -> 4`. The audited agent is `3`; under order `(0,1,2,3,4)`, agent `2`
  is a predecessor but not an ancestor.
- Horizon and discount: three steps, `gamma = 0.9`.
- State and action: each agent has `s_i, a_i in {0,1}`. The initial state is an
  independent product of Bernoulli variables with probabilities
  `(0.35, 0.30, 0.40, 0.25, 0.45)`.
- Root transition:
  `P(s'_i=1) = 0.15 + 0.20 s_i + 0.25 a_i`.
- Non-root transition with parent `p(i)`:
  `P(s'_i=1) = 0.10 + 0.10 s_i + 0.15 a_i + 0.10 s_p + 0.15 a_p`.
  Next-state components are conditionally independent given the current state
  and joint action.
- Root reward:
  `r_i = 0.20 (2s_i-1)(2a_i-1) + 0.10(2a_i-1)`.
- Non-root reward:
  `r_i = 0.20 (2s_i-1)(2a_i-1) + 0.40` when `a_i=a_p`, and the final term is
  `-0.40` otherwise. The team reward is the sum of local rewards.
- Observation and policy: agent `i` observes the state bits in
  `Anc(i) union {i}`. Its Bernoulli action-one probability is
  `sigmoid(theta_i + 0.35 mean(2s_j-1))` over that closure. The old parameters
  are `(-0.45,-0.20,0.10,-0.05,0.25)`.

## C1--C6 Certificate

| Condition | Certificate |
|---|---|
| C1 graph-local rewards | Every `r_i` uses only `(s_i,a_i)` and, if present, its parent variables. |
| C2 graph-local controlled transitions | Every next-state component uses only the same node and its parent; the joint kernel is their product. |
| C3 product policies and support | The joint policy is the product of five Bernoulli policies; sigmoid probabilities lie strictly in `(0,1)`, giving common support. |
| C4 ancestor-local observations | Policy features use exactly `Anc(i) union {i}` state bits. |
| C5 discounted return | `gamma = 0.9` and all finite-state/action rewards are bounded. |
| C6 ancestor-chain graph | The graph is a rooted tree; every ancestor closure is totally ordered. |

The script enumerates all 32 joint states, 32 joint actions, and 32 next states.
Backward dynamic programming computes exact finite-horizon `Q` and `V`; no
trajectory Monte Carlo or learned function approximation is used. Transition,
joint-action, and propagated state distributions are tested to sum to one to
`1e-12` tolerance.

## Verified Outcomes

- Maximum variation of agent 3's sequential local advantage when only the
  non-ancestor predecessor action `a_2` changes: `4.996e-16`.
- Maximum predecessor-versus-ancestor clipped local-objective gap across the
  frozen policy-shift sweep: `7.806e-18`.
- Predecessor/ancestor local-surrogate variance ratio: `1.000` to `1.086`.
- Maximum predecessor-versus-ancestor unclipped joint-gradient gap:
  `1.388e-11`.
- Removing true immediate ancestor `1` from the retained factor yields a
  maximum objective gap of `0.02251`.

Separately, the two-independent-root binary example from the paper reproduces
unclipped gradients `1.0/1.0` and clipped gradients `1.98/1.28`. That example
certifies the joint-clipping boundary; it is not presented as a failure of the
ideal local clipped-surrogate result verified above.

Raw outputs are in
`results/analysis/aaai2027_certified_forest_game/`. The automated test is
`tests/test_aaai2027_certified_forest_game.py`.
