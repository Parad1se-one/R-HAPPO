# AAAI 2027 Confirmatory Protocol

Frozen before observing seeds 6--10: 2026-07-13 (Asia/Shanghai)

## Research Questions

1. Does the original five-seed `27m_vs_30m` advantage replicate on untouched seeds?
2. With scheduling held to the same randomized legal topological distribution, does ancestor conditioning improve over the full predecessor factor?
3. How different are the predecessor- and ancestor-factor versions of the implemented post-update clipped joint-GAE surrogate on the same rollout?

## Frozen Matrix

| Label | Algorithm | Order distribution | Training factor | Seeds | Budget |
|---|---|---|---|---:|---:|
| HAPPO-random-all | HAPPO | uniform random permutation | all preceding agents | 6--10 | 10M |
| HAPPO-random-topo | HAPPO | randomized Kahn topological order | all preceding agents | 6--10 | 10M |
| R-HAPPO-random-topo | R-HAPPO | randomized Kahn topological order | preceding ancestors | 6--10 | 10M |

All arms use the existing `27m_vs_30m`, `3x9_balanced` forest, tuned HAPPO configuration, 20 rollout threads, evaluation schedule, architecture, critic, optimizer, PPO settings, and 10M environment-step budget. No paper-facing seed may be replaced or discarded. A crashed run may only resume from its own checkpoint under the same frozen source/config hashes.

The manifest is seed-major: the three matched arms of seed 6 are queued before seed 7, and so on. This reduces systematic load-window differences without changing the statistical unit or allowing result-dependent scheduling.

Environment, initialization, and order sampling use separate random streams. The order seed is `training_seed + 1,000,003` and must not consume global Python or Torch RNG state.

## Endpoints

The primary seed score is the median of the final ten evaluation win rates at or before 10M steps.

The primary confirmatory contrast is R-HAPPO-random-topo minus HAPPO-random-all on seeds 6--10. The mechanism contrast is R-HAPPO-random-topo minus HAPPO-random-topo. The scheduling contrast is HAPPO-random-topo minus HAPPO-random-all.

For each contrast, report the two method IQMs, stratified-bootstrap 95% intervals, probability of improvement, and all five paired seed differences. Use 20,000 bootstrap resamples with bootstrap seed `20270713`. Do not interpret `PoI > 0.5` as a conventional significance test.

Secondary endpoints are the IQM learning curve on the existing common evaluation grid, normalized AUC through 10M steps, and first crossing of win rate `0.5`. The threshold and endpoints must not be changed after results are observed.

Original seeds 1--5 and confirmatory seeds 6--10 must be reported separately. A pooled 10-seed result is secondary and cannot replace a failed confirmatory result. Three-seed or otherwise incomplete arms do not enter the paper.

## Practical-Surrogate Diagnostic

After each actor finishes its PPO update, evaluate both factors on the same full rollout without gradient tracking:

```text
z_pred = predecessor_factor * min(rho_i * A_GAE, clip(rho_i) * A_GAE)
z_anc  = ancestor_factor    * min(rho_i * A_GAE, clip(rho_i) * A_GAE)
```

Log active-sample count, both means and variances, ancestor-minus-predecessor mean gap, mean absolute per-sample gap, correlation, variance ratio, current-ratio clip fraction, factor statistics/lengths, actor-update wall time, and peak GPU memory. This is a post-update diagnostic of the implemented same-batch clipped joint-GAE surrogate. It is not called theoretical bias and is not presented as a direct empirical proof of the ideal local-surrogate theorem.

The frozen diagnostic summary uses rows from the final 10% of training (`step >= 9M`). It reports both all agents and the graph-defined compressed subset `cond_set_size_happo > cond_set_size_anc`. Within each seed/scope, first and second moments are pooled using active-sample counts; method summaries use the same five-seed IQM/bootstrap protocol. No agent or time window is selected after observing the values.

## Decision Rules

- If the confirmatory direction reverses or is materially uncertain, downgrade the abstract and conclusion; do not hide the result with pooled seeds.
- If HAPPO-random-topo explains most of the original gap, attribute benchmark gains primarily to scheduling rather than ancestor reduction.
- Only a stable R-HAPPO-random-topo advantage over HAPPO-random-topo supports a benchmark-level factor-reduction mechanism claim.
- A large practical-surrogate gap strengthens the structural-prior/approximation framing and rules out any claim of implemented clipped-loss equality.
- All outcomes, including negative outcomes, remain in the anonymous data archive.

## Reproducibility Gate

Each batch root must contain launcher-generated `launch_protocol.json` with the exact request, Git commit, source/config/forest/analysis-script SHA-256 hashes, command, Python/platform information, SC2 path, and GPU/driver snapshot. The launcher must reject reuse of a batch root if any frozen request or source hash differs.

The non-paper-facing smoke uses seed 101, 100K steps, and one run per arm. Formal seeds 6--10 may start only after all smoke runs write a summary, at least one evaluation event, finite practical-surrogate rows, and no traceback.
