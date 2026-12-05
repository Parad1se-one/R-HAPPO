# Learned Rooted-Forest Toy Results

Updated: 2026-07-13

## RF-Tree-7 confirmatory batch

- Batch: `results/aaai2027_toy_rf_tree7/20260713_110253`
- Design: HAPPO-predecessor vs R-HAPPO-ancestor, seeds 0--9, 200K steps, matched
  random legal topological orders.
- Validation: 20/20 runs complete; each seed has 20 diagnostic checkpoints through 200K;
  all 200 paired update orders are identical; all required diagnostic fields are finite.
- Statistics: IQM with 20,000 bootstrap replicates and bootstrap seed 20270713.

The installed `rliable` stratified bootstrap was found to draw from global NumPy state despite
receiving a `RandomState`. Original outputs are retained under `analysis_original_rliable/`;
reported intervals use an explicit deterministic seed-resampling implementation. Point estimates
and all qualitative conclusions are unchanged.

| Metric | HAPPO | R-HAPPO |
|---|---:|---:|
| Final-five evaluation median IQM | 3.740 [3.585, 3.806] | 3.745 [3.585, 3.824] |
| Normalized AUC IQM | 3.547 [3.444, 3.606] | 3.543 [3.446, 3.597] |
| Late predecessor/ancestor practical-surrogate variance | 0.993 [0.974, 0.998] | 0.994 [0.977, 0.998] |
| Late predecessor factor ESS | 1996.1 [1994.6, 1997.3] | 1995.2 [1993.3, 1997.1] |
| Late ancestor factor ESS | 1998.6 [1998.4, 1999.1] | 1998.7 [1997.8, 1999.4] |

The paired final-return effect is `R-HAPPO - HAPPO = +0.0036 [-0.0093, 0.0221]`.
The probability of improvement is `0.545 [0.280, 0.800]`. These results do not support a
meaningful learned-performance advantage on RF-Tree-7.

The mechanism result is mixed but informative. Removing non-ancestor predecessors improves the
factor ESS, and raw late-window rows show substantially smaller ancestor-factor variance. Once
the factor is multiplied by the centralized-GAE clipped term, however, the frozen pooled
predecessor/ancestor variance ratio is slightly below one. Thus the practical joint-GAE sample
surrogate does not inherit the ideal local-surrogate variance ordering in this setting. This is
consistent with the protocol's stated boundary: the exact certificate proves the ideal result,
whereas centralized GAE and clipping introduce correlations outside that guarantee.

## Paper decision

RF-Tree-7 should not be presented as positive return evidence for R-HAPPO. It is suitable as a
transparent boundary result in the anonymous artifact or limitations discussion: the structural
factor is compressed exactly as intended, but this alone neither guarantees lower practical
surrogate variance nor higher neural-PPO return.

Per the frozen protocol, the next experiment is `RF-Forest-2x7`, which increases irrelevant
predecessor inflation without increasing ancestor depth. If that stress test still shows no
practical or return benefit, stop the learned-toy scaling line and do not spend resources on
RF-Tree-15 for this submission.

## RF-Forest-2x7 stress test

- Batch: `results/aaai2027_toy_rf_forest2x7/20260713_114841`
- Design: two independent seven-agent trees; all other settings match RF-Tree-7.
- Validation: 20/20 runs complete; all 200 paired update orders are identical; all required
  fields are finite.

| Metric | HAPPO | R-HAPPO |
|---|---:|---:|
| Final-five evaluation median IQM | 3.730 [3.672, 3.774] | 3.750 [3.694, 3.789] |
| Normalized AUC IQM | 3.395 [3.337, 3.439] | 3.412 [3.360, 3.443] |
| Late predecessor/ancestor practical-surrogate variance | 0.985 [0.980, 0.991] | 0.988 [0.981, 0.992] |
| Late predecessor factor ESS | 1987.6 [1984.9, 1989.7] | 1985.4 [1980.8, 1987.8] |
| Late ancestor factor ESS | 1997.7 [1996.6, 1998.3] | 1997.3 [1995.0, 1998.2] |

The paired final-return effect is `+0.0190 [-0.0267, 0.0758]`, with probability of improvement
`0.570 [0.300, 0.820]`. The point estimates are mildly positive but the uncertainty includes
negative and negligible effects; this is not strong positive evidence.

Forest-2x7 increases the factor ESS gap from roughly 2--4 effective samples on Tree-7 to roughly
10--12, so the irrelevant-predecessor stress operates as designed. Nevertheless, the practical
surrogate variance ordering again goes in the opposite direction and the return effect remains
uncertain. This strengthens the boundary conclusion: factor compression is real, but it is not
sufficient for a practical centralized-GAE variance or performance gain.

## Final decision

Stop the learned-toy scaling line and do not run RF-Tree-15 for AAAI 2027. The exact certified
game remains the appropriate evidence for the theorem itself. The learned Tree-7 and Forest-2x7
results should be retained in the anonymous artifact and, if space permits, summarized as a
limitation/boundary result rather than used as a positive main-paper figure.
