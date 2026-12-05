# Evidence and source provenance

`sources.json` records numerical-input and controlled-kernel hashes. `relocation.csv` maps the audited candidate's source paths and hashes to this layout. The canonical experiment registry and current paper define public method names, settings and result populations.

Frozen protocols under `protocols/` retain their historical wording. Two order-sampling phrases in the toy protocols were clarified during paper preparation: the implementation uniformly chooses a node from the eligible Kahn frontier at each step. The induced distribution over complete topological orders is generally nonuniform. The current paper, sampler implementation and tests use this precise definition.

Historical run directories and configuration strings preserve source identifiers. Public commands use descriptive experiment names. The benchmark-summary CSV selects the six paper-relevant SMAC/clip rows from the older summary; corrected football native-win curves and endpoints are recorded separately in `data/extended/football/`.

Original large-task checkpoints and independent rollout buffers are external assets. Their numerical summaries remain associated with their original cohorts and estimators. The compact controlled-policy NPZ sources support the exhaustive graph audit directly.

