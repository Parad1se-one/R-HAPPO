# Reproducing the paper

## Naming and source of truth

The method is **Rooted-Forest Heterogeneous-Agent Proximal Policy Optimization (R-HAPPO)**. The canonical import and command are `rhappo`. One experiment registry defines methods, seeds, budgets, evaluation rules and data locations.

## Configuration policy

The principal SMAC optimizer uses actor/critic Adam learning rates .0005, five epochs each, GAE lambda .95, entropy .01 and gradient cap 10. The 27m configuration uses gamma .95, PPO clip .05 and 20×160 rollouts over 10M transitions.

Paper-matched comparisons share their architecture, critic, optimizer, rollout budget and evaluation schedule. These task-specific settings reproduce the published experiments:

| Cell | Budget | Rollout | Gamma / clip | Architectural or evaluation detail |
| --- | --- | --- | --- | --- |
| 27m HAPPO and clip-HAPPO pairs | 10M | 20×160 | .95 / .05 | recurrent actors; 40 evaluation episodes |
| Official A2PO pair | 10M | 10×320 | .99 / .20 | official shared-policy/two-stage loop; 32 evaluation episodes |
| 3s5z | 10M | 20×160 | .99 / .20 | one actor/critic minibatch |
| 3s5z_vs_3s6z | 10M | 10×160 | .95 / .10 | two actor/critic minibatches |
| MMM2 | 20M | 20×160 | .95 / .20 | feedforward actor |
| Ant, Walker2d, HalfCheetah | 10M | 8×200 | .99 / .20 | continuous actors; logged episodic training returns; final-ten median |
| RF-Tree / RF-Forest | 200K | 20×100 | .99 / .20 | two-layer width-32 tanh, lr .0003; final-five endpoint |
| Co-parent / graph errors | 200K / 1M | 20×100 | .99 / .20 | tabular sampled-GAE PPO, lr .003; exact-policy evaluation |
| Football | requested 5M | 16×400 | .995 / .20 | original GRF_MARL network and native win records |

`rhappo show NAME` resolves inheritance. `rhappo run NAME --method METHOD --seed SEED` prints the backend configuration. `--profile unified` creates an explicitly labeled new replication using the principal 27m hyperparameters for SMAC/MuJoCo. Archived paper results remain attached to their original configurations.

## Numerical verification

```bash
python -m pip install -e '.[test]'
python -m rhappo verify
python -m rhappo.studies.graph_audit
```

The main verifier checks IQMs, intervals, PoI, cohort endpoints, ratio diagnostics and exact identities. The extended verifier independently reduces the three-seed mask results, factorial cells, controlled learning contrasts and football curves, and checks file hashes. The graph audit reconstructs 3,968 graph/source/clipping conditions from compact NPZ policy arrays.

## Recompute primary aggregates

```bash
MPLBACKEND=Agg python scripts/reproduce_primary.py \
  --output-dir outputs/recomputed_primary --figure-dir outputs/figures
```

This uses all ten seed endpoints and retains cohort labels and the missing early curve prefix. Output stays separate from stored evidence. The five-seed exploratory and frozen summaries have their own named records.

## Controlled learning

```bash
python -m rhappo run coparent --method dag_safe --seed 41001 \
  --coupling .8 --execute --output outputs/coparent_seed41001
python -m rhappo run graph_errors --method drop_both --seed 52001 \
  --execute --output outputs/graph_errors_seed52001
```

Each update has 2,000 joint transitions. Co-parent learning uses 100 updates, couplings 0/.4/.8 and ten seeds. Graph errors use 500 updates, coupling .8 and twenty seeds; both 200K and 1M evidence windows are retained. All declared arms are listed in the registry. Bitwise reproduction depends on the recorded numerical runtime; paired identity controls are tested within a shared runtime.

The gap factorial runs through `python -m rhappo.studies.gap.gap_factorial --out NEW_DIRECTORY`; its fixed-RMS stress uses `python -m rhappo.studies.gap.gap_factorial_stress --out NEW_DIRECTORY`. Both preserve all cells and require new output locations.

## Simulator training

Install `.[training]`, the relevant simulator and its dependencies. SMAC requires StarCraft II and SMAC; MuJoCo requires a compatible MuJoCo environment. HARL and official A2PO code are vendored under `external/` with their licenses. Historical package freezes are retained under `data/` and frozen protocols under `provenance/protocols/`.

The SMAC/A2PO runtime additionally uses PySC2, `s2clientprotocol`, `smac`, `absl-py` and TensorBoardX. The recorded benchmark environment has Python 3.11.5, PyTorch 2.4.0+cu121, NumPy 1.26.4, PySC2 4.0.0, protobuf 3.20.0 and `s2clientprotocol` 5.0.15.95299.0. Use that isolated Linux environment when matching the historical simulator stack. The portable source/numerical checks and CPU smoke are validated separately on the release-validation runtime.

MA-MuJoCo task labels retain the historical `*-v2` aliases. The archived
released wrapper and current compatibility pipeline map them to Gymnasium
`Ant-v5`, `Walker2d-v5` and `HalfCheetah-v5`. Requested/effective IDs are
explicit in plans and precheck receipts; new runs also record installed
Gymnasium/MuJoCo versions. Historical package freezes and current compatibility
replications keep separate runtime identities.

The supported source syntax is Python 3.10–3.12. Local release checks use
macOS/Python 3.12; the GitHub analysis workflow exercises 3.10/3.11/3.12 on Linux.
Actual Actions results are verified at publication. Use
`constraints/analysis-py312.txt` for the locally validated numerical package
versions. Full historical simulator freezes remain under `data/`.

Main-map gradient probes require successful-source policy/critic/normalizer checkpoints. Their source construction and statistical kernels are in `rhappo/studies/gradient_probe/`; the release includes the per-candidate numerical audit, seeds 11–13 and all three masks.

Football numerical reproduction uses `data/extended/football/`. Its scientific configuration records retain the actual architecture, optimizer, gamma, rollout and evaluation settings. The integration overlay is recovered from the recorded source snapshot and retains the upstream Apache-2.0 license. Two other selected source files match upstream exactly. The dependency is pinned to GRF_MARL commit `6cf67a509dc204f5f413adaa57619652580c80f1`:

```bash
python scripts/setup_football.py                 # inspect the dependency plan
python scripts/setup_football.py --download      # fetch source and apply the verified overlay
```

Follow the [upstream simulator/dependency installation](https://github.com/jidiai/GRF_MARL/tree/6cf67a509dc204f5f413adaa57619652580c80f1). The helper fetches source plus the template's 31,902-byte built-in-opponent descriptor, verifies its pinned Git blob, preserves existing runtime directories and omits learned pretrained-policy archives. It never unpickles the descriptor during installation. `RHAPPO_GRF_MARL_ROOT` supports an existing prepared runtime in another location. Native `win` events are mandatory; zero win rates are retained and score/reward proxies cannot substitute for missing wins.

