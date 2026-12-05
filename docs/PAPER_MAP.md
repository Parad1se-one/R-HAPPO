# Paper-to-code and evidence map

This code-and-data release maps the accepted paper's claims to implementations
and numerical evidence. Manuscript PDFs and LaTeX sources are maintained
separately; the public repository contains the implementation and reproduction
resources for the entries below.

| Paper item | Implementation | Numerical evidence |
| --- | --- | --- |
| Structural marginalization and Algorithm 1 | `rhappo/utils/dag_utils.py`, `rhappo/algorithms/ratios.py`, `rhappo/integrations/harl/rhappo_runner.py` | exact enumeration and graph audits |
| Figure 1 / Table 1: graph and retained factors | `rhappo/configs/dags/` | `data/traces/structural_factor_counts.csv` |
| Table 2: effective training settings | `configs/experiments.json`, `rhappo/registry.py` | resolved plans and recorded configurations |
| Table 3 / Figure 4a: primary HAPPO pair | `rhappo/experiments/smac.py`, `scripts/reproduce_primary.py` | `data/primary_smac27m/` |
| Table 3 / Figure 4b: clip-HAPPO pair | `rhappo/integrations/harl/{r_,}clip_happo_runner.py` | `data/evaluation_protocol/`, clip traces in `data/traces/` |
| Table 3 / Figure 4c: A2PO pair | `rhappo/integrations/a2po_official/` | `data/smac_a2po/` |
| Figure 2: exact forest / co-parent boundary | `scripts/exact_enumeration.py`, `scripts/audit_dag.py` | `data/traces/exact_*`, `data/exact_dag_exhaustive_audit.json` |
| Figure 3: Ant, Walker2d, HalfCheetah | `rhappo/experiments/common.py`, MuJoCo adapter | corresponding raw curves in `data/traces/` |
| Table 4: matched-order isolation | `smac27m_order` registry entry | `data/matched_order_smac27m/` |
| Table 5: boundary SMAC maps | per-task entries in the registry | `data/evaluation_protocol/`, `data/smac_3s5z_vs_3s6z/`, `data/smac_mmm2/` |
| Table 6: graph shapes | balanced/deep/wide graph YAMLs | `data/extended/graph_shapes/`, shape traces in `data/traces/` |
| Order-distribution control | legal, full-shuffle and priority samplers | `data/order_ablation/` |
| Table 7 / Supplement Tables 11–12: mask and gradient probes | `rhappo/studies/mainmap/`, `rhappo/studies/gradient_probe/` | `data/extended/mainmap_masks/` |
| Supplement: learned factored tasks | `rhappo/experiments/factored.py`, `rhappo/envs/rooted_forest_toy.py` | `data/learned_toy/` |
| Supplement: practical gradient and certified game | `rhappo/utils/practical_gradient.py`, `scripts/practical_boundary.py`, `scripts/certified_game.py` | exact tests / stored tables |
| Supplement: clipping × GAE × reuse | `rhappo/studies/gap/` | `data/extended/gap_factorial/`, `data/extended/gap_stress/` |
| Supplement: co-parent learning | `rhappo/studies/coparent/`, `rhappo/studies/learning.py` | `data/extended/coparent/` |
| Supplement: missing/spurious edges | `rhappo/studies/graph_errors/`, `rhappo/studies/graph_audit.py` | `data/extended/graph_errors/` |
| Supplement: football | `rhappo/experiments/football.py`, GRF adapter | `data/extended/football/` |

Original/frozen SMAC cohorts, optimizer pairs, controlled studies and football each retain their own protocol identity. The displayed pooled ten-seed result, the five-seed cohort values, peak metrics and fixed endpoints are individually labeled by population and estimator.

## Conditioning and reference identifiers

The local marginalization identity conditions on the current state or
observation information, the current action, and the retained predecessor
actions. General DAGs use the co-influence safe set; on rooted forests it
reduces to ancestors. The validators and exact audits exercise these graph
contracts with fixed policies and graph-local assumptions.

`provenance/paper_reference_labels.json` records the formal identifiers used
by code comments, checked against the separately maintained manuscript at
release preparation. It contains reference labels and source hashes.

