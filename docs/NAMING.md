# Public names and interfaces

| Surface | Public name |
| --- | --- |
| Repository and displayed method | `R-HAPPO` |
| Python package and command | `rhappo` |
| Ratio configuration helpers | `rhappo.algorithms.RHAPPOConfig`, `build_rhappo_run_kwargs` |
| Main experiment | `rhappo run smac27m` and task-specific registry entries |
| Learned factored tasks | `rhappo run factored_tree` / `factored_forest` |
| Controlled mechanism studies | `rhappo/studies/` |
| Archived numerical evidence | `data/`, grouped by paper experiment |

The public release exposes one Python namespace, `rhappo`, and one command, `rhappo`. Public configuration helpers use `RHAPPOConfig` and `build_rhappo_run_kwargs`. The method's full name remains **Rooted-Forest Heterogeneous-Agent Proximal Policy Optimization**.

Python class names such as `RHAPPOHARunner`, environment variables beginning
with `RHAPPO_`, and the GRF backend's `RHAPPO` algorithm identifier follow
their programming-interface conventions. Displayed method names use `R-HAPPO`.
`RootedForestSpec`, `forest`, `ancestor`, `dag_safe` and graph-specific filenames
describe mathematical structures and retain their descriptive names.

Published numerical inputs keep their source hashes. Directory relocation and import rewriting have independent receipts. Frozen configuration strings preserve their historical contents. Rooted-forest environments and graph terminology keep their scientific names.

Development-only Humanoid/latent-torso Ant paths, the earlier HARL-based A2PO implementation and its traces, and superseded GRF reward-proxy summary rows are outside the public paper result set. A2PO/R-A2PO has one official-code integration. The corrected native-win football archive supplies the football evidence.

