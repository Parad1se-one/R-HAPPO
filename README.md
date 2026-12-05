# R-HAPPO

English | [简体中文](README.zh-CN.md)

**Rooted-Forest Heterogeneous-Agent Proximal Policy Optimization**

Official implementation for **Not Every Predecessor Matters: Ancestor-Conditioned Sequential Policy Optimization**, accepted to the **AAAI 2027 Main Technical Track**.

Linyi Wang, Ziao Qiu, Jia Ma, Yichao Zhang, Jihong Guan, Lingcheng Liu, Lingrui Chen.
Corresponding authors: Yichao Zhang and Jihong Guan, Tongji University.

[Interactive showcase — English](demo/index.en.html) · [中文展示](demo/index.html) · [Accepted submission](https://openreview.net/forum?id=HvrqG8mKZY)

R-HAPPO samples legal topological update orders and retains ancestor importance ratios. The general-DAG utilities implement the co-influence safe set. The ideal local-surrogate guarantee, practical clipping boundary, and benchmark evaluation are mapped in [the paper guide](docs/PAPER_MAP.md).

## Interactive research showcase

After cloning or downloading the repository, open [`demo/index.en.html`](demo/index.en.html) or [the Chinese version](demo/index.html) in a browser for a self-contained,
offline exploration of the update graph, exact marginalization model and ten
experiment categories. The repository builder reads numerical evidence and
graph specifications directly; each category records its protocol and source
paths, and the page exports the complete display data with SHA-256 provenance.
The language selector preserves the selected experiment, graph order and
controls; both entry points embed identical scientific data and work offline.

```bash
python scripts/build_demo.py --check
node demo/verify.mjs
```

See [demo maintenance and browser checks](demo/README.md). The standalone page
can also be embedded in the multi-robot research platform or served as static
web content.

## Install and verify

Use Python 3.10–3.12 from a source checkout; release validation uses Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m rhappo verify
python -m rhappo list
```

The verifier reconstructs stored numerical summaries and checks the evidence inventory. Core tests exercise graph logic and exact finite-action identities. Training tests additionally use `.[training]`; simulator runs require separately installed environments.

Release channel: code-and-data source ZIP/checkout with editable installation.
Root-level `configs/`, `data/`, and `external/` supply the experiment resources.
Use the full source archive when installing; a standalone wheel omits these resources.

## One experiment interface

```bash
# Inspect the paper experiment and its effective configuration.
python -m rhappo show smac27m
python -m rhappo run smac27m --method rhappo --seed 1

# Explicit execution writes a new run directory.
python -m rhappo run smac27m --method rhappo --seed 1 \
  --cuda --execute --output outputs/smac27m/rhappo_seed1
```

`configs/experiments.json` is the experiment index. Shared settings are inherited once; paper-specific task and optimizer settings are explicit. `run` prints a plan by default. Every executed run records its resolved and effective configuration, digest, runtime versions, actual completed steps and terminal state. Interrupted/failed runs retain their state receipt.

The `paper` profile binds each result to the configuration used in the paper. The `unified` profile applies the main 27m optimization/rollout settings across the HAPPO/R-HAPPO SMAC and MuJoCo tasks and records new replications separately:

```bash
python -m rhappo run walker2d --method rhappo --seed 1 --profile unified
```

MA-MuJoCo retains the archived `Ant-v2`, `Walker2d-v2` and `HalfCheetah-v2`
task aliases. The released compatibility pipeline executes the corresponding
Gymnasium v5 environments; plans and runtime receipts expose both IDs.
Historical stack records and new runtime versions are documented separately.

## Paper result reference

| SMAC 27m pair | Seeds | Base IQM [95% CI] | Restricted IQM [95% CI] |
| --- | --- | --- | --- |
| HAPPO / R-HAPPO | 1–10 | .549 [.409, .598] | .719 [.690, .764] |
| clip-HAPPO / R-clip-HAPPO | 1–5 | .717 [.671, .746] | .679 [.542, .775] |
| A2PO / R-A2PO | 1–5 | .865 [.620, .932] | .911 [.750, .979] |

The ten-seed descriptive result retains exploratory/frozen cohort labels. The matched-order comparison, boundary maps, continuous-control traces, graph/order ablations, and supplementary mechanism studies have separate evidence entries. The football study uses native win rates, with peak-of-cross-seed-mean and fixed-endpoint metrics labeled separately.

## Repository layout

| Directory | Purpose |
| --- | --- |
| `rhappo/` | Algorithm, environment adapters, runners, controlled studies and CLI |
| `configs/` | Paper experiment index and shared defaults |
| `rhappo/configs/dags/` | Fixed graph specifications |
| `data/` | Numerical evidence grouped by paper experiment |
| `demo/` | Offline interactive research showcase, generated data and editable sources |
| `scripts/` | Exact audits and primary-result reconstruction |
| `tests/` | Numerical, configuration, interface and runner tests |
| `docs/` | Reproduction instructions and paper-to-code map |
| `provenance/` | Source mapping, frozen protocols and evidence hashes |
| `external/` | HARL, official A2PO, and the pinned GRF_MARL integration overlay with original licenses |

[Reproduction](docs/REPRODUCING.md) · [Paper map](docs/PAPER_MAP.md) · [Naming and interfaces](docs/NAMING.md) · [Maintainer guide](docs/MAINTAINING.md) · [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Licenses and publication materials

Original software, showcase code and numerical artifact files use the [MIT license](LICENSE). Third-party components retain their respective notices; see [third-party notices](THIRD_PARTY_NOTICES.md).

This initial public repository contains the implementation, experiment settings,
numerical evidence, reproduction tools and bilingual showcase. Manuscript PDFs
and LaTeX sources are maintained separately. Signed copyright forms and private
administrative documents remain in the publication workspace. The associated manuscript uses
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); its publication files
will be added in an author-approved update. The accepted submission is linked above.

Simulator assets and the full historical large-task checkpoint/buffer archive are installed or obtained separately; numerical evidence and compact controlled-policy parameters used by the verifiers are included.

