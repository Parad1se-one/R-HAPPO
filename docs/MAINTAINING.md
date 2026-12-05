# Maintaining R-HAPPO

## Source and configuration ownership

`configs/experiments.json` is the experiment registry. Manuscript PDFs and
LaTeX sources are maintained separately from this code-and-data release.
Each backend consumes the serialized scientific
configuration; runtime paths, ports and device/library metadata are recorded
separately. Add experiments with explicit seeds, budget, endpoint, graph,
methods and evidence identity, then test plan-to-backend configuration binding.

## Frozen evidence

Keep `data/` and historical source hashes immutable. New training writes a new
output directory. Published exploratory/frozen cohorts, E1's three-seed study,
controlled tasks and new unified replications retain separate identities.
Correct a derived display value in the manuscript through a source-backed
reduction and a regression test. Record the change and its source.

## Dependency and vendor changes

Preserve each upstream license and source identity under `external/` and
`provenance/`. Change integrations in `rhappo/integrations/` where possible.
For a vendor update, record the exact revision and behavioral difference and
rerun the numerical, configuration, runner and cleanup checks. Simulator IDs
and effective versions belong in both the plan and runtime receipt.

Historical freezes describe the original Linux simulator stack. Portable
constraints describe a separately tested local analysis environment. Their
roles and verification platforms are listed in `REPRODUCING.md`.

## Verification and release

The research showcase lives in `demo/`. Edit `demo/src/`, then run
`python scripts/build_demo.py` and `python scripts/build_demo.py --check`.
Both `demo/index.html` (Chinese) and `demo/index.en.html` (English) embed the
same evidence. Keep translations in `demo/src/en.json`; missing translations
fail the build. Run `node demo/i18n-qa.mjs` for English layout and bidirectional
state-preserving language-switch acceptance. The builder binds every displayed result to versioned numerical evidence and
graph YAML, retaining estimator definitions, source selectors and SHA-256
hashes in `demo/evidence.json`. Run `node demo/verify.mjs`, the demo pytest
module and optional browser acceptance before updating the release manifest.
Keep external platform bridge scripts and private administrative files outside
this standalone module. See `demo/README.md` for embedding and QA commands.

1. Run analysis tests from a fresh complete source checkout with `.[test]`.
2. Run training-dependent tests and `scripts/smoke_training.py` with CPU training
   dependencies. Real simulator jobs have their own requirements and receipts.
3. Verify the code-and-data scope in `provenance/release_scope.json`, the
   numerical evidence, demo freshness and paper-to-code reference index.
   Manuscript updates are reviewed in the separate publication workspace.
4. Keep the version identical in `pyproject.toml`, `rhappo/__init__.py` and
   `CITATION.cff`.
5. Refresh current hashes in `provenance/sources.json` and
   `provenance/relocation.csv`, retaining historical source hashes and the
   transformation history. Regenerate `MANIFEST.sha256` last.
6. Run `python scripts/check_release.py`. Build the complete source ZIP, run
   `python scripts/check_release.py --archive PATH`, then install the unpacked
   final archive in a fresh environment and repeat the checks.
7. Review README, citation, MIT/CC BY/third-party notices, paper links and the
   external repository view. Publish an author-approved fresh-history initial
   commit/tag. Public visibility and upload require author confirmation.

## Run lifecycle

Execution requires a new output directory. `resolved_run.json` is saved before
training, `effective_configuration.json` is the consumed scientific payload,
and `run_state.json` records running/completed/failed/interrupted status.
Successful runs additionally write `completion.json` with actual steps and
their counter/loop evidence. Simulator precheck failures occur before run
creation. GRF cancellation terminates only the child-owned process session;
each acquired A2PO environment/logger registers cleanup immediately.

The released installation channel is the complete source ZIP/checkout plus
editable installation. The registry lists the supported paper tasks; MPE is
a reserved adapter outside that list.
